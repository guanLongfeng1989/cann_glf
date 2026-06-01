/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "jit_executor.h"

#include <checker.h>
#include <runtime/stream.h>
#include <chrono>
#include "framework/runtime/gert_api.h"
#include "common/memory/tensor_trans_utils.h"
#include "graph/manager/util/rt_context_util.h"
#include "graph/ge_context.h"
#include "common/model/external_allocator_manager.h"
#include "graph/load/model_manager/model_manager.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"
#include "graph/utils/op_type_utils.h"
#include "common/model/ge_root_model.h"
#include "common/model/ge_model.h"
#include "graph/manager/graph_manager_utils.h"
#include "ge/ge_graph_compile_summary.h"

#define JIT_ASSERT(exp, tsk, ...)              \
  do {                                          \
    bool tmp_ret = (exp);                       \
    if (!tmp_ret) {                             \
      std::vector<gert::Tensor> error_outputs;        \
      if ((tsk.callback) != nullptr) {            \
        tsk.callback(ge::FAILED, error_outputs); \
      }                                         \
      GE_ASSERT_TRUE(tmp_ret, __VA_ARGS__);     \
      return ::ErrorResult();                   \
    }                                           \
  } while (false)

#define JIT_ASSERT_NOTNULL(v, t, ...) JIT_ASSERT(((v) != nullptr), (t), __VA_ARGS__)
#define JIT_ASSERT_SUCCESS(v, t, ...) JIT_ASSERT(((v) == ge::SUCCESS), (t),  __VA_ARGS__)
#define JIT_ASSERT_RT_OK(v, t, ...) JIT_ASSERT(((v) == 0), (t),  __VA_ARGS__)

namespace ge {
namespace {
const uint64_t kStopOnFailure = 1U;
const int32_t kJitInvalidDeviceId = -1;

struct ExecuteTiming {
  std::vector<JitExecutor::LoopTiming> loops;
};

static uint64_t g_execute_call_count = 0;
static std::vector<ExecuteTiming> g_timing_records;

static inline uint64_t GetNowNs() {
  return static_cast<uint64_t>(
    std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count());
}

static void PrintTimingRecords(GraphManager &graph_manager, CompileContext &compile_context) {
  for (size_t r = 0; r < g_timing_records.size(); ++r) {
    auto &rec = g_timing_records[r];
    for (auto &lp : rec.loops) {
      if (lp.graph != nullptr) {
        lp.all_nodes_size = lp.graph->GetAllNodesSize();
      }
      GraphNodePtr graph_node = nullptr;
      if (graph_manager.GetGraphNode(lp.compiled_graph_id, graph_node) == SUCCESS && graph_node != nullptr) {
        const auto &ge_root_model = graph_node->GetGeRootModel();
        if (ge_root_model != nullptr) {
          const auto &root_graph = ge_root_model->GetRootGraph();
          if (root_graph != nullptr) {
            lp.compiled_all_nodes_size = root_graph->GetAllNodesSize();
          }
          const auto &flatten_graph = ge_root_model->GetFlattenGraph();
          if (flatten_graph != nullptr) {
            lp.flatten_nodes_size = flatten_graph->GetAllNodesSize();
            for (const auto &node : flatten_graph->GetAllNodes()) {
              lp.op_type_counts[node->GetType()]++;
            }
          } else {
            const auto &count_graph = (root_graph != nullptr) ? root_graph : lp.graph;
            if (count_graph != nullptr) {
              for (const auto &node : count_graph->GetAllNodes()) {
                lp.op_type_counts[node->GetType()]++;
              }
            }
          }
          lp.dynamic_nodes_size = ge_root_model->GetNodesToTaskDef().size();
          const auto &sub_models = ge_root_model->GetSubgraphInstanceNameToModel();
          lp.sub_model_count = sub_models.size();
          for (const auto &kv : sub_models) {
            if (kv.second != nullptr) {
              const auto task_def = kv.second->GetModelTaskDefPtr();
              if (task_def != nullptr) {
                lp.task_size += static_cast<size_t>(task_def->task_size());
              }
            }
          }
        }
      }
      CompiledGraphSummaryPtr summary{nullptr};
      if (compile_context.GetCompiledGraphSummary(lp.compiled_graph_id, summary) == SUCCESS && summary != nullptr) {
        lp.is_static = summary->IsStatic();
        (void)summary->GetStreamNum(lp.stream_num);
        (void)summary->GetEventNum(lp.event_num);
      }
    }
  }
  for (size_t r = 0; r < g_timing_records.size(); ++r) {
    const auto &rec = g_timing_records[r];
    uint64_t total_process_ns = 0;
    uint64_t total_next_ns = 0;
    uint64_t total_gap_ns = 0;
    for (size_t i = 0; i < rec.loops.size(); ++i) {
      const auto &lp = rec.loops[i];
      const uint64_t process_ns = lp.t_after_process - lp.t_before_process;
      const uint64_t next_ns = lp.t_after_next - lp.t_before_next;
      const uint64_t gap_ns = (lp.t_before_process - lp.t_loop_start) +
                              (lp.t_before_next - lp.t_after_process) +
                              (lp.t_loop_end - lp.t_after_next);
      total_process_ns += process_ns;
      total_next_ns += next_ns;
      total_gap_ns += gap_ns;
      GELOGE(ge::FAILED,
             "  [Execute #%lu] loop[%zu] EP[%ld] graph_id[%u] %s malloc[%d] "
             "io[%zu/%zu] direct_nodes[%zu] all_nodes[%zu] "
             "compiled_nodes[%zu] flatten_nodes[%zu] dynamic_nodes[%zu] tasks[%zu] sub_models[%zu] streams[%zu] events[%zu]: "
             "ProcessAndExecuteGraphAsync %.3f us, NextPoint %.3f us, gap %.3f us",
             g_execute_call_count - g_timing_records.size() + r + 1, i, lp.ep_id, lp.compiled_graph_id,
             lp.is_static ? "static" : "dynamic", lp.need_malloc ? 1 : 0,
             lp.input_size, lp.output_size, lp.direct_nodes_size, lp.all_nodes_size,
             lp.compiled_all_nodes_size, lp.flatten_nodes_size, lp.dynamic_nodes_size,
             lp.task_size, lp.sub_model_count, lp.stream_num, lp.event_num,
              static_cast<double>(process_ns) / 1000.0,
              static_cast<double>(next_ns) / 1000.0,
              static_cast<double>(gap_ns) / 1000.0);
      std::string op_types_str;
      for (const auto &kv : lp.op_type_counts) {
        op_types_str += kv.first + ":" + std::to_string(kv.second) + " ";
      }
      GELOGE(ge::FAILED, "  [Execute #%lu] loop[%zu] EP[%ld] op_types: %s",
             g_execute_call_count - g_timing_records.size() + r + 1, i, lp.ep_id, op_types_str.c_str());
    }
    GELOGE(ge::FAILED,
           "  [Execute #%lu] summary: loops[%zu] ProcessAndExecuteGraphAsync total %.3f us, NextPoint total %.3f us, gap total %.3f us",
           g_execute_call_count - g_timing_records.size() + r + 1, rec.loops.size(),
           static_cast<double>(total_process_ns) / 1000.0,
           static_cast<double>(total_next_ns) / 1000.0,
           static_cast<double>(total_gap_ns) / 1000.0);
  }
  uint64_t grand_process_ns = 0;
  uint64_t grand_next_ns = 0;
  uint64_t grand_gap_ns = 0;
  for (const auto &rec : g_timing_records) {
    for (const auto &lp : rec.loops) {
      grand_process_ns += (lp.t_after_process - lp.t_before_process);
      grand_next_ns += (lp.t_after_next - lp.t_before_next);
      grand_gap_ns += (lp.t_before_process - lp.t_loop_start) +
                      (lp.t_before_next - lp.t_after_process) +
                      (lp.t_loop_end - lp.t_after_next);
    }
  }
  GELOGE(ge::FAILED,
         "JitExecutor::Execute 10 calls summary: ProcessAndExecuteGraphAsync total %.3f us, NextPoint total %.3f us, gap total %.3f us",
         static_cast<double>(grand_process_ns) / 1000.0,
         static_cast<double>(grand_next_ns) / 1000.0,
         static_cast<double>(grand_gap_ns) / 1000.0);
}

static int32_t &GetJitThreadDeviceId() {
  thread_local int32_t tl_device_id = kJitInvalidDeviceId;
  return tl_device_id;
}

static int32_t SetDeviceCached(int32_t device_id) {
  auto &tl_id = GetJitThreadDeviceId();
  if (tl_id == device_id) {
    return 0;
  }
  const auto ret = rtSetDevice(device_id);
  if (ret == 0) {
    tl_id = device_id;
  }
  return ret;
}

void PrepareOutputs(const ExecutionPoint &ep, std::vector<gert::Tensor> &outputs,
                    std::vector<GeTensor> &output_ge_tensors) {
  outputs.resize(ep.GetEpOutNum());
  output_ge_tensors.resize(ep.GetEpOutNum());
  for (auto &tensor : outputs) {
    tensor.SetOriginFormat(FORMAT_RESERVED);
    tensor.SetData(gert::TensorData());
  }
}

bool IsEnableBatchCpy(const std::vector<gert::Tensor> &inputs) {
  std::string input_batch_cpy_str;
  (void)GetThreadLocalContext().GetOption(configure_option::INPUT_BATCH_CPY, input_batch_cpy_str);
  GELOGI("Get input_batch_cpy_str=%s, size of inputs=%zu", input_batch_cpy_str.c_str(), inputs.size());
  return (!input_batch_cpy_str.empty() && input_batch_cpy_str == "1" && inputs.size() > 1);
}

// todo if host exec option, remember to handle
Status CopyHostInputsToDevice(UserGraphExecution &execution_task, Allocator *const allocator,
  std::vector<gert::Tensor> &device_gert_tensors) {
  const auto *external_rt_inputs = execution_task.external_rt_inputs;
  auto &inputs_memblocks = execution_task.inputs_memblocks;
  bool enable_input_batch_cpy = IsEnableBatchCpy(*external_rt_inputs);
  GE_ASSERT_SUCCESS(TensorTransUtils::TransHostGertTensorsToDevice(allocator, *external_rt_inputs,
    device_gert_tensors, inputs_memblocks, enable_input_batch_cpy));
  return SUCCESS;
}

Status FreeInputsAllocByJit(std::vector<MemBlock *> &input_blocks) {
  for (auto &mem_block: input_blocks) {
    GE_ASSERT_NOTNULL(mem_block);
    mem_block->Free();
  }
  return SUCCESS;
}

Status CopyHostInputToDeviceAfterSlice(std::vector<gert::Tensor> *inputs, std::vector<MemBlock *> &input_mem_block,
                                       std::shared_ptr<ge::Allocator> device_allocator) {
  MemBlock *mem_block_to_keep = nullptr;
  for (size_t i = 0U; i < inputs->size(); i++) {
    if ((*inputs)[i].GetPlacement() == gert::TensorPlacement::kOnHost) {
      GE_ASSERT_SUCCESS(TensorTransUtils::HostTensorToDeviceGertTensor(
          device_allocator.get(), (*inputs)[i].GetAddr(), (*inputs)[i].GetSize(), (*inputs)[i], mem_block_to_keep));
      GE_ASSERT_NOTNULL(mem_block_to_keep);
      input_mem_block.emplace_back(mem_block_to_keep);
    }
  }
  return SUCCESS;
}

Status GetAllCondInputData(const ComputeGraphPtr &graph, std::set<size_t> &data_idx) {
  GE_ASSERT_NOTNULL(graph);
  for (const auto &node : graph->GetAllNodes()) {
    auto cond_input = SymbolicInferUtil::GetCondInput(node);
    if (cond_input == nullptr) {
      continue;
    }
    if (!OpTypeUtils::IsDataNode(cond_input->GetType())) {
      continue;
    }
    int32_t data_index = -1;
    GE_ASSERT_TRUE(AttrUtils::GetInt(cond_input->GetOpDesc(), "index", data_index),
      "get data node %s index failed", cond_input->GetNamePtr());
    data_idx.insert(static_cast<size_t>(data_index));
  }
  return SUCCESS;
}

Status BuildCompileInputs(const std::vector<gert::Tensor> &ori_inputs, const ComputeGraphPtr &graph,
  std::vector<gert::Tensor> &compile_inputs) {
  std::set<size_t> need_host_data_idx;
  GE_ASSERT_SUCCESS(GetAllCondInputData(graph, need_host_data_idx));

  compile_inputs = TensorTransUtils::ShareFromGertTenosrs(ori_inputs);
  for (size_t data_idx : need_host_data_idx) {
    GELOGD("input[%u] need copy data to host.", data_idx);
    GE_ASSERT_TRUE(data_idx < compile_inputs.size());
    gert::Tensor host_tensor;
    GE_ASSERT_SUCCESS(TensorTransUtils::TransGertTensorToHost(compile_inputs[data_idx], host_tensor));
    compile_inputs[data_idx] = std::move(host_tensor);
  }
  return SUCCESS;
}
}  // namespace
JitExecutor::JitExecutor(GraphManager &graph_manager, UserGraphExecutionQueue &task_queue, ExecutionOrder &order,
                         CompileContext &compile_context, CompiledModelCache &cmc, std::mutex &mutex)
    : graph_manager_(graph_manager),
      task_queue_(task_queue),
      order_(order),
      compile_context_(compile_context),
      cmc_(cmc),
      mutex_(mutex) {}

std::unique_ptr<JitExecutor> JitExecutor::Create(GraphManager &graph_manager, UserGraphExecutionQueue &task_queue,
                                                 ExecutionOrder &order, CompileContext &compile_context,
                                                 CompiledModelCache &cmc, std::mutex &mutex) {
  auto jit = std::unique_ptr<JitExecutor>(new JitExecutor(graph_manager, task_queue, order, compile_context, cmc, mutex));
  GE_ASSERT_NOTNULL(jit);

  // add rt context before create jix executor
  jit.get()->device_id_ = static_cast<int32_t>(GetContext().DeviceId());
  GE_ASSERT_RT_OK(rtSetDevice(jit.get()->device_id_));
  GELOGI("Set device, device id:%u.", GetContext().DeviceId());
  GE_ASSERT_RT_OK(rtStreamCreate(&(jit.get()->stream_), 0));
  GE_ASSERT_RT_OK(rtStreamSetMode(jit.get()->stream_, kStopOnFailure));
  // prepare allocator
  auto device_allocator = gert::AllocatorFactory::Create("usergraph", gert::kOnDeviceHbm);
  GE_ASSERT_NOTNULL(device_allocator);
  jit.get()->device_allocator_ = std::move(device_allocator);
  GE_ASSERT_SUCCESS(graph_manager.RegisterExternalAllocator(jit.get()->stream_, jit.get()->device_allocator_));
  // 对于Execute接口，子图间的output是jit内部给的，静态图场景且没有外置allocator时需要手动申请内存，上面的device_allocator是针对tf场景不考虑用户会外置allocator
  auto jit_allocator = gert::AllocatorFactory::Create("usergraph", gert::kOnDeviceHbm);
  GE_ASSERT_NOTNULL(jit_allocator);
  jit.get()->external_allocator_ = std::move(jit_allocator);
  return jit;
}

Status JitExecutor::Finalize() {
  // remove每张子图的时候需要降序进行remove，因为前一张图中的内存会给下一张内存复用，例如输出tensor，如果前一张先释放，后一张释放的时候会出现heap-use-after-free
  // 通过给jit挂外置allocator的方法必须在load graph之前，因为LoadGraph接口中会默认create一个allocator，而在execute阶段会优先使用默认create的allocator
  // 在load graph之前外置allocator会导致load过程中去申请const、feature等内存，这就强制要求这个外置allocator的生命周期大于整个GE的生命周期，否则会在remove的时候释放const内存失败。所以不在JIT中外置allocator
  auto sorted_geps_to_inner_graph_id = SortMapByValue(geps_to_inner_ge_graph_id_, false);
  for (const auto &gep_2_id : sorted_geps_to_inner_graph_id) {
    GELOGI("[Jit]RemoveGraph %u", gep_2_id.second);
    GE_ASSERT_SUCCESS(graph_manager_.RemoveGraph(gep_2_id.second));
  }
  geps_to_inner_ge_graph_id_.clear();
  compiled_ge_graph_id_.clear();
  GE_ASSERT_RT_OK(rtSetDevice(device_id_));
  GE_ASSERT_SUCCESS(graph_manager_.UnregisterExternalAllocator(stream_));
  device_allocator_ = nullptr;
  external_allocator_ = nullptr;
  GE_ASSERT_RT_OK(rtStreamDestroy(stream_));
  GE_ASSERT_RT_OK(rtDeviceReset(device_id_));
  return SUCCESS;
}

Status JitExecutor::CompileGraph(UserGraphExecution &task, uint64_t session_id) {
  ExecutionPoint *ep;
  GE_ASSERT_RT_OK(rtSetDevice(device_id_));
  std::vector<GeTensor> ge_tensors;
  GE_ASSERT_SUCCESS(TensorTransUtils::GertTensors2GeTensors(*task.external_rt_inputs, ge_tensors));
  GE_ASSERT_SUCCESS(order_.FirstPoint(ge_tensors, ep));
  GELOGD("Get EP[%ld] of USER_GRAPH[%u] for CompileGraph", ep->GetId(), task.user_graph_id);

  auto gep = ep->FindOrCreateGuarded(*task.external_rt_inputs);
  GE_ASSERT_NOTNULL(gep);
  GELOGD("Get GEP[compiled_graph_id:%u] [compiled? %d] of EP[%ld] USER_GRAPH[%u].", gep->GetCompiledGraphId(),
         gep->Compiled(), ep->GetId(), task.user_graph_id);
  std::vector<Tensor> tensors;
  for (auto ge_tensor : ge_tensors) {
    tensors.emplace_back(TensorAdapter::AsTensor(ge_tensor));
  }
  GE_ASSERT_SUCCESS(Compile(tensors, gep, session_id));
  if (!ep->IsLast()) {
    GELOGD("Get EP[%ld] of USER_GRAPH[%u] is not last, need compile whole graph", ep->GetId(), task.user_graph_id);
    return ge::GE_GRAPH_NOT_BUILT;
  }
  return SUCCESS;
}

Status JitExecutor::LoadGraph(UserGraphExecution &task) {
  ExecutionPoint *ep;
  GE_ASSERT_RT_OK(rtSetDevice(device_id_));
  rtStream_t const stream = (task.stream == nullptr) ? stream_ : task.stream;
  std::vector<GeTensor> ge_tensors;
  GE_ASSERT_SUCCESS(TensorTransUtils::GertTensors2GeTensors(*task.external_rt_inputs, ge_tensors));
  GE_ASSERT_SUCCESS(order_.FirstPoint(ge_tensors, ep));
  GELOGD("Get EP[%ld] of USER_GRAPH[%u] for LoadGraph", ep->GetId(), task.user_graph_id);

  auto gep = ep->FindGuarded(*task.external_rt_inputs);
  if (gep == nullptr || !gep->Compiled()) {
    GELOGE(ge::FAILED, "Guarde is not exist or Compiled EP[%ld], USER_GRAPH[%u]", ep->GetId(), task.user_graph_id);
    return FAILED;
  }
  GELOGD("Get GEP[compiled_graph_id:%u] [compiled? %d] of EP[%ld] USER_GRAPH[%u].", gep->GetCompiledGraphId(),
         gep->Compiled(), ep->GetId(), task.user_graph_id);
  auto iter = geps_to_inner_ge_graph_id_.find(gep);
  GE_ASSERT_TRUE(iter != geps_to_inner_ge_graph_id_.end());
  
  GE_ASSERT_SUCCESS(compile_context_.Load(iter->second, task.load_options, stream));
  return SUCCESS;
}

Status JitExecutor::RunWithCallback(UserGraphExecution &&task) {
  ExecutionPoint *ep;
  GE_ASSERT_RT_OK(SetDeviceCached(device_id_));
  JIT_ASSERT_NOTNULL(task.external_rt_inputs, task);

  std::vector<GeTensor> ge_tensors;
  ep = order_.GetFirstPoint();
  if (ep == nullptr) {
    JIT_ASSERT_SUCCESS(TensorTransUtils::GertTensors2GeTensors(*task.external_rt_inputs, ge_tensors), task);
    JIT_ASSERT_SUCCESS(order_.FirstPoint(ge_tensors, ep), task);  
  }
  GELOGD("Get EP[%ld] of USER_GRAPH[%u]", ep->GetId(), task.user_graph_id);

  std::vector<gert::Tensor> tensors0;
  GE_MAKE_GUARD(free_input_mem, [&task]() { (void)FreeInputsAllocByJit(task.inputs_memblocks); });
  JIT_ASSERT_SUCCESS(CopyHostInputsToDevice(task, device_allocator_.get(), tensors0), task);

  std::vector<gert::Tensor> tensors1;
  auto inputs = &tensors0;
  auto outputs = &tensors1;

  std::vector<MemBlock *> input_mem_block;
  auto free_mem_block_callback = [&input_mem_block] () {
    for (auto &mem_block : input_mem_block) {
      mem_block->Free();
    }
    input_mem_block.clear();
  };
  GE_MAKE_GUARD(free_mem, free_mem_block_callback);

  while (ep != nullptr) {
    PrepareOutputs(*ep, *outputs, ge_tensors);
    GE_ASSERT_SUCCESS(ProcessAndExecuteGraphAsync(task, stream_, *inputs, *outputs, ep));
    for (size_t i = 0U; i < ge_tensors.size(); ++i) {
      JIT_ASSERT_SUCCESS(TensorTransUtils::TransRtTensorToGeTensor((*outputs)[i], ge_tensors[i]), task);
    }
    JIT_ASSERT_SUCCESS(order_.NextPoint(*ep, ge_tensors, ep), task);
    free_mem_block_callback();
    if (ep != nullptr) {
      std::swap(inputs, outputs);
      GE_ASSERT_SUCCESS(CopyHostInputToDeviceAfterSlice(inputs, input_mem_block, device_allocator_));
    }
  }
  JIT_ASSERT_RT_OK(rtStreamSynchronize(stream_), task);
  GE_CHECK_NOTNULL(task.callback);
  std::vector<gert::Tensor> host_tensors;
  GE_ASSERT_SUCCESS(TensorTransUtils::TransGertTensorsToHost(*outputs, host_tensors));
  task.callback(SUCCESS, host_tensors);
  return SUCCESS;
}

Status JitExecutor::Execute(UserGraphExecution &&task) {
  const auto ret = TryExecuteWithoutProcess(task);
  if (ret != ge::UNSUPPORTED) {
    return ret;
  }
  ExecutionPoint *ep;
  GE_ASSERT_RT_OK(SetDeviceCached(device_id_));
  rtStream_t const stream = (task.stream == nullptr) ? stream_ : task.stream;
  const bool has_allocator = (ExternalAllocatorManager::GetExternalAllocator(stream) != nullptr);

  auto first_ep = order_.GetFirstPoint();
  std::vector<GeTensor> ge_tensors;
  if (first_ep == nullptr) {
    std::vector<Tensor> tensors;
    GE_ASSERT_SUCCESS(TensorTransUtils::TransRtTensorToTensor(*task.external_rt_inputs, tensors, true));
    for (auto &t : tensors) {
      ge_tensors.emplace_back(TensorAdapter::AsGeTensor(t));
    }
  } else {
    GE_ASSERT_SUCCESS(TensorTransUtils::GertTensors2GeTensors(*task.external_rt_inputs, ge_tensors));
  }
  GE_ASSERT_SUCCESS(order_.FirstPoint(ge_tensors, ep));
  GELOGD("Get EP[%ld] of USER_GRAPH[%u]", ep->GetId(), task.user_graph_id);

  std::vector<gert::Tensor> tensors0;
  std::vector<gert::Tensor> tensors1;
  auto inputs = task.external_rt_inputs;
  auto outputs = &tensors0;

  ExecuteTiming timing;
  while (ep != nullptr) {
    LoopTiming lt{};
    lt.ep_id = ep->GetId();
    lt.direct_nodes_size = ep->GetSlicedGraph()->GetDirectNodesSize();
    lt.t_loop_start = GetNowNs();
    PrepareOutputs(*ep, *outputs, ge_tensors);
    if (ep->IsLast()) {
      outputs = task.rt_outputs;
    }
    const bool need_malloc = (!has_allocator && !ep->IsLast());
    lt.need_malloc = need_malloc;
    lt.input_size = inputs->size();
    lt.t_before_process = GetNowNs();
    GE_ASSERT_SUCCESS(ProcessAndExecuteGraphAsync(task, stream, *inputs, *outputs, ep, need_malloc, &lt));
    lt.t_after_process = GetNowNs();
    lt.output_size = outputs->size();
    for (size_t i = 0U; i < ge_tensors.size(); ++i) {
      GE_ASSERT_SUCCESS(TensorTransUtils::TransRtTensorToGeTensor((*outputs)[i], ge_tensors[i]));
    }
    task.load_options.clear();
    lt.t_before_next = GetNowNs();
    GE_ASSERT_SUCCESS(order_.NextPoint(*ep, ge_tensors, ep));
    lt.t_after_next = GetNowNs();
    if (ep != nullptr) {
      inputs = outputs;
      outputs = (outputs == &tensors0) ? &tensors1 : &tensors0;
    }
    lt.t_loop_end = GetNowNs();
    timing.loops.push_back(lt);
  }
  ++g_execute_call_count;
  g_timing_records.push_back(std::move(timing));
  if (g_execute_call_count % 10 == 0) {
    PrintTimingRecords(graph_manager_, compile_context_);
    g_timing_records.clear();
  }
  return SUCCESS;
}

Status JitExecutor::MallocOutputsForStatic(uint32_t guarded_ep_instance_id, const GuardedExecutionPoint *gep,
                                           std::vector<gert::Tensor> &outputs) {
  CompiledGraphSummaryPtr summary{nullptr};
  GE_ASSERT_SUCCESS(graph_manager_.GetCompiledGraphSummary(guarded_ep_instance_id, summary));
  if (summary->IsStatic()) {
    GraphNodePtr graph_node = make_shared<GraphNode>(guarded_ep_instance_id);
    graph_node->SetComputeGraph(gep->GetGraph());
    GE_ASSERT_SUCCESS(MallocOutputsMemory(guarded_ep_instance_id, graph_node, external_allocator_, outputs));
  }
  return SUCCESS;
}

Status JitExecutor::ProcessAndExecuteGraphAsync(UserGraphExecution &task, const rtStream_t stream,
                                                const std::vector<gert::Tensor> &inputs,
                                                std::vector<gert::Tensor> &outputs, ExecutionPoint *ep,
                                                bool need_malloc_output, LoopTiming *timing) {
  GuardedExecutionPoint *gep = nullptr;
  std::vector<gert::Tensor> compile_inputs;
  GE_ASSERT_SUCCESS(BuildCompileInputs(inputs, ep->GetSlicedGraph(), compile_inputs));
  uint32_t guarded_ep_instance_id;
  {
    std::lock_guard<std::mutex> locker(mutex_);
    gep = ep->FindOrCreateGuarded(compile_inputs);
    JIT_ASSERT_NOTNULL(gep, task);
    GELOGD("Get GEP[compiled_graph_id:%u] [compiled? %d] of EP[%ld] USER_GRAPH[%u], session_id:%llu.",
      gep->GetCompiledGraphId(), gep->Compiled(), ep->GetId(), task.user_graph_id, task.session_id);
  }
  // 需要value
  JIT_ASSERT_SUCCESS(CompileAndLoad(compile_inputs, gep, guarded_ep_instance_id, stream, task.load_options, task.session_id),
    task);
  JIT_ASSERT_NOTNULL(gep, task);
  GELOGD("ExecuteGraphWithStreamAsync GEP[ins_id:%u] of EP[%ld] USER_GRAPH[%u].", guarded_ep_instance_id,
         gep->GetOwnerEp()->GetId(), task.user_graph_id);

  if (timing != nullptr) {
    timing->compiled_graph_id = guarded_ep_instance_id;
    timing->graph = gep->GetGraph();
  }

  // 非最后一张slice graph以外的图需要尝试进行output内存的申请，因为子图间的output是jit内部给的，静态图场景且没有外置allocator时需要手动申请内存
  if (need_malloc_output) {
    GE_ASSERT_SUCCESS(MallocOutputsForStatic(guarded_ep_instance_id, gep, outputs));
  }
  JIT_ASSERT_SUCCESS(graph_manager_.ExecuteGraphWithStreamAsync(guarded_ep_instance_id, stream, inputs, outputs), task);
  return SUCCESS;
}

Status JitExecutor::TryExecuteWithoutProcess(UserGraphExecution &task) {
  auto first_ep = order_.GetFirstPoint();
  if (first_ep != nullptr && first_ep->IsLast()) {
    GELOGD("Get EP[%ld] of USER_GRAPH[%u] for LoadGraph", first_ep->GetId(), task.user_graph_id);
    auto gep = first_ep->FindGuarded(*(task.external_rt_inputs));
    if (gep == nullptr || !gep->Compiled()) {
      return ge::UNSUPPORTED;
    }
    GELOGD("Get GEP[compiled_graph_id:%u] [compiled? %d] of EP[%ld] USER_GRAPH[%u].", gep->GetCompiledGraphId(),
         gep->Compiled(), first_ep->GetId(), task.user_graph_id);
    auto iter = geps_to_inner_ge_graph_id_.find(gep);
    if (iter != geps_to_inner_ge_graph_id_.end()) {
      GELOGD("Graph id:%u No need Execute with Jit process.", iter->second);
      rtStream_t const stream = (task.stream == nullptr) ? stream_ : task.stream;
      GE_ASSERT_SUCCESS(graph_manager_.ExecuteGraphWithStreamAsync(iter->second, stream, *(task.external_rt_inputs), *(task.rt_outputs)));
      return SUCCESS;
    }
  }
  return ge::UNSUPPORTED;
}

Status JitExecutor::Compile(const std::vector<ge::Tensor> &inputs, GuardedExecutionPoint *gep, uint64_t session_id) {
  std::lock_guard<std::mutex> locker(mutex_);
  if (!gep->Compiled()) {
    auto instance_id = compile_context_.GenNewGraphId();
    GELOGI("Start to compile GEP[%u] for EP[%ld].", instance_id, gep->GetOwnerEp()->GetId());
    GE_ASSERT_TRUE(geps_to_inner_ge_graph_id_.emplace(gep, instance_id).second);

    GE_ASSERT_SUCCESS(compile_context_.Compile(instance_id, gep->GetGraph(), inputs, session_id, gep->GetOwnerEp()->GetEpGraphOptions()));
    GE_ASSERT_RT_OK(SetDeviceCached(device_id_));
    compiled_ge_graph_id_.emplace_back(instance_id);
    GE_ASSERT_TRUE(gep->SetCompiled(instance_id, gep->GetGraph()));
  }
  return SUCCESS;
}

Status JitExecutor::CompileAndLoad(const std::vector<gert::Tensor> &inputs, GuardedExecutionPoint *gep,
    uint32_t &instance_id, const rtStream_t stream, const std::map<AscendString, AscendString> &load_options,
    uint64_t session_id) {
  /*
   * | epm status    | instance exists | instance does not exist |
   * |---------------|-----------------|--------------------|
   * | not compiled  | ERROR           | compile + load     |
   * | compiled      | load            | fork + load        |
   * | loaded        | do nothing      | ERROR              |
   *
   *  NOTE: The "Compiled & Instance Exists" scenario represents a cache aged case,
   *        which has not been implemented yet.
   */
  if (!gep->Compiled()) {
    instance_id = compile_context_.GenNewGraphId();
    GELOGI("Start to compile GEP[%u] for EP[%ld], session_id: %llu.", instance_id, gep->GetOwnerEp()->GetId(),
      session_id);
    {
      std::lock_guard<std::mutex> locker(mutex_);
      GE_ASSERT_TRUE(geps_to_inner_ge_graph_id_.emplace(gep, instance_id).second);
    }

    std::map<std::string, std::string> options;
    GE_ASSERT_SUCCESS(cmc_.CreateKeyOptionForGuardedExecutionPoint(gep, options));
    GE_ASSERT_SUCCESS(compile_context_.Compile(instance_id, gep->GetGraph(), inputs, options, session_id),
      "GEP:%u, EP:%ld, session_id:%llu", instance_id, gep->GetOwnerEp()->GetId(), session_id);
    GE_ASSERT_RT_OK(SetDeviceCached(device_id_));
    // todo 编译失败的时候，需要处理死锁问题
    {
      std::lock_guard<std::mutex> locker(mutex_);
      if (gep->Compiled()) {
        GELOGI("GEP[%u] already compiled by another thread, discard duplicated compile result", instance_id);
        geps_to_inner_ge_graph_id_.erase(gep);
        instance_id = gep->GetCompiledGraphId();
      } else {
        compiled_ge_graph_id_.emplace_back(instance_id);
        GE_ASSERT_TRUE(gep->SetCompiled(instance_id, gep->GetGraph()));
      }
    }
    GE_ASSERT_SUCCESS(compile_context_.Load(instance_id, load_options, stream));
  } else {
    auto iter = geps_to_inner_ge_graph_id_.find(gep);
    if (iter == geps_to_inner_ge_graph_id_.end()) {
      instance_id = compile_context_.GenNewGraphId();
      GE_ASSERT_SUCCESS(compile_context_.Fork(gep->GetCompiledGraphId(), instance_id));
      GE_ASSERT_SUCCESS(compile_context_.Load(instance_id, load_options, stream));
      {
        std::lock_guard<std::mutex> locker(mutex_);
        auto [it, inserted] = geps_to_inner_ge_graph_id_.emplace(gep, instance_id);
        if (!inserted) {
          GELOGI("GEP[%u] already forked by another thread, reuse instance_id=%u", instance_id, it->second);
          instance_id = it->second;
        }
      }
      gep->SetForked(instance_id);
    } else {
      instance_id = iter->second;
    }
  }
  return SUCCESS;
}
bool JitExecutor::IsUserGraphNeedRebuild() {
  return std::any_of(compiled_ge_graph_id_.cbegin(), compiled_ge_graph_id_.cend(), [this](uint32_t graph_id) {
    const auto is_graph_need_rebuild = compile_context_.IsGraphNeedRebuild(graph_id);
    GELOGI("Graph instance id %u need rebuild : %d", graph_id, is_graph_need_rebuild);
    return is_graph_need_rebuild;
  });
}
}  // namespace ge