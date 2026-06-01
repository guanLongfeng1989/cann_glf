/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/om2/codegen/file_code_generator/load_and_run_file_code_generator.h"

#include <iomanip>
#include <sstream>
#include <typeindex>
#include <unordered_set>

#include "common/om2/codegen/task_code_builder/task_code_builder.h"
#include "graph/debug/ge_attr_define.h"
#include "common/om2/codegen/om2_codegen_utils.h"

namespace ge {
namespace {
constexpr uint64_t kDefaultMemBlockSize = 2UL * 1024UL * 1024UL;
constexpr uint64_t kTsMemBlockSize = 4UL * 1024UL;
constexpr uint64_t kMemAlignSize = 512UL;
}  // namespace

LoadAndRunFileCodeGenerator::LoadAndRunFileCodeGenerator(AstBuildContext &ast) : Om2ModelClassGeneratorBase(ast) {}

std::vector<DeclNode *> LoadAndRunFileCodeGenerator::BuildAnonymousNamespaceItems(
    const Om2CodegenModel &codegen_model, const std::vector<TaskCodeBuilderPtr> &task_code_builders) const {
  (void)codegen_model;
  std::vector<DeclNode *> items;
  std::unordered_set<std::type_index> helper_types;
  GE_ASSERT_SUCCESS(const_cast<LoadAndRunFileCodeGenerator *>(this)->BuildCommonHelperFunctions(items));
  for (const auto &task_code_builder : task_code_builders) {
    GE_ASSERT_NOTNULL(task_code_builder);
    if (!helper_types.insert(std::type_index(typeid(*task_code_builder))).second) {
      continue;
    }
    GE_ASSERT_SUCCESS(task_code_builder->RenderDistHelper(items));
  }
  return items;
}

MethodDef *LoadAndRunFileCodeGenerator::BuildLoadMethod(const Om2CodegenModel &codegen_model,
                                                        const std::vector<TaskCodeBuilderPtr> &task_code_builders) {
  std::vector<BodyItem> body;
  (void)BuildLoadBody(body, codegen_model, task_code_builders);
  return ast_.DefineMethod("Om2Model", "Load", {}, "aclError", body);
}

MethodDef *LoadAndRunFileCodeGenerator::BuildGetRtModelHandleMethod() const {
  return ast_.DefineMethod("Om2Model", "GetRtModelHandle", {}, "aclmdlRI", {ast_.Return("model_handle_")});
}

Status LoadAndRunFileCodeGenerator::BuildLoadBody(std::vector<BodyItem> &body, const Om2CodegenModel &codegen_model,
                                                  const std::vector<TaskCodeBuilderPtr> &task_code_builders) {
  body.push_back(dev_ext_info_mem_ptrs_.Resize(codegen_model.aicpu_task_count));
  uint32_t dispatch_idx = 0;
  for (const auto &task_code_builder : task_code_builders) {
    GE_ASSERT_NOTNULL(task_code_builder);
    if (IsTableDrivenType(task_code_builder->GetTaskType())) {
      const auto stream_id = static_cast<int64_t>(task_code_builder->GetHeader().stream_id);
      body.push_back(ChkStatus(
          ast_.Call("DispatchOp", {ast_.Var("OpDef", "kOpDefs")[static_cast<int64_t>(dispatch_idx)].Addr(),
                                   ast_.InitListWithDesignators({{"total_dev_mem_ptr", total_dev_mem_ptr_},
                                                                 {"session_scope_mem_ptr", session_scope_mem_ptr_},
                                                                 {"constants", constants_},
                                                                 {"args_table", args_table_},
                                                                 {"func_handles", func_handles_.Attr("data")()},
                                                                 {"stream", stream_list_[stream_id]},
                                                                 {"model_id", model_id_},
                                                                 {"instance_handle", instance_handle_},
                                                                 {"model_handle", model_handle_},
                                                                 {"event_list", event_list_},
                                                                 {"event_id_mem_map", mem_event_id_mem_map_},
                                                                 {"dev_dynamic_mem_ptrs", dev_dynamic_mem_ptrs_},
                                                                 {"overflow_addr", overflow_addr_}})})));
      dispatch_idx++;
    } else {
      std::vector<BodyItem> task_body;
      GE_ASSERT_SUCCESS(task_code_builder->RenderDistribution(task_body));
      body.push_back(ast_.Block(task_body));
    }
  }
  body.push_back(ChkStatus(AclmdlRIBuildEnd(model_handle_, nullptr)));
  body.push_back(ast_.Return("ACL_SUCCESS"));
  return SUCCESS;
}

bool LoadAndRunFileCodeGenerator::IsTableDrivenType(ModelTaskType type) const {
  return type == ModelTaskType::MODEL_TASK_KERNEL || type == ModelTaskType::MODEL_TASK_EVENT_RECORD ||
         type == ModelTaskType::MODEL_TASK_EVENT_WAIT || type == ModelTaskType::MODEL_TASK_FUSION_START ||
         type == ModelTaskType::MODEL_TASK_FUSION_END || type == ModelTaskType::MODEL_TASK_END_GRAPH;
}

uint32_t LoadAndRunFileCodeGenerator::ModelTaskTypeToOpDispatchType(ModelTaskType type) const {
  switch (type) {
    case ModelTaskType::MODEL_TASK_KERNEL:
      return 0U;  // DISPATCH_AICORE
    case ModelTaskType::MODEL_TASK_EVENT_RECORD:
      return 1U;  // DISPATCH_EVENT_RECORD
    case ModelTaskType::MODEL_TASK_EVENT_WAIT:
      return 2U;  // DISPATCH_EVENT_WAIT
    case ModelTaskType::MODEL_TASK_FUSION_START:
      return 3U;  // DISPATCH_FUSION_START
    case ModelTaskType::MODEL_TASK_FUSION_END:
      return 4U;  // DISPATCH_FUSION_END
    case ModelTaskType::MODEL_TASK_END_GRAPH:
      return 5U;  // DISPATCH_END_GRAPH
    default:
      return 0U;
  }
}

DeclNode *LoadAndRunFileCodeGenerator::BuildOpDefTable(const Om2CodegenModel &codegen_model,
                                                       const std::vector<TaskCodeBuilderPtr> &task_code_builders,
                                                       size_t &table_entry_count) const {
  (void)codegen_model;
  std::vector<Arg> entries;
  for (const auto &task_code_builder : task_code_builders) {
    GE_ASSERT_NOTNULL(task_code_builder);
    if (!IsTableDrivenType(task_code_builder->GetTaskType())) {
      continue;
    }
    const auto &header = task_code_builder->GetHeader();
    const auto opdef_data = task_code_builder->GetOpDefBuildData();

    auto build_arg_list = [this](const std::vector<OpArgBuildData> &args) -> Arg {
      if (args.empty()) {
        return Arg(nullptr);
      }
      std::vector<Arg> arg_entries;
      for (const auto &a : args) {
        std::vector<int64_t> padded_shape(8, 0);
        if (a.type == 5) {
          for (size_t i = 0; i < a.shape_info_data.size() && i < 8U; ++i) {
            padded_shape[i] = a.shape_info_data[i];
          }
        } else {
          for (size_t i = 0; i < a.shape_dims.size() && i < 8U; ++i) {
            padded_shape[i] = a.shape_dims[i];
          }
        }
        uint32_t num_dims = (a.type == 5) ? static_cast<uint32_t>(a.shape_info_data.size())
                                          : static_cast<uint32_t>(a.shape_dims.size());
        Arg raw_data_arg(nullptr);
        uint32_t raw_data_len = 0U;
        if (!a.raw_data.empty()) {
          std::ostringstream oss;
          for (const auto byte : a.raw_data) {
            oss << "\\" << std::oct << std::setw(3) << std::setfill('0') << static_cast<int>(byte);
          }
          raw_data_arg = ast_.ReinterpretCast("const uint8_t *", Arg::StringLiteral(oss.str()));
          raw_data_len = static_cast<uint32_t>(a.raw_data.size());
        }
        arg_entries.push_back(ast_.InitList({
            a.type,
            a.ptr_idx,
            static_cast<int64_t>(a.offset),
            static_cast<int64_t>(a.size),
            a.data_type,
            a.format,
            ast_.InitList(std::vector<Arg>(padded_shape.begin(), padded_shape.end())),
            static_cast<int64_t>(num_dims),
            static_cast<int64_t>(a.custom_value),
            raw_data_arg,
            static_cast<int64_t>(raw_data_len),
            a.is_session_scope,
        }));
      }
      return ast_.CCast("const OpArgDef[]", ast_.InitList(arg_entries));
    };

    std::vector<std::pair<std::string, Arg>> fields;
    const auto dispatch_type = ModelTaskTypeToOpDispatchType(task_code_builder->GetTaskType());
    const bool is_aicore = (dispatch_type == 0U);
    const bool is_event = (dispatch_type == 1U || dispatch_type == 2U);

    if (is_aicore || is_event) {
      fields.push_back({"op_name", Arg::StringLiteral(header.op_name)});
    }
    if (is_aicore) {
      fields.push_back({"op_type", Arg::StringLiteral(header.op_type)});
    }
    fields.push_back({"dispatch_type", ast_.StaticCast("OpDispatchType", static_cast<int64_t>(dispatch_type))});
    if (is_aicore) {
      fields.push_back({"op_idx", static_cast<int64_t>(header.op_index)});
      fields.push_back({"args_idx", static_cast<int64_t>(opdef_data.args_idx)});
      fields.push_back({"func_idx", static_cast<int64_t>(opdef_data.func_idx)});
      fields.push_back({"block_dim", opdef_data.block_dim});
      fields.push_back({"schedule_mode", opdef_data.schedule_mode});
      fields.push_back({"engine_type", static_cast<int64_t>(opdef_data.engine_type)});
      fields.push_back({"block_dim_offset", opdef_data.block_dim_offset});
      fields.push_back({"is_block_task_prefetch", opdef_data.is_block_task_prefetch});
      fields.push_back({"time_out", opdef_data.time_out});
      fields.push_back({"local_memory_size", opdef_data.local_memory_size});
    }
    if (is_event) {
      fields.push_back({"event_id", opdef_data.event_id});
    }
    if (is_aicore) {
      fields.push_back({"num_args", static_cast<int64_t>(opdef_data.ordered_args.size())});
      fields.push_back({"args", build_arg_list(opdef_data.ordered_args)});
    }

    entries.push_back(ast_.InitListWithDesignators(fields));
  }
  table_entry_count = entries.size();
  return ast_.Field("const OpDef", "kOpDefs[]", ast_.InitList(entries));
}

MethodDef *LoadAndRunFileCodeGenerator::BuildRunAsyncMethod(const Om2CodegenModel &codegen_model) {
  std::vector<BodyItem> body;
  (void)BuildRunBodyImpl(body, codegen_model, true);
  auto exe_stream = ast_.Var("aclrtStream &", "exe_stream");
  auto input_count = ast_.Var("size_t", "input_count");
  auto input_data = ast_.Var("void **", "input_data");
  auto output_count = ast_.Var("size_t", "output_count");
  auto output_data = ast_.Var("void **", "output_data");
  return ast_.DefineMethod("Om2Model", "RunAsync", {exe_stream, input_count, input_data, output_count, output_data},
                           "aclError", body);
}

MethodDef *LoadAndRunFileCodeGenerator::BuildRunMethod(const Om2CodegenModel &codegen_model) {
  std::vector<BodyItem> body;
  (void)BuildRunBodyImpl(body, codegen_model, false);
  auto input_count = ast_.Var("size_t", "input_count");
  auto input_data = ast_.Var("void **", "input_data");
  auto output_count = ast_.Var("size_t", "output_count");
  auto output_data = ast_.Var("void **", "output_data");
  auto stream_sync_timeout = ast_.Var("int32_t", "stream_sync_timeout");
  return ast_.DefineMethod("Om2Model", "Run", {input_count, input_data, output_count, output_data, stream_sync_timeout},
                           "aclError", body);
}

Status LoadAndRunFileCodeGenerator::BuildRunBodyImpl(std::vector<BodyItem> &body, const Om2CodegenModel &codegen_model,
                                                     bool is_async) {
  auto input_count = ast_.Var("size_t", "input_count");
  auto input_data = ast_.Var("void **", "input_data");
  auto output_count = ast_.Var("size_t", "output_count");
  auto output_data = ast_.Var("void **", "output_data");
  auto exe_stream = ast_.Var("aclrtStream &", "exe_stream");
  body.push_back(ast_.If((input_count != "om2::INPUT_NUM") || (output_count != "om2::OUTPUT_NUM"),
                         {
                             ast_.Return("ACL_ERROR_FAILURE"),
                         }));
  uint32_t input_data_index = 0U;
  uint32_t output_data_index = 0U;
  for (const auto &entry : codegen_model.model_io.entries) {
    std::string tensor_var_name = "";
    std::string addr_var_name = "";
    if (entry.is_input) {
      tensor_var_name = "input_data_" + std::to_string(input_data_index) + "_tensor";
      addr_var_name = "dev_input" + std::to_string(input_data_index) + "_ptr";
      input_data_index++;
    } else {
      tensor_var_name = "output_data_" + std::to_string(output_data_index) + "_tensor";
      addr_var_name = "dev_output" + std::to_string(output_data_index) + "_ptr";
      output_data_index++;
    }
    auto tensor = ast_.Var("auto", tensor_var_name);
    body.push_back(ast_.VarDecl(
        tensor, ast_.ReinterpretCast("gert::Tensor *", (entry.is_input ? input_data : output_data)[entry.index])));
    if (entry.is_addr_refreshable) {
      body.push_back(ChkStatus(args_table_.Attr("UpdateHostArgs")(
          entry.update_host_args_index, ast_.ReinterpretCast("uintptr_t", tensor.Arrow("GetAddr")()))));
    } else {
      auto dev_addr = ast_.Var("auto", addr_var_name);
      body.push_back(ast_.VarDecl(dev_addr, GetAddr(ast_.Var("void *", "total_dev_mem_ptr_"), entry.memory_offset)));
      if (is_async) {
        body.push_back(
            ChkStatus(AclrtMemcpyAsync(dev_addr, tensor.Arrow("GetSize")(), tensor.Arrow("GetAddr")(),
                                       tensor.Arrow("GetSize")(), "ACL_MEMCPY_DEVICE_TO_DEVICE", exe_stream)));
      } else {
        body.push_back(ChkStatus(AclrtMemcpy(dev_addr, tensor.Arrow("GetSize")(), tensor.Arrow("GetAddr")(),
                                             tensor.Arrow("GetSize")(), "ACL_MEMCPY_DEVICE_TO_DEVICE")));
      }
    }
  }
  body.push_back(ast_.BlankLine());
  body.push_back(ChkStatus(args_table_.Attr("CopyArgsToDevice")()));
  if (is_async) {
    body.push_back(ChkStatus(AclmdlRIExecuteAsync(model_handle_, exe_stream)));
  } else {
    body.push_back(ChkStatus(AclmdlRIExecute(model_handle_, ast_.Var("int32_t", "stream_sync_timeout"))));
  }
  body.push_back(ast_.BlankLine());
  body.push_back(ast_.Return("ACL_SUCCESS"));
  return SUCCESS;
}

Status LoadAndRunFileCodeGenerator::BuildCommonHelperFunctions(std::vector<DeclNode *> &items) const {
  auto dev_ptr = ast_.Var("void *&", "dev_ptr");
  auto size = ast_.Var("const size_t", "size");
  auto mem_type = ast_.Var("const uint32_t", "mem_type");
  auto mem_ptrs = ast_.Var("std::vector<void *> &", "mem_ptrs");
  auto block_size = ast_.Var("uint64_t", "block_size");
  auto aligned_size = ast_.Var("const auto", "aligned_size");
  auto final_block_size = ast_.Var("const auto", "final_block_size");
  auto rt_ret = ast_.Var("const auto", "rt_ret");

  items.push_back(ast_.Field("constexpr uint16_t", "GE_MODULE_NAME_U16", GE_MODULE_NAME_U16));
  items.push_back(ast_.DefineFunction(
      "MallocDeviceMemory", {dev_ptr, size, mem_type, mem_ptrs}, "aclError",
      {
          ast_.VarDecl(block_size, kDefaultMemBlockSize),
          ast_.If(mem_type == "RT_MEMORY_TS",
                  {
                      ast_.Assign(block_size, kTsMemBlockSize),
                  }),
          ast_.VarDecl(aligned_size, ((size + kMemAlignSize) - 1) / kMemAlignSize * kMemAlignSize),
          ast_.VarDecl(final_block_size, ((aligned_size + block_size) - 1) / block_size * block_size),
          ast_.VarDecl(rt_ret, RtMalloc(dev_ptr.Addr(), final_block_size, mem_type, "GE_MODULE_NAME_U16")),
          ast_.If((rt_ret != "RT_ERROR_NONE") || (dev_ptr == nullptr),
                  {
                      ast_.Return("ACL_ERROR_FAILURE"),
                  }),
          ChkTrue(RtMemset(dev_ptr, block_size, 0, block_size) == "RT_ERROR_NONE"),
          mem_ptrs.PushBack(dev_ptr),
          ast_.Return("ACL_SUCCESS"),
      }));
  items.push_back(ast_.Field("constexpr const size_t", "max_launch_cfg_num = 8UL"));
  items.push_back(BuildLaunchKernelCfgHolder());
  items.push_back(BuildLaunchKernelConfig());
  items.push_back(BuildAssembleLaunchConfig());
  return SUCCESS;
}

StructDecl *LoadAndRunFileCodeGenerator::BuildLaunchKernelCfgHolder() const {
  return ast_.Struct("LaunchKernelCfgHolder", {
                                                  ast_.Field("aclrtLaunchKernelCfg", "cfg{}"),
                                                  ast_.Field("aclrtLaunchKernelAttr", "attrs[max_launch_cfg_num]"),
                                              });
}

StructDecl *LoadAndRunFileCodeGenerator::BuildLaunchKernelConfig() const {
  return ast_.Struct("LaunchKernelConfig", {
                                               ast_.Field("uint8_t", "schedule_mode{0U}"),
                                               ast_.Field("aclrtEngineType", "engine_type{ACL_RT_ENGINE_TYPE_AIC}"),
                                               ast_.Field("uint32_t", "block_dim_offset{0U}"),
                                               ast_.Field("bool", "is_block_task_prefetch{false}"),
                                               ast_.Field("uint8_t", "is_data_dump{0U}"),
                                               ast_.Field("uint16_t", "time_out{0U}"),
                                               ast_.Field("uint32_t", "local_memory_size{0U}"),
                                           });
}

FunctionDef *LoadAndRunFileCodeGenerator::BuildAssembleLaunchConfig() const {
  auto holder = ast_.Var("LaunchKernelCfgHolder &", "holder");
  auto launch_config = ast_.Var("const LaunchKernelConfig &", "launch_config");
  auto actual_cfg_num = ast_.Var("size_t", "actual_cfg_num");
  auto attrs = holder.Attr("attrs");
  std::vector<BodyItem> body = {
      ast_.VarDecl(actual_cfg_num, "0UL"),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("schemMode"), launch_config.Attr("schedule_mode")),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("engineType"), launch_config.Attr("engine_type")),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_BLOCKDIM_OFFSET"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("blockDimOffset"), launch_config.Attr("block_dim_offset")),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_BLOCK_TASK_PREFETCH"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("isBlockTaskPrefetch"),
                  ast_.StaticCast("uint8_t", launch_config.Attr("is_block_task_prefetch"))),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_DATA_DUMP"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("isDataDump"), launch_config.Attr("is_data_dump")),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("dynUBufSize"), launch_config.Attr("local_memory_size")),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("timeout"), launch_config.Attr("time_out")),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(holder.Attr("cfg").Attr("attrs"), attrs[0].Addr()),
      ast_.Assign(holder.Attr("cfg").Attr("numAttrs"), actual_cfg_num),
  };
  return ast_.DefineFunction("AssembleLaunchConfig", {holder, launch_config}, "void", ast_.Body(body));
}
}  // namespace ge
