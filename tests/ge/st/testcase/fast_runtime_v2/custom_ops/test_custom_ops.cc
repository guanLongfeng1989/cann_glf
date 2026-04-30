/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <array>
#include <mutex>
#include "engine/custom/converter/custom_node_converter.h"
#include "common/share_graph.h"
#include "check/executor_statistician.h"
#include "framework/runtime/model_v2_executor.h"
#include "faker/ge_model_builder.h"
#include "lowering/model_converter.h"
#include "faker/fake_value.h"
#include "framework/runtime/executor_option/multi_thread_executor_option.h"
#include "graph/custom_op_factory.h"
#include "graph/custom_op.h"
#include "core/executor/multi_thread_topological/executor/schedule/producer/task_producer_factory.h"
#include "core/executor/multi_thread_topological/executor/schedule/config/task_scheduler_config.h"
#include "core/executor/multi_thread_topological/execution_data/multi_thread_execution_data.h"
#include "operator_reg.h"
#include "common/executor_tracer_on.h"
#include "stub/gert_runtime_stub.h"
#include "depends/checker/mem_trace_checker.h"
#include "common/global_variables/diagnose_switch.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/execute_graph_utils.h"
#include "graph/utils/fast_node_utils.h"

using namespace ge;
using namespace gert::bg;

namespace {
std::string MockCompile() {
  return "mock_compile_path";
}

constexpr const char *kBaselineCustomOpTypeForSt = "FastRtV2CustomOpStBaseline";
constexpr const char *kThirdClassCustomOpTypeForSt = "FastRtV2CustomOpStThirdClass";
constexpr size_t kThirdClassMaxOutputRows = 24U;
constexpr size_t kThirdClassOutputRank = 3U;
constexpr size_t kThirdClassActualOutputRows = 2U;
constexpr size_t kThirdClassOutputElemNum = kThirdClassActualOutputRows * kThirdClassOutputRank;
// 需与 runtime/v2/engine/custom/kernel/custom_op_kernel.cc 中三类 CustomOp 的 shape buffer 协议保持一致。
constexpr size_t kThirdClassShapeBufferSlots = 26U;
const std::array<float, kThirdClassOutputElemNum> kThirdClassOutputData = {0.0F, 1.0F, 2.0F, 1.0F, 2.0F, 3.0F};

void UpdateCustomOpNodeType(const ge::ComputeGraphPtr &graph, const char *node_type) {
  auto custom_op = graph->FindNode("custom_op");
  EXPECT_NE(custom_op, nullptr);
  if (custom_op == nullptr) {
    return;
  }
  custom_op->GetOpDesc()->SetType(node_type);
}

void UpdateThirdClassOutputDesc(const ge::ComputeGraphPtr &graph) {
  auto custom_op = graph->FindNode("custom_op");
  EXPECT_NE(custom_op, nullptr);
  if (custom_op == nullptr) {
    return;
  }
  auto output_desc = custom_op->GetOpDesc()->MutableOutputDesc(0);
  EXPECT_NE(output_desc, nullptr);
  if (output_desc == nullptr) {
    return;
  }
  output_desc->SetShape(ge::GeShape({-1, static_cast<int64_t>(kThirdClassOutputRank)}));
  output_desc->SetOriginShape(ge::GeShape({-1, static_cast<int64_t>(kThirdClassOutputRank)}));
  output_desc->SetFormat(ge::FORMAT_ND);
  output_desc->SetOriginFormat(ge::FORMAT_ND);
  output_desc->SetDataType(ge::DT_FLOAT);
  output_desc->SetOriginDataType(ge::DT_FLOAT);
  EXPECT_EQ(output_desc->SetShapeRange({{0, static_cast<int64_t>(kThirdClassMaxOutputRows)},
                                        {static_cast<int64_t>(kThirdClassOutputRank),
                                         static_cast<int64_t>(kThirdClassOutputRank)}}),
            ge::GRAPH_SUCCESS);

  auto net_output = graph->FindNode("NetOutput");
  EXPECT_NE(net_output, nullptr);
  if (net_output == nullptr) {
    return;
  }
  auto net_output_desc = net_output->GetOpDesc()->MutableInputDesc(0);
  EXPECT_NE(net_output_desc, nullptr);
  if (net_output_desc == nullptr) {
    return;
  }
  *net_output_desc = *output_desc;
}

ge::ComputeGraphPtr BuildRuntimeCustomOpGraph() {
  auto graph = gert::ShareGraph::BuildCustomOpGraph();
  UpdateCustomOpNodeType(graph, kBaselineCustomOpTypeForSt);
  graph->TopologicalSorting();
  return graph;
}

ge::ComputeGraphPtr BuildThirdClassCustomOpGraph() {
  auto graph = gert::ShareGraph::BuildCustomOpGraph();
  UpdateCustomOpNodeType(graph, kThirdClassCustomOpTypeForSt);
  auto custom_op = graph->FindNode("custom_op");
  EXPECT_NE(custom_op, nullptr);
  if (custom_op != nullptr) {
    AttrUtils::SetInt(custom_op->GetOpDesc(), ge::ATTR_NAME_UNKNOWN_SHAPE_TYPE, ge::DEPEND_SHAPE_RANGE);
  }
  UpdateThirdClassOutputDesc(graph);
  graph->TopologicalSorting();
  return graph;
}
}  // namespace
namespace gert {
namespace kernel {
class TestCustomNodeKernel : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

void *output_addr = nullptr;

class TestBaselineCustomOp : public EagerExecuteOp{
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    auto input_tensor0 = ctx->GetInputTensor(0);
    GE_ASSERT_NOTNULL(input_tensor0);
    auto input_shape0 = input_tensor0->GetShape().GetStorageShape();
    GE_ASSERT_TRUE(input_shape0.GetDimNum() == 1);
    GE_ASSERT_TRUE(input_shape0.GetDim(0) == 2048);
    auto input_tensor1 = ctx->GetInputTensor(1);
    GE_ASSERT_NOTNULL(input_tensor1);
    auto input_shape1 = input_tensor1->GetShape().GetStorageShape();
    GE_ASSERT_TRUE(input_shape1.GetDimNum() == 1);
    GE_ASSERT_TRUE(input_shape1.GetDim(0) == 2048);
    auto input_tensor2 = ctx->GetInputTensor(2);
    GE_ASSERT_NOTNULL(input_tensor2);
    auto input_shape2 = input_tensor2->GetShape().GetStorageShape();
    GE_ASSERT_TRUE(input_shape2.GetDimNum() == 1);
    GE_ASSERT_TRUE(input_shape2.GetDim(0) == 2048);
    auto workspaces = ctx->MallocWorkSpace(1024);
    GE_ASSERT_NOTNULL(workspaces);
    auto output_tensor = ctx->MallocOutputTensor(0, StorageShape({2048}, {2048}),
        StorageFormat(FORMAT_ND, FORMAT_ND, ExpandDimsType()), DT_FLOAT);
    GE_ASSERT_NOTNULL(output_tensor);
    auto output_shape = output_tensor->GetShape().GetStorageShape();
    GE_ASSERT_TRUE(output_shape.GetDimNum() == 1);
    GE_ASSERT_TRUE(output_shape.GetDim(0) == 2048);
    output_addr = output_tensor->GetAddr();
    GE_ASSERT_NOTNULL(output_addr);
    return SUCCESS;
  }
};

class TestThirdClassCustomOp : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    auto input_tensor0 = ctx->GetInputTensor(0);
    GE_ASSERT_NOTNULL(input_tensor0);
    auto input_shape0 = input_tensor0->GetShape().GetStorageShape();
    GE_ASSERT_TRUE(input_shape0.GetDimNum() == 3);
    GE_ASSERT_TRUE(input_shape0.GetDim(0) == 2);
    GE_ASSERT_TRUE(input_shape0.GetDim(1) == 3);
    GE_ASSERT_TRUE(input_shape0.GetDim(2) == 4);

    auto output_tensor = ctx->MallocOutputTensor(
        0, StorageShape({static_cast<int64_t>(kThirdClassMaxOutputRows), static_cast<int64_t>(kThirdClassOutputRank)},
                        {static_cast<int64_t>(kThirdClassMaxOutputRows), static_cast<int64_t>(kThirdClassOutputRank)}),
        StorageFormat(FORMAT_ND, FORMAT_ND, ExpandDimsType()), DT_FLOAT);
    GE_ASSERT_NOTNULL(output_tensor);
    void *shape_buffer = ctx->MallocWorkSpace(kThirdClassShapeBufferSlots * sizeof(uint64_t));
    GE_ASSERT_NOTNULL(shape_buffer);
    GE_ASSERT_TRUE(output_tensor->GetAddr() != shape_buffer);
    auto workspaces = ctx->MallocWorkSpace(256);
    GE_ASSERT_NOTNULL(shape_buffer);
    auto *shape_buffer_u32 = reinterpret_cast<uint32_t *>(shape_buffer);
    shape_buffer_u32[0] = static_cast<uint32_t>(kThirdClassActualOutputRows);
    shape_buffer_u32[1] = static_cast<uint32_t>(kThirdClassActualOutputRows);
    shape_buffer_u32[2] = static_cast<uint32_t>(kThirdClassOutputRank);

    auto *output_data = static_cast<float *>(output_tensor->GetAddr());
    GE_ASSERT_NOTNULL(output_data);
    for (size_t i = 0U; i < kThirdClassOutputData.size(); ++i) {
      output_data[i] = kThirdClassOutputData[i];
    }
    output_addr = output_tensor->GetAddr();
    GE_ASSERT_NOTNULL(output_addr);
    return SUCCESS;
  }
};

graphStatus RegisterBaselineCustomOpCreatorOnce() {
  static std::once_flag once;
  static graphStatus ret = GRAPH_SUCCESS;
  std::call_once(once, []() {
    ret = CustomOpFactory::RegisterCustomOpCreator(kBaselineCustomOpTypeForSt, []()->std::unique_ptr<BaseCustomOp> {
      return std::make_unique<TestBaselineCustomOp>();
    });
  });
  return ret;
}

graphStatus RegisterThirdClassCustomOpCreatorOnce() {
  static std::once_flag once;
  static graphStatus ret = GRAPH_SUCCESS;
  std::call_once(once, []() {
    ret = CustomOpFactory::RegisterCustomOpCreator(kThirdClassCustomOpTypeForSt, []()->std::unique_ptr<BaseCustomOp> {
      return std::make_unique<TestThirdClassCustomOp>();
    });
  });
  return ret;
}

class TestCompilableCustomOp : public EagerExecuteOp, CompilableOp {
 public:
  graphStatus Execute(EagerOpExecutionContext *ctx) override {
    return SUCCESS;
  }
  graphStatus Compile(OpCompileContext *ctx) override {
    auto input_tensor0 = ctx->GetInputTensor(0);
    GE_ASSERT_NOTNULL(input_tensor0);
    auto input_shape0 = input_tensor0->GetShape().GetStorageShape();
    GE_ASSERT_TRUE(input_shape0.GetDimNum() == 1);
    GE_ASSERT_TRUE(input_shape0.GetDim(0) == 2048);
    GE_ASSERT_TRUE(input_tensor0->GetDataType() == DT_FLOAT);
    GE_ASSERT_TRUE(input_tensor0->GetStorageFormat() == FORMAT_ND);
    mock_compile_path_ = MockCompile();
    return SUCCESS;
  }
private:
  std::string mock_compile_path_;
};

REG_OP(CustomOp)
  .INPUT(x1, TensorType::BasicType())
  .INPUT(x2, TensorType::BasicType())
  .INPUT(x3, TensorType::BasicType())
  .OUTPUT(y, TensorType::BasicType())
  .OP_END_FACTORY_REG(CustomOp)

REG_OP(FastRtV2CustomOpStBaseline)
  .INPUT(x1, TensorType::BasicType())
  .INPUT(x2, TensorType::BasicType())
  .INPUT(x3, TensorType::BasicType())
  .OUTPUT(y, TensorType::BasicType())
  .OP_END_FACTORY_REG(FastRtV2CustomOpStBaseline)

REG_OP(FastRtV2CustomOpStThirdClass)
  .INPUT(x1, TensorType::BasicType())
  .INPUT(x2, TensorType::BasicType())
  .INPUT(x3, TensorType::BasicType())
  .OUTPUT(y, TensorType::BasicType())
  .OP_END_FACTORY_REG(FastRtV2CustomOpStThirdClass)

TEST_F(TestCustomNodeKernel, custom_op_kernel_execute_test) {
  ASSERT_EQ(RegisterBaselineCustomOpCreatorOnce(), GRAPH_SUCCESS);
  auto graph = BuildRuntimeCustomOpGraph();
  GertRuntimeStub runtime_stub;
  runtime_stub.GetKernelStub().StubTiling();
  GeModelBuilder builder(graph);
  auto ge_root_model = builder.BuildGeRootModel();
  bg::ValueHolder::PopGraphFrame();
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model, {});
  ASSERT_NE(exe_graph, nullptr);
  ASSERT_EQ(3, exe_graph->GetDirectNodesSize());
  auto main_node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph.get(), "Main");
  ASSERT_NE(main_node, nullptr);
  auto main_graph = ge::FastNodeUtils::GetSubgraphFromNode(main_node, 0);
  ASSERT_NE(main_graph, nullptr);
  TaskProducerFactory::GetInstance().SetProducerType(TaskProducerType::KERNEL);
  ASSERT_EQ(TaskProducerFactory::GetInstance().GetProducerType(), TaskProducerType::KERNEL);
  auto model_executor = ModelV2Executor::Create(exe_graph,
      ExecutorOption(ExecutorType::kTopologicalPriority), ge_root_model);
  ASSERT_NE(model_executor, nullptr);
  ASSERT_EQ(model_executor->Load(), GRAPH_SUCCESS);

  auto outputs = FakeTensors({2048}, 1);
  auto inputs = FakeTensors({2048}, 3);
  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  auto ess = StartExecutorStatistician(model_executor);
  // 第一次执行，无缓存，全部算子调用tiling_func
  ess->Clear();
  // 打开info日志验证traceprinter
  ExecutorTracerOn executor_tracer_on;  // 开启trace
  ge::diagnoseSwitch::EnableProfiling({gert::ProfilingType::kTaskTime, gert::ProfilingType::kDevice});
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            GRAPH_SUCCESS);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(kBaselineCustomOpTypeForSt, "ExecuteCustomOp"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(kBaselineCustomOpTypeForSt, "FreeCustomOpWorkspaces"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(kBaselineCustomOpTypeForSt, "FreeMemory"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(kBaselineCustomOpTypeForSt, "UpdateCustomOpOutputShape"), 0);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(kBaselineCustomOpTypeForSt, "SyncStream"), 0);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindFirstNodeMatchType(main_graph, "UpdateCustomOpOutputShape"), nullptr);
  EXPECT_TRUE(MemoryTraceChecker(runtime_stub.GetSlogStub(), output_addr)
      .AppendExpectEvent(kAllocRe, 0) // (1) alloc in stream 0
      .AppendExpectEvent(kFreeRe, 0)  // (3) free on stream 0, trigger LocalRecycle
      .AsYouWish());
  ge::diagnoseSwitch::DisableProfiling();
  rtStreamDestroy(stream);
}

TEST_F(TestCustomNodeKernel, third_class_custom_op_kernel_execute_updates_actual_shape_and_data_test) {
  ASSERT_EQ(RegisterThirdClassCustomOpCreatorOnce(), GRAPH_SUCCESS);
  auto graph = BuildThirdClassCustomOpGraph();
  GertRuntimeStub runtime_stub;
  runtime_stub.GetKernelStub().StubTiling();
  GeModelBuilder builder(graph);
  auto ge_root_model = builder.BuildGeRootModel();
  bg::ValueHolder::PopGraphFrame();
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model, {});
  ASSERT_NE(exe_graph, nullptr);
  auto main_node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph.get(), "Main");
  ASSERT_NE(main_node, nullptr);
  auto main_graph = ge::FastNodeUtils::GetSubgraphFromNode(main_node, 0);
  ASSERT_NE(main_graph, nullptr);
  ASSERT_NE(ge::ExecuteGraphUtils::FindFirstNodeMatchType(main_graph, "UpdateCustomOpOutputShape"), nullptr);
  ASSERT_NE(ge::ExecuteGraphUtils::FindFirstNodeMatchType(main_graph, "SyncStream"), nullptr);

  TaskProducerFactory::GetInstance().SetProducerType(TaskProducerType::KERNEL);
  auto model_executor = ModelV2Executor::Create(exe_graph,
      ExecutorOption(ExecutorType::kTopologicalPriority), ge_root_model);
  ASSERT_NE(model_executor, nullptr);
  ASSERT_EQ(model_executor->Load(), GRAPH_SUCCESS);

  auto outputs = FakeTensors({static_cast<int64_t>(kThirdClassMaxOutputRows), static_cast<int64_t>(kThirdClassOutputRank)},
                             1, nullptr, kOnDeviceHbm, ge::FORMAT_ND, ge::DT_FLOAT);
  auto inputs = FakeTensors({2, 3, 4}, 3, nullptr, kOnDeviceHbm, ge::FORMAT_ND, ge::DT_FLOAT);
  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  auto ess = StartExecutorStatistician(model_executor);
  ess->Clear();
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            GRAPH_SUCCESS);

  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(kThirdClassCustomOpTypeForSt, "ExecuteCustomOp"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(kThirdClassCustomOpTypeForSt, "UpdateCustomOpOutputShape"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(kThirdClassCustomOpTypeForSt, "SyncStream"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(kThirdClassCustomOpTypeForSt, "FreeCustomOpWorkspaces"), 1);

  auto output_shape = outputs.at(0).GetShape().GetStorageShape();
  EXPECT_EQ(output_shape.GetDimNum(), 2U);
  EXPECT_EQ(output_shape.GetDim(0), static_cast<int64_t>(kThirdClassActualOutputRows));
  EXPECT_EQ(output_shape.GetDim(1), static_cast<int64_t>(kThirdClassOutputRank));
  auto *output_data = reinterpret_cast<const float *>(outputs.at(0).GetAddr());
  ASSERT_NE(output_data, nullptr);
  for (size_t i = 0U; i < kThirdClassOutputData.size(); ++i) {
    EXPECT_FLOAT_EQ(output_data[i], kThirdClassOutputData[i]);
  }

  ASSERT_EQ(model_executor->UnLoad(), GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}
}
}
