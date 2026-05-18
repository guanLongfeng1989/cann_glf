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
#include "common/global_variables/diagnose_switch.h"
#include "graph/utils/inference_rule.h"
#include "graph/utils/execute_graph_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "register/kernel_registry.h"
#include "register/kernel_registry_impl.h"
#include "exe_graph/runtime/extended_kernel_context.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/gert_tensor_data.h"
#include "kernel/common_kernel_impl/infer_shape.h"
#include "engine/custom/kernel/custom_op_kernel.h"
#include "tests/graph_metadef/depends/faker/allocator_faker.h"
#include "faker/kernel_run_context_facker.h"
#include "stub/gert_runtime_stub.h"

using namespace ge;
using namespace gert::bg;

namespace gert {
namespace kernel {
namespace {
constexpr size_t kThirdClassCustomOpMaxDimNum = 25U;
constexpr size_t kThirdClassCustomOpShapeBufferSlots = kThirdClassCustomOpMaxDimNum + 1U;

template<size_t N>
std::vector<GertMemBlock *> BuildWorkspaceHolder(uint64_t (&shape_buffer_data)[N],
                                                 std::unique_ptr<GertMemBlockFaker> &shape_buffer_block) {
  shape_buffer_block = std::make_unique<GertMemBlockFaker>(shape_buffer_data, sizeof(shape_buffer_data));
  return {shape_buffer_block.get()};
}
}  // namespace

class CustomNodeKernelUT : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};
class TestBaseCustomOp : public EagerExecuteOp {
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
    return SUCCESS;
  }
};

class TestBaseCustomOpWithInferShape : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    auto input_tensor0 = ctx->GetInputTensor(0);
    GE_ASSERT_NOTNULL(input_tensor0);
    auto input_tensor1 = ctx->GetInputTensor(1);
    GE_ASSERT_NOTNULL(input_tensor1);
    auto input_tensor2 = ctx->GetInputTensor(2);
    GE_ASSERT_NOTNULL(input_tensor2);
    auto workspaces = ctx->MallocWorkSpace(1024);
    GE_ASSERT_NOTNULL(workspaces);

    const gert::Tensor* output_desc_0 = ctx->GetOutputTensor(0);
    GE_ASSERT_NOTNULL(output_desc_0);
    gert::StorageShape out_shape_0 = output_desc_0->GetShape();
    GE_ASSERT_TRUE(out_shape_0.GetStorageShape().GetDimNum() == 1);
    GE_ASSERT_TRUE(out_shape_0.GetStorageShape().GetDim(0) == 2048);
    ge::DataType out_dtype_0 = output_desc_0->GetDataType();
    gert::StorageFormat out_format_0 = output_desc_0->GetFormat();
    gert::Tensor* ge_output_0 = ctx->MallocOutputTensor(0, out_shape_0, out_format_0, out_dtype_0);
    GE_ASSERT_NOTNULL(ge_output_0);
    return SUCCESS;
  }
};

REG_OP(CustomOp)
  .INPUT(x1, TensorType::BasicType())
  .INPUT(x2, TensorType::BasicType())
  .INPUT(x3, TensorType::BasicType())
  .OUTPUT(y, TensorType::BasicType())
  .OP_END_FACTORY_REG(CustomOp)

static void RegisterInferShapeByRuleKernel() {
  KernelRegistry::KernelFuncs infer_shape_funcs = {};
  infer_shape_funcs.run_func = [](KernelContext *context) -> ge::graphStatus {
    const auto ctx = reinterpret_cast<ExtendedKernelContext *>(context);
    const auto input_num = context->GetInputNum();
    GE_ASSERT(input_num > 0U);
    const auto compute_node_info = ctx->GetComputeNodeInfo();
    GE_ASSERT_NOTNULL(compute_node_info);

    const auto *rule = context->GetInputValue<std::shared_ptr<ge::ShapeInferenceRule> *>(input_num - 1);
    GE_ASSERT_NOTNULL(rule);
    GE_ASSERT_NOTNULL(*rule);
    GE_ASSERT_EQ((*rule)->Error(), "");
    auto ret = (*rule)->InferOnRuntime(reinterpret_cast<InferShapeContext *>(context));
    if (ret != ge::GRAPH_SUCCESS) {
      return ret;
    }
    ret = kernel::TransformAllOutputsShape(compute_node_info, context);
    if (ret != ge::GRAPH_SUCCESS) {
      return ret;
    }
    return ge::GRAPH_SUCCESS;
  };
  infer_shape_funcs.outputs_creator = [](const ge::FastNode *n, KernelContext *context) -> ge::graphStatus {
    (void)n;
    auto extend_context = reinterpret_cast<ExtendedKernelContext *>(context);
    GE_ASSERT_NOTNULL(extend_context);
    for (size_t index = 0; index < context->GetOutputNum(); index++) {
      auto chain = context->GetOutput(index);
      GE_ASSERT_NOTNULL(chain);
      auto output_desc = extend_context->GetOutputDesc(index);
      GE_ASSERT_NOTNULL(output_desc);
      chain->SetWithDefaultDeleter(new (std::nothrow) Tensor(StorageShape(),
          output_desc->GetFormat(), output_desc->GetDataType()));
    }
    return ge::GRAPH_SUCCESS;
  };
  KernelRegistry::GetInstance().RegisterKernel("InferShapeByRule", {infer_shape_funcs, ""});
}

static void RegisterLoadShapeRuleKernels() {
  KernelRegistry::KernelFuncs load_rule_funcs = {};
  load_rule_funcs.run_func = [](KernelContext *context) -> ge::graphStatus {
    const auto input_num = context->GetInputNum();
    auto *handle = context->GetOutputPointer<std::shared_ptr<ge::ShapeInferenceRule>>(0);
    GE_ASSERT_NOTNULL(handle);

    if (input_num == 1U) {
      auto *rule_json = context->GetInputValue<const char *>(0);
      GE_ASSERT_NOTNULL(rule_json);
      auto rule = ge::ShapeInferenceRule::FromJsonString(rule_json);
      handle->swap(rule);
    } else if (input_num == 3U) {
      auto *compiled_rule = context->GetInputValue<const uint8_t *>(0);
      const auto compiled_rule_size = context->GetInputValue<const size_t>(1);
      GE_ASSERT_NOTNULL(compiled_rule);
      auto *rule_json = context->GetInputValue<const char *>(2);
      GE_ASSERT_NOTNULL(rule_json);
      auto rule = std::make_shared<ge::ShapeInferenceRule>(
          ge::ShapeInferenceRule::FromCompiledBinary(compiled_rule, compiled_rule_size));
      handle->swap(rule);
    }
    return ge::GRAPH_SUCCESS;
  };
  load_rule_funcs.outputs_creator = [](const ge::FastNode *n, KernelContext *context) -> ge::graphStatus {
    GE_ASSERT_NOTNULL(context->GetOutput(0));
    context->GetOutput(0)->SetWithDefaultDeleter(new (std::nothrow) std::shared_ptr<ge::ShapeInferenceRule>());
    return ge::GRAPH_SUCCESS;
  };
  KernelRegistry::GetInstance().RegisterKernel("LoadShapeRuleFromJson", {load_rule_funcs, ""});
  KernelRegistry::GetInstance().RegisterKernel("LoadShapeRuleFromBinary", {load_rule_funcs, ""});
}

static void RegisterInferShapeKernels() {
  RegisterInferShapeByRuleKernel();
  RegisterLoadShapeRuleKernels();
}

static ComputeGraphPtr BuildCustomOpGraphWithInferRule(const std::string &rule) {
  auto graph = ShareGraph::BuildCustomOpGraph();
  auto custom_op = graph->FindNode("custom_op");
  AttrUtils::SetStr(custom_op->GetOpDesc(), ge::ATTR_NAME_INFER_RULE, rule);
  std::vector<uint8_t> binary;
  if (ShapeInferenceRule::CompileJsonString(rule, binary) != ge::GRAPH_SUCCESS) {
    return nullptr;
  }
  AttrUtils::SetBytes(custom_op->GetOpDesc(), ge::COMPILED_INFERENCE_RULE_BINARY,
                      ge::Buffer::CopyFrom(binary.data(), binary.size()));
  graph->TopologicalSorting();
  return graph;
}

TEST_F(CustomNodeKernelUT, custom_op_kernel_execute_test) {
  auto graph = ShareGraph::BuildCustomOpGraph();
  graph->TopologicalSorting();
  CustomOpFactory::RegisterCustomOpCreator("CustomOp", []()->std::unique_ptr<BaseCustomOp> {
    return std::make_unique<TestBaseCustomOp>();
  });
  GeModelBuilder builder(graph);
  auto ge_root_model = builder.BuildGeRootModel();
  bg::ValueHolder::PopGraphFrame();
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model, {});
  ASSERT_NE(exe_graph, nullptr);
  ASSERT_EQ(3, exe_graph->GetDirectNodesSize());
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
  ess->Clear();
  ExecutorTracerOn executor_tracer_on;
  ge::diagnoseSwitch::EnableProfiling({gert::ProfilingType::kTaskTime, gert::ProfilingType::kDevice});
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableProfiling();
  rtStreamDestroy(stream);
}

TEST_F(CustomNodeKernelUT, custom_op_with_inference_rule_execute_test) {
  RegisterInferShapeKernels();
  const std::string rule = R"({"shape":{"inputs":[["s0"],["s1"],["s2"]],"outputs":[["s0"]]}})";
  auto graph = BuildCustomOpGraphWithInferRule(rule);
  if (graph == nullptr) {
    GTEST_SKIP() << "JIT compiler not available, skip test";
  }

  CustomOpFactory::RegisterCustomOpCreator("CustomOp", []()->std::unique_ptr<BaseCustomOp> {
    return std::make_unique<TestBaseCustomOpWithInferShape>();
  });
  GeModelBuilder builder(graph);
  auto ge_root_model = builder.BuildGeRootModel();
  bg::ValueHolder::PopGraphFrame();
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model, {});
  ASSERT_NE(exe_graph, nullptr);

  TaskProducerFactory::GetInstance().SetProducerType(TaskProducerType::KERNEL);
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
  ess->Clear();
  ExecutorTracerOn executor_tracer_on;
  ge::diagnoseSwitch::EnableProfiling({gert::ProfilingType::kTaskTime, gert::ProfilingType::kDevice});
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableProfiling();
  rtStreamDestroy(stream);
}

/**
 * 验证 UpdateCustomOpOutputShape 能解析 uint64 格式 shape buffer。
 * 校验 dim_num 中的 dtype flag 被清理，并同步更新输出 StorageShape holder 和 Tensor shape。
 */
TEST_F(CustomNodeKernelUT, update_custom_op_output_shape_uint64_test) {
  KernelRunContextFaker faker;
  uint64_t shape_buffer_data[kThirdClassCustomOpShapeBufferSlots] = {};
  // dim_num
  shape_buffer_data[0] = (1UL << 31U) | 2U;
  // shape [0]
  shape_buffer_data[1] = 2U;
  // shape [1]
  shape_buffer_data[2] = 3U;
  std::unique_ptr<GertMemBlockFaker> shape_buffer_block;
  auto workspaces = BuildWorkspaceHolder(shape_buffer_data, shape_buffer_block);
  Tensor output_tensor(StorageShape({6}, {6}), StorageFormat(FORMAT_ND, FORMAT_ND, ExpandDimsType()), DT_FLOAT);
  output_tensor.MutableTensorData().SetSize(sizeof(float) * 6U);
  std::vector<void *> inputs = {&workspaces, &output_tensor};
  faker.KernelIONum(inputs.size(), 1U).NodeIoNum(0U, 1U).Inputs(inputs);
  auto holder = faker.Build();
  auto context = holder.GetContext<KernelContext>();
  ASSERT_NE(context, nullptr);
  StorageShape output_shape_holder;
  context->GetOutput(0)->Set(&output_shape_holder, nullptr);
  GertRuntimeStub runtime_stub;

  ASSERT_EQ(UpdateCustomOpOutputShapeFunc(context), GRAPH_SUCCESS);
  auto actual_shape = context->GetOutputPointer<StorageShape>(0);
  ASSERT_NE(actual_shape, nullptr);
  EXPECT_EQ(actual_shape->GetStorageShape().GetDimNum(), 2U);
  EXPECT_EQ(actual_shape->GetStorageShape().GetDim(0), 2);
  EXPECT_EQ(actual_shape->GetStorageShape().GetDim(1), 3);
  EXPECT_EQ(output_tensor.GetStorageShape(), actual_shape->GetStorageShape());
}

/**
 * 验证 UpdateCustomOpOutputShape 能解析 uint32 格式 shape buffer。
 * 校验输出 Tensor 从 max shape 预分配元数据更新为实际 shape。
 */
TEST_F(CustomNodeKernelUT, update_custom_op_output_shape_uint32_test) {
  KernelRunContextFaker faker;
  uint64_t shape_buffer_data[kThirdClassCustomOpShapeBufferSlots] = {};
  auto *shape_buffer_data_u32 = reinterpret_cast<uint32_t *>(shape_buffer_data);
  shape_buffer_data_u32[0] = 2U;
  shape_buffer_data_u32[1] = 2U;
  shape_buffer_data_u32[2] = 3U;
  std::unique_ptr<GertMemBlockFaker> shape_buffer_block;
  auto workspaces = BuildWorkspaceHolder(shape_buffer_data, shape_buffer_block);
  Tensor output_tensor(StorageShape({6}, {6}), StorageFormat(FORMAT_ND, FORMAT_ND, ExpandDimsType()), DT_FLOAT);
  output_tensor.MutableTensorData().SetSize(sizeof(float) * 6U);
  std::vector<void *> inputs = {&workspaces, &output_tensor};
  faker.KernelIONum(inputs.size(), 1U).NodeIoNum(0U, 1U).Inputs(inputs);
  auto holder = faker.Build();
  auto context = holder.GetContext<KernelContext>();
  ASSERT_NE(context, nullptr);
  StorageShape output_shape_holder;
  context->GetOutput(0)->Set(&output_shape_holder, nullptr);
  GertRuntimeStub runtime_stub;

  ASSERT_EQ(UpdateCustomOpOutputShapeFunc(context), GRAPH_SUCCESS);
  auto actual_shape = context->GetOutputPointer<StorageShape>(0);
  ASSERT_NE(actual_shape, nullptr);
  EXPECT_EQ(actual_shape->GetStorageShape().GetDimNum(), 2U);
  EXPECT_EQ(actual_shape->GetStorageShape().GetDim(0), 2);
  EXPECT_EQ(actual_shape->GetStorageShape().GetDim(1), 3);
  EXPECT_EQ(output_tensor.GetStorageShape(), actual_shape->GetStorageShape());
}

/**
 * 验证 device 写回的 dim_num 超过每个输出支持的最大维度数时会返回失败。
 * 防止非法 shape buffer 元数据导致越界解析。
 */
TEST_F(CustomNodeKernelUT, update_custom_op_output_shape_dim_num_exceed_limit_failed_test) {
  KernelRunContextFaker faker;
  uint64_t shape_buffer_data[kThirdClassCustomOpShapeBufferSlots] = {};
  shape_buffer_data[0] = (1UL << 31U) | (kThirdClassCustomOpMaxDimNum + 1U);
  std::unique_ptr<GertMemBlockFaker> shape_buffer_block;
  auto workspaces = BuildWorkspaceHolder(shape_buffer_data, shape_buffer_block);
  Tensor output_tensor(StorageShape({6}, {6}), StorageFormat(FORMAT_ND, FORMAT_ND, ExpandDimsType()), DT_FLOAT);
  output_tensor.MutableTensorData().SetSize(sizeof(float) * 6U);
  std::vector<void *> inputs = {&workspaces, &output_tensor};
  faker.KernelIONum(inputs.size(), 1U).NodeIoNum(0U, 1U).Inputs(inputs);
  auto holder = faker.Build();
  auto context = holder.GetContext<KernelContext>();
  ASSERT_NE(context, nullptr);
  StorageShape output_shape_holder;
  context->GetOutput(0)->Set(&output_shape_holder, nullptr);
  GertRuntimeStub runtime_stub;

  EXPECT_NE(UpdateCustomOpOutputShapeFunc(context), GRAPH_SUCCESS);
}

/**
 * 验证多输出 shape buffer 按每个输出一个固定长度 record 解析。
 * 校验每个输出 Tensor 都更新为各自的实际 shape。
 */
TEST_F(CustomNodeKernelUT, update_custom_op_output_shape_multi_output_test) {
  KernelRunContextFaker faker;
  uint64_t shape_buffer_data[kThirdClassCustomOpShapeBufferSlots * 2U] = {};
  shape_buffer_data[0] = (1UL << 31U) | 1U;
  shape_buffer_data[1] = 2U;
  shape_buffer_data[kThirdClassCustomOpShapeBufferSlots] = (1UL << 31U) | 2U;
  shape_buffer_data[kThirdClassCustomOpShapeBufferSlots + 1U] = 1U;
  shape_buffer_data[kThirdClassCustomOpShapeBufferSlots + 2U] = 3U;
  std::unique_ptr<GertMemBlockFaker> shape_buffer_block;
  auto workspaces = BuildWorkspaceHolder(shape_buffer_data, shape_buffer_block);
  Tensor output_tensor0(StorageShape({2}, {2}), StorageFormat(FORMAT_ND, FORMAT_ND, ExpandDimsType()), DT_FLOAT);
  Tensor output_tensor1(StorageShape({3}, {3}), StorageFormat(FORMAT_ND, FORMAT_ND, ExpandDimsType()), DT_FLOAT);
  output_tensor0.MutableTensorData().SetSize(sizeof(float) * 2U);
  output_tensor1.MutableTensorData().SetSize(sizeof(float) * 3U);
  std::vector<void *> inputs = {&workspaces, &output_tensor0, &output_tensor1};
  faker.KernelIONum(inputs.size(), 2U).NodeIoNum(0U, 2U).Inputs(inputs);
  auto holder = faker.Build();
  auto context = holder.GetContext<KernelContext>();
  ASSERT_NE(context, nullptr);
  StorageShape output_shape_holder0;
  StorageShape output_shape_holder1;
  context->GetOutput(0)->Set(&output_shape_holder0, nullptr);
  context->GetOutput(1)->Set(&output_shape_holder1, nullptr);
  GertRuntimeStub runtime_stub;

  ASSERT_EQ(UpdateCustomOpOutputShapeFunc(context), GRAPH_SUCCESS);
  auto actual_shape0 = context->GetOutputPointer<StorageShape>(0);
  auto actual_shape1 = context->GetOutputPointer<StorageShape>(1);
  ASSERT_NE(actual_shape0, nullptr);
  ASSERT_NE(actual_shape1, nullptr);
  EXPECT_EQ(actual_shape0->GetStorageShape().GetDimNum(), 1U);
  EXPECT_EQ(actual_shape0->GetStorageShape().GetDim(0), 2);
  EXPECT_EQ(actual_shape1->GetStorageShape().GetDimNum(), 2U);
  EXPECT_EQ(actual_shape1->GetStorageShape().GetDim(0), 1);
  EXPECT_EQ(actual_shape1->GetStorageShape().GetDim(1), 3);
  EXPECT_EQ(output_tensor0.GetStorageShape(), actual_shape0->GetStorageShape());
  EXPECT_EQ(output_tensor1.GetStorageShape(), actual_shape1->GetStorageShape());
}

/**
 * 验证 uint32 shape buffer 也遵循每个输出固定
 * kThirdClassCustomOpShapeBufferSlots * sizeof(uint64_t) 字节 record 的协议。
 * 第二个输出的 shape 元数据放在下一个 uint64 record 起点，而不是紧随第一个 uint32 record。
 */
TEST_F(CustomNodeKernelUT, update_custom_op_output_shape_uint32_multi_output_fixed_record_test) {
  KernelRunContextFaker faker;
  uint64_t shape_buffer_data[kThirdClassCustomOpShapeBufferSlots * 2U] = {};
  auto *shape_buffer_data_u32 = reinterpret_cast<uint32_t *>(shape_buffer_data);
  shape_buffer_data_u32[0] = 1U;
  shape_buffer_data_u32[1] = 2U;
  shape_buffer_data_u32[kThirdClassCustomOpShapeBufferSlots * 2U] = 2U;
  shape_buffer_data_u32[kThirdClassCustomOpShapeBufferSlots * 2U + 1U] = 1U;
  shape_buffer_data_u32[kThirdClassCustomOpShapeBufferSlots * 2U + 2U] = 3U;
  std::unique_ptr<GertMemBlockFaker> shape_buffer_block;
  auto workspaces = BuildWorkspaceHolder(shape_buffer_data, shape_buffer_block);
  Tensor output_tensor0(StorageShape({2}, {2}), StorageFormat(FORMAT_ND, FORMAT_ND, ExpandDimsType()), DT_FLOAT);
  Tensor output_tensor1(StorageShape({3}, {3}), StorageFormat(FORMAT_ND, FORMAT_ND, ExpandDimsType()), DT_FLOAT);
  output_tensor0.MutableTensorData().SetSize(sizeof(float) * 2U);
  output_tensor1.MutableTensorData().SetSize(sizeof(float) * 3U);
  std::vector<void *> inputs = {&workspaces, &output_tensor0, &output_tensor1};
  faker.KernelIONum(inputs.size(), 2U).NodeIoNum(0U, 2U).Inputs(inputs);
  auto holder = faker.Build();
  auto context = holder.GetContext<KernelContext>();
  ASSERT_NE(context, nullptr);
  StorageShape output_shape_holder0;
  StorageShape output_shape_holder1;
  context->GetOutput(0)->Set(&output_shape_holder0, nullptr);
  context->GetOutput(1)->Set(&output_shape_holder1, nullptr);
  GertRuntimeStub runtime_stub;

  ASSERT_EQ(UpdateCustomOpOutputShapeFunc(context), GRAPH_SUCCESS);
  auto actual_shape0 = context->GetOutputPointer<StorageShape>(0);
  auto actual_shape1 = context->GetOutputPointer<StorageShape>(1);
  ASSERT_NE(actual_shape0, nullptr);
  ASSERT_NE(actual_shape1, nullptr);
  EXPECT_EQ(actual_shape0->GetStorageShape().GetDimNum(), 1U);
  EXPECT_EQ(actual_shape0->GetStorageShape().GetDim(0), 2);
  EXPECT_EQ(actual_shape1->GetStorageShape().GetDimNum(), 2U);
  EXPECT_EQ(actual_shape1->GetStorageShape().GetDim(0), 1);
  EXPECT_EQ(actual_shape1->GetStorageShape().GetDim(1), 3);
  EXPECT_EQ(output_tensor0.GetStorageShape(), actual_shape0->GetStorageShape());
  EXPECT_EQ(output_tensor1.GetStorageShape(), actual_shape1->GetStorageShape());
}

/**
 * 验证实际 shape 对应字节数超过 CustomOp 输出 Tensor 最大预分配容量时会返回失败。
 * 防止 device 写回的 actual shape 超过 max shape 上界。
 */
TEST_F(CustomNodeKernelUT, update_custom_op_output_shape_exceed_capacity_failed_test) {
  KernelRunContextFaker faker;
  uint64_t shape_buffer_data[kThirdClassCustomOpShapeBufferSlots] = {};
  auto *shape_buffer_data_u32 = reinterpret_cast<uint32_t *>(shape_buffer_data);
  shape_buffer_data_u32[0] = 1U;
  shape_buffer_data_u32[1] = 7U;
  std::unique_ptr<GertMemBlockFaker> shape_buffer_block;
  auto workspaces = BuildWorkspaceHolder(shape_buffer_data, shape_buffer_block);
  Tensor output_tensor(StorageShape({6}, {6}), StorageFormat(FORMAT_ND, FORMAT_ND, ExpandDimsType()), DT_FLOAT);
  output_tensor.MutableTensorData().SetSize(sizeof(float) * 6U);
  std::vector<void *> inputs = {&workspaces, &output_tensor};
  faker.KernelIONum(inputs.size(), 1U).NodeIoNum(0U, 1U).Inputs(inputs);
  auto holder = faker.Build();
  auto context = holder.GetContext<KernelContext>();
  ASSERT_NE(context, nullptr);
  StorageShape output_shape_holder;
  context->GetOutput(0)->Set(&output_shape_holder, nullptr);
  GertRuntimeStub runtime_stub;

  EXPECT_NE(UpdateCustomOpOutputShapeFunc(context), GRAPH_SUCCESS);
}

TEST_F(CustomNodeKernelUT, update_custom_op_output_shape_outputs_creator_success_test) {
  auto funcs = KernelRegistry::GetInstance().FindKernelFuncs("UpdateCustomOpOutputShape");
  ASSERT_NE(funcs, nullptr);
  ASSERT_NE(funcs->outputs_creator, nullptr);

  auto holder = KernelRunContextFaker().KernelIONum(0U, 2U).NodeIoNum(0U, 2U).Build();
  auto context = holder.GetContext<KernelContext>();
  ASSERT_NE(context, nullptr);

  ASSERT_EQ(funcs->outputs_creator(nullptr, context), GRAPH_SUCCESS);
  EXPECT_NE(context->GetOutputPointer<StorageShape>(0), nullptr);
  EXPECT_NE(context->GetOutputPointer<StorageShape>(1), nullptr);
}

/**
 * 验证当前新增三类 CustomOp 链路已支持 25 维 shape buffer。
 * 维度值需保证总元素数可被 Tensor size 计算逻辑正常表示；这里用前 24 维为 1、最后 1 维为 2
 * 来验证 25 维 record 解析，不引入 shape size 乘积溢出噪声。
 * 这里的 record 宽度需与 custom_op_kernel.cc 中的协议常量保持一致。
 */
TEST_F(CustomNodeKernelUT, update_custom_op_output_shape_max_dim_25_success_test) {
  KernelRunContextFaker faker;
  uint64_t shape_buffer_data[kThirdClassCustomOpShapeBufferSlots] = {};
  shape_buffer_data[0] = (1UL << 31U) | kThirdClassCustomOpMaxDimNum;
  for (size_t i = 0U; i < kThirdClassCustomOpMaxDimNum; ++i) {
    shape_buffer_data[i + 1U] = 1U;
  }
  shape_buffer_data[kThirdClassCustomOpMaxDimNum] = 2U;
  std::unique_ptr<GertMemBlockFaker> shape_buffer_block;
  auto workspaces = BuildWorkspaceHolder(shape_buffer_data, shape_buffer_block);
  Tensor output_tensor(StorageShape({25}, {25}), StorageFormat(FORMAT_ND, FORMAT_ND, ExpandDimsType()), DT_FLOAT);
  output_tensor.MutableTensorData().SetSize(sizeof(float) * 25U);
  std::vector<void *> inputs = {&workspaces, &output_tensor};
  faker.KernelIONum(inputs.size(), 1U).NodeIoNum(0U, 1U).Inputs(inputs);
  auto holder = faker.Build();
  auto context = holder.GetContext<KernelContext>();
  ASSERT_NE(context, nullptr);
  StorageShape output_shape_holder;
  context->GetOutput(0)->Set(&output_shape_holder, nullptr);
  GertRuntimeStub runtime_stub;

  ASSERT_EQ(UpdateCustomOpOutputShapeFunc(context), GRAPH_SUCCESS);
  auto actual_shape = context->GetOutputPointer<StorageShape>(0);
  ASSERT_NE(actual_shape, nullptr);
  EXPECT_EQ(actual_shape->GetStorageShape().GetDimNum(), kThirdClassCustomOpMaxDimNum);
  EXPECT_EQ(actual_shape->GetStorageShape().GetDim(0), 1);
  EXPECT_EQ(actual_shape->GetStorageShape().GetDim(24), 2);
}
}
}
