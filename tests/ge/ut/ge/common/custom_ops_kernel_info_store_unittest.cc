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
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "engines/custom_engine/custom_graph_optimizer.h"
#include "engines/custom_engine/custom_ops_kernel_builder.h"
#include "engines/custom_engine/custom_ops_kernel_info_store.h"
#include "common/checker.h"
#include "graph/compute_graph.h"
#include "graph/custom_op_factory.h"
#include "graph/ascend_string.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_tensor.h"
#include "graph/op_kernel_bin.h"
#include "graph/op_desc.h"
#include "graph/custom_op.h"
#include "graph/utils/args_format_desc_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/tensor_utils.h"

namespace ge {
namespace custom {

class MockCustomOp : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return GRAPH_SUCCESS;
  }
};

class MockBaseOnlyCustomOp : public BaseCustomOp {};

std::atomic_bool g_compile_context_output_called{false};
constexpr uintptr_t kLogicDataMemBase = 0x80000000UL;
constexpr uintptr_t kLogicWeightMemBase = 0x90000000UL;

class MockCompileContextOutputOp : public EagerExecuteOp, public CompilableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return GRAPH_SUCCESS;
  }

  graphStatus Compile(gert::OpCompileContext *ctx) override {
    g_compile_context_output_called.store(true);
    if (ctx == nullptr) {
      return GRAPH_FAILED;
    }
    if (ctx->GetInputTensor(0U) != nullptr) {
      return GRAPH_FAILED;
    }

    const auto output0 = ctx->GetOutputTensor(0U);
    const auto output1 = ctx->GetOutputTensor(1U);
    const auto output2 = ctx->GetOutputTensor(2U);
    if ((output0 == nullptr) || (output1 == nullptr) || (output2 == nullptr)) {
      return GRAPH_FAILED;
    }
    if ((output0 != ctx->GetRequiredOutputTensor(0U)) ||
        (output1 != ctx->GetDynamicOutputTensor(1U, 0U)) ||
        (output2 != ctx->GetDynamicOutputTensor(1U, 1U))) {
      return GRAPH_FAILED;
    }
    if ((ctx->GetOutputTensor(3U) != nullptr) ||
        (ctx->GetRequiredOutputTensor(2U) != nullptr) ||
        (ctx->GetDynamicOutputTensor(1U, 2U) != nullptr)) {
      return GRAPH_FAILED;
    }
    if ((output0->GetStorageShape() != gert::Shape({8, 16})) ||
        (output0->GetDataType() != DT_FLOAT16) ||
        (output0->GetStorageFormat() != FORMAT_ND)) {
      return GRAPH_FAILED;
    }
    if ((output1->GetStorageShape() != gert::Shape({16, 16})) ||
        (output1->GetDataType() != DT_FLOAT)) {
      return GRAPH_FAILED;
    }
    if ((output2->GetStorageShape() != gert::Shape({32, 16})) ||
        (output2->GetDataType() != DT_INT32)) {
      return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
  }
};

class MockLaunchKernelCustomOp : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    static const uint8_t kBin[] = {0x11U, 0x22U, 0x33U, 0x44U};
    auto input = ctx->GetInputTensor(0U);
    auto output = ctx->GetOutputTensor(0U);
    GE_ASSERT_NOTNULL(input);
    GE_ASSERT_NOTNULL(output);
    gert::AnnotatedKernelArgs args(gert::InputAddr{0U, input->GetAddr()},
                                   gert::OutputAddr{0U, output->GetAddr()},
                                   uint64_t{7U});
    return ctx->LaunchKernel(gert::KernelBin{"custom_add_kernel", kBin, sizeof(kBin)}, 8U, args);
  }
};

class MockLaunchKernelWithConstInputCustomOp : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    static const uint8_t kBin[] = {0x11U, 0x22U, 0x33U, 0x44U};
    auto input0 = ctx->GetInputTensor(0U);
    auto input1 = ctx->GetInputTensor(1U);
    auto output = ctx->GetOutputTensor(0U);
    GE_ASSERT_NOTNULL(input0);
    GE_ASSERT_NOTNULL(input1);
    GE_ASSERT_NOTNULL(output);
    gert::AnnotatedKernelArgs args(gert::InputAddr{0U, input0->GetAddr()},
                                   gert::InputAddr{1U, input1->GetAddr()},
                                   gert::OutputAddr{0U, output->GetAddr()},
                                   uint64_t{7U});
    return ctx->LaunchKernel(gert::KernelBin{"custom_add_kernel", kBin, sizeof(kBin)}, 8U, args);
  }
};

class MockLaunchKernelWithWorkspaceCustomOp : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    static const uint8_t kBin[] = {0x21U, 0x22U, 0x23U, 0x24U};
    auto input = ctx->GetInputTensor(0U);
    auto output = ctx->GetOutputTensor(0U);
    GE_ASSERT_NOTNULL(input);
    GE_ASSERT_NOTNULL(output);
    void *workspace = ctx->MallocWorkSpace(100U);
    GE_ASSERT_NOTNULL(workspace);
    gert::AnnotatedKernelArgs args(gert::InputAddr{0U, input->GetAddr()},
                                   gert::OutputAddr{0U, output->GetAddr()},
                                   gert::WorkspaceAddr{0U, workspace});
    return ctx->LaunchKernel(gert::KernelBin{"custom_workspace_kernel", kBin, sizeof(kBin)}, 4U, args);
  }
};

std::atomic_uint32_t g_mismatch_workspace_execute_count{0U};

class MockLaunchKernelWithMismatchedWorkspaceCustomOp : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    static const uint8_t kBin[] = {0x31U, 0x32U, 0x33U, 0x34U};
    const uint32_t count = g_mismatch_workspace_execute_count.fetch_add(1U);
    const size_t workspace_size = (count == 0U) ? 100U : 200U;
    void *workspace = ctx->MallocWorkSpace(workspace_size);
    GE_ASSERT_NOTNULL(workspace);
    auto input = ctx->GetInputTensor(0U);
    GE_ASSERT_NOTNULL(input);
    gert::AnnotatedKernelArgs args(gert::InputAddr{0U, input->GetAddr()},
                                   gert::WorkspaceAddr{0U, workspace});
    return ctx->LaunchKernel(gert::KernelBin{"custom_mismatch_workspace_kernel", kBin, sizeof(kBin)}, 4U, args);
  }
};

class MockLaunchKernelWithConstInputAndWorkspaceCustomOp : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    static const uint8_t kBin[] = {0x41U, 0x42U, 0x43U, 0x44U};
    auto input0 = ctx->GetInputTensor(0U);
    auto input1 = ctx->GetInputTensor(1U);
    auto output = ctx->GetOutputTensor(0U);
    GE_ASSERT_NOTNULL(input0);
    GE_ASSERT_NOTNULL(input1);
    GE_ASSERT_NOTNULL(output);
    void *workspace = ctx->MallocWorkSpace(100U);
    GE_ASSERT_NOTNULL(workspace);
    gert::AnnotatedKernelArgs args(gert::InputAddr{0U, input0->GetAddr()},
                                   gert::InputAddr{1U, input1->GetAddr()},
                                   gert::OutputAddr{0U, output->GetAddr()},
                                   gert::WorkspaceAddr{0U, workspace});
    return ctx->LaunchKernel(gert::KernelBin{"custom_const_workspace_kernel", kBin, sizeof(kBin)}, 4U, args);
  }
};

enum class InvalidLaunchKernelCase {
  kEmptyName,
  kEmptyBin,
  kZeroBlockDim,
  kEmptyArgs,
};

class MockInvalidLaunchKernelCustomOp : public EagerExecuteOp {
 public:
  explicit MockInvalidLaunchKernelCustomOp(const InvalidLaunchKernelCase invalid_case) : invalid_case_(invalid_case) {}

  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    static const uint8_t kBin[] = {0x11U, 0x22U, 0x33U, 0x44U};
    auto input = ctx->GetInputTensor(0U);
    GE_ASSERT_NOTNULL(input);
    gert::AnnotatedKernelArgs valid_args(gert::InputAddr{0U, input->GetAddr()});
    gert::AnnotatedKernelArgs empty_args;
    switch (invalid_case_) {
      case InvalidLaunchKernelCase::kEmptyName:
        return ctx->LaunchKernel(gert::KernelBin{"", kBin, sizeof(kBin)}, 8U, valid_args);
      case InvalidLaunchKernelCase::kEmptyBin:
        return ctx->LaunchKernel(gert::KernelBin{"custom_add_kernel", kBin, 0U}, 8U, valid_args);
      case InvalidLaunchKernelCase::kZeroBlockDim:
        return ctx->LaunchKernel(gert::KernelBin{"custom_add_kernel", kBin, sizeof(kBin)}, 0U, valid_args);
      case InvalidLaunchKernelCase::kEmptyArgs:
        return ctx->LaunchKernel(gert::KernelBin{"custom_add_kernel", kBin, sizeof(kBin)}, 8U, empty_args);
      default:
        return GRAPH_FAILED;
    }
  }

 private:
  InvalidLaunchKernelCase invalid_case_;
};

class UtestCustomOpsKernelInfoStore : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}
};

NodePtr BuildStaticCustomNode(const std::string &op_type) {
  auto graph = std::make_shared<ComputeGraph>("custom_builder_graph");
  auto op_desc = std::make_shared<OpDesc>("custom_builder_node", op_type);
  op_desc->SetId(7);
  op_desc->SetStreamId(3);
  op_desc->AppendIrInput("x", kIrInputRequired);
  op_desc->AppendIrOutput("y", kIrOutputRequired);

  GeTensorDesc input_desc(GeShape({1, 16}), FORMAT_ND, DT_FLOAT16);
  input_desc.SetOriginShape(GeShape({1, 16}));
  GeTensorDesc output_desc(GeShape({1, 16}), FORMAT_ND, DT_FLOAT16);
  output_desc.SetOriginShape(GeShape({1, 16}));
  (void)op_desc->AddInputDesc("x", input_desc);
  (void)op_desc->AddOutputDesc("y", output_desc);
  op_desc->SetInputOffset({1024});
  op_desc->SetOutputOffset({2048});
  return graph->AddNode(op_desc);
}

NodePtr BuildStaticCustomNodeWithConstInput(const std::string &op_type) {
  auto node = BuildStaticCustomNode(op_type);
  if (node == nullptr) {
    return nullptr;
  }
  auto op_desc = node->GetOpDesc();
  if (op_desc == nullptr) {
    return nullptr;
  }

  op_desc->AppendIrInput("w", kIrInputRequired);
  GeTensorDesc weight_desc(GeShape({1, 16}), FORMAT_ND, DT_FLOAT16);
  weight_desc.SetOriginShape(GeShape({1, 16}));
  TensorUtils::SetDataOffset(weight_desc, 4096);
  (void)op_desc->AddInputDesc("w", weight_desc);
  op_desc->SetInputOffset({1024, 8192});
  op_desc->SetIsInputConst({false, true});
  return node;
}

Status GenerateTaskForNode(const NodePtr &node, std::vector<domi::TaskDef> &tasks) {
  CustomOpsKernelBuilder builder;
  RunContext context = {};
  context.dataMemBase = reinterpret_cast<uint8_t *>(kLogicDataMemBase);
  context.dataMemSize = 4096U;
  context.weightMemBase = reinterpret_cast<uint8_t *>(kLogicWeightMemBase);
  context.weightMemSize = 4096U;
  return builder.GenerateTask(*node, context, tasks);
}

void FinalizeCustomWorkspaceForDirectBuilderTest(const NodePtr &node, const int64_t workspace_offset) {
  ASSERT_NE(node, nullptr);
  auto op_desc = node->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);
  std::vector<int64_t> append_ws;
  ASSERT_TRUE(AttrUtils::GetListInt(op_desc, "_append_ws", append_ws));
  ASSERT_EQ(append_ws.size(), 1U);
  op_desc->SetWorkspace({workspace_offset});
  op_desc->SetWorkspaceBytes(append_ws);
}

void ExpectGenerateTaskFailed(const std::string &op_type) {
  auto node = BuildStaticCustomNode(op_type);
  ASSERT_NE(node, nullptr);

  std::vector<domi::TaskDef> tasks;
  EXPECT_NE(GenerateTaskForNode(node, tasks), SUCCESS);
  EXPECT_TRUE(tasks.empty());
}

TEST_F(UtestCustomOpsKernelInfoStore, InitializeSuccess) {
  CustomOpsKernelInfoStore store;
  std::map<std::string, std::string> options;
  EXPECT_EQ(store.Initialize(options), SUCCESS);
}

TEST_F(UtestCustomOpsKernelInfoStore, FinalizeSuccess) {
  CustomOpsKernelInfoStore store;
  std::map<std::string, std::string> options;
  EXPECT_EQ(store.Initialize(options), SUCCESS);
  EXPECT_EQ(store.Finalize(), SUCCESS);
}

TEST_F(UtestCustomOpsKernelInfoStore, RefreshSuccess) {
  CustomOpsKernelInfoStore store;
  std::map<std::string, std::string> options;
  EXPECT_EQ(store.Initialize(options), SUCCESS);
  EXPECT_EQ(store.Refresh(), SUCCESS);
}

TEST_F(UtestCustomOpsKernelInfoStore, GetAllOpsKernelInfo) {
  CustomOpsKernelInfoStore store;
  std::map<std::string, std::string> options;
  EXPECT_EQ(store.Initialize(options), SUCCESS);
  
  std::map<std::string, OpInfo> infos;
  store.GetAllOpsKernelInfo(infos);
  
  std::vector<AscendString> registered_ops;
  CustomOpFactory::GetAllRegisteredOps(registered_ops);
  EXPECT_EQ(infos.size(), registered_ops.size());
}

TEST_F(UtestCustomOpsKernelInfoStore, CheckSupported) {
  CustomOpsKernelInfoStore store;
  std::map<std::string, std::string> options;
  EXPECT_EQ(store.Initialize(options), SUCCESS);
  
  std::vector<AscendString> registered_ops;
  CustomOpFactory::GetAllRegisteredOps(registered_ops);
  
  if (!registered_ops.empty()) {
    auto op_desc = std::make_shared<OpDesc>(std::string(registered_ops[0].GetString()), std::string(registered_ops[0].GetString()));
    std::string reason;
    EXPECT_TRUE(store.CheckSupported(op_desc, reason));
  }
}

TEST_F(UtestCustomOpsKernelInfoStore, RefreshCapturesNewRegisteredOp) {
  const std::string kTestOpType = "TestDynamicRegisteredOp_RefreshTest";
  
  CustomOpsKernelInfoStore store;
  std::map<std::string, std::string> options;
  EXPECT_EQ(store.Initialize(options), SUCCESS);
  
  std::map<std::string, OpInfo> infos_before;
  store.GetAllOpsKernelInfo(infos_before);
  size_t count_before = infos_before.size();
  EXPECT_EQ(infos_before.count(kTestOpType), 0U);
  
  auto creator = []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<MockCustomOp>();
  };
  EXPECT_EQ(CustomOpFactory::RegisterCustomOpCreator(AscendString(kTestOpType.c_str()), creator), GRAPH_SUCCESS);
  
  std::map<std::string, OpInfo> infos_no_refresh;
  store.GetAllOpsKernelInfo(infos_no_refresh);
  EXPECT_EQ(infos_no_refresh.count(kTestOpType), 0U);
  
  EXPECT_EQ(store.Refresh(), SUCCESS);
  
  std::map<std::string, OpInfo> infos_after;
  store.GetAllOpsKernelInfo(infos_after);
  EXPECT_GT(infos_after.size(), count_before);
  EXPECT_NE(infos_after.count(kTestOpType), 0U);
  
  auto op_desc = std::make_shared<OpDesc>(kTestOpType, kTestOpType);
  std::string reason;
  EXPECT_TRUE(store.CheckSupported(op_desc, reason));
}

TEST_F(UtestCustomOpsKernelInfoStore, ThreadSafety) {
  CustomOpsKernelInfoStore store;
  std::map<std::string, std::string> options;
  EXPECT_EQ(store.Initialize(options), SUCCESS);
  
  std::map<std::string, OpInfo> infos1;
  std::map<std::string, OpInfo> infos2;
  
  store.GetAllOpsKernelInfo(infos1);
  store.GetAllOpsKernelInfo(infos2);
  
  EXPECT_EQ(infos1.size(), infos2.size());
}

TEST_F(UtestCustomOpsKernelInfoStore, OptimizeSubgraphPostProcConstructsCompileContextOutputs) {
  const std::string kTestOpType = "TestCompileContextOutputOp_OptimizerTest";
  auto graph = std::make_shared<ComputeGraph>("compile_context_output_graph");
  auto op_desc = std::make_shared<OpDesc>("compile_context_output_op", kTestOpType);
  op_desc->AppendIrOutput("y", kIrOutputRequired);
  op_desc->AppendIrOutput("dy", kIrOutputDynamic);

  GeTensorDesc required_output_desc(GeShape({8, 16}), FORMAT_ND, DT_FLOAT16);
  op_desc->AddOutputDesc("y", required_output_desc);
  GeTensorDesc dynamic_output_desc0(GeShape({16, 16}), FORMAT_ND, DT_FLOAT);
  op_desc->AddOutputDesc("dy0", dynamic_output_desc0);
  GeTensorDesc dynamic_output_desc1(GeShape({32, 16}), FORMAT_ND, DT_INT32);
  op_desc->AddOutputDesc("dy1", dynamic_output_desc1);
  ASSERT_NE(graph->AddNode(op_desc), nullptr);

  auto creator = []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<MockCompileContextOutputOp>();
  };
  ASSERT_EQ(CustomOpFactory::RegisterCustomOpCreator(AscendString(kTestOpType.c_str()), creator), GRAPH_SUCCESS);

  g_compile_context_output_called.store(false);
  CustomGraphOptimizer optimizer;
  EXPECT_EQ(optimizer.OptimizeSubgraphPostProc(*graph), SUCCESS);
  EXPECT_TRUE(g_compile_context_output_called.load());
}

TEST_F(UtestCustomOpsKernelInfoStore, GenerateTaskCapturesLaunchKernelAndFillsKernelDef) {
  const std::string kTestOpType = "TestLaunchKernelCustomOp_BuilderTest";
  auto creator = []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<MockLaunchKernelWithConstInputCustomOp>();
  };
  ASSERT_EQ(CustomOpFactory::RegisterCustomOpCreator(AscendString(kTestOpType.c_str()), creator), GRAPH_SUCCESS);

  auto node = BuildStaticCustomNodeWithConstInput(kTestOpType);
  ASSERT_NE(node, nullptr);

  std::vector<domi::TaskDef> tasks;
  EXPECT_EQ(GenerateTaskForNode(node, tasks), SUCCESS);

  ASSERT_EQ(tasks.size(), 1U);
  const auto &task = tasks[0];
  EXPECT_EQ(task.stream_id(), 3U);
  EXPECT_EQ(task.type(), static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  const auto &kernel = task.kernel();
  EXPECT_EQ(kernel.stub_func(), "custom_add_kernel");
  EXPECT_EQ(kernel.kernel_name(), "custom_add_kernel");
  EXPECT_EQ(kernel.block_dim(), 8U);
  EXPECT_EQ(kernel.args_size(), 32U);
  ASSERT_EQ(kernel.args().size(), 32);

  const auto *slots = reinterpret_cast<const uint64_t *>(kernel.args().data());
  EXPECT_EQ(slots[0], static_cast<uint64_t>(kLogicDataMemBase + 1024U));
  EXPECT_EQ(slots[1], static_cast<uint64_t>(kLogicWeightMemBase + 4096U));
  EXPECT_EQ(slots[2], static_cast<uint64_t>(kLogicDataMemBase + 2048U));
  EXPECT_EQ(slots[3], 7U);

  const auto &kernel_context = kernel.context();
  EXPECT_EQ(kernel_context.op_index(), 7);
  EXPECT_EQ(kernel_context.args_count(), 4U);
  ASSERT_EQ(kernel_context.args_offset().size(), static_cast<int>(4U * sizeof(uint16_t)));
  const auto *offsets = reinterpret_cast<const uint16_t *>(kernel_context.args_offset().data());
  EXPECT_EQ(offsets[0], 0U);
  EXPECT_EQ(offsets[1], 8U);
  EXPECT_EQ(offsets[2], 16U);
  EXPECT_EQ(offsets[3], 24U);

  std::vector<ArgDesc> parsed_arg_descs;
  ASSERT_EQ(ArgsFormatDescUtils::Parse(kernel_context.args_format(), parsed_arg_descs), GRAPH_SUCCESS);
  ASSERT_EQ(parsed_arg_descs.size(), 4U);
  EXPECT_EQ(parsed_arg_descs[0].addr_type, AddrType::INPUT);
  EXPECT_EQ(parsed_arg_descs[0].ir_idx, 0);
  EXPECT_EQ(parsed_arg_descs[1].addr_type, AddrType::INPUT);
  EXPECT_EQ(parsed_arg_descs[1].ir_idx, 1);
  EXPECT_EQ(parsed_arg_descs[2].addr_type, AddrType::OUTPUT);
  EXPECT_EQ(parsed_arg_descs[2].ir_idx, 0);
  EXPECT_EQ(parsed_arg_descs[3].addr_type, AddrType::CUSTOM_VALUE);

  auto op_desc = node->GetOpDesc();
  const auto *kernel_name = AttrUtils::GetStr(op_desc, ATTR_NAME_TBE_KERNEL_NAME);
  ASSERT_NE(kernel_name, nullptr);
  EXPECT_EQ(*kernel_name, "custom_add_kernel");
  auto tbe_kernel = op_desc->TryGetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, OpKernelBinPtr());
  ASSERT_NE(tbe_kernel, nullptr);
  EXPECT_EQ(tbe_kernel->GetName(), "custom_add_kernel");
  ASSERT_EQ(tbe_kernel->GetBinDataSize(), 4U);
  const uint8_t expected_bin[] = {0x11U, 0x22U, 0x33U, 0x44U};
  EXPECT_EQ(std::memcmp(tbe_kernel->GetBinData(), expected_bin, sizeof(expected_bin)), 0);
}

TEST_F(UtestCustomOpsKernelInfoStore, GenerateTaskProbeRecordsDynamicWorkspace) {
  const std::string kTestOpType = "TestLaunchKernelWithWorkspaceProbe_BuilderTest";
  auto creator = []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<MockLaunchKernelWithWorkspaceCustomOp>();
  };
  ASSERT_EQ(CustomOpFactory::RegisterCustomOpCreator(AscendString(kTestOpType.c_str()), creator), GRAPH_SUCCESS);

  auto node = BuildStaticCustomNode(kTestOpType);
  ASSERT_NE(node, nullptr);

  std::vector<domi::TaskDef> tasks;
  EXPECT_EQ(GenerateTaskForNode(node, tasks), SUCCESS);

  std::vector<int64_t> append_ws;
  ASSERT_TRUE(AttrUtils::GetListInt(node->GetOpDesc(), "_append_ws", append_ws));
  ASSERT_EQ(append_ws.size(), 1U);
  EXPECT_EQ(append_ws[0], 512);

  bool custom_append_ws = false;
  EXPECT_TRUE(AttrUtils::GetBool(node->GetOpDesc(), "_custom_omc_append_ws", custom_append_ws));
  EXPECT_TRUE(custom_append_ws);
}

TEST_F(UtestCustomOpsKernelInfoStore, GenerateTaskFinalCaptureUsesPlannedWorkspaceOffset) {
  const std::string kTestOpType = "TestLaunchKernelWithWorkspaceFinal_BuilderTest";
  auto creator = []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<MockLaunchKernelWithWorkspaceCustomOp>();
  };
  ASSERT_EQ(CustomOpFactory::RegisterCustomOpCreator(AscendString(kTestOpType.c_str()), creator), GRAPH_SUCCESS);

  auto node = BuildStaticCustomNode(kTestOpType);
  ASSERT_NE(node, nullptr);

  std::vector<domi::TaskDef> probe_tasks;
  ASSERT_EQ(GenerateTaskForNode(node, probe_tasks), SUCCESS);
  FinalizeCustomWorkspaceForDirectBuilderTest(node, 4096);

  CustomOpsKernelBuilder builder;
  RunContext final_context = {};
  final_context.dataMemBase = reinterpret_cast<uint8_t *>(kLogicDataMemBase);
  final_context.dataMemSize = 4608U;
  final_context.weightMemBase = reinterpret_cast<uint8_t *>(kLogicWeightMemBase);
  final_context.weightMemSize = 4096U;

  std::vector<domi::TaskDef> final_tasks;
  EXPECT_EQ(builder.GenerateTask(*node, final_context, final_tasks), SUCCESS);

  ASSERT_EQ(final_tasks.size(), 1U);
  const auto &kernel = final_tasks[0].kernel();
  ASSERT_EQ(kernel.args().size(), 24);
  const auto *slots = reinterpret_cast<const uint64_t *>(kernel.args().data());
  EXPECT_EQ(slots[0], static_cast<uint64_t>(kLogicDataMemBase + 1024U));
  EXPECT_EQ(slots[1], static_cast<uint64_t>(kLogicDataMemBase + 2048U));
  EXPECT_EQ(slots[2], static_cast<uint64_t>(kLogicDataMemBase + 4096U));

  std::vector<ArgDesc> parsed_arg_descs;
  ASSERT_EQ(ArgsFormatDescUtils::Parse(kernel.context().args_format(), parsed_arg_descs), GRAPH_SUCCESS);
  ASSERT_EQ(parsed_arg_descs.size(), 3U);
  EXPECT_EQ(parsed_arg_descs[2].addr_type, AddrType::WORKSPACE);
  EXPECT_EQ(parsed_arg_descs[2].ir_idx, 0);
}

TEST_F(UtestCustomOpsKernelInfoStore, GenerateTaskFailsWhenFinalWorkspaceSizeDiffersFromProbe) {
  const std::string kTestOpType = "TestLaunchKernelWithWorkspaceMismatch_BuilderTest";
  auto creator = []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<MockLaunchKernelWithMismatchedWorkspaceCustomOp>();
  };
  ASSERT_EQ(CustomOpFactory::RegisterCustomOpCreator(AscendString(kTestOpType.c_str()), creator), GRAPH_SUCCESS);

  g_mismatch_workspace_execute_count.store(0U);
  auto node = BuildStaticCustomNode(kTestOpType);
  ASSERT_NE(node, nullptr);

  std::vector<domi::TaskDef> probe_tasks;
  ASSERT_EQ(GenerateTaskForNode(node, probe_tasks), SUCCESS);
  FinalizeCustomWorkspaceForDirectBuilderTest(node, 4096);

  std::vector<domi::TaskDef> final_tasks;
  EXPECT_NE(GenerateTaskForNode(node, final_tasks), SUCCESS);
  EXPECT_TRUE(final_tasks.empty());
}

TEST_F(UtestCustomOpsKernelInfoStore, GenerateTaskFinalCaptureRefreshesConstInputWeightBase) {
  const std::string kTestOpType = "TestConstInputWorkspaceFinal_BuilderTest";
  auto creator = []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<MockLaunchKernelWithConstInputAndWorkspaceCustomOp>();
  };
  ASSERT_EQ(CustomOpFactory::RegisterCustomOpCreator(AscendString(kTestOpType.c_str()), creator), GRAPH_SUCCESS);

  auto node = BuildStaticCustomNodeWithConstInput(kTestOpType);
  ASSERT_NE(node, nullptr);

  std::vector<domi::TaskDef> probe_tasks;
  ASSERT_EQ(GenerateTaskForNode(node, probe_tasks), SUCCESS);
  FinalizeCustomWorkspaceForDirectBuilderTest(node, 4096);

  CustomOpsKernelBuilder builder;
  RunContext final_context = {};
  final_context.dataMemBase = reinterpret_cast<uint8_t *>(kLogicDataMemBase);
  final_context.dataMemSize = 4608U;
  final_context.weightMemBase = reinterpret_cast<uint8_t *>(kLogicWeightMemBase + 512U);
  final_context.weightMemSize = 4096U;

  std::vector<domi::TaskDef> final_tasks;
  EXPECT_EQ(builder.GenerateTask(*node, final_context, final_tasks), SUCCESS);

  ASSERT_EQ(final_tasks.size(), 1U);
  const auto &kernel = final_tasks[0].kernel();
  ASSERT_EQ(kernel.args().size(), 32);
  const auto *slots = reinterpret_cast<const uint64_t *>(kernel.args().data());
  EXPECT_EQ(slots[0], static_cast<uint64_t>(kLogicDataMemBase + 1024U));
  EXPECT_EQ(slots[1], static_cast<uint64_t>(kLogicWeightMemBase + 512U + 4096U));
  EXPECT_EQ(slots[2], static_cast<uint64_t>(kLogicDataMemBase + 2048U));
  EXPECT_EQ(slots[3], static_cast<uint64_t>(kLogicDataMemBase + 4096U));
}

TEST_F(UtestCustomOpsKernelInfoStore, GenerateTaskFailsWhenCustomOpNotRegistered) {
  ExpectGenerateTaskFailed("TestUnregisteredCustomOp_BuilderTest");
}

TEST_F(UtestCustomOpsKernelInfoStore, GenerateTaskFailsWhenRegisteredOpIsNotEagerExecuteOp) {
  const std::string kTestOpType = "TestBaseOnlyCustomOp_BuilderTest";
  auto creator = []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<MockBaseOnlyCustomOp>();
  };
  ASSERT_EQ(CustomOpFactory::RegisterCustomOpCreator(AscendString(kTestOpType.c_str()), creator), GRAPH_SUCCESS);

  ExpectGenerateTaskFailed(kTestOpType);
}

TEST_F(UtestCustomOpsKernelInfoStore, GenerateTaskFailsWhenExecuteDoesNotLaunchKernel) {
  const std::string kTestOpType = "TestNoLaunchKernelCustomOp_BuilderTest";
  auto creator = []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<MockCustomOp>();
  };
  ASSERT_EQ(CustomOpFactory::RegisterCustomOpCreator(AscendString(kTestOpType.c_str()), creator), GRAPH_SUCCESS);

  ExpectGenerateTaskFailed(kTestOpType);
}

TEST_F(UtestCustomOpsKernelInfoStore, GenerateTaskFailsWhenOutputShapeIsDynamic) {
  const std::string kTestOpType = "TestDynamicShapeCustomOp_BuilderTest";
  auto creator = []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<MockLaunchKernelCustomOp>();
  };
  ASSERT_EQ(CustomOpFactory::RegisterCustomOpCreator(AscendString(kTestOpType.c_str()), creator), GRAPH_SUCCESS);

  auto node = BuildStaticCustomNode(kTestOpType);
  ASSERT_NE(node, nullptr);
  auto op_desc = node->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);
  op_desc->MutableOutputDesc(0U)->SetShape(GeShape({-1, 16}));

  std::vector<domi::TaskDef> tasks;
  EXPECT_NE(GenerateTaskForNode(node, tasks), SUCCESS);
  EXPECT_TRUE(tasks.empty());
}

TEST_F(UtestCustomOpsKernelInfoStore, GenerateTaskFailsWhenLaunchKernelRejectsParameters) {
  const std::vector<std::pair<std::string, InvalidLaunchKernelCase>> cases = {
      {"TestInvalidEmptyKernelNameCustomOp_BuilderTest", InvalidLaunchKernelCase::kEmptyName},
      {"TestInvalidEmptyKernelBinCustomOp_BuilderTest", InvalidLaunchKernelCase::kEmptyBin},
      {"TestInvalidZeroBlockDimCustomOp_BuilderTest", InvalidLaunchKernelCase::kZeroBlockDim},
      {"TestInvalidEmptyArgsCustomOp_BuilderTest", InvalidLaunchKernelCase::kEmptyArgs},
  };

  for (const auto &test_case : cases) {
    const std::string &op_type = test_case.first;
    const InvalidLaunchKernelCase invalid_case = test_case.second;
    auto creator = [invalid_case]() -> std::unique_ptr<BaseCustomOp> {
      return std::make_unique<MockInvalidLaunchKernelCustomOp>(invalid_case);
    };
    ASSERT_EQ(CustomOpFactory::RegisterCustomOpCreator(AscendString(op_type.c_str()), creator), GRAPH_SUCCESS);
    ExpectGenerateTaskFailed(op_type);
  }
}

}  // namespace custom
}  // namespace ge
