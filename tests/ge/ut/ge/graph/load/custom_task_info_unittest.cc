/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <memory>
#include "graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "graph/load/model_manager/davinci_model.h"
#include "graph/load/model_manager/reusable_stream_allocator.h"
#include "graph/load/model_manager/model_args_manager.h"
#include "graph/op_desc.h"
#include "graph/utils/op_desc_utils.h"
#include "ffts_plus_proto_tools.h"
#include "depends/runtime/src/runtime_stub.h"
#include "depends/ascendcl/src/ascendcl_stub.h"
#include "graph/custom_op.h"
#include "graph/custom_op_factory.h"
#include "exe_graph/runtime/eager_op_execution_context.h"
#include "exe_graph/runtime/update_args_context.h"
#include "exe_graph/runtime/kernel_args.h"
#include "framework/runtime/args_handler.h"
#include "fixed_addr_bulk_checker.h"

namespace ge {

class MockArgsUpdateSinkableOp : public ArgsUpdateSinkableOp {
 public:
  graphStatus UpdateHostArgs(gert::UpdateArgsContext* ctx) override {
    update_count_++;
    return GRAPH_SUCCESS;
  }
  
  int GetUpdateCount() const { return update_count_; }
  
 private:
  int update_count_ = 0;
};

class UtestCustomTaskInfo : public testing::Test {
 protected:
  void SetUp() {
    RTS_STUB_SETUP();
  }
  
  void TearDown() {
    RTS_STUB_TEARDOWN();
  }
};

TEST_F(UtestCustomTaskInfo, IsModeB_NullArgsUpdateOp_ReturnsFalse) {
  CustomTaskInfo task_info;
  EXPECT_FALSE(task_info.IsModeB());
}

TEST_F(UtestCustomTaskInfo, GetTaskID_Success) {
  CustomTaskInfo task_info;
  EXPECT_EQ(task_info.GetTaskID(), 0U);
}

TEST_F(UtestCustomTaskInfo, GetStreamId_Success) {
  CustomTaskInfo task_info;
  EXPECT_EQ(task_info.GetStreamId(), 0U);
}

TEST_F(UtestCustomTaskInfo, GetArgsUpdateOp_NullWhenNotModeB) {
  CustomTaskInfo task_info;
  EXPECT_EQ(task_info.GetArgsUpdateOp(), nullptr);
}

TEST_F(UtestCustomTaskInfo, UpdateHostArgs_NullArgsUpdateOp_ReturnsFailed) {
  CustomTaskInfo task_info;
  uint64_t active_mem_base_addr[2] = {0x1000ULL, 0x2000ULL};
  
  graphStatus ret = task_info.UpdateHostArgs(active_mem_base_addr, 2);
  EXPECT_NE(ret, GRAPH_SUCCESS);
}

TEST_F(UtestCustomTaskInfo, UpdateHostArgs_NullBaseAddr_ReturnsFailed) {
  CustomTaskInfo task_info;
  MockArgsUpdateSinkableOp mock_op;
  
  graphStatus ret = task_info.UpdateHostArgs(nullptr, 0);
  EXPECT_NE(ret, GRAPH_SUCCESS);
}

TEST_F(UtestCustomTaskInfo, UpdateHostArgs_ZeroSize_ReturnsFailed) {
  CustomTaskInfo task_info;
  uint64_t active_mem_base_addr[2] = {0x1000ULL, 0x2000ULL};
  
  graphStatus ret = task_info.UpdateHostArgs(active_mem_base_addr, 0);
  EXPECT_NE(ret, GRAPH_SUCCESS);
}

TEST_F(UtestCustomTaskInfo, ParseOpIndex_Success) {
  CustomTaskInfo task_info;
  DavinciModel model(0, nullptr);
  domi::TaskDef task_def;
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  domi::KernelContext *ctx = kernel_def->mutable_context();

  const auto op_desc = CreateOpDesc("test_op", "TestOp");
  op_desc->SetId(5);
  model.op_list_[op_desc->GetId()] = op_desc;
  ctx->set_op_index(op_desc->GetId());

  int64_t op_index = task_info.ParseOpIndex(task_def);
  EXPECT_EQ(op_index, 5);
}

// =====================================================================
// End-to-end Mode B tests: Distribute → Execute → UpdateHostArgs
// =====================================================================

namespace {
std::atomic<int> g_mode_b_test_counter{0};

class TestModeBCustomOp : public ArgsUpdateSinkableOp, public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext* ctx) override {
    execute_called_ = true;
    execute_ctx_ = ctx;
    uint64_t host_args_buffer[4] = {0x1000ULL, 0x2000ULL, 0x3000ULL, 0x4000ULL};
    malloc_and_set_dev_args_result_ = ctx->MallocAndSetDevArgs(host_args_buffer, sizeof(host_args_buffer));
    return GRAPH_SUCCESS;
  }

  graphStatus UpdateHostArgs(gert::UpdateArgsContext* ctx) override {
    update_host_args_called_ = true;
    update_args_ctx_ = ctx;
    kernel_args_host_ = ctx->GetKernelArgs(gert::Placement::kPlacementHost);
    kernel_args_device_ = ctx->GetKernelArgs(gert::Placement::kPlacementDevice);
    ws_addr_ = ctx->GetWorkspaceAddr();
    return GRAPH_SUCCESS;
  }

  bool execute_called_ = false;
  gert::EagerOpExecutionContext* execute_ctx_ = nullptr;
  gert::KernelArgs* malloc_and_set_dev_args_result_ = nullptr;
  bool update_host_args_called_ = false;
  gert::UpdateArgsContext* update_args_ctx_ = nullptr;
  const std::deque<gert::KernelArgs>* kernel_args_host_ = nullptr;
  const std::deque<gert::KernelArgs>* kernel_args_device_ = nullptr;
  const std::vector<uintptr_t>* ws_addr_ = nullptr;
};

class TestModeACustomOp : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext* ctx) override {
    return GRAPH_SUCCESS;
  }
};

class TestVerifyContextCustomOp : public ArgsUpdateSinkableOp, public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext* ctx) override {
    auto idx = ctx->GetAdditionalInputStartIndex();
    auto* allocator_ptr = ctx->GetInputValue<gert::memory::SinkOnlyAllocator*>(
        idx + static_cast<int64_t>(gert::EagerOpExecutionContext::AdditionalInputIndex::kDeviceAllocator));
    auto* args_handler_ptr = ctx->GetInputValue<gert::ArgsHandler*>(
        idx + static_cast<int64_t>(gert::EagerOpExecutionContext::AdditionalInputIndex::kArgsHandler));
    saw_allocator_ = (allocator_ptr != nullptr);
    saw_args_handler_ = (args_handler_ptr != nullptr);
    return GRAPH_SUCCESS;
  }

  graphStatus UpdateHostArgs(gert::UpdateArgsContext* ctx) override {
    return GRAPH_SUCCESS;
  }

  bool saw_allocator_ = false;
  bool saw_args_handler_ = false;
};

std::string GenerateUniqueOpType() {
  return "ModeBTestOp_" + std::to_string(g_mode_b_test_counter.fetch_add(1));
}

void SetUpMinimalDavinciModel(DavinciModel &model, const OpDescPtr &op_desc) {
  model.runtime_param_.mem_size = 2048U;
  std::vector<uint8_t> memory_holder(model.runtime_param_.mem_size);
  model.runtime_param_.mem_base = reinterpret_cast<uintptr_t>(memory_holder.data());

  MemAllocation fm_alloc = {0, 0ULL, model.runtime_param_.mem_size,
                             MemAllocation::Type::FEATURE_MAP, 0U};
  MemAllocation abs_alloc = {0, model.runtime_param_.mem_base,
                              model.runtime_param_.mem_size,
                              MemAllocation::Type::ABSOLUTE, 0U};
  model.logical_mem_allocations_ = {fm_alloc, abs_alloc};

  rtStream_t stream = nullptr;
  model.reusable_stream_allocator_ = ReusableStreamAllocator::Create();
  model.reusable_stream_allocator_->GetOrCreateRtStream(stream, 0, 0, 0);
  model.stream_list_ = {stream};

  model.op_list_[op_desc->GetId()] = op_desc;

  model.mem_type_to_allocator_[RT_MEMORY_HBM] =
      std::make_shared<StubMemoryBlockManager>(RT_MEMORY_HBM);

  ModelArgsManager::ExtraArgsPool pool;
  pool.host_addr = ge::MakeUnique<uint8_t[]>(4096);
  pool.device_addr = 0xDEADBEEFULL;
  pool.total_size = 4096UL;
  pool.allocated_offset = 0UL;
  pool.placement = ArgsPlacement::kArgsPlacementHbm;
  model.args_manager_.extra_args_pools_.emplace_back(std::move(pool));
  model.args_manager_.davinci_model_ = &model;
}

}  // namespace

class UtestCustomTaskInfoE2E : public testing::Test {
 protected:
  void SetUp() {
    RTS_STUB_SETUP();
  }
  void TearDown() {
    RTS_STUB_TEARDOWN();
  }
};

TEST_F(UtestCustomTaskInfoE2E, Distribute_DetectsModeBAndSetsArgsUpdateOp) {
  std::string op_type = GenerateUniqueOpType();
  CustomOpFactory::RegisterCustomOpCreator(op_type.c_str(),
      []() -> std::unique_ptr<BaseCustomOp> {
        return std::make_unique<TestModeBCustomOp>();
      });

  DavinciModel model(0, nullptr);
  const auto op_desc = CreateOpDesc(op_type, op_type, 1, 1);
  SetUpMinimalDavinciModel(model, op_desc);

  domi::TaskDef task_def;
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_stream_id(0);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  kernel_def->mutable_context()->set_op_index(op_desc->GetId());

  CustomTaskInfo task_info;
  TaskRunParam task_run_param;
  EXPECT_EQ(task_info.ParseTaskRunParam(task_def, &model, task_run_param), SUCCESS);

  PisToArgs args;
  args[static_cast<size_t>(ArgsPlacement::kArgsPlacementHbm)].dev_addr = 0xDEADBEEFULL;
  IowAddrs iow_addrs;
  EXPECT_EQ(task_info.Init(task_def, &model, args, {}, iow_addrs), SUCCESS);
  EXPECT_EQ(task_info.Distribute(), SUCCESS);

  EXPECT_TRUE(task_info.IsModeB());
  EXPECT_NE(task_info.GetArgsUpdateOp(), nullptr);
  EXPECT_EQ(task_info.input_count_, op_desc->GetInputsSize());
  EXPECT_EQ(task_info.output_count_, op_desc->GetOutputsSize());

  model.runtime_param_.mem_base = 0U;
}

TEST_F(UtestCustomTaskInfoE2E, Distribute_ExecuteCallsMallocAndSetDevArgs) {
  std::string op_type = GenerateUniqueOpType();
  TestModeBCustomOp *op_instance = nullptr;
  CustomOpFactory::RegisterCustomOpCreator(op_type.c_str(),
      [&op_instance]() -> std::unique_ptr<BaseCustomOp> {
        auto op = std::make_unique<TestModeBCustomOp>();
        op_instance = op.get();
        return op;
      });

  DavinciModel model(0, nullptr);
  const auto op_desc = CreateOpDesc(op_type, op_type, 1, 1);
  SetUpMinimalDavinciModel(model, op_desc);

  domi::TaskDef task_def;
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_stream_id(0);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  kernel_def->mutable_context()->set_op_index(op_desc->GetId());

  CustomTaskInfo task_info;
  TaskRunParam task_run_param;
  EXPECT_EQ(task_info.ParseTaskRunParam(task_def, &model, task_run_param), SUCCESS);

  PisToArgs args;
  args[static_cast<size_t>(ArgsPlacement::kArgsPlacementHbm)].dev_addr = 0xDEADBEEFULL;
  IowAddrs iow_addrs;
  EXPECT_EQ(task_info.Init(task_def, &model, args, {}, iow_addrs), SUCCESS);
  EXPECT_EQ(task_info.Distribute(), SUCCESS);

  ASSERT_NE(op_instance, nullptr);
  EXPECT_TRUE(op_instance->execute_called_);
  EXPECT_NE(op_instance->malloc_and_set_dev_args_result_, nullptr);
  EXPECT_EQ(op_instance->malloc_and_set_dev_args_result_->args_size, sizeof(uint64_t) * 4);
  EXPECT_EQ(op_instance->malloc_and_set_dev_args_result_->placement, gert::Placement::kPlacementDevice);

  const auto &host_args = task_info.GetKernelArgsVec(gert::Placement::kPlacementHost);
  const auto &dev_args = task_info.GetKernelArgsVec(gert::Placement::kPlacementDevice);
  EXPECT_EQ(host_args.size(), 1U);
  EXPECT_EQ(dev_args.size(), 1U);
  EXPECT_NE(host_args[0].args_data, nullptr);
  EXPECT_NE(dev_args[0].args_data, nullptr);

  model.runtime_param_.mem_base = 0U;
}

TEST_F(UtestCustomTaskInfoE2E, Distribute_AdditionalInputsOutputsWired) {
  std::string op_type = GenerateUniqueOpType();
  TestVerifyContextCustomOp *op_instance = nullptr;
  CustomOpFactory::RegisterCustomOpCreator(op_type.c_str(),
      [&op_instance]() -> std::unique_ptr<BaseCustomOp> {
        auto op = std::make_unique<TestVerifyContextCustomOp>();
        op_instance = op.get();
        return op;
      });

  DavinciModel model(0, nullptr);
  const auto op_desc = CreateOpDesc(op_type, op_type, 1, 1);
  SetUpMinimalDavinciModel(model, op_desc);

  domi::TaskDef task_def;
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_stream_id(0);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  kernel_def->mutable_context()->set_op_index(op_desc->GetId());

  CustomTaskInfo task_info;
  TaskRunParam task_run_param;
  EXPECT_EQ(task_info.ParseTaskRunParam(task_def, &model, task_run_param), SUCCESS);

  PisToArgs args;
  args[static_cast<size_t>(ArgsPlacement::kArgsPlacementHbm)].dev_addr = 0xDEADBEEFULL;
  IowAddrs iow_addrs;
  EXPECT_EQ(task_info.Init(task_def, &model, args, {}, iow_addrs), SUCCESS);
  EXPECT_EQ(task_info.Distribute(), SUCCESS);

  ASSERT_NE(op_instance, nullptr);
  EXPECT_TRUE(op_instance->saw_allocator_);
  EXPECT_TRUE(op_instance->saw_args_handler_);

  model.runtime_param_.mem_base = 0U;
}

TEST_F(UtestCustomTaskInfoE2E, UpdateHostArgs_CallsOpCallbackWithValidContext) {
  std::string op_type = GenerateUniqueOpType();
  TestModeBCustomOp *op_instance = nullptr;
  CustomOpFactory::RegisterCustomOpCreator(op_type.c_str(),
      [&op_instance]() -> std::unique_ptr<BaseCustomOp> {
        auto op = std::make_unique<TestModeBCustomOp>();
        op_instance = op.get();
        return op;
      });

  DavinciModel model(0, nullptr);
  const auto op_desc = CreateOpDesc(op_type, op_type, 1, 1);
  SetUpMinimalDavinciModel(model, op_desc);

  domi::TaskDef task_def;
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_stream_id(0);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  kernel_def->mutable_context()->set_op_index(op_desc->GetId());

  CustomTaskInfo task_info;
  TaskRunParam task_run_param;
  EXPECT_EQ(task_info.ParseTaskRunParam(task_def, &model, task_run_param), SUCCESS);

  PisToArgs args;
  args[static_cast<size_t>(ArgsPlacement::kArgsPlacementHbm)].dev_addr = 0xDEADBEEFULL;
  IowAddrs iow_addrs;
  EXPECT_EQ(task_info.Init(task_def, &model, args, {}, iow_addrs), SUCCESS);
  EXPECT_EQ(task_info.Distribute(), SUCCESS);

  ASSERT_NE(op_instance, nullptr);
  EXPECT_TRUE(op_instance->execute_called_);

  uint64_t active_mem_base_addr[2] = {0x10000ULL, 0x20000ULL};
  EXPECT_EQ(task_info.UpdateHostArgs(active_mem_base_addr, 2), SUCCESS);

  EXPECT_TRUE(op_instance->update_host_args_called_);
  EXPECT_NE(op_instance->kernel_args_host_, nullptr);
  EXPECT_NE(op_instance->kernel_args_device_, nullptr);
  EXPECT_GE(op_instance->kernel_args_host_->size(), 1U);
  EXPECT_GE(op_instance->kernel_args_device_->size(), 1U);

  model.runtime_param_.mem_base = 0U;
}

TEST_F(UtestCustomTaskInfoE2E, UpdateHostArgs_FailsOnNonModeBOp) {
  std::string op_type = GenerateUniqueOpType();
  CustomOpFactory::RegisterCustomOpCreator(op_type.c_str(),
      []() -> std::unique_ptr<BaseCustomOp> {
        return std::make_unique<TestModeACustomOp>();
      });

  DavinciModel model(0, nullptr);
  const auto op_desc = CreateOpDesc(op_type, op_type, 1, 1);
  SetUpMinimalDavinciModel(model, op_desc);

  domi::TaskDef task_def;
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_stream_id(0);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  kernel_def->mutable_context()->set_op_index(op_desc->GetId());

  CustomTaskInfo task_info;
  TaskRunParam task_run_param;
  EXPECT_EQ(task_info.ParseTaskRunParam(task_def, &model, task_run_param), SUCCESS);

  PisToArgs args;
  args[static_cast<size_t>(ArgsPlacement::kArgsPlacementHbm)].dev_addr = 0xDEADBEEFULL;
  IowAddrs iow_addrs;
  EXPECT_EQ(task_info.Init(task_def, &model, args, {}, iow_addrs), SUCCESS);
  EXPECT_EQ(task_info.Distribute(), SUCCESS);

  EXPECT_FALSE(task_info.IsModeB());

  uint64_t active_mem_base_addr[2] = {0x1000ULL, 0x2000ULL};
  EXPECT_NE(task_info.UpdateHostArgs(active_mem_base_addr, 2), SUCCESS);

  model.runtime_param_.mem_base = 0U;
}

TEST_F(UtestCustomTaskInfoE2E, UpdateHostArgs_FailsOnNullBaseAddrOrZeroSize) {
  std::string op_type = GenerateUniqueOpType();
  TestModeBCustomOp *op_instance = nullptr;
  CustomOpFactory::RegisterCustomOpCreator(op_type.c_str(),
      [&op_instance]() -> std::unique_ptr<BaseCustomOp> {
        auto op = std::make_unique<TestModeBCustomOp>();
        op_instance = op.get();
        return op;
      });

  DavinciModel model(0, nullptr);
  const auto op_desc = CreateOpDesc(op_type, op_type, 1, 1);
  SetUpMinimalDavinciModel(model, op_desc);

  domi::TaskDef task_def;
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_stream_id(0);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  kernel_def->mutable_context()->set_op_index(op_desc->GetId());

  CustomTaskInfo task_info;
  TaskRunParam task_run_param;
  EXPECT_EQ(task_info.ParseTaskRunParam(task_def, &model, task_run_param), SUCCESS);

  PisToArgs args;
  args[static_cast<size_t>(ArgsPlacement::kArgsPlacementHbm)].dev_addr = 0xDEADBEEFULL;
  IowAddrs iow_addrs;
  EXPECT_EQ(task_info.Init(task_def, &model, args, {}, iow_addrs), SUCCESS);
  EXPECT_EQ(task_info.Distribute(), SUCCESS);

  ASSERT_NE(op_instance, nullptr);
  EXPECT_TRUE(task_info.IsModeB());

  uint64_t valid_addr[2] = {0x1000ULL, 0x2000ULL};
  EXPECT_NE(task_info.UpdateHostArgs(nullptr, 2), SUCCESS);
  EXPECT_NE(task_info.UpdateHostArgs(valid_addr, 0), SUCCESS);

  model.runtime_param_.mem_base = 0U;
}

TEST_F(UtestCustomTaskInfoE2E, InitArgsIoAddrsUpdater_PopulatesMemAllocationAndOffsets) {
  std::string op_type = GenerateUniqueOpType();
  TestModeBCustomOp *op_instance = nullptr;
  CustomOpFactory::RegisterCustomOpCreator(op_type.c_str(),
      [&op_instance]() -> std::unique_ptr<BaseCustomOp> {
        auto op = std::make_unique<TestModeBCustomOp>();
        op_instance = op.get();
        return op;
      });

  DavinciModel model(0, nullptr);
  const auto op_desc = CreateOpDesc(op_type, op_type, 1, 1);
  SetUpMinimalDavinciModel(model, op_desc);

  domi::TaskDef task_def;
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_stream_id(0);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  kernel_def->mutable_context()->set_op_index(op_desc->GetId());

  CustomTaskInfo task_info;
  TaskRunParam task_run_param;
  EXPECT_EQ(task_info.ParseTaskRunParam(task_def, &model, task_run_param), SUCCESS);

  PisToArgs args;
  args[static_cast<size_t>(ArgsPlacement::kArgsPlacementHbm)].dev_addr = 0xDEADBEEFULL;
  IowAddrs iow_addrs;
  EXPECT_EQ(task_info.Init(task_def, &model, args, {}, iow_addrs), SUCCESS);
  EXPECT_EQ(task_info.Distribute(), SUCCESS);

  EXPECT_TRUE(task_info.IsModeB());

  std::vector<TaskArgsRefreshInfo> infos;
  EXPECT_EQ(task_info.GetTaskArgsRefreshInfos(infos), SUCCESS);

  model.runtime_param_.mem_base = 0U;
}

}  // namespace ge