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
#include "graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "graph/load/model_manager/davinci_model.h"
#include "graph/op_desc.h"
#include "graph/utils/op_desc_utils.h"
#include "ffts_plus_proto_tools.h"
#include "depends/runtime/src/runtime_stub.h"
#include "depends/ascendcl/src/ascendcl_stub.h"
#include "exe_graph/runtime/annotated_kernel_args.h"
#include "exe_graph/runtime/kernel_launcher.h"
#include "exe_graph/runtime/args_update_sinkable_op.h"

namespace ge {

class MockArgsUpdateSinkableOp : public ArgsUpdateSinkableOp {
 public:
  graphStatus UpdateHostArgs(gert::UpdateHostArgsContext* ctx) override {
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

TEST_F(UtestCustomTaskInfo, IsModeA_EmptySlotDescs_ReturnsFalse) {
  CustomTaskInfo task_info;
  EXPECT_FALSE(task_info.IsModeA());
}

TEST_F(UtestCustomTaskInfo, IsModeA_NonEmptySlotDescs_ReturnsTrue) {
  CustomTaskInfo task_info;
  std::vector<gert::ArgSlotDesc> descs = {
    {gert::ArgSlotType::INPUT, 0, 0}
  };
  task_info.SaveSlotDescs(descs);
  EXPECT_TRUE(task_info.IsModeA());
}

TEST_F(UtestCustomTaskInfo, IsModeB_NullArgsUpdateOp_ReturnsFalse) {
  CustomTaskInfo task_info;
  EXPECT_FALSE(task_info.IsModeB());
}

TEST_F(UtestCustomTaskInfo, SaveSlotDescs_Success) {
  CustomTaskInfo task_info;
  
  std::vector<gert::ArgSlotDesc> slot_descs = {
    {gert::ArgSlotType::INPUT, 0, 0},
    {gert::ArgSlotType::OUTPUT, 0, sizeof(void*)},
    {gert::ArgSlotType::WORKSPACE, 0, 2 * sizeof(void*)}
  };
  
  task_info.SaveSlotDescs(slot_descs);
  EXPECT_TRUE(task_info.IsModeA());
}

TEST_F(UtestCustomTaskInfo, SaveSlotDescs_MultipleSlots_Success) {
  CustomTaskInfo task_info;
  
  std::vector<gert::ArgSlotDesc> slot_descs = {
    {gert::ArgSlotType::INPUT, 0, 0},
    {gert::ArgSlotType::INPUT, 1, sizeof(void*)},
    {gert::ArgSlotType::OUTPUT, 0, 2 * sizeof(void*)}
  };
  
  task_info.SaveSlotDescs(slot_descs);
  EXPECT_TRUE(task_info.IsModeA());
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

TEST_F(UtestCustomTaskInfo, DoLaunchKernel_NullDavinciModel_ReturnsFailed) {
  CustomTaskInfo task_info;
  gert::KernelArgs args{nullptr, 0, gert::Placement::kPlacementHost};
  graphStatus ret = task_info.DoLaunchKernel(nullptr, 0, args, nullptr);
  EXPECT_NE(ret, GRAPH_SUCCESS);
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

TEST_F(UtestCustomTaskInfo, GetTaskArgsRefreshInfos_EmptySlotDescs_ReturnsEmpty) {
  CustomTaskInfo task_info;
  std::vector<TaskArgsRefreshInfo> infos;
  
  Status ret = task_info.GetTaskArgsRefreshInfos(infos);
  EXPECT_EQ(ret, SUCCESS);
  EXPECT_EQ(infos.size(), 0UL);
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

}  // namespace ge