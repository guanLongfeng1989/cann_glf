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
#include "common/share_graph.h"
#include "faker/global_data_faker.h"
#include "ge/ge_api.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/load/model_manager/model_manager.h"
#include "graph/load/model_manager/davinci_model.h"
#include "graph/load/model_manager/task_info/task_info.h"
#include "graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "graph/custom_op_factory.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "ge_graph_dsl/op_desc/op_desc_cfg_box.h"
#include "exe_graph/runtime/annotated_kernel_args.h"
#include "exe_graph/runtime/args_update_sinkable_op.h"
#include "utils/taskdef_builder.h"
#include "utils/mock_ops_kernel_builder.h"
#include "init_ge.h"

namespace ge {
namespace {

Status GenerateTaskForCustomOp(const Node &node,
                                RunContext &run_context,
                                std::vector<domi::TaskDef> &tasks) {
  domi::TaskDef task_def = {};
  task_def.set_stream_id(node.GetOpDesc()->GetStreamId());
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_sqe_num(5);

  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  kernel_def->mutable_context()->set_op_index(node.GetOpDesc()->GetId());
  tasks.push_back(task_def);
  return SUCCESS;
}

class TestModeACustomOp : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext* ctx) override {
    auto* input_tensor = ctx->GetInputTensor(0);
    if (input_tensor == nullptr) {
      return GRAPH_FAILED;
    }
    
    gert::AnnotatedKernelArgs args(gert::InputAddr{0, input_tensor->GetAddr()});
    ctx->LaunchKernel(nullptr, 1, args);
    
    return GRAPH_SUCCESS;
  }
};

class TestModeBCustomOp : public ArgsUpdateSinkableOp, public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext* ctx) override {
    return GRAPH_SUCCESS;
  }
  
  graphStatus UpdateHostArgs(gert::UpdateArgsContext* ctx) override {
    auto input_addr = ctx->GetInputTensorAddr(0);
    auto output_addr = ctx->GetOutputTensorAddr(0);
    
    void* host_buf = ctx->GetHostArgsBuffer();
    size_t host_size = ctx->GetHostArgsSize();
    
    if (host_buf != nullptr && host_size >= sizeof(uint64_t) * 2) {
      uint64_t* args = static_cast<uint64_t*>(host_buf);
      args[0] = input_addr;
      args[1] = output_addr;
    }
    
    return GRAPH_SUCCESS;
  }
};

}  // namespace

class CustomTaskInfoModeTest : public testing::Test {
 protected:
  void SetUp() {
    MockForGenerateTask("DNN_VM_CUSTOM_OP_STORE", GenerateTaskForCustomOp);
    ReInitGe();
  }
  
  void TearDown() {
    ReInitGe();
  }
};

TEST_F(CustomTaskInfoModeTest, ModeA_Detection_ViaSlotDescs) {
  CustomTaskInfo task_info;
  
  std::vector<gert::ArgSlotDesc> slot_descs = {
    {gert::ArgSlotType::INPUT, 0, 0},
    {gert::ArgSlotType::OUTPUT, 0, sizeof(void*)}
  };
  
  task_info.SaveSlotDescs(slot_descs);
  
  EXPECT_TRUE(task_info.IsModeA());
  EXPECT_FALSE(task_info.IsModeB());
}

TEST_F(CustomTaskInfoModeTest, ModeB_Detection_ViaArgsUpdateOp) {
  CustomOpFactory::RegisterCustomOpCreator("ModeBTestOp", []()->std::unique_ptr<BaseCustomOp> {
    return std::make_unique<TestModeBCustomOp>();
  });
  
  auto custom_op_ptr = CustomOpFactory::CreateOrGetCustomOp(AscendString("ModeBTestOp"));
  ASSERT_NE(custom_op_ptr, nullptr);
  
  auto* args_update_op = dynamic_cast<ArgsUpdateSinkableOp*>(custom_op_ptr);
  ASSERT_NE(args_update_op, nullptr);
}

TEST_F(CustomTaskInfoModeTest, AnnotatedKernelArgs_ModeA_Construction) {
  void* input_addr = reinterpret_cast<void*>(0x1000ULL);
  void* output_addr = reinterpret_cast<void*>(0x2000ULL);
  int32_t param = 42;
  
  gert::AnnotatedKernelArgs args(gert::InputAddr{0, input_addr},
                                  gert::OutputAddr{0, output_addr},
                                  param);
  
  const auto& slot_descs = args.GetSlotDescs();
  EXPECT_EQ(slot_descs.size(), 2UL);
  
  EXPECT_EQ(slot_descs[0].type, gert::ArgSlotType::INPUT);
  EXPECT_EQ(slot_descs[0].io_index, 0UL);
  EXPECT_EQ(slot_descs[0].byte_offset, 0UL);
  
  EXPECT_EQ(slot_descs[1].type, gert::ArgSlotType::OUTPUT);
  EXPECT_EQ(slot_descs[1].io_index, 0UL);
  EXPECT_EQ(slot_descs[1].byte_offset, sizeof(void*));  // after InputAddr (8 bytes)
}

TEST_F(CustomTaskInfoModeTest, AnnotatedKernelArgs_MultipleInputs_Success) {
  void* input0 = reinterpret_cast<void*>(0x1000ULL);
  void* input1 = reinterpret_cast<void*>(0x2000ULL);
  void* output0 = reinterpret_cast<void*>(0x3000ULL);
  
  gert::AnnotatedKernelArgs args(gert::InputAddr{0, input0},
                                  gert::InputAddr{1, input1},
                                  gert::OutputAddr{0, output0});
  
  const auto& slot_descs = args.GetSlotDescs();
  EXPECT_EQ(slot_descs.size(), 3UL);
  
  EXPECT_EQ(slot_descs[0].type, gert::ArgSlotType::INPUT);
  EXPECT_EQ(slot_descs[0].io_index, 0UL);
  
  EXPECT_EQ(slot_descs[1].type, gert::ArgSlotType::INPUT);
  EXPECT_EQ(slot_descs[1].io_index, 1UL);
  
  EXPECT_EQ(slot_descs[2].type, gert::ArgSlotType::OUTPUT);
  EXPECT_EQ(slot_descs[2].io_index, 0UL);
}

TEST_F(CustomTaskInfoModeTest, CustomOpFactory_RegisterModeA_Success) {
  CustomOpFactory::RegisterCustomOpCreator("ModeATestOp", []()->std::unique_ptr<BaseCustomOp> {
    return std::make_unique<TestModeACustomOp>();
  });
  
  auto custom_op_ptr = CustomOpFactory::CreateOrGetCustomOp(AscendString("ModeATestOp"));
  ASSERT_NE(custom_op_ptr, nullptr);
  
  auto* eager_execute_op = dynamic_cast<EagerExecuteOp*>(custom_op_ptr);
  ASSERT_NE(eager_execute_op, nullptr);
  
  auto* args_update_op = dynamic_cast<ArgsUpdateSinkableOp*>(custom_op_ptr);
  EXPECT_EQ(args_update_op, nullptr);  // Mode A does not implement ArgsUpdateSinkableOp
}

TEST_F(CustomTaskInfoModeTest, CustomOpFactory_RegisterModeB_Success) {
  CustomOpFactory::RegisterCustomOpCreator("ModeBTestOp2", []()->std::unique_ptr<BaseCustomOp> {
    return std::make_unique<TestModeBCustomOp>();
  });
  
  auto custom_op_ptr = CustomOpFactory::CreateOrGetCustomOp(AscendString("ModeBTestOp2"));
  ASSERT_NE(custom_op_ptr, nullptr);
  
  auto* eager_execute_op = dynamic_cast<EagerExecuteOp*>(custom_op_ptr);
  ASSERT_NE(eager_execute_op, nullptr);  // Mode B also implements EagerExecuteOp
  
  auto* args_update_op = dynamic_cast<ArgsUpdateSinkableOp*>(custom_op_ptr);
  ASSERT_NE(args_update_op, nullptr);  // Mode B implements ArgsUpdateSinkableOp
}

TEST_F(CustomTaskInfoModeTest, SlotDescs_Empty_NotModeA) {
  CustomTaskInfo task_info;
  
  EXPECT_FALSE(task_info.IsModeA());
}

TEST_F(CustomTaskInfoModeTest, AnnotatedKernelArgs_WorkspaceAddr_Success) {
  void* input_addr = reinterpret_cast<void*>(0x1000ULL);
  void* workspace_addr = reinterpret_cast<void*>(0x5000ULL);
  
  gert::AnnotatedKernelArgs args(gert::InputAddr{0, input_addr},
                                  gert::WorkspaceAddr{0, workspace_addr});
  
  const auto& slot_descs = args.GetSlotDescs();
  EXPECT_EQ(slot_descs.size(), 2UL);
  
  EXPECT_EQ(slot_descs[0].type, gert::ArgSlotType::INPUT);
  EXPECT_EQ(slot_descs[1].type, gert::ArgSlotType::WORKSPACE);
}

TEST_F(CustomTaskInfoModeTest, TaskDef_Generation_Success) {
  DavinciModel model(0, nullptr);
  domi::ModelTaskDef model_task_def;
  domi::TaskDef* task = model_task_def.add_task();
  task->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  
  domi::KernelDef* kernel_def = task->mutable_kernel();
  domi::KernelContext* ctx = kernel_def->mutable_context();
  
  auto op_desc = std::make_shared<OpDesc>("custom_test", "CustomOp");
  op_desc->SetId(0);
  model.op_list_[op_desc->GetId()] = op_desc;
  ctx->set_op_index(op_desc->GetId());
  
  EXPECT_EQ(ctx->op_index(), 0U);
  EXPECT_EQ(task->type(), static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
}

}  // namespace ge