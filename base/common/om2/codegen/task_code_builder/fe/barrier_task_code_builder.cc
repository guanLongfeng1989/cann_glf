/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "barrier_task_code_builder.h"

#include "common/om2/codegen/task_code_builder/task_code_builder_util.h"
#include "common/om2/codegen/task_code_builder_factory.h"
#include "common/ge_common/debug/ge_log.h"

namespace ge {
Status BarrierTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  GE_ASSERT_NOTNULL(context.runtime);

  const domi::CmoBarrierTaskDef &barrier_task_def = context.task_def.cmo_barrier_task();

  barrier_task_info_.logicIdNum = static_cast<uint8_t>(barrier_task_def.logic_id_num());
  barrier_info_count_ = barrier_task_def.barrier_info_size();
  if (barrier_info_count_ > static_cast<int32_t>(RT_CMO_MAX_BARRIER_NUM)) {
    GELOGE(PARAM_INVALID, "Barrier info size %d exceeds max %d", barrier_info_count_,
           static_cast<int32_t>(RT_CMO_MAX_BARRIER_NUM));
    return PARAM_INVALID;
  }

  for (int32_t index = 0; index < barrier_info_count_; ++index) {
    const domi::CmoBarrierInfoDef &barrier_info_def = barrier_task_def.barrier_info(index);
    barrier_task_info_.cmoInfo[index].cmoType = static_cast<uint16_t>(barrier_info_def.cmo_type());
    barrier_task_info_.cmoInfo[index].logicId = barrier_info_def.logic_id();
  }

  GELOGI("BarrierTaskCodeBuilder: logicIdNum[%u], barrier_info_count[%d], stream_id[%u]", barrier_task_info_.logicIdNum,
         barrier_info_count_, header_.stream_id);

  GE_ASSERT_SUCCESS(AssembleBuildData());
  return SUCCESS;
}

Status BarrierTaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto barrier_info = ast_.Var("const rtBarrierTaskInfo_t &", "barrier_info");
  auto stream = ast_.Var("aclrtStream", "stream");
  auto flag = ast_.Var("uint32_t", "flag");

  auto inputs = ast_.Var("std::array<uintptr_t, 3U>", "inputs");
  items.push_back(ast_.DefineFunction(
      "KernelBarrierTaskDistribute", {barrier_info, stream, flag}, "aclError",
      {ast_.VarDecl(inputs,
                    ast_.InitList({ast_.ReinterpretCast("uintptr_t", barrier_info.Addr()),
                                   ast_.ReinterpretCast("uintptr_t", stream), ast_.StaticCast("uintptr_t", flag)})),
       ChkRt(RtGeneralCtrl(inputs[0].Addr(), ast_.StaticCast("uint32_t", 3), "RT_GNL_CTRL_TYPE_BARRIER_TSK")),
       ast_.Return("ACL_SUCCESS")}));

  // dispatch function
  std::vector<BodyItem> body;
  auto op = ast_.Var("const OpDef *", "op");
  auto ctx = ast_.Var("const DispatchOpContext &", "ctx");
  body.push_back(ast_.VarDecl("rtBarrierTaskInfo_t", "barrier_info", ast_.InitList({})));
  body.push_back(ast_.Assign(ast_.Var("", "barrier_info").Attr("logicIdNum"),
                             op.Arrow("dispatch_info").Attr("barrier").Attr("logic_id_num")));
  body.push_back(
      ast_.For(ast_.VarDecl("uint32_t", "i", ast_.UInt(0)),
               ast_.Var("", "i") < op.Arrow("dispatch_info").Attr("barrier").Attr("logic_id_num"),
               ast_.PostInc(ast_.Var("", "i")),
               {
                   ast_.Assign(ast_.Var("", "barrier_info").Attr("cmoInfo")[ast_.Var("", "i")].Attr("cmoType"),
                               op.Arrow("dispatch_info").Attr("barrier").Attr("cmo_info")[ast_.Var("", "i") * 2]),
                   ast_.Assign(ast_.Var("", "barrier_info").Attr("cmoInfo")[ast_.Var("", "i")].Attr("logicId"),
                               op.Arrow("dispatch_info").Attr("barrier").Attr("cmo_info")[ast_.Var("", "i") * 2 + 1]),
               }));
  body.push_back(
      ChkStatus(ast_.Call("KernelBarrierTaskDistribute",
                          {
                              ast_.Var("", "barrier_info"),
                              ctx.Attr("stream_list")[op.Arrow("dispatch_info").Attr("barrier").Attr("stream_id")],
                              ast_.UInt(0),
                          })));
  GE_ASSERT_SUCCESS(TaskCodeBuilderUtil::RenderDispatchFunc(ast_, kDispatchFuncName, body, items));
  return SUCCESS;
}

Status BarrierTaskCodeBuilder::RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields) {
  // build_data_ 已在 Contribute 中通过 AssembleBuildData 填充
  fields.push_back({"dispatch_type", ast_.StaticCast("OpDispatchType", static_cast<int64_t>(kDispatchType))});
  fields.push_back({"op_name", Arg::StringLiteral(header_.op_name)});
  std::vector<Arg> cmo_info;
  for (const auto &info : build_data_.cmo_info) {
    cmo_info.push_back(static_cast<int64_t>(info.cmo_type));
    cmo_info.push_back(static_cast<int64_t>(info.logic_id));
  }
  fields.push_back(
      {"dispatch_info", ast_.DesignatedInit({{"barrier", ast_.InitList({build_data_.logic_id_num, build_data_.stream_id,
                                                                        ast_.InitList(cmo_info)})}})});
  return SUCCESS;
}

Status BarrierTaskCodeBuilder::AssembleBuildData() {
  build_data_.stream_id = header_.stream_id;
  build_data_.logic_id_num = static_cast<uint32_t>(barrier_task_info_.logicIdNum);
  for (int32_t i = 0; i < barrier_task_info_.logicIdNum && i < 64; i++) {
    build_data_.cmo_info.push_back({barrier_task_info_.cmoInfo[i].cmoType, barrier_task_info_.cmoInfo[i].logicId});
  }
  return SUCCESS;
}

std::string BarrierTaskCodeBuilder::GetFuncName() const {
  return kDispatchFuncName;
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_BARRIER, BarrierTaskCodeBuilder);
}  // namespace ge
