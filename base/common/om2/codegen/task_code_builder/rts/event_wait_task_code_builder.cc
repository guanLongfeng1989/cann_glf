/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "event_wait_task_code_builder.h"
#include "common/om2/codegen/task_code_builder/task_code_builder_util.h"

#include "common/om2/codegen/task_code_builder_factory.h"

namespace ge {
Status EventWaitTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  GE_ASSERT_NOTNULL(context.runtime);
  event_id_ = context.task_def.event_id();
  GE_ASSERT_TRUE(event_id_ < context.runtime->event_num, "[OM2][Check][Param] event list size:%u, cur:%u!",
                 context.runtime->event_num, event_id_);
  GE_ASSERT_SUCCESS(AssembleBuildData());
  return SUCCESS;
}

Status EventWaitTaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto op_name = ast_.Var("const char_t *const", "op_name");
  auto event = ast_.Var("aclrtEvent", "event");
  auto stream = ast_.Var("aclrtStream", "stream");
  items.push_back(ast_.DefineFunction("KernelEventWaitDistribute", {op_name, event, stream}, "aclError",
                                      {
                                          ChkRt(RtSetTaskTag(op_name)),
                                          ChkRt(AclrtStreamWaitEvent(stream, event)),
                                          ChkRt(RtSetTaskTag(op_name)),
                                          ChkStatus(AclrtResetEvent(event, stream)),
                                          ast_.Return("ACL_SUCCESS"),
                                      }));
  std::vector<BodyItem> body;
  auto op = ast_.Var("const OpDef *", "op");
  auto ctx = ast_.Var("const DispatchOpContext &", "ctx");
  body.push_back(
      ChkStatus(ast_.Call("KernelEventWaitDistribute",
                          {
                              op.Arrow("op_name"),
                              ctx.Attr("event_list")[op.Arrow("dispatch_info").Attr("event").Attr("event_id")],
                              ctx.Attr("stream_list")[op.Arrow("dispatch_info").Attr("event").Attr("stream_id")],
                          })));
  GE_ASSERT_SUCCESS(TaskCodeBuilderUtil::RenderDispatchFunc(ast_, kDispatchFuncName, body, items));
  return SUCCESS;
}

int64_t EventWaitTaskCodeBuilder::ParseOpIndex(const domi::TaskDef &task_def) {
  if (!task_def.has_event_ex()) {
    return kInvalidOpIndex;
  }
  return static_cast<int64_t>(task_def.event_ex().op_index());
}

Status EventWaitTaskCodeBuilder::AssembleBuildData() {
  build_data_.event_id = event_id_;
  build_data_.stream_id = header_.stream_id;
  return SUCCESS;
}

std::string EventWaitTaskCodeBuilder::GetFuncName() const {
  return kDispatchFuncName;
}

Status EventWaitTaskCodeBuilder::RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields) {
  // build_data_ 已在 Contribute 中通过 AssembleBuildData 填充
  fields.push_back({"dispatch_type", ast_.StaticCast("OpDispatchType", static_cast<int64_t>(kDispatchType))});
  fields.push_back({"op_name", Arg::StringLiteral(header_.op_name)});
  fields.push_back({"dispatch_info",
                    ast_.DesignatedInit({{"event", ast_.InitList({build_data_.event_id, build_data_.stream_id})}})});
  return SUCCESS;
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_EVENT_WAIT, EventWaitTaskCodeBuilder);
}  // namespace ge
