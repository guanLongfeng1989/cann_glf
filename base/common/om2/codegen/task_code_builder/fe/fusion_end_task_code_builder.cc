/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fusion_end_task_code_builder.h"
#include "common/om2/codegen/task_code_builder_factory.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/opskernel/ops_kernel_info_types.h"

namespace ge {
std::string FusionEndTaskCodeBuilder::GetFuncName() const {
  return kDispatchFuncName;
}

Status FusionEndTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  return SUCCESS;
}


Status FusionEndTaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto stream = ast_.Var("aclrtStream", "stream");
  items.push_back(ast_.DefineFunction("KernelFusionEndDistribute", {stream}, "aclError", {
      ast_.IgnoreOutput(RtKernelFusionEnd(stream)),
      ast_.Return("ACL_SUCCESS"),
  }));
  // dispatch function
  std::vector<BodyItem> body;
  auto ctx = ast_.Var("const DispatchOpContext &", "ctx");
  body.push_back(ChkStatus(ast_.Call("KernelFusionEndDistribute", {ctx.Attr("stream")})));
  GE_ASSERT_SUCCESS(AppendDispatchFunc(kDispatchFuncName, body, items));
  return SUCCESS;
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_FUSION_END, FusionEndTaskCodeBuilder);
}  // namespace ge
