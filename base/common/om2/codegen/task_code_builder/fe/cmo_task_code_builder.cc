/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cmo_task_code_builder.h"

#include "common/om2/codegen/task_code_builder_factory.h"
#include "common/om2/codegen/om2_model_utils.h"
#include "common/ge_common/debug/ge_log.h"

namespace ge {
Status CmoTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  GE_ASSERT_NOTNULL(context.runtime);

  const domi::CmoTaskDef &cmo_task_def = context.task_def.cmo_task();

  cmo_task_info_.cmoType = static_cast<uint16_t>(cmo_task_def.cmo_type());
  cmo_task_info_.logicId = cmo_task_def.logic_id();
  cmo_task_info_.opCode = static_cast<uint16_t>(cmo_task_def.op_code());
  cmo_task_info_.qos = static_cast<uint8_t>(cmo_task_def.qos());
  cmo_task_info_.partId = static_cast<uint8_t>(cmo_task_def.part_id());
  cmo_task_info_.pmg = static_cast<uint8_t>(cmo_task_def.pmg());
  cmo_task_info_.numInner = static_cast<uint16_t>(cmo_task_def.num_inner());
  cmo_task_info_.numOuter = static_cast<uint16_t>(cmo_task_def.num_outer());
  cmo_task_info_.lengthInner = cmo_task_def.length_inner();
  cmo_task_info_.striderOuter = cmo_task_def.strider_outer();
  cmo_task_info_.striderInner = cmo_task_def.strider_inner();

  GE_ASSERT_SUCCESS(Om2ModelUtils::GetRtAddress(context,
                                                static_cast<uintptr_t>(cmo_task_def.source_addr()),
                                                source_addr_, true, 0U));

  GELOGI(
      "CmoTaskCodeBuilder: cmoType[%u], logicId[%u], opCode[%u], qos[%u], partId[%u], pmg[%u], "
      "numInner[%u], numOuter[%u], lengthInner[%u], source_addr[0x%" PRIx64
      "], "
      "striderOuter[%u], striderInner[%u], stream_id[%u]",
      cmo_task_info_.cmoType, cmo_task_info_.logicId, cmo_task_info_.opCode, cmo_task_info_.qos, cmo_task_info_.partId,
      cmo_task_info_.pmg, cmo_task_info_.numInner, cmo_task_info_.numOuter, cmo_task_info_.lengthInner,
      source_addr_.mem_offset, cmo_task_info_.striderOuter, cmo_task_info_.striderInner, header_.stream_id);

  GE_ASSERT_SUCCESS(AssembleBuildData());
  return SUCCESS;
}


Status CmoTaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto cmo_info = ast_.Var("const rtCmoTaskInfo_t &", "cmo_info");
  auto stream = ast_.Var("aclrtStream", "stream");
  auto flag = ast_.Var("uint32_t", "flag");

  auto inputs = ast_.Var("std::array<uintptr_t, 3U>", "inputs");
  items.push_back(ast_.DefineFunction(
      "KernelCmoTaskDistribute", {cmo_info, stream, flag}, "aclError",
      {ast_.VarDecl(inputs,
                    ast_.InitList({ast_.ReinterpretCast("uintptr_t", cmo_info.Addr()),
                                   ast_.ReinterpretCast("uintptr_t", stream), ast_.StaticCast("uintptr_t", flag)})),
       ChkRt(RtGeneralCtrl(inputs[0].Addr(), ast_.StaticCast("uint32_t", 3),
                           "RT_GNL_CTRL_TYPE_CMO_TSK")),
       ast_.Return("ACL_SUCCESS")}));

  // dispatch function
  std::vector<BodyItem> body;
  auto op = ast_.Var("const OpDef *", "op");
  auto ctx = ast_.Var("const DispatchOpContext &", "ctx");
  auto d = op.Arrow("task_data").Attr("cmo");
  body.push_back(ast_.VarDecl("rtCmoTaskInfo_t", "cmo_info", ast_.InitList({})));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("qos"), ast_.StaticCast("uint8_t", d.Attr("qos"))));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("partId"), ast_.StaticCast("uint8_t", d.Attr("part_id"))));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("pmg"), ast_.StaticCast("uint8_t", d.Attr("pmg"))));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("reserved"), ast_.UInt(0U)));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("cmoType"), ast_.StaticCast("uint16_t", d.Attr("cmo_type"))));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("opCode"), ast_.StaticCast("uint16_t", d.Attr("op_code"))));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("numInner"), ast_.StaticCast("uint16_t", d.Attr("num_inner"))));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("numOuter"), ast_.StaticCast("uint16_t", d.Attr("num_outer"))));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("logicId"), d.Attr("logic_id")));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("lengthInner"), d.Attr("length_inner")));
  // 从 op->args[0] 读取 source_addr，使用 ResolveOpAddr 运行时解析
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("sourceAddr"),
      ast_.ReinterpretCast("uint64_t",
          ast_.Call("ResolveOpAddr", {
              op.Arrow("args")[ast_.UInt(0)].Attr("mem_src"),
              op.Arrow("args")[ast_.UInt(0)].Attr("offset"),
              ctx.Attr("total_dev_mem_ptr"),
              ctx.Attr("session_scope_mem_ptr"),
              ctx.Attr("constants")}))));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("striderOuter"), d.Attr("strider_outer")));
  body.push_back(ast_.Assign(ast_.Var("", "cmo_info").Attr("striderInner"), d.Attr("strider_inner")));
  body.push_back(ChkStatus(ast_.Call("KernelCmoTaskDistribute", {
      ast_.Var("", "cmo_info"),
      ctx.Attr("stream_list")[d.Attr("stream_id")],
      ast_.UInt(0),
  })));
  GE_ASSERT_SUCCESS(TaskCodeBuilderUtil::RenderDispatchFunc(ast_, kDispatchFuncName, body, items));
  return SUCCESS;
}

Status CmoTaskCodeBuilder::AssembleBuildData() {
  build_data_ = CmoBuildData{};
  build_data_.ordered_args.push_back(TaskCodeBuilderUtil::ConvertAddrDesc(source_addr_));
  build_data_.qos = cmo_task_info_.qos;
  build_data_.part_id = cmo_task_info_.partId;
  build_data_.pmg = cmo_task_info_.pmg;
  build_data_.cmo_type = static_cast<uint32_t>(cmo_task_info_.cmoType);
  build_data_.op_code = static_cast<uint32_t>(cmo_task_info_.opCode);
  build_data_.num_inner = static_cast<uint32_t>(cmo_task_info_.numInner);
  build_data_.num_outer = static_cast<uint32_t>(cmo_task_info_.numOuter);
  build_data_.logic_id = cmo_task_info_.logicId;
  build_data_.length_inner = cmo_task_info_.lengthInner;
  build_data_.strider_outer = cmo_task_info_.striderOuter;
  build_data_.strider_inner = cmo_task_info_.striderInner;
  build_data_.stream_id = header_.stream_id;
  return SUCCESS;
}

Status CmoTaskCodeBuilder::RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields) {
  // build_data_ 已在 Contribute 中通过 AssembleBuildData 填充
  fields.push_back({"dispatch_type", ast_.StaticCast("OpDispatchType", static_cast<int64_t>(kDispatchType))});
  fields.push_back({"op_name", Arg::StringLiteral(header_.op_name)});
  fields.push_back({"argsInfo", TaskCodeBuilderUtil::RenderOpArgDesc(ast_, build_data_.ordered_args)});
  fields.push_back({"task_data", ast_.DesignatedInit(
      {{"cmo", ast_.InitList({build_data_.qos, build_data_.part_id, build_data_.pmg, build_data_.cmo_type, build_data_.op_code,
                               build_data_.num_inner, build_data_.num_outer, build_data_.logic_id, build_data_.length_inner,
                               static_cast<int64_t>(build_data_.source_addr),
                               build_data_.strider_outer, build_data_.strider_inner, build_data_.stream_id})}})});
  return SUCCESS;
}

std::string CmoTaskCodeBuilder::GetFuncName() const {
  return kDispatchFuncName;
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_CMO, CmoTaskCodeBuilder);
}  // namespace ge
