/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "label_goto_ex_op.h"

#include "op_factory.h"
#include "graph/debug/ge_attr_define.h"
#include "common/util/log.h"
#include "../../../inc/framework/common/runtime_model_ge.h"
#include "common/constant/constant.h"
#include "common/util.h"

using namespace ge;
namespace cce {
namespace runtime {
LabelGotoExOp::LabelGotoExOp(const Node &node, RunContext &runContext) : Op(node, runContext), label_index_(0) {}

Status LabelGotoExOp::Init() {
  RTS_LOGI("LabelGotoExOp Init, node: %s.", name_.c_str());
  input_num_ = 0;
  output_num_ = 0;

  Status ret = Op::Init();
  if (ret != SUCCESS) {
    RTS_LOGE("Op::Init failed, node: %s, retCode=%#x.", name_.c_str(), ret);
    return ret;
  }

  uint32_t label_index = 0U;
  if (!AttrUtils::GetInt(op_desc_, ATTR_NAME_LABEL_SWITCH_INDEX, label_index)) {
    RTS_REPORT_CALL_ERROR("LabelGotoExOp: %s attr [%s] not exist.", name_.c_str(),
                          ATTR_NAME_LABEL_SWITCH_INDEX.c_str());
    return FAILED;
  }

  label_index_ = label_index;
  return SUCCESS;
}

Status LabelGotoExOp::Run(vector<TaskDef> &tasks) {
  char_t version[SOC_VERSION_LEN] = {0};
  const rtError_t ret = GetSocVersion(version, SOC_VERSION_LEN);
  if (ret != SUCCESS) {
    RTS_LOGE("GetSocVersion failed.");
    return FAILED;
  }
  RTS_LOGI("Get soc version is %s.", version);
  OpDescPtr opDesc = node_.GetOpDesc();
  if (opDesc != nullptr) {
    if ((strncmp(version, "Ascend910A", strlen("Ascend910A")) != 0) &&
        (strncmp(version, "Ascend310P1", strlen("Ascend310P1")) != 0) &&
        (strncmp(version, "Ascend310P3", strlen("Ascend310P3")) != 0)) {
      (void)AttrUtils::SetInt(opDesc, ATTR_NAME_RTS_OP_IMPL_TYPE, RT_OP_IMPL_TSCPU);
    } else {
      (void)AttrUtils::SetInt(opDesc, ATTR_NAME_RTS_OP_IMPL_TYPE, RT_OP_IMPL_STARS);
    }
  }

  const uint32_t streamId = op_desc_->GetStreamId();
  TaskDef taskDef = {};
  taskDef.set_type(ACL_RT_MODEL_TASK_STREAM_LABEL_GOTO);
  taskDef.set_stream_id(streamId);
  domi::LabelGotoExDef *labelGotoDef = taskDef.mutable_label_goto_ex();
  labelGotoDef->set_op_index(static_cast<uint32_t>(op_desc_->GetId()));
  labelGotoDef->set_label_id(label_index_);
  tasks.push_back(taskDef);
  RTS_LOGI("end LabelGotoExOp streamId:%u, labelIndex:%u.", streamId, label_index_);

  return SUCCESS;
}

}  // namespace runtime
}  // namespace cce
