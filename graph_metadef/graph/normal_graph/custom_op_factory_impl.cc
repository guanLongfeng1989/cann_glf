/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/custom_op_factory_impl.h"

#include "external/graph/custom_op.h"
#include "debug/ge_log.h"
#include "common/util/mem_utils.h"
#include "framework/common/framework_types_internal.h"

namespace ge {
graphStatus CustomOpFactoryImpl::RegisterCustomOpCreator(const AscendString &op_type, const BaseOpCreator &op_creator) {
  const std::lock_guard<std::mutex> lock(mu_);
  return registry_.RegisterCreator(op_type, op_creator);
}

BaseCustomOp *CustomOpFactoryImpl::CreateOrGetCustomOp(const AscendString &op_type) {
  const std::lock_guard<std::mutex> lock(mu_);
  return registry_.CreateOrGetCustomOp(op_type);
}

graphStatus CustomOpFactoryImpl::GetAllRegisteredOps(std::vector<AscendString> &all_registered_ops) {
  const std::lock_guard<std::mutex> lock(mu_);
  return registry_.GetAllRegisteredOps(all_registered_ops);
}

bool CustomOpFactoryImpl::IsExistOp(const AscendString &op_type) {
  const std::lock_guard<std::mutex> lock(mu_);
  return registry_.HasCreator(op_type);
}

BaseCustomOp *CustomOpFactoryImpl::FindCustomOp(const AscendString &op_type) {
  const std::lock_guard<std::mutex> lock(mu_);
  return registry_.FindCustomOp(op_type);
}

bool CustomOpFactoryImpl::HasCustomOp(const AscendString &op_type) {
  const std::lock_guard<std::mutex> lock(mu_);
  return registry_.HasCustomOp(op_type);
}

graphStatus CustomOpFactoryImpl::LoadCustomOpsPartition(const uint8_t *data, size_t len) {
  const std::lock_guard<std::mutex> lock(mu_);
  return registry_.LoadCustomOpsPartition(data, len);
}

CustomOpFactoryImpl::CustomOpFactoryImpl() = default;
}  // namespace ge
