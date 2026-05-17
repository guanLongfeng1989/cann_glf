/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/custom_op_pull_registry.h"

#include <cstring>
#include <mutex>
#include <vector>

namespace {
std::mutex &GetLocalCreatorMutex() {
  static std::mutex mu;
  return mu;
}

std::vector<ge::CustomOpTypeToCreator> &GetLocalCreators() {
  static std::vector<ge::CustomOpTypeToCreator> creators;
  return creators;
}
}  // namespace

namespace ge {
CustomOpLocalCreatorRegister::CustomOpLocalCreatorRegister(const char *op_type, CustomOpCreateFunc creator) {
  if ((op_type == nullptr) || (creator == nullptr)) {
    return;
  }
  const std::lock_guard<std::mutex> lock(GetLocalCreatorMutex());
  GetLocalCreators().push_back({sizeof(CustomOpTypeToCreator), op_type, creator});
}
}  // namespace ge

extern "C" uint32_t GetRegisteredCustomOpCreatorAbiVersion() {
  return ge::kCustomOpCreatorPullAbiVersion;
}

extern "C" size_t GetRegisteredCustomOpCreatorNum() {
  const std::lock_guard<std::mutex> lock(GetLocalCreatorMutex());
  return GetLocalCreators().size();
}

extern "C" int32_t GetRegisteredCustomOpCreators(ge::CustomOpTypeToCreator *creators, size_t creator_num,
                                                  size_t creator_struct_size) {
  const std::lock_guard<std::mutex> lock(GetLocalCreatorMutex());
  const auto &local_creators = GetLocalCreators();
  if ((creator_num < local_creators.size()) || ((creator_num > 0U) && (creators == nullptr)) ||
      (creator_struct_size < sizeof(ge::CustomOpTypeToCreator))) {
    return -1;
  }
  for (size_t i = 0U; i < local_creators.size(); ++i) {
    auto *creator_addr = reinterpret_cast<uint8_t *>(creators) + (i * creator_struct_size);
    std::memcpy(creator_addr, &local_creators[i], sizeof(ge::CustomOpTypeToCreator));
  }
  return 0;
}
