/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_GRAPH_ENGINE_CUSTOM_OP_PULL_REGISTRY_H
#define CANN_GRAPH_ENGINE_CUSTOM_OP_PULL_REGISTRY_H

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "securec.h"

#ifdef __GNUC__
#define CUSTOM_OP_PULL_REGISTRY_VISIBILITY __attribute__((visibility("default")))
#define CUSTOM_OP_PULL_REGISTRY_HIDDEN __attribute__((visibility("hidden")))
#define CUSTOM_OP_PULL_REGISTRY_USED __attribute__((used))
#else
#define CUSTOM_OP_PULL_REGISTRY_VISIBILITY
#define CUSTOM_OP_PULL_REGISTRY_HIDDEN
#define CUSTOM_OP_PULL_REGISTRY_USED
#endif

namespace ge {
class BaseCustomOp;

constexpr uint32_t kCustomOpCreatorPullAbiVersion = 1U;
using CustomOpCreateFunc = ge::BaseCustomOp *(*)();

struct CustomOpTypeToCreator {
  uint32_t struct_size;
  const char *op_type;
  CustomOpCreateFunc creator;
};

CUSTOM_OP_PULL_REGISTRY_HIDDEN inline std::mutex &GetCustomOpLocalCreatorMutex() {
  static std::mutex mu;
  return mu;
}

CUSTOM_OP_PULL_REGISTRY_HIDDEN inline std::vector<CustomOpTypeToCreator> &GetCustomOpLocalCreators() {
  static std::vector<CustomOpTypeToCreator> creators;
  return creators;
}

class CustomOpLocalCreatorRegister {
 public:
  CustomOpLocalCreatorRegister(const char *op_type, CustomOpCreateFunc creator) {
    if ((op_type == nullptr) || (creator == nullptr)) {
      return;
    }
    const std::lock_guard<std::mutex> lock(GetCustomOpLocalCreatorMutex());
    GetCustomOpLocalCreators().push_back({sizeof(CustomOpTypeToCreator), op_type, creator});
  }
  ~CustomOpLocalCreatorRegister() = default;
};
}  // namespace ge

extern "C" CUSTOM_OP_PULL_REGISTRY_VISIBILITY CUSTOM_OP_PULL_REGISTRY_USED inline uint32_t
GetRegisteredCustomOpCreatorAbiVersion() {
  return ge::kCustomOpCreatorPullAbiVersion;
}

extern "C" CUSTOM_OP_PULL_REGISTRY_VISIBILITY CUSTOM_OP_PULL_REGISTRY_USED inline size_t
GetRegisteredCustomOpCreatorNum() {
  const std::lock_guard<std::mutex> lock(ge::GetCustomOpLocalCreatorMutex());
  return ge::GetCustomOpLocalCreators().size();
}

extern "C" CUSTOM_OP_PULL_REGISTRY_VISIBILITY CUSTOM_OP_PULL_REGISTRY_USED inline int32_t GetRegisteredCustomOpCreators(
    ge::CustomOpTypeToCreator *creators, size_t creator_num, size_t creator_struct_size) {
  const std::lock_guard<std::mutex> lock(ge::GetCustomOpLocalCreatorMutex());
  const auto &local_creators = ge::GetCustomOpLocalCreators();
  if ((creator_num < local_creators.size()) || ((creator_num > 0U) && (creators == nullptr)) ||
      (creator_struct_size < sizeof(ge::CustomOpTypeToCreator))) {
    return -1;
  }
  for (size_t i = 0U; i < local_creators.size(); ++i) {
    auto *creator_addr = reinterpret_cast<uint8_t *>(creators) + (i * creator_struct_size);
    if (memcpy_s(creator_addr, creator_struct_size, &local_creators[i], sizeof(ge::CustomOpTypeToCreator)) != EOK) {
      return -1;
    }
  }
  return 0;
}

#undef CUSTOM_OP_PULL_REGISTRY_VISIBILITY
#undef CUSTOM_OP_PULL_REGISTRY_HIDDEN
#undef CUSTOM_OP_PULL_REGISTRY_USED

#endif  // CANN_GRAPH_ENGINE_CUSTOM_OP_PULL_REGISTRY_H
