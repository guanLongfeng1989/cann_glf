/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "om2_memory.h"

#include <cstdint>

#include "common/ge_common/debug/ge_log.h"

namespace gert {
namespace {
constexpr uint16_t kOm2ModuleId = 0U;
}  // namespace

aclError Om2Malloc(void **ptr, const size_t size) {
  if (ptr == nullptr) {
    GELOGE(ge::FAILED, "[OM2][Alloc] ptr is nullptr.");
    return ACL_ERROR_INVALID_PARAM;
  }
  *ptr = nullptr;
  if (size == 0U) {
    return ACL_SUCCESS;
  }

  aclrtMallocAttribute attr{};
  attr.attr = ACL_RT_MEM_ATTR_MODULE_ID;
  attr.value.moduleId = kOm2ModuleId;
  aclrtMallocConfig cfg{};
  cfg.attrs = &attr;
  cfg.numAttrs = 1U;

  const auto ret = aclrtMallocWithCfg(ptr, size, ACL_MEM_TYPE_HIGH_BAND_WIDTH, &cfg);
  if (ret != ACL_SUCCESS) {
    *ptr = nullptr;
    GELOGE(ge::FAILED, "[OM2][Alloc] aclrtMallocWithCfg failed, size=%zu, ret=%u", size, ret);
  }
  return ret;
}

aclError Om2Free(void *const ptr) {
  if (ptr == nullptr) {
    return ACL_SUCCESS;
  }
  return aclrtFree(ptr);
}
}  // namespace gert
