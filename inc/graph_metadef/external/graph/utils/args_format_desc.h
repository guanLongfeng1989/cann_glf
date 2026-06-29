/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_CXX_ARGS_FORMAT_DESC_H
#define METADEF_CXX_ARGS_FORMAT_DESC_H

#include <cstdint>
#include <type_traits>

namespace ge {
enum class AddrType : int32_t {
  INPUT = 0,
  OUTPUT,
  WORKSPACE,
  TILING,
  INPUT_DESC,
  OUTPUT_DESC,
  FFTS_ADDR,
  OVERFLOW_ADDR,
  TILING_FFTS,
  HIDDEN_INPUT,
  TILING_CONTEXT,
  OP_TYPE,
  PLACEHOLDER,
  CUSTOM_VALUE,
  INPUT_INSTANCE,
  OUTPUT_INSTANCE,
  SUPER_KERNEL_SUB_NODE,
  EVENT_ADDR,
  MAX  // the end, add new value before MAX.
};
static_assert(sizeof(AddrType) == sizeof(int32_t), "AddrType ABI size must be 4 bytes");

struct ArgDesc {
  AddrType addr_type;
  int32_t ir_idx;
  bool folded;
  uint8_t reserved[8];
};
static_assert(std::is_standard_layout<ArgDesc>::value, "The class ArgDesc must be a POD");
static_assert(sizeof(ArgDesc) == 20U, "ArgDesc ABI size must be 20 bytes");
static_assert(alignof(ArgDesc) == 4U, "ArgDesc ABI alignment must be 4 bytes");
}  // namespace ge

#endif  // METADEF_CXX_ARGS_FORMAT_DESC_H
