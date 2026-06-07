/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_CXX_INC_EXE_GRAPH_RUNTIME_CUSTOM_KERNEL_LAUNCH_INFO_H_
#define METADEF_CXX_INC_EXE_GRAPH_RUNTIME_CUSTOM_KERNEL_LAUNCH_INFO_H_

#include <cstdint>
#include <string>
#include <vector>

#include "graph/utils/args_format_desc_utils.h"

namespace gert {
struct CustomKernelLaunchInfo {
  bool launched = false;
  std::string kernel_name;
  std::vector<uint8_t> kernel_bin;
  uint32_t block_dim = 0U;
  std::vector<uint8_t> args;
  std::vector<ge::ArgDesc> arg_descs;
};
}  // namespace gert

#endif  // METADEF_CXX_INC_EXE_GRAPH_RUNTIME_CUSTOM_KERNEL_LAUNCH_INFO_H_
