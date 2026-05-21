/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_EXE_GRAPH_RUNTIME_ANNOTATED_KERNEL_ARGS_IMPL_H_
#define METADEF_EXE_GRAPH_RUNTIME_ANNOTATED_KERNEL_ARGS_IMPL_H_

#include <vector>
#include <cstdint>
#include "external/exe_graph/runtime/annotated_kernel_args.h"

namespace gert {
struct AnnotatedKernelArgsImpl {
  std::vector<uint8_t> buffer;
  std::vector<ArgSlotDesc> slot_descs;
};
}  // namespace gert
#endif