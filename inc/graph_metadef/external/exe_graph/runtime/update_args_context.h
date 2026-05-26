/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_ARGS_CONTEXT_H_
#define METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_ARGS_CONTEXT_H_

#include <deque>
#include "exe_graph/runtime/eager_op_execution_context.h"
#include "exe_graph/runtime/kernel_args.h"

namespace gert {
class UpdateArgsContext : public EagerOpExecutionContext {
 public:
  /**
   * 获取指定内存位置的 kernel args buffer
   * @param placement kPlacementHost 获取 host buffer，kPlacementDevice 获取 device buffer
   * @return KernelArgs deque 的指针，失败返回 nullptr
   */
  const std::deque<KernelArgs>* GetKernelArgs(Placement placement) const;

  /**
   * 获取所有 workspace 地址
   * @return workspace 地址 deque 的指针，失败返回 nullptr
   */
  const std::deque<uintptr_t>* GetWorkspaceAddr() const;
};

static_assert(std::is_standard_layout<UpdateArgsContext>::value,
              "UpdateArgsContext must be standard layout");
static_assert(sizeof(UpdateArgsContext) == sizeof(EagerOpExecutionContext),
              "POD constraint violated: UpdateArgsContext must not add member variables");
}  // namespace gert

#endif  // METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_ARGS_CONTEXT_H_
