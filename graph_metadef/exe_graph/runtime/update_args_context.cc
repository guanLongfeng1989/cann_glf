/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/update_args_context.h"
#include "exe_graph/runtime/kernel_args.h"
#include "framework/runtime/args_handler.h"
#include "common/checker.h"

namespace gert {

const std::vector<KernelArgs>* UpdateArgsContext::GetKernelArgs(Placement placement) const {
  auto additional_start_index = GetAdditionalInputStartIndex();
  GE_ASSERT_TRUE(additional_start_index >= 0);

  auto *handler = GetInputValue<ArgsHandler *>(
      additional_start_index + static_cast<int64_t>(EagerOpExecutionContext::AdditionalInputIndex::kArgsHandler));
  GE_ASSERT_NOTNULL(handler);

  return &handler->GetKernelArgs(placement);
}

const std::vector<uintptr_t>* UpdateArgsContext::GetWorkspaceAddr() const {
  auto additional_output_start = GetAdditionalOutputStartIndex();
  GE_ASSERT_TRUE(additional_output_start >= 0);
  
  auto addr_vec = GetOutputPointer<std::vector<uintptr_t>>(
      static_cast<size_t>(additional_output_start) +
      static_cast<size_t>(AdditionalOutputIndex::kWorkSpaceRawAddr));
  GE_ASSERT_NOTNULL(addr_vec);
  
  return addr_vec;
}
}  // namespace gert