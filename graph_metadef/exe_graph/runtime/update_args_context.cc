/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/update_args_context.h"
#include "exe_graph/runtime/gert_mem_allocator.h"
#include "exe_graph/runtime/gert_mem_block.h"
#include "exe_graph/runtime/kernel_args.h"
#include "framework/runtime/kernel_launcher.h"

namespace gert {

const std::vector<KernelArgs>& UpdateArgsContext::GetKernelArgs(Placement placement) const {
  auto additional_output_start = GetAdditionalOutputStartIndex();
  if (additional_output_start < 0) {
    static const std::vector<KernelArgs> empty_args;
    return empty_args;
  }
  
  auto idx = static_cast<size_t>(additional_output_start);
  if (placement == Placement::kPlacementHost) {
    auto *args_vec = GetOutputPointer<std::vector<KernelArgs>>(
        idx + static_cast<size_t>(AdditionalOutputIndex::kKernelArgsHost));
    if (args_vec == nullptr) {
      static const std::vector<KernelArgs> empty_args;
      return empty_args;
    }
    return *args_vec;
  } else {
    auto *args_vec = GetOutputPointer<std::vector<KernelArgs>>(
        idx + static_cast<size_t>(AdditionalOutputIndex::kKernelArgsDevice));
    if (args_vec == nullptr) {
      static const std::vector<KernelArgs> empty_args;
      return empty_args;
    }
    return *args_vec;
  }
}

std::vector<uintptr_t>& UpdateArgsContext::GetWorkspaceAddr() const {
  auto additional_output_start = GetAdditionalOutputStartIndex();
  if (additional_output_start < 0) {
    static std::vector<uintptr_t> empty_vec;
    return empty_vec;
  }
  
  auto ws_vec = GetOutputPointer<std::vector<GertMemBlock*>>(
      static_cast<size_t>(additional_output_start) +
      static_cast<size_t>(AdditionalOutputIndex::kWorkSpace));
  
  if (ws_vec == nullptr) {
    static std::vector<uintptr_t> empty_vec;
    return empty_vec;
  }
  
  static std::vector<uintptr_t> addr_vec;
  addr_vec.clear();
  for (auto *block : *ws_vec) {
    if (block != nullptr) {
      addr_vec.push_back(reinterpret_cast<uintptr_t>(block->GetAddr()));
    }
  }
  return addr_vec;
}
}  // namespace gert