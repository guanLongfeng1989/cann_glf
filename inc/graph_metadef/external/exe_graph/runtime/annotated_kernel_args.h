/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_CXX_INC_EXE_GRAPH_RUNTIME_ANNOTATED_KERNEL_ARGS_H_
#define METADEF_CXX_INC_EXE_GRAPH_RUNTIME_ANNOTATED_KERNEL_ARGS_H_

#include <cstdint>
#include <type_traits>
#include <utility>

#include "graph/ge_error_codes.h"

namespace gert {
class OfflineLaunchTask;

struct InputAddr {
  uint32_t index;
  const void *addr;
};

struct OutputAddr {
  uint32_t index;
  const void *addr;
};

struct WorkspaceAddr {
  uint32_t index;
  const void *addr;
};

class AnnotatedKernelArgs {
 public:
  AnnotatedKernelArgs();

  template <typename Arg, typename... Args,
            typename = typename std::enable_if<
                !std::is_same<typename std::decay<Arg>::type, AnnotatedKernelArgs>::value>::type>
  explicit AnnotatedKernelArgs(Arg &&arg, Args &&...args) : AnnotatedKernelArgs() {
    AppendAll(std::forward<Arg>(arg), std::forward<Args>(args)...);
  }

  AnnotatedKernelArgs(const AnnotatedKernelArgs &other);
  AnnotatedKernelArgs(AnnotatedKernelArgs &&other) noexcept;
  AnnotatedKernelArgs &operator=(const AnnotatedKernelArgs &other);
  AnnotatedKernelArgs &operator=(AnnotatedKernelArgs &&other) noexcept;
  ~AnnotatedKernelArgs();

  ge::graphStatus AppendArg(const InputAddr &addr);
  ge::graphStatus AppendArg(const OutputAddr &addr);
  ge::graphStatus AppendArg(const WorkspaceAddr &addr);
  ge::graphStatus AppendArg(uint64_t value);

  ge::graphStatus GetStatus() const;

 private:
  void AppendAll() {}

  template <typename Arg, typename... Args>
  void AppendAll(Arg &&arg, Args &&...args) {
    if (GetStatus() == ge::GRAPH_SUCCESS) {
      (void)AppendArg(std::forward<Arg>(arg));
    }
    AppendAll(std::forward<Args>(args)...);
  }

  void *impl_;
  friend class OfflineLaunchTask;
};
}  // namespace gert

#endif  // METADEF_CXX_INC_EXE_GRAPH_RUNTIME_ANNOTATED_KERNEL_ARGS_H_
