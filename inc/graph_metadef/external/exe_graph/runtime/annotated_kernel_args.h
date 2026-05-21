/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_INC_EXE_GRAPH_RUNTIME_ANNOTATED_KERNEL_ARGS_H_
#define METADEF_INC_EXE_GRAPH_RUNTIME_ANNOTATED_KERNEL_ARGS_H_

#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace gert {
struct InputAddr {
  size_t io_index;
  const void *addr;
};

struct OutputAddr {
  size_t io_index;
  const void *addr;
};

struct WorkspaceAddr {
  size_t io_index;
  const void *addr;
};

enum class ArgSlotType { INPUT, OUTPUT, WORKSPACE };

struct ArgSlotDesc {
  ArgSlotType type;
  size_t io_index;
  size_t byte_offset;
};

struct AnnotatedKernelArgsImpl;

class AnnotatedKernelArgs {
 public:
  template <typename... Args>
  explicit AnnotatedKernelArgs(Args&&... args) : impl_(CreateImpl()) {
    (Append(std::forward<Args>(args)), ...);
  }
  
  ~AnnotatedKernelArgs();
  
  AnnotatedKernelArgs(AnnotatedKernelArgs &&other) noexcept;
  AnnotatedKernelArgs &operator=(AnnotatedKernelArgs &&other) noexcept;
  
  AnnotatedKernelArgs(const AnnotatedKernelArgs &) = delete;
  AnnotatedKernelArgs &operator=(const AnnotatedKernelArgs &) = delete;
  
  const std::vector<ArgSlotDesc> &GetSlotDescs() const;
  const void* GetData() const;
  size_t GetSize() const;
  
 private:
  friend class EagerOpExecutionContext;
  
  static AnnotatedKernelArgsImpl* CreateImpl();
  
  void Append(const InputAddr &a);
  void Append(const OutputAddr &a);
  void Append(const WorkspaceAddr &a);
  
  template <typename T>
  void Append(const T &data) {
    static_assert(!std::is_pointer<T>::value, 
                  "Use InputAddr/OutputAddr/WorkspaceAddr for address slots");
    static_assert(std::is_trivially_copyable<T>::value,
                  "Only trivially copyable types can be appended");
    AppendData(&data, sizeof(T));
  }
  
  void AppendData(const void *data, size_t size);
  
  AnnotatedKernelArgsImpl *impl_ = nullptr;
};
}  // namespace gert
#endif