/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_CXX_INC_EXE_GRAPH_RUNTIME_OFFLINE_LAUNCH_TASK_H_
#define METADEF_CXX_INC_EXE_GRAPH_RUNTIME_OFFLINE_LAUNCH_TASK_H_

#include <cstddef>
#include <cstdint>

#include "exe_graph/runtime/annotated_kernel_args.h"
#include "graph/ge_error_codes.h"
#include "graph/utils/args_format_desc.h"

namespace gert {
class OfflineLaunchContext;
namespace internal {
struct OfflineLaunchTaskImpl;
}  // namespace internal

class OfflineLaunchTask {
 public:
  class Builder;

  OfflineLaunchTask();
  OfflineLaunchTask(const OfflineLaunchTask &other);
  OfflineLaunchTask(OfflineLaunchTask &&other) noexcept;
  OfflineLaunchTask &operator=(const OfflineLaunchTask &other);
  OfflineLaunchTask &operator=(OfflineLaunchTask &&other) noexcept;
  ~OfflineLaunchTask();

  static Builder CreateBuilder();

  // Returned pointers are valid only while this OfflineLaunchTask object is alive and unmodified.
  const char *GetKernelName() const;
  const uint8_t *GetKernelBinData() const;
  size_t GetKernelBinSize() const;
  const uint8_t *GetArgsData() const;
  size_t GetArgsSize() const;
  const ge::ArgDesc *GetArgDescs() const;
  size_t GetArgDescCount() const;
  uint32_t GetBlockDim() const;
  uint32_t GetStreamId() const;
  ge::graphStatus GetStatus() const;
  bool HasStreamId() const;

 private:
  ge::graphStatus SetArgs(AnnotatedKernelArgs &&args);
  void SetDefaultStreamId(uint32_t stream_id);
  void SetStatus(ge::graphStatus status);

  internal::OfflineLaunchTaskImpl *impl_;

  friend class OfflineLaunchContext;
};

class OfflineLaunchTask::Builder {
 public:
  Builder();
  Builder &SetKernel(const char *kernel_name, const void *bin_data, size_t bin_size);
  Builder &SetBlockDim(uint32_t block_dim);
  Builder &SetStreamId(uint32_t stream_id);
  Builder &SetArgs(AnnotatedKernelArgs &&args);
  OfflineLaunchTask Build();

 private:
  OfflineLaunchTask task_;
};

static_assert(sizeof(OfflineLaunchTask) == sizeof(void *),
              "OfflineLaunchTask external ABI must stay opaque");
}  // namespace gert

#endif  // METADEF_CXX_INC_EXE_GRAPH_RUNTIME_OFFLINE_LAUNCH_TASK_H_
