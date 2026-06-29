/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/offline_launch_task.h"
#include "annotated_kernel_args_impl.h"

#include <new>
#include <string>
#include <utility>
#include <vector>

#include "common/checker.h"

namespace gert {
namespace internal {
struct OfflineLaunchTaskImpl {
  ge::graphStatus status = ge::GRAPH_FAILED;
  std::string kernel_name;
  std::vector<uint8_t> kernel_bin;
  std::vector<uint8_t> args_data;
  std::vector<ge::ArgDesc> arg_descs;
  uint32_t block_dim = 0U;
  uint32_t stream_id = 0U;
  bool has_stream_id = false;
};
}  // namespace internal

namespace {
bool IsKernelNameValid(const char *kernel_name) {
  return (kernel_name != nullptr) && (kernel_name[0] != '\0');
}
}  // namespace

OfflineLaunchTask::Builder::Builder() {
  task_.SetStatus(ge::GRAPH_SUCCESS);
}

OfflineLaunchTask::OfflineLaunchTask() : impl_(new (std::nothrow) internal::OfflineLaunchTaskImpl()) {}

OfflineLaunchTask::OfflineLaunchTask(const OfflineLaunchTask &other)
    : impl_(new (std::nothrow) internal::OfflineLaunchTaskImpl()) {
  if ((impl_ != nullptr) && (other.impl_ != nullptr)) {
    *impl_ = *other.impl_;
  } else if (impl_ != nullptr) {
    impl_->status = ge::GRAPH_FAILED;
  }
}

OfflineLaunchTask::OfflineLaunchTask(OfflineLaunchTask &&other) noexcept : impl_(other.impl_) {
  other.impl_ = nullptr;
}

OfflineLaunchTask &OfflineLaunchTask::operator=(const OfflineLaunchTask &other) {
  if (this == &other) {
    return *this;
  }
  if (impl_ == nullptr) {
    impl_ = new (std::nothrow) internal::OfflineLaunchTaskImpl();
  }
  if ((impl_ != nullptr) && (other.impl_ != nullptr)) {
    *impl_ = *other.impl_;
  } else if (impl_ != nullptr) {
    impl_->status = ge::GRAPH_FAILED;
  }
  return *this;
}

OfflineLaunchTask &OfflineLaunchTask::operator=(OfflineLaunchTask &&other) noexcept {
  if (this != &other) {
    delete impl_;
    impl_ = other.impl_;
    other.impl_ = nullptr;
  }
  return *this;
}

OfflineLaunchTask::~OfflineLaunchTask() {
  delete impl_;
  impl_ = nullptr;
}

OfflineLaunchTask::Builder &OfflineLaunchTask::Builder::SetKernel(const char *kernel_name,
                                                                   const void *bin_data,
                                                                   const size_t bin_size) {
  if (task_.impl_ == nullptr) {
    return *this;
  }
  if (!IsKernelNameValid(kernel_name) || (bin_data == nullptr) || (bin_size == 0U)) {
    task_.SetStatus(ge::GRAPH_FAILED);
    return *this;
  }
  const auto *data = static_cast<const uint8_t *>(bin_data);
  task_.impl_->kernel_name = kernel_name;
  task_.impl_->kernel_bin.assign(data, data + bin_size);
  return *this;
}

OfflineLaunchTask::Builder &OfflineLaunchTask::Builder::SetBlockDim(const uint32_t block_dim) {
  if (task_.impl_ == nullptr) {
    return *this;
  }
  if (block_dim == 0U) {
    task_.SetStatus(ge::GRAPH_FAILED);
    return *this;
  }
  task_.impl_->block_dim = block_dim;
  return *this;
}

OfflineLaunchTask::Builder &OfflineLaunchTask::Builder::SetStreamId(const uint32_t stream_id) {
  if (task_.impl_ == nullptr) {
    return *this;
  }
  task_.impl_->stream_id = stream_id;
  task_.impl_->has_stream_id = true;
  return *this;
}

OfflineLaunchTask::Builder &OfflineLaunchTask::Builder::SetArgs(AnnotatedKernelArgs &&args) {
  (void)task_.SetArgs(std::move(args));
  return *this;
}

OfflineLaunchTask OfflineLaunchTask::Builder::Build() {
  if ((task_.impl_ == nullptr) || (task_.impl_->status != ge::GRAPH_SUCCESS) || task_.impl_->kernel_name.empty() ||
      task_.impl_->kernel_bin.empty() || (task_.impl_->block_dim == 0U) || task_.impl_->args_data.empty()) {
    task_.SetStatus(ge::GRAPH_FAILED);
    return std::move(task_);
  }
  task_.SetStatus(ge::GRAPH_SUCCESS);
  return std::move(task_);
}

OfflineLaunchTask::Builder OfflineLaunchTask::CreateBuilder() {
  return Builder();
}

ge::graphStatus OfflineLaunchTask::SetArgs(AnnotatedKernelArgs &&args) {
  GE_ASSERT_NOTNULL(impl_);
  std::vector<uint8_t> args_data;
  std::vector<ge::ArgDesc> arg_descs;
  const auto ret = internal::ExtractArgsData(
      static_cast<const internal::AnnotatedKernelArgsImpl *>(args.impl_), args_data, arg_descs);
  if (ret != ge::GRAPH_SUCCESS) {
    SetStatus(ret);
    return ret;
  }
  impl_->args_data = std::move(args_data);
  impl_->arg_descs = std::move(arg_descs);
  return ge::GRAPH_SUCCESS;
}

void OfflineLaunchTask::SetDefaultStreamId(const uint32_t stream_id) {
  if ((impl_ != nullptr) && !impl_->has_stream_id) {
    impl_->stream_id = stream_id;
    impl_->has_stream_id = true;
  }
}

void OfflineLaunchTask::SetStatus(const ge::graphStatus status) {
  if (impl_ != nullptr) {
    impl_->status = status;
  }
}

const char *OfflineLaunchTask::GetKernelName() const {
  if ((impl_ == nullptr) || impl_->kernel_name.empty()) {
    return "";
  }
  return impl_->kernel_name.c_str();
}

const uint8_t *OfflineLaunchTask::GetKernelBinData() const {
  if ((impl_ == nullptr) || impl_->kernel_bin.empty()) {
    return nullptr;
  }
  return impl_->kernel_bin.data();
}

size_t OfflineLaunchTask::GetKernelBinSize() const {
  if (impl_ == nullptr) {
    return 0U;
  }
  return impl_->kernel_bin.size();
}

const uint8_t *OfflineLaunchTask::GetArgsData() const {
  if ((impl_ == nullptr) || impl_->args_data.empty()) {
    return nullptr;
  }
  return impl_->args_data.data();
}

size_t OfflineLaunchTask::GetArgsSize() const {
  if (impl_ == nullptr) {
    return 0U;
  }
  return impl_->args_data.size();
}

const ge::ArgDesc *OfflineLaunchTask::GetArgDescs() const {
  if ((impl_ == nullptr) || impl_->arg_descs.empty()) {
    return nullptr;
  }
  return impl_->arg_descs.data();
}

size_t OfflineLaunchTask::GetArgDescCount() const {
  if (impl_ == nullptr) {
    return 0U;
  }
  return impl_->arg_descs.size();
}

uint32_t OfflineLaunchTask::GetBlockDim() const {
  if (impl_ == nullptr) {
    return 0U;
  }
  return impl_->block_dim;
}

uint32_t OfflineLaunchTask::GetStreamId() const {
  if (impl_ == nullptr) {
    return 0U;
  }
  return impl_->stream_id;
}

ge::graphStatus OfflineLaunchTask::GetStatus() const {
  if (impl_ == nullptr) {
    return ge::GRAPH_FAILED;
  }
  return impl_->status;
}

bool OfflineLaunchTask::HasStreamId() const {
  return (impl_ != nullptr) && impl_->has_stream_id;
}
}  // namespace gert
