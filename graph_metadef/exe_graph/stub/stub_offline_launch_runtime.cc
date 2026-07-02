/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/eager_op_execution_context.h"
#include "exe_graph/runtime/offline_launch_context.h"
#include "exe_graph/runtime/offline_launch_task.h"

#include <limits>
#include <new>
#include <securec.h>
#include <string>
#include <utility>
#include <vector>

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
constexpr size_t kKernelArgSlotSize = sizeof(uint64_t);
constexpr int32_t kCustomValueWidthBit64 = -1;

struct StubAnnotatedKernelArgsImpl {
  std::vector<uint8_t> args;
  std::vector<ge::ArgDesc> arg_descs;
  ge::graphStatus status = ge::GRAPH_SUCCESS;
};

void AppendSlot(const uint64_t value, StubAnnotatedKernelArgsImpl &impl) {
  const auto old_size = impl.args.size();
  impl.args.resize(old_size + kKernelArgSlotSize);
  if (memcpy_s(impl.args.data() + old_size, kKernelArgSlotSize, &value, sizeof(value)) != EOK) {
    impl.status = ge::GRAPH_FAILED;
  }
}

bool IsValidIrIndex(const uint32_t index) {
  return index <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
}

ge::graphStatus AppendAddrArg(const ge::AddrType addr_type, const uint32_t index, const void *const addr,
                              StubAnnotatedKernelArgsImpl &impl) {
  if (!IsValidIrIndex(index)) {
    impl.status = ge::GRAPH_FAILED;
    return impl.status;
  }
  impl.arg_descs.push_back({addr_type, static_cast<int32_t>(index), false, {0}});
  AppendSlot(reinterpret_cast<uint64_t>(addr), impl);
  return impl.status;
}

}  // namespace

AnnotatedKernelArgs::AnnotatedKernelArgs(const AnnotatedKernelArgs &other)
    : impl_(new (std::nothrow) StubAnnotatedKernelArgsImpl()) {
  const auto *other_impl = static_cast<const StubAnnotatedKernelArgsImpl *>(other.impl_);
  auto *impl = static_cast<StubAnnotatedKernelArgsImpl *>(impl_);
  if ((impl != nullptr) && (other_impl != nullptr)) {
    *impl = *other_impl;
  } else if (impl != nullptr) {
    impl->status = ge::GRAPH_FAILED;
  }
}

AnnotatedKernelArgs::AnnotatedKernelArgs() : impl_(new (std::nothrow) StubAnnotatedKernelArgsImpl()) {}

AnnotatedKernelArgs::AnnotatedKernelArgs(AnnotatedKernelArgs &&other) noexcept : impl_(other.impl_) {
  other.impl_ = nullptr;
}

AnnotatedKernelArgs &AnnotatedKernelArgs::operator=(const AnnotatedKernelArgs &other) {
  if (this == &other) {
    return *this;
  }
  if (impl_ == nullptr) {
    impl_ = new (std::nothrow) StubAnnotatedKernelArgsImpl();
  }
  const auto *other_impl = static_cast<const StubAnnotatedKernelArgsImpl *>(other.impl_);
  auto *impl = static_cast<StubAnnotatedKernelArgsImpl *>(impl_);
  if ((impl != nullptr) && (other_impl != nullptr)) {
    *impl = *other_impl;
  } else if (impl != nullptr) {
    impl->status = ge::GRAPH_FAILED;
  }
  return *this;
}

AnnotatedKernelArgs &AnnotatedKernelArgs::operator=(AnnotatedKernelArgs &&other) noexcept {
  if (this != &other) {
    delete static_cast<StubAnnotatedKernelArgsImpl *>(impl_);
    impl_ = other.impl_;
    other.impl_ = nullptr;
  }
  return *this;
}

AnnotatedKernelArgs::~AnnotatedKernelArgs() {
  delete static_cast<StubAnnotatedKernelArgsImpl *>(impl_);
  impl_ = nullptr;
}

ge::graphStatus AnnotatedKernelArgs::AppendArg(const InputAddr &addr) {
  auto *impl = static_cast<StubAnnotatedKernelArgsImpl *>(impl_);
  if (impl == nullptr) {
    return ge::GRAPH_FAILED;
  }
  return AppendAddrArg(ge::AddrType::INPUT, addr.index, addr.addr, *impl);
}

ge::graphStatus AnnotatedKernelArgs::AppendArg(const OutputAddr &addr) {
  auto *impl = static_cast<StubAnnotatedKernelArgsImpl *>(impl_);
  if (impl == nullptr) {
    return ge::GRAPH_FAILED;
  }
  return AppendAddrArg(ge::AddrType::OUTPUT, addr.index, addr.addr, *impl);
}

ge::graphStatus AnnotatedKernelArgs::AppendArg(const WorkspaceAddr &addr) {
  auto *impl = static_cast<StubAnnotatedKernelArgsImpl *>(impl_);
  if (impl == nullptr) {
    return ge::GRAPH_FAILED;
  }
  return AppendAddrArg(ge::AddrType::WORKSPACE, addr.index, addr.addr, *impl);
}

ge::graphStatus AnnotatedKernelArgs::AppendArg(const uint64_t value) {
  auto *impl = static_cast<StubAnnotatedKernelArgsImpl *>(impl_);
  if (impl == nullptr) {
    return ge::GRAPH_FAILED;
  }
  ge::ArgDesc arg = {ge::AddrType::CUSTOM_VALUE, kCustomValueWidthBit64, false, {0}};
  if (memcpy_s(arg.reserved, sizeof(arg.reserved), &value, sizeof(value)) != EOK) {
    impl->status = ge::GRAPH_FAILED;
    return impl->status;
  }
  impl->arg_descs.emplace_back(arg);
  AppendSlot(value, *impl);
  return impl->status;
}

ge::graphStatus AnnotatedKernelArgs::GetStatus() const {
  const auto *impl = static_cast<const StubAnnotatedKernelArgsImpl *>(impl_);
  if (impl == nullptr) {
    return ge::GRAPH_FAILED;
  }
  return impl->status;
}

rtStream EagerOpExecutionContext::GetStream() const {
  return nullptr;
}

Tensor *EagerOpExecutionContext::MallocOutputTensor(const size_t index, const StorageShape &shape,
                                                    const StorageFormat &format, const ge::DataType dtype) {
  (void)index;
  (void)shape;
  (void)format;
  (void)dtype;
  return nullptr;
}

Tensor *EagerOpExecutionContext::MakeOutputRefInput(const size_t output_index, const size_t input_index) const {
  (void)output_index;
  (void)input_index;
  return nullptr;
}

void *EagerOpExecutionContext::MallocWorkSpace(const size_t size) {
  (void)size;
  return nullptr;
}

const KernelArgs *EagerOpExecutionContext::MallocReadOnlyDevArgs(void *const host_args, const size_t args_size) const {
  (void)host_args;
  (void)args_size;
  return nullptr;
}

WorkspaceAddr OfflineLaunchContext::MallocWorkSpace(const size_t size) {
  (void)size;
  return WorkspaceAddr{0U, nullptr};
}

uint32_t OfflineLaunchContext::GetStreamId() const {
  return 0U;
}

uint32_t OfflineLaunchContext::RequestAttachedStream(const AttachStreamSyncMode sync_mode) {
  (void)sync_mode;
  return 0U;
}

size_t OfflineLaunchContext::GetAttachedStreamNum() const {
  return 0U;
}

uint32_t OfflineLaunchContext::GetAttachedStream(const size_t index) const {
  (void)index;
  return 0U;
}

ge::graphStatus OfflineLaunchContext::AddLaunch(OfflineLaunchTask &&task) {
  if (task.GetStatus() != ge::GRAPH_SUCCESS) {
    return task.GetStatus();
  }
  task.SetDefaultStreamId(GetStreamId());
  const auto additional_output_start = GetAdditionalOutputStartIndex();
  if (additional_output_start < 0) {
    return ge::GRAPH_SUCCESS;
  }
  const int64_t tasks_index = additional_output_start + static_cast<int64_t>(AdditionalOutputIndex::kLaunchTasks);
  auto *tasks = GetOutputPointer<std::vector<OfflineLaunchTask>>(tasks_index);
  if (tasks != nullptr) {
    (void)tasks->emplace_back(std::move(task));
  }
  return ge::GRAPH_SUCCESS;
}

OfflineLaunchTask::Builder OfflineLaunchTask::CreateBuilder() {
  return Builder();
}

ge::graphStatus OfflineLaunchTask::SetArgs(AnnotatedKernelArgs &&args) {
  if (impl_ == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto *impl = static_cast<const StubAnnotatedKernelArgsImpl *>(args.impl_);
  if ((impl == nullptr) || (impl->status != ge::GRAPH_SUCCESS) || impl->args.empty()) {
    SetStatus(ge::GRAPH_FAILED);
    return impl_->status;
  }
  impl_->args_data = impl->args;
  impl_->arg_descs = impl->arg_descs;
  return ge::GRAPH_SUCCESS;
}

void OfflineLaunchTask::SetDefaultStreamId(const uint32_t stream_id) {
  if ((impl_ != nullptr) && !impl_->has_stream_id) {
    impl_->stream_id = stream_id;
    impl_->has_stream_id = true;
  }
}

OfflineLaunchTask::Builder::Builder() {
  task_.SetStatus(ge::GRAPH_SUCCESS);
}

void OfflineLaunchTask::SetStatus(const ge::graphStatus status) {
  if (impl_ != nullptr) {
    impl_->status = status;
  }
}

OfflineLaunchTask::OfflineLaunchTask() : impl_(new (std::nothrow) internal::OfflineLaunchTaskImpl()) {}

OfflineLaunchTask::OfflineLaunchTask(OfflineLaunchTask &&other) noexcept : impl_(other.impl_) {
  other.impl_ = nullptr;
}

OfflineLaunchTask::OfflineLaunchTask(const OfflineLaunchTask &other)
    : impl_(new (std::nothrow) internal::OfflineLaunchTaskImpl()) {
  if ((impl_ != nullptr) && (other.impl_ != nullptr)) {
    *impl_ = *other.impl_;
  } else if (impl_ != nullptr) {
    impl_->status = ge::GRAPH_FAILED;
  }
}

OfflineLaunchTask &OfflineLaunchTask::operator=(OfflineLaunchTask &&other) noexcept {
  if (this != &other) {
    delete impl_;
    impl_ = other.impl_;
    other.impl_ = nullptr;
  }
  return *this;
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

OfflineLaunchTask::~OfflineLaunchTask() {
  delete impl_;
  impl_ = nullptr;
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

OfflineLaunchTask::Builder &OfflineLaunchTask::Builder::SetKernel(const char *const kernel_name,
                                                                  const void *const bin_data, const size_t bin_size) {
  if (task_.impl_ == nullptr) {
    return *this;
  }
  if ((kernel_name == nullptr) || (kernel_name[0] == '\0') || (bin_data == nullptr) || (bin_size == 0U)) {
    task_.SetStatus(ge::GRAPH_FAILED);
    return *this;
  }
  const auto *data = static_cast<const uint8_t *>(bin_data);
  task_.impl_->kernel_name = kernel_name;
  task_.impl_->kernel_bin.assign(data, data + bin_size);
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

OfflineLaunchTask OfflineLaunchTask::Builder::Build() {
  if ((task_.impl_ == nullptr) || (task_.impl_->status != ge::GRAPH_SUCCESS) || task_.impl_->kernel_bin.empty() ||
      task_.impl_->kernel_name.empty() || (task_.impl_->block_dim == 0U) || task_.impl_->args_data.empty()) {
    task_.SetStatus(ge::GRAPH_FAILED);
    return std::move(task_);
  }
  task_.SetStatus(ge::GRAPH_SUCCESS);
  return std::move(task_);
}

OfflineLaunchTask::Builder &OfflineLaunchTask::Builder::SetArgs(AnnotatedKernelArgs &&args) {
  (void)task_.SetArgs(std::move(args));
  return *this;
}

const uint8_t *OfflineLaunchTask::GetKernelBinData() const {
  if ((impl_ == nullptr) || impl_->kernel_bin.empty()) {
    return nullptr;
  }
  return impl_->kernel_bin.data();
}

const char *OfflineLaunchTask::GetKernelName() const {
  if ((impl_ == nullptr) || impl_->kernel_name.empty()) {
    return "";
  }
  return impl_->kernel_name.c_str();
}

size_t OfflineLaunchTask::GetKernelBinSize() const {
  if (impl_ == nullptr) {
    return 0U;
  }
  return impl_->kernel_bin.size();
}

size_t OfflineLaunchTask::GetArgsSize() const {
  if (impl_ == nullptr) {
    return 0U;
  }
  return impl_->args_data.size();
}

const uint8_t *OfflineLaunchTask::GetArgsData() const {
  if ((impl_ == nullptr) || impl_->args_data.empty()) {
    return nullptr;
  }
  return impl_->args_data.data();
}

size_t OfflineLaunchTask::GetArgDescCount() const {
  if (impl_ == nullptr) {
    return 0U;
  }
  return impl_->arg_descs.size();
}

const ge::ArgDesc *OfflineLaunchTask::GetArgDescs() const {
  if ((impl_ == nullptr) || impl_->arg_descs.empty()) {
    return nullptr;
  }
  return impl_->arg_descs.data();
}

uint32_t OfflineLaunchTask::GetBlockDim() const {
  if (impl_ == nullptr) {
    return 0U;
  }
  return impl_->block_dim;
}

bool OfflineLaunchTask::HasStreamId() const {
  return (impl_ != nullptr) && impl_->has_stream_id;
}

ge::graphStatus OfflineLaunchTask::GetStatus() const {
  if (impl_ == nullptr) {
    return ge::GRAPH_FAILED;
  }
  return impl_->status;
}

uint32_t OfflineLaunchTask::GetStreamId() const {
  if (impl_ == nullptr) {
    return 0U;
  }
  return impl_->stream_id;
}
}  // namespace gert
