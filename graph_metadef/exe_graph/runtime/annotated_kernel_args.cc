/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/annotated_kernel_args.h"
#include "exe_graph/runtime/annotated_kernel_args_impl.h"

namespace gert {
AnnotatedKernelArgsImpl* AnnotatedKernelArgs::CreateImpl() {
  return new AnnotatedKernelArgsImpl();
}

AnnotatedKernelArgs::~AnnotatedKernelArgs() {
  delete impl_;
}

AnnotatedKernelArgs::AnnotatedKernelArgs(AnnotatedKernelArgs &&other) noexcept {
  impl_ = other.impl_;
  other.impl_ = nullptr;
}

AnnotatedKernelArgs &AnnotatedKernelArgs::operator=(AnnotatedKernelArgs &&other) noexcept {
  if (this != &other) {
    delete impl_;
    impl_ = other.impl_;
    other.impl_ = nullptr;
  }
  return *this;
}

const std::vector<ArgSlotDesc> &AnnotatedKernelArgs::GetSlotDescs() const {
  return impl_->slot_descs;
}

const void* AnnotatedKernelArgs::GetData() const {
  return impl_->buffer.data();
}

size_t AnnotatedKernelArgs::GetSize() const {
  return impl_->buffer.size();
}

void AnnotatedKernelArgs::Append(const InputAddr &a) {
  impl_->slot_descs.push_back({ArgSlotType::INPUT, a.io_index, impl_->buffer.size()});
  AppendData(&a.addr, sizeof(a.addr));
}

void AnnotatedKernelArgs::Append(const OutputAddr &a) {
  impl_->slot_descs.push_back({ArgSlotType::OUTPUT, a.io_index, impl_->buffer.size()});
  AppendData(&a.addr, sizeof(a.addr));
}

void AnnotatedKernelArgs::Append(const WorkspaceAddr &a) {
  impl_->slot_descs.push_back({ArgSlotType::WORKSPACE, a.io_index, impl_->buffer.size()});
  AppendData(&a.addr, sizeof(a.addr));
}

void AnnotatedKernelArgs::AppendData(const void *data, size_t size) {
  const auto *p = static_cast<const uint8_t *>(data);
  impl_->buffer.insert(impl_->buffer.end(), p, p + size);
}
}  // namespace gert