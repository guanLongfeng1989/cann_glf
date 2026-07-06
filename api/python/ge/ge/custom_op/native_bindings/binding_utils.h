/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef API_PYTHON_GE_GE_CUSTOM_OP_NATIVE_BINDINGS_BINDING_UTILS_H_
#define API_PYTHON_GE_GE_CUSTOM_OP_NATIVE_BINDINGS_BINDING_UTILS_H_

#include <memory>
#include <stdexcept>
#include <utility>

namespace ge {
namespace python_custom_op_native {

template <typename T>
class BorrowedPtr {
 public:
  explicit BorrowedPtr(T *ptr) : ptr_(ptr), valid_(std::make_shared<bool>(true)) {}
  BorrowedPtr(T *ptr, std::shared_ptr<bool> valid) : ptr_(ptr), valid_(std::move(valid)) {}

  T *Get() const {
    if ((valid_ == nullptr) || (!(*valid_)) || (ptr_ == nullptr)) {
      throw std::runtime_error("Borrowed native object has expired");
    }
    return ptr_;
  }

  void Invalidate() {
    if (valid_ != nullptr) {
      *valid_ = false;
    }
    ptr_ = nullptr;
  }

 protected:
  const std::shared_ptr<bool> &GetValidity() const {
    return valid_;
  }

 private:
  T *ptr_{nullptr};
  std::shared_ptr<bool> valid_;
};
}  // namespace python_custom_op_native
}  // namespace ge

#endif  // API_PYTHON_GE_GE_CUSTOM_OP_NATIVE_BINDINGS_BINDING_UTILS_H_
