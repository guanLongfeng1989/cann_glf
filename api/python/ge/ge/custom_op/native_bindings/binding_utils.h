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
#include <vector>

#include "binding_common.h"
#include "exe_graph/runtime/kernel_args.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tensor.h"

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

inline std::vector<int64_t> ShapeToDims(const gert::Shape &shape) {
  std::vector<int64_t> dims;
  const size_t dim_num = shape.GetDimNum();
  dims.reserve(dim_num);
  for (size_t index = 0U; index < dim_num; ++index) {
    dims.emplace_back(shape.GetDim(index));
  }
  return dims;
}

inline py::object MakeGraphTypeEnum(const char *enum_name, int32_t enum_value) {
  py::module_ graph_module = py::module_::import("ge.graph");
  return graph_module.attr(enum_name)(enum_value);
}

class BorrowedShape : public BorrowedPtr<const gert::Shape> {
 public:
  using BorrowedPtr::BorrowedPtr;

  std::vector<int64_t> GetDims() const {
    return ShapeToDims(*Get());
  }

  size_t GetDimNum() const {
    return Get()->GetDimNum();
  }

  int64_t GetDim(size_t index) const {
    const auto dim_num = Get()->GetDimNum();
    if (index >= dim_num) {
      throw std::invalid_argument("shape dimension index out of range");
    }
    return Get()->GetDim(index);
  }

  int64_t GetSize() const {
    return Get()->GetShapeSize();
  }
};

class BorrowedStorageShape : public BorrowedPtr<const gert::StorageShape> {
 public:
  using BorrowedPtr::BorrowedPtr;

  std::vector<int64_t> GetOriginDims() const {
    return ShapeToDims(Get()->GetOriginShape());
  }

  std::vector<int64_t> GetStorageDims() const {
    return ShapeToDims(Get()->GetStorageShape());
  }
};

class BorrowedStorageFormat : public BorrowedPtr<const gert::StorageFormat> {
 public:
  using BorrowedPtr::BorrowedPtr;

  py::object GetOriginFormat() const {
    return MakeGraphTypeEnum("Format", static_cast<int32_t>(Get()->GetOriginFormat()));
  }

  py::object GetStorageFormat() const {
    return MakeGraphTypeEnum("Format", static_cast<int32_t>(Get()->GetStorageFormat()));
  }
};

class BorrowedTensor {
 public:
  BorrowedTensor(gert::Tensor *ptr, std::shared_ptr<bool> valid) : ptr_(ptr), valid_(std::move(valid)) {}

  gert::Tensor *Get() const {
    if ((valid_ == nullptr) || (!(*valid_)) || (ptr_ == nullptr)) {
      throw std::runtime_error("Borrowed native object has expired");
    }
    return ptr_;
  }

  uintptr_t GetAddr() const {
    return reinterpret_cast<uintptr_t>(Get()->GetAddr());
  }

  size_t GetSize() const {
    return Get()->GetSize();
  }

  BorrowedStorageShape GetShape() const {
    return BorrowedStorageShape(&Get()->GetShape(), GetValidity());
  }

  BorrowedShape GetStorageShape() const {
    return BorrowedShape(&Get()->GetStorageShape(), GetValidity());
  }

  BorrowedShape GetOriginShape() const {
    return BorrowedShape(&Get()->GetOriginShape(), GetValidity());
  }

  BorrowedStorageFormat GetFormat() const {
    return BorrowedStorageFormat(&Get()->GetFormat(), GetValidity());
  }

  gert::TensorPlacement GetPlacement() const {
    return Get()->GetPlacement();
  }

  py::object GetStorageFormat() const {
    return MakeGraphTypeEnum("Format", static_cast<int32_t>(Get()->GetStorageFormat()));
  }

  py::object GetOriginFormat() const {
    return MakeGraphTypeEnum("Format", static_cast<int32_t>(Get()->GetOriginFormat()));
  }

  py::object GetDataType() const {
    return MakeGraphTypeEnum("DataType", static_cast<int32_t>(Get()->GetDataType()));
  }

 private:
  const std::shared_ptr<bool> &GetValidity() const {
    return valid_;
  }

  gert::Tensor *ptr_{nullptr};
  std::shared_ptr<bool> valid_;
};

class BorrowedKernelArgs : public BorrowedPtr<const gert::KernelArgs> {
 public:
  using BorrowedPtr::BorrowedPtr;

  uintptr_t GetArgsData() const {
    return reinterpret_cast<uintptr_t>(Get()->args_data);
  }

  size_t GetArgsSize() const {
    return Get()->args_size;
  }

  py::object GetPlacement() const {
    return MakeGraphTypeEnum("Placement", static_cast<int32_t>(Get()->placement));
  }
};

}  // namespace python_custom_op_native
}  // namespace ge

#endif  // API_PYTHON_GE_GE_CUSTOM_OP_NATIVE_BINDINGS_BINDING_UTILS_H_
