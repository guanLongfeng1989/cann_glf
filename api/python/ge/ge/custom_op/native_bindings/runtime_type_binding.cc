/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "binding_utils.h"
#include "bindings.h"

namespace ge {
namespace python_custom_op_native {
void BindRuntimeTypes(py::module_ &m) {
  py::enum_<gert::TensorPlacement>(m, "TensorPlacement", "Placement of gert::Tensor data")
      .value("ON_DEVICE_HBM", gert::TensorPlacement::kOnDeviceHbm)
      .value("ON_HOST", gert::TensorPlacement::kOnHost)
      .value("FOLLOWING", gert::TensorPlacement::kFollowing)
      .value("ON_DEVICE_P2P", gert::TensorPlacement::kOnDeviceP2p)
      .value("END", gert::TensorPlacement::kTensorPlacementEnd);

  py::class_<BorrowedShape>(m, "Shape", "Borrowed view of gert::Shape")
      .def("get_dim", &BorrowedShape::GetDim, py::arg("index"))
      .def_property_readonly("dims", &BorrowedShape::GetDims)
      .def_property_readonly("dim_num", &BorrowedShape::GetDimNum)
      .def_property_readonly("size", &BorrowedShape::GetSize);

  py::class_<BorrowedStorageShape>(m, "StorageShape", "Borrowed view of gert::StorageShape")
      .def_property_readonly("origin_shape", &BorrowedStorageShape::GetOriginDims)
      .def_property_readonly("storage_shape", &BorrowedStorageShape::GetStorageDims);

  py::class_<BorrowedStorageFormat>(m, "StorageFormat", "Borrowed view of gert::StorageFormat")
      .def_property_readonly("origin_format", &BorrowedStorageFormat::GetOriginFormat)
      .def_property_readonly("storage_format", &BorrowedStorageFormat::GetStorageFormat);

  py::class_<BorrowedTensor>(m, "Tensor", "Borrowed view of gert::Tensor")
      .def_property_readonly("addr", &BorrowedTensor::GetAddr)
      .def_property_readonly("size", &BorrowedTensor::GetSize)
      .def_property_readonly("shape", &BorrowedTensor::GetShape)
      .def_property_readonly("storage_shape", &BorrowedTensor::GetStorageShape)
      .def_property_readonly("origin_shape", &BorrowedTensor::GetOriginShape)
      .def_property_readonly("format", &BorrowedTensor::GetFormat)
      .def_property_readonly("storage_format", &BorrowedTensor::GetStorageFormat)
      .def_property_readonly("origin_format", &BorrowedTensor::GetOriginFormat)
      .def_property_readonly("data_type", &BorrowedTensor::GetDataType)
      .def_property_readonly("placement", &BorrowedTensor::GetPlacement);

  py::class_<BorrowedKernelArgs>(m, "KernelArgs", "Borrowed view of gert::KernelArgs")
      .def_property_readonly("args_data", &BorrowedKernelArgs::GetArgsData)
      .def_property_readonly("args_size", &BorrowedKernelArgs::GetArgsSize)
      .def_property_readonly("placement", &BorrowedKernelArgs::GetPlacement);
}

}  // namespace python_custom_op_native
}  // namespace ge
