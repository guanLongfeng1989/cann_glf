/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "tensor_utils.h"
#include <complex>

namespace gerec {
namespace {
uint32_t GetDataTypeSize(ge::DataType dt) {
  static const std::unordered_map<ge::DataType, uint32_t> type_size_map = {
      {ge::DT_FLOAT, 4}, {ge::DT_FLOAT16, 2}, {ge::DT_INT8, 1},
      {ge::DT_INT16, 2}, {ge::DT_INT32, 4}, {ge::DT_INT64, 8},
      {ge::DT_UINT32, 4}, {ge::DT_UINT64, 8}
  };
  auto it = type_size_map.find(dt);
  return (it != type_size_map.end()) ? it->second : 1;
}
}

ge::Status AllocateBufferForHostTensor(gert::Tensor &tensor) {
  const uint32_t elem_count = tensor.GetShapeSize();
  const uint32_t elem_size = GetDataTypeSize(tensor.GetDataType());
  if (elem_count > (std::numeric_limits<uint32_t>::max() / elem_size)) {
    std::cout << "Multiplication overflow: datalen exceeds uint32_t limits" << std::endl;
    return ge::FAILED;
  }
  const uint32_t data_len = elem_count * elem_size;
  void *host_buf = nullptr;
  aclError ret = aclrtMallocHost(&host_buf, data_len);
  if (ret != ACL_ERROR_NONE || host_buf == nullptr) {
    std::cout << "aclrtMallocHost failed, ret=" << ret << std::endl;
    return ge::FAILED;
  }
  gert::TensorData td(host_buf, nullptr, data_len, gert::kOnHost);
  tensor.SetData(std::move(td));
  return ge::SUCCESS;
}

ge::Status GenRandomDataForHostTensor(gert::Tensor &tensor) {
  void *host_buf = tensor.GetAddr();
  const uint32_t elem_count = tensor.GetShapeSize();
  static thread_local std::mt19937 rng(std::random_device{}());
  switch (tensor.GetDataType()) {
    case ge::DT_INT8: {
      auto *ptr = reinterpret_cast<int8_t *>(host_buf);
      std::uniform_int_distribution<int> dist(0, 127);
      for (uint32_t i = 0; i < elem_count; ++i) ptr[i] = static_cast<int8_t>(dist(rng));
      break;
    }
    case ge::DT_INT16: {
      auto *ptr = reinterpret_cast<int16_t *>(host_buf);
      std::uniform_int_distribution<int> dist(0, 32767);
      for (uint32_t i = 0; i < elem_count; ++i) ptr[i] = static_cast<int16_t>(dist(rng));
      break;
    }
    case ge::DT_INT32: {
      auto *ptr = reinterpret_cast<int32_t *>(host_buf);
      std::uniform_int_distribution<int32_t> dist(0, 1000);
      for (uint32_t i = 0; i < elem_count; ++i) ptr[i] = dist(rng);
      break;
    }
    case ge::DT_INT64: {
      auto *ptr = reinterpret_cast<int64_t *>(host_buf);
      std::uniform_int_distribution<int64_t> dist(0, 1000000);
      for (uint32_t i = 0; i < elem_count; ++i) ptr[i] = dist(rng);
      break;
    }
    case ge::DT_FLOAT: {
      auto *ptr = reinterpret_cast<float *>(host_buf);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      for (uint32_t i = 0; i < elem_count; ++i) ptr[i] = dist(rng);
      break;
    }
    default:
      std::cout << "Unsupported dtype in GenRandomDataForHostTensor: " << tensor.GetDataType() << std::endl;
      return ge::FAILED;
  }
  return ge::SUCCESS;
}

ge::Status ConstructHostTensor(const gert::StorageShape &shape, gert::Tensor &tensor) {
  tensor.GetShape() = shape;
  tensor.MutableFormat() = gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, {});
  tensor.SetDataType(ge::DT_FLOAT);
  if (AllocateBufferForHostTensor(tensor) != ge::SUCCESS) {
    return ge::FAILED;
  }
  return ge::SUCCESS;
}

void PrintTensorData(gert::Tensor &tensor) {
  // 当前写死的float类型，如果模型有变更这里可能要修改
  auto shape = tensor.GetStorageShape();
  std::cout << "Tensor Shape [";
  for (size_t i = 0UL; i < shape.GetDimNum(); i++) {
    std::cout << shape.GetDim(i);
    if (i < shape.GetDimNum() - 1) {
      std::cout << ", ";
    }
  }
  std::cout << "]" << std::endl;

  float *output_data = reinterpret_cast<float *>(tensor.GetAddr());
  const size_t output_size = tensor.GetSize();
  std::cout << "Tensor Data [";
  for (size_t i = 0UL; i < output_size / sizeof(float); i++) {
    std::cout << output_data[i];
    if (i < output_size / sizeof(float) - 1) {
      std::cout << ", ";
    }
    if ((i + 1) % 50 == 0) {
      std::cout << std::endl;
    }
  }
  std::cout << "]" << std::endl;
}
}