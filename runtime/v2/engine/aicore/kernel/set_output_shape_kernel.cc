/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "set_output_shape_kernel.h"
#include "acl/acl_rt.h"
#include "engine/node_converter_utils.h"
#include "register/ffts_node_calculater_registry.h"
#include "engine/aicore/kernel/rt_ffts_plus_launch_args.h"
#include "common/dump/kernel_tracing_utils.h"
#include "exe_graph/runtime/tiling_data.h"
#include "register/kernel_registry_impl.h"
#include "register/op_tiling.h"
#include "common/math/math_util.h"
#include "utils/extern_math_util.h"
#include "exe_graph/runtime/tensor.h"
#include "exe_graph/lowering/shape_utils.h"
#include "engine/ffts_plus/converter/ffts_plus_proto_transfer.h"
namespace {
const size_t kMaxDimNum = 8U;
const size_t kShapeBufferNum = kMaxDimNum + 1U;
const uint32_t kDataTypeFlagBit = 31U;
enum class OutputShapeDtype {
  ISUINT32 = 0,
  ISUINT64 = 1,
};
}  // namespace
namespace gert {
namespace kernel {
// 判断一个int变量的每个bit位的值（1或者0）
//  num =4  --转成2进制--  100
//  1 << pos，
// 将1左移0位   1     100 & 1     结果得到是000  --> 说明该变量的右起第1位是0
// 将1左移1位   10    100 & 10    结果得到是000  --> 说明该变量的右起第2位是0
// 将1左移2位   100   100 & 100   结果得到是100  --> 说明该变量的右起第3位是1
OutputShapeDtype GetBitStatu(const uint32_t num, const uint32_t pos) {
  if (num & (1 << pos)) {  // 按位与之后的结果非0
    return OutputShapeDtype::ISUINT64;
  } else {
    return OutputShapeDtype::ISUINT32;
  }
}

// 将一个uint64_t数据类型数的第31个bit位置为0
uint64_t SetBit31ToZero(uint64_t &num) {
  return num &= (~(1U << kDataTypeFlagBit));
}

ge::graphStatus UpdateOutputShape(KernelContext *context, StorageShape *output_shape, const size_t index,
                                  const uint64_t dim_num, const uint64_t *output_shape_record) {
  if (dim_num > kMaxDimNum) {
    KLOGE("output[%zu] dim_num=[%lu] is greater than MaxDimNum[%zu]", index, static_cast<unsigned long>(dim_num),
          kMaxDimNum);
    return ge::GRAPH_FAILED;
  }
  Shape &origin_shape = output_shape->MutableOriginShape();
  Shape &storage_shape = output_shape->MutableStorageShape();
  origin_shape.SetDimNum(0);
  storage_shape.SetDimNum(0);
  for (size_t j = 1U; j <= dim_num; ++j) {
    origin_shape.AppendDim(static_cast<int64_t>(output_shape_record[j]));
    storage_shape.AppendDim(static_cast<int64_t>(output_shape_record[j]));
  }
  return ge::GRAPH_SUCCESS;
}

std::vector<std::string> SetOutputShapeKernelTrace(const KernelContext *context) {
  return {PrintNodeType(context), PrintOutputShapeInfo(context)};
}

ge::graphStatus SetOutputShapeProforUint32(KernelContext *context, const size_t output_size,
                                           const std::unique_ptr<uint8_t[]> host_shapebuffer) {
  for (size_t i = 0U; i < output_size; ++i) {
    auto output_shape = context->GetOutputPointer<StorageShape>(i);
    if (output_shape == nullptr) {
      continue;
    }
    // 这里保持与 device 侧 shape buffer 分配一致的 segment 步长：每个输出固定占
    // 9 个 uint64 槽位。uint32 模式只改变 segment 内部元素的解释方式，
    // 不改变下一个输出 segment 的起始偏移。
    const auto *output_shape_record =
        reinterpret_cast<const uint32_t *>(host_shapebuffer.get() + i * kShapeBufferNum * sizeof(uint64_t));
    std::array<uint64_t, kShapeBufferNum> shape_record = {};
    for (size_t j = 0U; j < kShapeBufferNum; ++j) {
      shape_record[j] = output_shape_record[j];
    }
    const auto ret = UpdateOutputShape(context, output_shape, i, shape_record[0], shape_record.data());
    if (ret != ge::GRAPH_SUCCESS) {
      return ret;
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus SetOutputShapeProforUint64(KernelContext *context, const size_t output_size,
                                           const std::unique_ptr<uint8_t[]> host_shapebuffer) {
  for (size_t i = 0U; i < output_size; ++i) {
    auto output_shape = context->GetOutputPointer<StorageShape>(i);
    if (output_shape == nullptr) {
      continue;
    }
    // uint64 模式同样遵循固定宽度 segment 协议，与分配侧和写回侧保持一致。
    const auto *output_shape_record =
        reinterpret_cast<const uint64_t *>(host_shapebuffer.get() + i * kShapeBufferNum * sizeof(uint64_t));
    uint64_t dim_num = output_shape_record[0];
    dim_num = SetBit31ToZero(dim_num);
    const auto ret = UpdateOutputShape(context, output_shape, i, dim_num, output_shape_record);
    if (ret != ge::GRAPH_SUCCESS) {
      return ret;
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus SetOutputShape(KernelContext *context) {
  auto shapebuffer_addr = context->GetInputValue<gert::GertTensorData *>(0);
  auto extend_context = reinterpret_cast<ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  FE_ASSERT_NOTNULL(shapebuffer_addr);
  FE_ASSERT_NOTNULL(compute_node_info);
  const size_t output_size = compute_node_info->GetOutputsNum();
  const size_t shapebuffer_size = output_size * sizeof(uint64_t) * kShapeBufferNum;
  std::unique_ptr<uint8_t[]> host_shapebuffer(new (std::nothrow) uint8_t[shapebuffer_size]);
  if (host_shapebuffer == nullptr) {
    KLOGE("Failed to alloc host memory for op[%s, %s].", compute_node_info->GetNodeName(),
          compute_node_info->GetNodeType());
    return ge::GRAPH_FAILED;
  }
  KLOGD("The value of shapebuffer_size is %zu, shapebuffer_addr->GetAddr() is %zu", shapebuffer_size,
        shapebuffer_addr->GetSize());
aclError ret = aclrtMemcpy(host_shapebuffer.get(), static_cast<uint64_t>(shapebuffer_size), shapebuffer_addr->GetAddr(),
                            static_cast<uint64_t>(shapebuffer_size), ACL_MEMCPY_DEVICE_TO_HOST);
  if (ret != RT_ERROR_NONE) {
    KLOGE("Failed to copy shape buffer data from device to host for op [%s, %s].", compute_node_info->GetNodeName(),
          compute_node_info->GetNodeType());
    return ge::GRAPH_FAILED;
  }
  const auto output_shapes_data_check = reinterpret_cast<uint32_t (*)[kShapeBufferNum]>(host_shapebuffer.get());
  if (GetBitStatu(output_shapes_data_check[0][0], kDataTypeFlagBit) == OutputShapeDtype::ISUINT64) {
    return SetOutputShapeProforUint64(context, output_size, std::move(host_shapebuffer));
  } else {
    return SetOutputShapeProforUint32(context, output_size, std::move(host_shapebuffer));
  }
}
REGISTER_KERNEL(SetOutputShape).RunFunc(SetOutputShape).TracePrinter(SetOutputShapeKernelTrace);
}  // namespace kernel
}  // namespace gert
