/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "custom_op_kernel.h"
#include <memory>
#include <type_traits>
#include "register/kernel_registry.h"
#include "common/checker.h"
#include "graph/custom_op_factory.h"
#include "graph/custom_op.h"
#include "kernel/memory/multi_stream_mem_block.h"
#include "graph/def_types.h"
#include "graph/utils/type_utils.h"
#include "runtime/mem.h"
#include "exe_graph/runtime/eager_op_execution_context.h"
#include "runtime/kernel.h"

namespace gert {
namespace kernel {
namespace {
// 三类 CustomOp 的 shape buffer 协议参考：
// 1. device 侧按每个 output 一个固定宽度 record 写回 shape；
// 2. host 侧在 UpdateCustomOpOutputShape 中按相同步长解析；
// 3. sample / ST / UT 需与这里保持一致。
constexpr size_t kMaxDimNum = 25U;
constexpr size_t kShapeBufferNum = kMaxDimNum + 1U;
constexpr uint32_t kDataTypeFlagBit = 31U;
enum class CustomOpInput {
  kAllocator = 0,
  kStream,
  kFunc,
  kEnd
};

enum class ShapeBufferDtype {
  kUint32 = 0,
  kUint64 = 1,
};

std::string PrintNodeType(const KernelContext *context) {
  std::stringstream ss;
  auto extend_context = reinterpret_cast<const ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  if (compute_node_info == nullptr) {
    return "compute_node_info is nullptr";
  }
  ss << "node_type[" << compute_node_info->GetNodeType() << "]";
  return ss.str();
}

void ShapeToStringStream(std::stringstream &ss, const Shape &shape) {
  ss << "[";
  for (size_t j = 0U; j < shape.GetDimNum(); ++j) {
    ss << shape.GetDim(j);
    if (j + 1U < shape.GetDimNum()) {
      ss << ", ";
    }
  }
  ss << "]";
}

void PrintTensor(std::stringstream &ss, const gert::Tensor *tensor) {
  ss << "format: ";
  ss << ge::TypeUtils::FormatToSerialString(tensor->GetStorageFormat()) << ", ";
  ss << "datatype: ";
  ss << ge::TypeUtils::DataTypeToSerialString(tensor->GetDataType()) << ", ";
  ss << "shape: ";
  ShapeToStringStream(ss, tensor->GetStorageShape());
  ss << ", addr: " << ge::PtrToValue(tensor->GetAddr());
}

ShapeBufferDtype GetShapeBufferDtype(const uint32_t value) {
  return ((value & (1U << kDataTypeFlagBit)) != 0U) ? ShapeBufferDtype::kUint64 : ShapeBufferDtype::kUint32;
}

uint64_t ClearDtypeFlag(uint64_t value) {
  return value & (~(1ULL << kDataTypeFlagBit));
}

ge::graphStatus CreateStorageShapeOutputs(const ge::FastNode *, KernelContext *context) {
  for (size_t i = 0U; i < context->GetOutputNum(); ++i) {
    auto chain = context->GetOutput(i);
    GE_ASSERT_NOTNULL(chain);
    chain->SetWithDefaultDeleter(new (std::nothrow) StorageShape);
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus CopyShapeBufferToHost(GertMemBlock &shape_buffer, size_t output_num,
                                      std::unique_ptr<uint8_t[]> &host_shape_buffer) {
  const size_t shape_buffer_size = output_num * sizeof(uint64_t) * kShapeBufferNum;
  if (auto *multi_stream_shape_buffer = dynamic_cast<memory::MultiStreamMemBlock *>(&shape_buffer);
      multi_stream_shape_buffer != nullptr) {
    GE_ASSERT_TRUE(multi_stream_shape_buffer->GetSize() >= shape_buffer_size,
        "Shape buffer size[%zu] is smaller than expected size[%zu].", multi_stream_shape_buffer->GetSize(),
        shape_buffer_size);
  }
  host_shape_buffer.reset(new (std::nothrow) uint8_t[shape_buffer_size]);
  GE_ASSERT_NOTNULL(host_shape_buffer);
  // Device kernel writes actual output shapes into shape_buffer. Read only this compact metadata back to host.
  const auto ret = rtMemcpy(host_shape_buffer.get(), static_cast<uint64_t>(shape_buffer_size), shape_buffer.GetAddr(),
                            static_cast<uint64_t>(shape_buffer_size), RT_MEMCPY_DEVICE_TO_HOST);
  GE_ASSERT_RT_OK(ret);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckAndUpdateOutputTensorShape(size_t index, const StorageShape &actual_shape, Tensor *output_tensor) {
  GE_ASSERT_NOTNULL(output_tensor);
  const auto actual_size = ge::GetSizeInBytes(actual_shape.GetStorageShape().GetShapeSize(), output_tensor->GetDataType());
  if (actual_size < 0) {
    GELOGE(ge::GRAPH_FAILED, "Failed to calc custom op output[%zu] tensor size.", index);
    return ge::GRAPH_FAILED;
  }
  if (static_cast<size_t>(actual_size) > output_tensor->GetTensorData().GetSize()) {
    GELOGE(ge::GRAPH_FAILED,
           "Custom op output[%zu] actual size[%ld] exceeds max output tensor size[%zu].", index, actual_size,
           output_tensor->GetTensorData().GetSize());
    return ge::GRAPH_FAILED;
  }
  // The tensor data buffer was allocated by max shape. Only its logical shape and valid size are narrowed here.
  output_tensor->MutableStorageShape() = actual_shape.GetStorageShape();
  output_tensor->MutableOriginShape() = actual_shape.GetOriginShape();
  output_tensor->MutableTensorData().SetSize(static_cast<size_t>(actual_size));
  return ge::GRAPH_SUCCESS;
}

template<typename T>
ge::graphStatus UpdateOutputShapeByBuffer(KernelContext *context, const uint8_t *host_shape_buffer) {
  const auto output_num = context->GetOutputNum();
  for (size_t i = 0U; i < output_num; ++i) {
    // host 侧 buffer 与 device 侧协议保持一致：每个输出对应 1 个固定宽度的
    // kShapeBufferNum * sizeof(uint64_t) 的 segment。对于 uint32 场景，只改变
    // segment 内部元素的解释方式，不改变 segment 到 segment 之间的步长。
    const auto *output_shape_record =
        reinterpret_cast<const T *>(host_shape_buffer + i * kShapeBufferNum * sizeof(uint64_t));
    uint64_t dim_num = static_cast<uint64_t>(output_shape_record[0]);
    if (std::is_same<T, uint64_t>::value) {
      // uint64 shape buffer uses bit[31] of dim_num as the format flag; clear it before parsing dims.
      dim_num = ClearDtypeFlag(dim_num);
    }
    if (dim_num > kMaxDimNum) {
      GELOGE(ge::GRAPH_FAILED, "Custom op output[%zu] dim_num[%lu] is greater than max dim num[%zu].", i, dim_num,
             kMaxDimNum);
      return ge::GRAPH_FAILED;
    }

    auto output_shape = context->GetOutputPointer<StorageShape>(i);
    GE_ASSERT_NOTNULL(output_shape);
    Shape &origin_shape = output_shape->MutableOriginShape();
    Shape &storage_shape = output_shape->MutableStorageShape();
    origin_shape.SetDimNum(0);
    storage_shape.SetDimNum(0);
    for (size_t j = 1U; j <= dim_num; ++j) {
      origin_shape.AppendDim(static_cast<int64_t>(output_shape_record[j]));
      storage_shape.AppendDim(static_cast<int64_t>(output_shape_record[j]));
    }

    // Update shape of tensor in context from index 1 to end
    auto output_tensor = context->MutableInputPointer<Tensor>(i + 1U);
    GE_ASSERT_SUCCESS(CheckAndUpdateOutputTensorShape(i, *output_shape, output_tensor));
  }
  return ge::GRAPH_SUCCESS;
}
}

// call after kernel launch
std::string PrintStreamIdAndTaskId() {
  std::stringstream ss;
  uint32_t stream_id = 0U;
  uint32_t flip_task_id = 0U;
  if (rtGetTaskIdAndStreamID(&flip_task_id, &stream_id) == RT_ERROR_NONE) {
    const uint32_t task_id = flip_task_id & 0xFFFFU; // lower 16bits
    const uint32_t flip_num = flip_task_id >> 16U;   // high 16bits
    ss << "stream_id=" << stream_id << ", task_id=" << task_id << ", flip_num=" << flip_num
       << ", flip_task_id=" << flip_task_id;
  }
  return ss.str();
}

ge::graphStatus FindCustomOpFunc(KernelContext *context) {
  const char *node_type = context->GetInputValue<char *>(0);
  GE_ASSERT_NOTNULL(node_type, "Failed to find custom op func, node type is nullptr");
  auto custom_op_ptr = ge::CustomOpFactory::CreateOrGetCustomOp(node_type);
  GE_ASSERT_NOTNULL(custom_op_ptr);
  auto chain = context->GetOutput(0);
  GE_ASSERT_NOTNULL(chain);
  chain->Set(custom_op_ptr, nullptr);
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CreateOutputTensors(ExtendedKernelContext *extended_kernel_context, KernelContext *context) {
  const size_t node_output_num = extended_kernel_context->GetComputeNodeOutputNum();
  for (size_t index = 0; index < node_output_num; index++) {
    auto chain = context->GetOutput(index);
    GE_ASSERT_NOTNULL(chain);
    auto output_desc = extended_kernel_context->GetOutputDesc(index);
    GE_ASSERT_NOTNULL(output_desc);
    chain->SetWithDefaultDeleter(new (std::nothrow) Tensor(StorageShape(),
        output_desc->GetFormat(), output_desc->GetDataType()));
  }
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CreateWorkspaceHolder(KernelContext *context, size_t node_output_num) {
  auto workspace_memory_av = context->GetOutput(node_output_num);
  GE_ASSERT_NOTNULL(workspace_memory_av);
  auto workspace_memory_holder = new (std::nothrow) std::vector<GertMemBlock *>();
  GE_ASSERT_NOTNULL(workspace_memory_holder);
  // 三类算子约定 workspace[0] 作为 shape buffer，至少预留 1 个槽位，避免首个 workspace 扩容。
  workspace_memory_holder->reserve(1U);
  workspace_memory_av->SetWithDefaultDeleter(workspace_memory_holder);
  return ge::GRAPH_SUCCESS;
}
  
static ge::graphStatus CreateWorkspacesMemory(const ge::FastNode *node, KernelContext *context) {
  (void)node;
  auto *extended_kernel_context = reinterpret_cast<ExtendedKernelContext *>(context);
  GE_ASSERT_NOTNULL(extended_kernel_context);
  const size_t node_output_num = extended_kernel_context->GetComputeNodeOutputNum();
  GE_ASSERT_SUCCESS(CreateOutputTensors(extended_kernel_context, context));
  GE_ASSERT_SUCCESS(CreateWorkspaceHolder(context, node_output_num));
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CopyShapeFromTemplateTensors(KernelContext *context, size_t node_input_num, size_t node_output_num) {
  const size_t template_tensor_start = node_input_num + static_cast<size_t>(CustomOpInput::kEnd);
  for (size_t index = 0; index < node_output_num; ++index) {
    auto template_tensor = context->GetInputPointer<Tensor>(template_tensor_start + index);
    auto output_tensor = context->GetOutputPointer<Tensor>(index);
    GE_ASSERT_NOTNULL(template_tensor);
    GE_ASSERT_NOTNULL(output_tensor);
    output_tensor->MutableStorageShape() = template_tensor->GetStorageShape();
    output_tensor->MutableOriginShape() = template_tensor->GetOriginShape();
  }
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ExecuteCustomOpImpl(KernelContext *context) {
  auto *eager_context = reinterpret_cast<EagerOpExecutionContext *>(context);
  GE_ASSERT_NOTNULL(eager_context);
  const size_t node_input_num = eager_context->GetComputeNodeInputNum();
  auto custom_op_ptr =
      context->GetInputValue<ge::BaseCustomOp *>(node_input_num + static_cast<size_t>(CustomOpInput::kFunc));
  GE_ASSERT_NOTNULL(custom_op_ptr);
  auto *eager_execute_op_ptr = dynamic_cast<ge::EagerExecuteOp *>(custom_op_ptr);
  if (eager_execute_op_ptr == nullptr) {
    GELOGE(ge::FAILED, "%s is custom op but did not implement EagerExecuteOp", eager_context->GetNodeType());
    return ge::GRAPH_FAILED;
  }
  GE_ASSERT_SUCCESS(eager_execute_op_ptr->Execute(reinterpret_cast<EagerOpExecutionContext *>(context)));
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ExecuteCustomOpFunc(KernelContext *context) {
  return ExecuteCustomOpImpl(context);
}

ge::graphStatus ExecuteCustomOpWithInferShapeFunc(KernelContext *context) {
  auto *eager_context = reinterpret_cast<EagerOpExecutionContext *>(context);
  GE_ASSERT_NOTNULL(eager_context);
  GE_ASSERT_SUCCESS(CopyShapeFromTemplateTensors(context, eager_context->GetComputeNodeInputNum(),
                                                   eager_context->GetComputeNodeOutputNum()));
  return ExecuteCustomOpImpl(context);
}

ge::graphStatus UpdateCustomOpOutputShapeFunc(KernelContext *context) {
  // inputs[0] 是 ExecuteCustomOp 返回的 workspace holder，其中 workspace[0] 约定为 shape buffer。
  auto workspace_holder = context->GetInputValue<std::vector<GertMemBlock *> *>(0U);
  GE_ASSERT_NOTNULL(workspace_holder);
  GE_ASSERT_TRUE(!workspace_holder->empty(), "Workspace holder is empty, shape buffer is not allocated.");
  auto shape_buffer = workspace_holder->at(0U);
  GE_ASSERT_NOTNULL(shape_buffer);
  const auto output_num = context->GetOutputNum();
  // inputs[0]       = workspace_holder
  // inputs[1..M]    = output_tensor[0..M-1]
  // outputs[0..M-1] = actual_shape[0..M-1]
  // thus input num == 1 + output num
  GE_ASSERT_TRUE(context->GetInputNum() == output_num + 1U);

  std::unique_ptr<uint8_t[]> host_shape_buffer;
  GE_ASSERT_SUCCESS(CopyShapeBufferToHost(*shape_buffer, output_num, host_shape_buffer));
  // The first uint32 word carries the dtype flag. It is enough to decide how all output records are parsed.
  const auto shape_buffer_check = reinterpret_cast<const uint32_t(*)[kShapeBufferNum]>(host_shape_buffer.get());
  if (GetShapeBufferDtype(shape_buffer_check[0][0]) == ShapeBufferDtype::kUint64) {
    return UpdateOutputShapeByBuffer<uint64_t>(context, host_shape_buffer.get());
  }
  return UpdateOutputShapeByBuffer<uint32_t>(context, host_shape_buffer.get());
}

ge::graphStatus FreeCustomOpWorkspacesFunc(KernelContext *context) {
  auto memory_vec =
      context->MutableInputPointer<std::vector<GertMemBlock *>>(0);
  GE_ASSERT_NOTNULL(memory_vec);
  auto gert_allocator = context->GetInputValue<GertAllocator *>(1);
  GE_ASSERT_NOTNULL(gert_allocator);
  auto stream_id = gert_allocator->GetStreamId();
  for (size_t i = 0UL; i < memory_vec->size(); i++) {
    if (memory_vec->at(i) != nullptr) {
      memory_vec->at(i)->Free(stream_id);
    }
  }
  memory_vec->clear();
  return ge::GRAPH_SUCCESS;
}

static std::vector<std::string> CustomOpExecuteKernelTrace(const KernelContext *context) {
  auto extend_context = reinterpret_cast<const ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  if (compute_node_info == nullptr) {
    return {PrintNodeType(context), "compute_node_info is nullptr"};
  }
  auto *eager_op_context = reinterpret_cast<const EagerOpExecutionContext *>(context);
  std::stringstream input_tensor_ss;
  input_tensor_ss << "input tensor: ";
  for (size_t i = 0U; i < compute_node_info->GetInputsNum(); ++i) {
    auto tensor = eager_op_context->GetInputTensor(i);
    if (tensor == nullptr) {
      return {PrintNodeType(context), "The " + std::to_string(i) + "th's input tensor is nullptr"};
    }
    input_tensor_ss << "[" << i << "]: [";
    PrintTensor(input_tensor_ss, tensor);
    input_tensor_ss << "]";
    if ((i + 1U) < compute_node_info->GetInputsNum()) {
      input_tensor_ss << ", ";
    }
  }
  std::stringstream output_tensor_ss;
  output_tensor_ss << "output tensor: ";
  for (size_t i = 0U; i < compute_node_info->GetOutputsNum(); ++i) {
    auto tensor = eager_op_context->GetOutputTensor(i);
    if (tensor == nullptr) {
      return {PrintNodeType(context), "The " + std::to_string(i) + "th's output tensor is nullptr"};
    }
    output_tensor_ss << "[" << i << "]: [";
    PrintTensor(output_tensor_ss, tensor);
    output_tensor_ss << "]";
    if ((i + 1U) < compute_node_info->GetOutputsNum()) {
      output_tensor_ss << ", ";
    }
  }
  return {PrintNodeType(context), input_tensor_ss.str(), output_tensor_ss.str(), PrintStreamIdAndTaskId()};  
}

ge::graphStatus CustomOpProfilingDataFill(const KernelContext *context, ProfilingInfoWrapper &prof_info) {
  prof_info.SetBlockDim(std::numeric_limits<uint32_t>::max());
  auto extend_context = reinterpret_cast<const ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  GE_ASSERT_NOTNULL(compute_node_info);
  auto node_input_num = compute_node_info->GetInputsNum();
  const auto eager_context = reinterpret_cast<const EagerOpExecutionContext *>(context);
  GE_ASSERT_NOTNULL(eager_context);
  std::vector<std::vector<int64_t>> input_shapes;
  for (size_t i = 0UL; i < node_input_num; i++) {
    auto tensor = eager_context->GetInputTensor(i);
    GE_ASSERT_NOTNULL(tensor);
    auto shape = tensor->GetStorageShape();
    std::vector<int64_t> dims;
    for (size_t j = 0U; j < shape.GetDimNum(); ++j) {
      dims.emplace_back(shape.GetDim(j));
    }
    input_shapes.emplace_back(dims);
  }
  auto node_output_num = compute_node_info->GetOutputsNum();
  std::vector<std::vector<int64_t>> output_shapes;
  for (size_t i = 0UL; i < node_output_num; i++) {
    auto tensor = eager_context->GetOutputTensor(i);
    GE_ASSERT_NOTNULL(tensor);
    auto shape = tensor->GetStorageShape();
    std::vector<int64_t> dims;
    for (size_t j = 0U; j < shape.GetDimNum(); ++j) {
      dims.emplace_back(shape.GetDim(j));
    }
    output_shapes.emplace_back(dims);
  }
  GE_ASSERT_SUCCESS(prof_info.FillShapeInfo(input_shapes, output_shapes));
  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(FindCustomOp).RunFunc(FindCustomOpFunc);
REGISTER_KERNEL(ExecuteCustomOp).OutputsCreator(CreateWorkspacesMemory)
    .RunFunc(ExecuteCustomOpFunc).TracePrinter(CustomOpExecuteKernelTrace)
    .ProfilingInfoFiller(CustomOpProfilingDataFill);
REGISTER_KERNEL(ExecuteCustomOpWithInferShape).OutputsCreator(CreateWorkspacesMemory)
    .RunFunc(ExecuteCustomOpWithInferShapeFunc).TracePrinter(CustomOpExecuteKernelTrace)
    .ProfilingInfoFiller(CustomOpProfilingDataFill);
REGISTER_KERNEL(UpdateCustomOpOutputShape).OutputsCreator(CreateStorageShapeOutputs).RunFunc(UpdateCustomOpOutputShapeFunc);
REGISTER_KERNEL(FreeCustomOpWorkspaces).RunFunc(FreeCustomOpWorkspacesFunc);
}
}
