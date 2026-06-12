/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "engines/custom_engine/custom_ops_kernel_builder.h"
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "framework/common/ge_inner_error_codes.h"
#include "framework/common/debug/ge_log.h"
#include "framework/omg/omg_inner_types.h"
#include "register/ops_kernel_builder_registry.h"
#include "common/ge_common/ge_types.h"
#include "common/checker.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/tensor_utils_ex.h"
#include "graph/utils/type_utils.h"
#include "graph/utils/node_utils.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "exe_graph/lowering/kernel_run_context_builder.h"
#include "exe_graph/runtime/custom_kernel_launch_info.h"
#include "exe_graph/runtime/eager_op_execution_context.h"
#include "exe_graph/runtime/gert_mem_allocator.h"
#include "exe_graph/runtime/storage_shape.h"
#include "graph/buffer.h"
#include "graph/custom_op.h"
#include "graph/custom_op_factory.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_context.h"
#include "graph/op_kernel_bin.h"
#include "graph/utils/args_format_desc_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph_metadef/graph/debug/ge_util.h"

namespace ge {
namespace {
  // A5上没有sqe的限制，此处后续要打开限制
  constexpr uint32_t kMaxCustomOpSqeNum = 5;
  constexpr uint32_t kKernelArgSlotSize = sizeof(uint64_t);

void GetStorageShape(const GeTensorDesc &tensor_desc, gert::StorageShape &storage_shape) {
  const auto &storage_dims = tensor_desc.GetShape().GetDims();
  for (const auto &dim : storage_dims) {
    (void)storage_shape.MutableStorageShape().AppendDim(dim);
  }
  const auto &origin_dims = tensor_desc.GetOriginShape().GetDims();
  for (const auto &dim : origin_dims) {
    (void)storage_shape.MutableOriginShape().AppendDim(dim);
  }
}

std::vector<void *> GetHoldersRawPtr(const std::vector<std::unique_ptr<uint8_t[]>> &holders) {
  std::vector<void *> holder_raw_ptr;
  holder_raw_ptr.reserve(holders.size());
  for (const auto &holder : holders) {
    (void)holder_raw_ptr.emplace_back(holder.get());
  }
  return holder_raw_ptr;
}

Status CheckStaticShape(const OpDescPtr &op_desc) {
  for (uint32_t i = 0U; i < op_desc->GetAllInputsSize(); ++i) {
    const auto &input_desc = op_desc->GetInputDesc(i);
    GE_ASSERT_TRUE(!input_desc.GetShape().IsUnknownShape(),
                   "Custom op %s(%s) input[%u] is unknown shape, not supported.",
                   op_desc->GetNamePtr(), op_desc->GetTypePtr(), i);
  }
  for (uint32_t i = 0U; i < op_desc->GetAllOutputsDescSize(); ++i) {
    const auto &output_desc = op_desc->GetOutputDesc(i);
    GE_ASSERT_TRUE(!output_desc.GetShape().IsUnknownShape(),
                   "Custom op %s(%s) output[%u] is unknown shape, not supported.",
                   op_desc->GetNamePtr(), op_desc->GetTypePtr(), i);
  }
  return SUCCESS;
}

Status BuildTensorHolder(const GeTensorDesc &tensor_desc, void *const address,
                         std::unique_ptr<uint8_t[]> &tensor_holder) {
  gert::StorageShape storage_shape;
  GetStorageShape(tensor_desc, storage_shape);
  tensor_holder = ComGraphMakeUnique<uint8_t[]>(sizeof(gert::Tensor));
  GE_ASSERT_NOTNULL(tensor_holder, "Create eager context tensor holder failed.");
  new (tensor_holder.get()) gert::Tensor(storage_shape,
                                         {tensor_desc.GetOriginFormat(), tensor_desc.GetFormat(), {}},
                                         gert::kOnDeviceHbm, tensor_desc.GetDataType(), address);
  return SUCCESS;
}

void *GetLogicAddr(const uint8_t *const base, const int64_t offset) {
  return ValueToPtr(PtrToValue(base) + static_cast<uint64_t>(offset));
}

Status GetInputLogicAddr(const OpDescPtr &op_desc, const RunContext &context, const uint32_t index,
                         const bool is_const_input, const int64_t input_offset, void *&address) {
  if (is_const_input) {
    GE_ASSERT_NOTNULL(context.weightMemBase, "Custom op %s(%s) weightMemBase is null.",
                      op_desc->GetNamePtr(), op_desc->GetTypePtr());
    int64_t weight_offset = 0;
    const auto &input_desc = op_desc->GetInputDesc(index);
    GE_ASSERT_SUCCESS(TensorUtils::GetDataOffset(input_desc, weight_offset),
                      "Get weight offset failed for custom op %s(%s) input[%u].",
                      op_desc->GetNamePtr(), op_desc->GetTypePtr(), index);
    GE_ASSERT_TRUE(weight_offset >= 0, "Tensor offset %ld is invalid.", weight_offset);
    address = GetLogicAddr(context.weightMemBase, weight_offset);
    return SUCCESS;
  }
  GE_ASSERT_NOTNULL(context.dataMemBase, "Custom op %s(%s) dataMemBase is null.",
                    op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_TRUE(input_offset >= 0, "Tensor offset %ld is invalid.", input_offset);
  address = GetLogicAddr(context.dataMemBase, input_offset);
  return SUCCESS;
}

Status ConstructInputTensors(const OpDescPtr &op_desc, const RunContext &context,
                             std::vector<std::unique_ptr<uint8_t[]>> &inputs) {
  const auto input_offsets = op_desc->GetInputOffset();
  const auto is_input_const = op_desc->GetIsInputConst();
  for (uint32_t i = 0U; i < op_desc->GetAllInputsSize(); ++i) {
    const bool is_const_input = (is_input_const.size() > i) && is_input_const[i];
    GE_ASSERT_TRUE(is_const_input || (input_offsets.size() > i),
                   "Custom op %s(%s) input offset size %zu is less than input index %u.",
                   op_desc->GetNamePtr(), op_desc->GetTypePtr(), input_offsets.size(), i);
    const int64_t offset = is_const_input ? 0 : input_offsets[i];
    std::unique_ptr<uint8_t[]> tensor_holder;
    void *address = nullptr;
    GE_ASSERT_SUCCESS(GetInputLogicAddr(op_desc, context, i, is_const_input, offset, address));
    GE_ASSERT_SUCCESS(BuildTensorHolder(op_desc->GetInputDesc(i), address, tensor_holder));
    (void)inputs.emplace_back(std::move(tensor_holder));
  }
  return SUCCESS;
}

Status ConstructOutputTensors(const OpDescPtr &op_desc, const RunContext &context,
                              std::vector<std::unique_ptr<uint8_t[]>> &outputs) {
  GE_ASSERT_NOTNULL(context.dataMemBase, "Custom op %s(%s) dataMemBase is null.",
                    op_desc->GetNamePtr(), op_desc->GetTypePtr());
  const auto output_offsets = op_desc->GetOutputOffset();
  GE_ASSERT_TRUE(output_offsets.size() >= op_desc->GetAllOutputsDescSize(),
                 "Custom op %s(%s) output offset size %zu is less than output size %u.",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr(), output_offsets.size(), op_desc->GetAllOutputsDescSize());
  for (uint32_t i = 0U; i < op_desc->GetAllOutputsDescSize(); ++i) {
    const int64_t offset = output_offsets[i];
    GE_ASSERT_TRUE(offset >= 0, "Tensor offset %ld is invalid.", offset);
    std::unique_ptr<uint8_t[]> tensor_holder;
    GE_ASSERT_SUCCESS(BuildTensorHolder(op_desc->GetOutputDesc(i), GetLogicAddr(context.dataMemBase, offset),
                                        tensor_holder));
    (void)outputs.emplace_back(std::move(tensor_holder));
  }
  return SUCCESS;
}

Status SetArgsOffset(const size_t slot_count, domi::KernelContext *const kernel_context) {
  GE_ASSERT_NOTNULL(kernel_context);
  std::vector<uint16_t> args_offset;
  args_offset.reserve(slot_count);
  for (size_t i = 0U; i < slot_count; ++i) {
    const size_t offset = i * kKernelArgSlotSize;
    GE_ASSERT_TRUE(offset <= std::numeric_limits<uint16_t>::max(), "Custom kernel args offset %zu overflow.", offset);
    args_offset.emplace_back(static_cast<uint16_t>(offset));
  }
  kernel_context->set_args_offset(args_offset.data(), args_offset.size() * sizeof(uint16_t));
  return SUCCESS;
}

Status SetKernelBinAttrs(const gert::CustomKernelLaunchInfo &launch_info, const OpDescPtr &op_desc) {
  std::vector<char> kernel_bin(launch_info.kernel_bin.begin(), launch_info.kernel_bin.end());
  auto tbe_kernel = std::make_shared<OpKernelBin>(launch_info.kernel_name, std::move(kernel_bin));
  GE_ASSERT_NOTNULL(tbe_kernel, "Create OpKernelBin failed.");
  GE_ASSERT_TRUE(op_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel),
                 "Set ext attr %s failed for custom op %s(%s).",
                 OP_EXTATTR_NAME_TBE_KERNEL, op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_TRUE(AttrUtils::SetStr(op_desc, ATTR_NAME_TBE_KERNEL_NAME, launch_info.kernel_name),
                 "Set %s failed for custom op %s(%s).",
                 ATTR_NAME_TBE_KERNEL_NAME.c_str(), op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_TRUE(AttrUtils::SetBytes(op_desc, ATTR_NAME_TBE_KERNEL_BUFFER,
                                     Buffer::CopyFrom(launch_info.kernel_bin.data(), launch_info.kernel_bin.size())),
                 "Set %s failed for custom op %s(%s).",
                 ATTR_NAME_TBE_KERNEL_BUFFER.c_str(), op_desc->GetNamePtr(), op_desc->GetTypePtr());
  return SUCCESS;
}

Status FillKernelTask(const Node &node, const gert::CustomKernelLaunchInfo &launch_info, domi::TaskDef &task_def) {
  const auto op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  const size_t slot_count = launch_info.arg_descs.size();
  GE_ASSERT_TRUE(!launch_info.kernel_name.empty(), "Custom op %s(%s) kernel name is empty.",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_TRUE(!launch_info.kernel_bin.empty(), "Custom op %s(%s) kernel bin is empty.",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_TRUE((!launch_info.args.empty()) && (launch_info.args.size() == (slot_count * kKernelArgSlotSize)),
                 "Custom op %s(%s) args size %zu does not match arg desc size %zu.",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr(), launch_info.args.size(), slot_count);
  GE_ASSERT_TRUE(launch_info.args.size() <= std::numeric_limits<uint32_t>::max(),
                 "Custom op %s(%s) args size %zu overflow.",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr(), launch_info.args.size());
  GE_ASSERT_TRUE(slot_count <= std::numeric_limits<uint32_t>::max(),
                 "Custom op %s(%s) args count %zu overflow.",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr(), slot_count);

  task_def.set_stream_id(op_desc->GetStreamId());
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_sqe_num(kMaxCustomOpSqeNum);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  kernel_def->set_stub_func(launch_info.kernel_name);
  kernel_def->set_kernel_name(launch_info.kernel_name);
  kernel_def->set_block_dim(launch_info.block_dim);
  kernel_def->set_args(launch_info.args.data(), launch_info.args.size());
  kernel_def->set_args_size(static_cast<uint32_t>(launch_info.args.size()));

  auto *kernel_context = kernel_def->mutable_context();
  kernel_context->set_op_index(op_desc->GetId());
  kernel_context->set_args_format(ArgsFormatDescUtils::Serialize(launch_info.arg_descs));
  kernel_context->set_args_count(static_cast<uint32_t>(slot_count));
  GE_ASSERT_SUCCESS(SetArgsOffset(slot_count, kernel_context));
  GE_ASSERT_SUCCESS(SetKernelBinAttrs(launch_info, op_desc));
  return SUCCESS;
}
}
namespace custom {
REGISTER_OPS_KERNEL_BUILDER(kCustomOpKernelLibName, CustomOpsKernelBuilder);

CustomOpsKernelBuilder::~CustomOpsKernelBuilder() {
  GELOGI("CustomOpsKernelBuilder destroyed");
}

Status CustomOpsKernelBuilder::Initialize(const std::map<std::string, std::string> &options) {
  (void)options;
  return SUCCESS;
}

Status CustomOpsKernelBuilder::Finalize() {
  return SUCCESS;
}

Status CustomOpsKernelBuilder::CalcOpRunningParam(Node &node) {
  auto op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  for (size_t i = 0; i < op_desc->GetOutputsSize(); i++) {
    if (op_desc->GetOutputDesc(i).GetShape().IsUnknownShape()) {
      GELOGI("Node[%s] output[%zu] is unknown shape.", op_desc->GetName().c_str(), i);
      continue;
    }
    int64_t tensor_size = 0;
    GE_ASSERT_SUCCESS(TensorUtilsEx::GetTensorMemorySizeInBytesWithAutoPadding(*op_desc->MutableOutputDesc(i), tensor_size));
    TensorUtils::SetSize(*op_desc->MutableOutputDesc(i), tensor_size);
  }
  (void)node;
  return SUCCESS;
}

Status CustomOpsKernelBuilder::GenerateTask(const Node &node,
    RunContext &context, std::vector<domi::TaskDef> &tasks) {
  const auto op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  std::string soc_version;
  (void)ge::GetContext().GetOption(ge::SOC_VERSION, soc_version);
  if (ge::configure_option::kMobileSocVersions.find(soc_version) == ge::configure_option::kMobileSocVersions.end()) {
    GELOGI("Custom op %s(%s) skip GenerateTask, not OMC scenario, soc_version: %s",
           op_desc->GetNamePtr(), op_desc->GetTypePtr(), soc_version.c_str());
    return SUCCESS;
  }

  GE_ASSERT_SUCCESS(CheckStaticShape(op_desc));

  auto *const base_custom_op_ptr = CustomOpFactory::CreateOrGetCustomOp(AscendString(op_desc->GetTypePtr()));
  GE_ASSERT_NOTNULL(base_custom_op_ptr, "Create custom op failed, op_name:%s, op_type:%s",
                    op_desc->GetNamePtr(), op_desc->GetTypePtr());
  auto *const eager_execute_op_ptr = dynamic_cast<EagerExecuteOp *>(base_custom_op_ptr);
  GE_ASSERT_NOTNULL(eager_execute_op_ptr, "Custom op does not implement EagerExecuteOp, op_name:%s, op_type:%s",
                    op_desc->GetNamePtr(), op_desc->GetTypePtr());

  std::vector<std::unique_ptr<uint8_t[]>> input_tensor_holders;
  std::vector<std::unique_ptr<uint8_t[]>> output_tensor_holders;
  GE_ASSERT_SUCCESS(ConstructInputTensors(op_desc, context, input_tensor_holders));
  GE_ASSERT_SUCCESS(ConstructOutputTensors(op_desc, context, output_tensor_holders));

  std::vector<void *> inputs = GetHoldersRawPtr(input_tensor_holders);
  inputs.push_back(nullptr);  // device allocator is not needed when static output addresses are prefilled.
  inputs.push_back(nullptr);  // stream is unused for compile-time launch capture.

  auto workspace_mems = std::make_shared<std::vector<gert::GertMemBlock *>>();
  gert::CustomKernelLaunchInfo launch_info;
  std::vector<void *> outputs = GetHoldersRawPtr(output_tensor_holders);
  outputs.push_back(workspace_mems.get());
  outputs.push_back(&launch_info);

  auto eager_context_holder = gert::KernelRunContextBuilder()
                                  .Inputs(std::move(inputs))
                                  .Outputs(std::move(outputs))
                                  .Build(op_desc);
  auto *const eager_context = reinterpret_cast<gert::EagerOpExecutionContext *>(
      eager_context_holder.GetKernelContext());
  GE_ASSERT_NOTNULL(eager_context, "Create eager execution context failed, op_name:%s, op_type:%s",
                    op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_SUCCESS(eager_execute_op_ptr->Execute(eager_context),
                    "Execute custom op failed during launch capture, op_name:%s, op_type:%s",
                    op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_TRUE(launch_info.launched, "Custom op did not call LaunchKernel, op_name:%s, op_type:%s",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr());

  domi::TaskDef task_def = {};
  GE_ASSERT_SUCCESS(FillKernelTask(node, launch_info, task_def));
  tasks.push_back(task_def);
  return SUCCESS;
}
}  // namespace custom
}  // namespace ge
