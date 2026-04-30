/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/gert_tensor_data.h"
#include "custom_node_converter.h"
#include "graph_builder/converter_checker.h"
#include "graph_builder/bg_tensor.h"
#include "graph_builder/bg_infer_shape.h"
#include "common/checker.h"
#include "exe_graph/lowering/frame_selector.h"
#include "kernel/common_kernel_impl/build_tensor.h"
#include "graph/custom_op_factory.h"
#include "graph_builder/bg_memory.h"
#include "lowering/placement/placed_lowering_result.h"
#include "exe_graph/lowering/lowering_definitions.h"
#include "common/ge_common/ge_types.h"
#include "graph/utils/inference_rule.h"
#include "graph/debug/ge_attr_define.h"

namespace gert {
namespace {
constexpr size_t kMaxDimNum = 8U;
constexpr size_t kShapeBufferNum = kMaxDimNum + 1U;

bool IsThirdClassOp(const ge::OpDescPtr &op_desc) {
  if (op_desc == nullptr) {
    return false;
  }
  int32_t unknown_shape_type_val = 0;
  (void)ge::AttrUtils::GetInt(op_desc, ge::ATTR_NAME_UNKNOWN_SHAPE_TYPE, unknown_shape_type_val);
  return static_cast<ge::UnknowShapeOpType>(unknown_shape_type_val) == ge::DEPEND_SHAPE_RANGE;
}

bg::ValueHolderPtr FindCustomExecutorFunc(const ge::NodePtr &node, const LowerInput &lower_input) {
  auto builder = [&node]() -> std::vector<bg::ValueHolderPtr> {
    return bg::FrameSelector::OnInitRoot([&]() -> std::vector<bg::ValueHolderPtr> {
      auto node_type = bg::ValueHolder::CreateConst(node->GetTypePtr(), node->GetType().size() + 1, true);
      return {bg::ValueHolder::CreateSingleDataOutput("FindCustomOp", {node_type})};
    });
  };
  return lower_input.global_data->GetOrCreateUniqueValueHolder(node->GetType() + "_FindCustomOp_", builder)[0];
}

ge::graphStatus BuildInputTensors(const ge::NodePtr &node, const LowerInput &lower_input,
  std::vector<bg::ValueHolderPtr> &input_tensor_holders, std::vector<bg::ValueHolderPtr> &input_addr_holders) {
  const ge::OpDescPtr op_desc = node->GetOpDesc();
  for (const ge::InDataAnchorPtr &in_data_anchor : node->GetAllInDataAnchors()) {
    GE_ASSERT_NOTNULL(in_data_anchor);
    // optional场景
    ge::OutDataAnchorPtr out_data_anchor = in_data_anchor->GetPeerOutAnchor();
    if (out_data_anchor == nullptr) {
      continue;
    }
    ge::NodePtr peer_node = out_data_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(peer_node);
    const auto *const_lower_result = peer_node->GetOpDesc()->GetExtAttr<PlacedLoweringResult>(kLoweringResult);
    GE_ASSERT_NOTNULL(const_lower_result, "Lowering result of node [%s, %s] is not found.", peer_node->GetNamePtr(),
        peer_node->GetTypePtr());
    auto *lower_result = const_cast<PlacedLoweringResult *>(const_lower_result);
    GE_ASSERT_NOTNULL(lower_result);
    // remove last true
    const OutputLowerResult *result = lower_result->GetOutputTensorResult(
        *lower_input.global_data, out_data_anchor->GetIdx(), {kOnDeviceHbm, node->GetOpDesc()->GetStreamId()});
    GE_ASSERT_NOTNULL(result, "Lowering result of node [%s, %s] output[%d] is nullptr.",
        peer_node->GetNamePtr(), peer_node->GetTypePtr(), out_data_anchor->GetIdx());
    GE_ASSERT_NOTNULL(result->shape);
    input_tensor_holders.emplace_back(result->shape);
    input_addr_holders.emplace_back(result->address);
  }
  GE_ASSERT_TRUE(lower_input.input_shapes.size() == input_tensor_holders.size(),
      "Size[%zu] of input shapes and size[%zu] of input tensor is not same.",
      lower_input.input_shapes.size(), input_tensor_holders.size());
  return ge::SUCCESS;
}

bg::DevMemValueHolderPtr AllocCustomOpShapeBuffer(const ge::NodePtr &node, const LowerInput &lower_input) {
  // shape buffer 在 device 侧按固定宽度的 segment 切分：每个输出占 9 个 uint64 槽位
  // （1 个 dim_num + 最多 8 个 dim）。即使 kernel 实际写回的是 uint32 维度值，
  // 下一个输出也仍然从下一个 uint64 宽度的 segment 起点开始。
  const size_t shape_buffer_size = node->GetAllOutDataAnchorsSize() * kShapeBufferNum * sizeof(uint64_t);
  auto shape_buffer_size_holder = bg::ValueHolder::CreateConst(&shape_buffer_size, sizeof(shape_buffer_size));
  return bg::AllocMemWithoutGuarder(kOnDeviceHbm, shape_buffer_size_holder, *lower_input.global_data,
                                    node->GetOpDesc()->GetStreamId());
}

std::vector<bg::ValueHolderPtr> UpdateCustomOpOutputShapes(
    const ge::NodePtr &node, const LowerInput &lower_input, const bg::DevMemValueHolderPtr &shape_buffer,
    const std::vector<bg::ValueHolderPtr> &output_tensor_holders, const std::vector<bg::ValueHolderPtr> &output_shapes) {
  if (shape_buffer == nullptr || output_shapes.empty()) {
    return {};
  }
  auto sync_stream = bg::ValueHolder::CreateVoid<bg::ValueHolder>("SyncStream", {lower_input.global_data->GetStream()});
  bg::ValueHolder::AddDependency(output_tensor_holders.front(), sync_stream);

  std::vector<bg::ValueHolderPtr> update_shape_inputs = {shape_buffer};
  update_shape_inputs.insert(update_shape_inputs.end(), output_tensor_holders.begin(),
                             output_tensor_holders.begin() + static_cast<ptrdiff_t>(node->GetAllOutDataAnchorsSize()));
  auto updated_shapes = bg::ValueHolder::CreateDataOutput("UpdateCustomOpOutputShape", update_shape_inputs,
                                                          output_shapes.size());
  if (updated_shapes.size() != output_shapes.size()) {
    return {};
  }
  auto free_shape_buffer = bg::ValueHolder::CreateVoidGuarder("FreeMemory", shape_buffer, {});
  for (size_t i = 0U; i < updated_shapes.size(); ++i) {
    if (updated_shapes[i] == nullptr) {
      return {};
    }
    updated_shapes[i]->RefFrom(output_shapes[i]);
    bg::ValueHolder::AddDependency(sync_stream, updated_shapes[i]);
    bg::ValueHolder::AddDependency(updated_shapes[i], free_shape_buffer);
  }
  return updated_shapes;
}

void AppendCustomOpRuntimeInputs(const ge::NodePtr &node, const LowerInput &lower_input,
                                 std::vector<bg::ValueHolderPtr> &input_holders,
                                 bg::ValueHolderPtr &allocator_holder,
                                 bg::DevMemValueHolderPtr &shape_buffer) {
  const gert::GertTensorData *null_shape_buffer = nullptr;
  allocator_holder = lower_input.global_data->GetOrCreateAllocator({kOnDeviceHbm, AllocatorUsage::kAllocNodeOutput});
  input_holders.emplace_back(allocator_holder);
  input_holders.emplace_back(lower_input.global_data->GetStream());
  input_holders.emplace_back(FindCustomExecutorFunc(node, lower_input));
  if (IsThirdClassOp(node->GetOpDesc())) {
    shape_buffer = AllocCustomOpShapeBuffer(node, lower_input);
    input_holders.emplace_back(shape_buffer);
    return;
  }
  // 固定保留 shape buffer 槽位，非三类算子传空指针占位，保持 ExecuteCustomOp 输入协议稳定。
  input_holders.emplace_back(bg::ValueHolder::CreateConst(&null_shape_buffer, sizeof(null_shape_buffer)));
}

void AppendInferShapeInputs(const ge::OpDescPtr &op_desc, const ge::NodePtr &node, const LowerInput &lower_input,
                            std::string &kernel_type, std::vector<bg::ValueHolderPtr> &input_holders) {
  const std::string infer_rule = ge::InferenceRule::GetInferenceRule(op_desc);
  if (infer_rule.empty()) {
    kernel_type = "ExecuteCustomOp";
    return;
  }
  kernel_type = "ExecuteCustomOpWithInferShape";
  auto infer_output_shapes = bg::InferCustomOpShape(node, lower_input.input_shapes, *lower_input.global_data);
  input_holders.insert(input_holders.end(), infer_output_shapes.begin(), infer_output_shapes.end());
}

LowerResult BuildCustomOpOutputs(const ge::OpDescPtr &op_desc, const ge::NodePtr &node,
                                 const bg::ValueHolderPtr &allocator_holder,
                                 const std::vector<bg::ValueHolderPtr> &output_tensor_holders) {
  std::vector<bg::ValueHolderPtr> output_shapes;
  std::vector<bg::DevMemValueHolderPtr> output_addrs;
  for (size_t i = 0UL; i < node->GetAllOutDataAnchorsSize(); i++) {
    auto split_outputs = bg::DevMemValueHolder::CreateDataOutput(kernel::kSplitDataTensor,
        {output_tensor_holders[i], allocator_holder}, static_cast<size_t>(kernel::SplitTensorOutputs::kNum),
        op_desc->GetStreamId());
    CONVERTER_CHECK_HOLDERS_ALL_OK(split_outputs, static_cast<size_t>(kernel::SplitTensorOutputs::kNum));
    LOWER_REQUIRE_NOTNULL(bg::ValueHolder::CreateVoidGuarder("FreeMemory",
        split_outputs[static_cast<size_t>(kernel::SplitTensorOutputs::kTensorData)], {}));
    output_shapes.emplace_back(split_outputs[static_cast<size_t>(kernel::SplitTensorOutputs::kShape)]);
    output_addrs.emplace_back(split_outputs[static_cast<size_t>(kernel::SplitTensorOutputs::kTensorData)]);
  }
  return {HyperStatus::Success(), {}, output_shapes, output_addrs};
}

HyperStatus AddCustomOpInputGuarders(const std::vector<bg::ValueHolderPtr> &input_addr_holders,
                                     const bg::ValueHolderPtr &execute_holder) {
  for (const auto &addr : input_addr_holders) {
    auto guarder = addr->GetGuarder();
    if (guarder == nullptr) {
      continue;
    }
    auto status = bg::ValueHolder::AddDependency(execute_holder, guarder);
    if (!status.IsSuccess()) {
      return status;
    }
  }
  return HyperStatus::Success();
}
}

LowerResult LoweringCustomNode(const ge::NodePtr &node, const LowerInput &lower_input) {
  LOWER_REQUIRE_HYPER_SUCCESS(CheckLowerInput(lower_input));
  std::vector<bg::ValueHolderPtr> input_holders;
  std::vector<bg::ValueHolderPtr> input_addr_holders;
  LOWER_REQUIRE_SUCCESS(BuildInputTensors(node, lower_input, input_holders, input_addr_holders));
  const auto op_desc = node->GetOpDesc();
  LOWER_REQUIRE_NOTNULL(op_desc);
  bg::ValueHolderPtr allocator_holder;
  bg::DevMemValueHolderPtr shape_buffer;
  AppendCustomOpRuntimeInputs(node, lower_input, input_holders, allocator_holder, shape_buffer);
  LOWER_REQUIRE_NOTNULL(input_holders.back());
  std::string kernel_type;
  AppendInferShapeInputs(op_desc, node, lower_input, kernel_type, input_holders);
  // 最后需要一个workspace地址
  std::vector<bg::ValueHolderPtr> output_tensor_holders =
      bg::ValueHolder::CreateDataOutput(kernel_type.c_str(),
      input_holders, node->GetAllOutDataAnchorsSize() + 1);
  auto ret = BuildCustomOpOutputs(op_desc, node, allocator_holder, output_tensor_holders);
  LOWER_RETURN_IF_ERROR(ret);
  if (IsThirdClassOp(op_desc)) {
    auto updated_shapes = UpdateCustomOpOutputShapes(node, lower_input, shape_buffer, output_tensor_holders,
                                                     ret.out_shapes);
    if (!updated_shapes.empty()) {
      ret.out_shapes = std::move(updated_shapes);
    }
  }
  LOWER_REQUIRE_NOTNULL(bg::ValueHolder::CreateVoidGuarder("FreeCustomOpWorkspaces",
      output_tensor_holders.back(), {allocator_holder}));
  LOWER_REQUIRE_HYPER_SUCCESS(AddCustomOpInputGuarders(input_addr_holders, output_tensor_holders.front()));
  return ret;
}
REGISTER_NODE_CONVERTER_PLACEMENT(ge::kCustomOpKernelLibName.c_str(), kOnDeviceHbm, LoweringCustomNode);
}
