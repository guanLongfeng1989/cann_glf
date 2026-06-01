/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ascendc_ir/ascendc_ir_core/asc_graph_ge_bridge.h"
#include "common/common_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"

namespace af {
// The open CANN 9.1 package used by LLT exposes AscIR attr implementations in
// the ge namespace, while this stub target builds against the af declarations.
// Keep minimal af definitions here so non-autofusion LLTs can load ge_compiler.
namespace {
ComputeGraphPtr GetEmptyComputeGraph() {
  static const auto graph = std::make_shared<ComputeGraph>("aihac_empty_graph");
  return graph;
}
}  // namespace

std::unique_ptr<AscIrAttrDefBase> AscIrAttrDefBase::Clone() {
  return std::unique_ptr<AscIrAttrDefBase>(new (std::nothrow) AscIrAttrDefBase());
}

graphStatus AscDataIrAttrDef::SetIndex(int64_t index) {
  (void)index;
  return GRAPH_SUCCESS;
}

AscTensor &AscNodeInputs::operator[](uint32_t index) {
  return tensors_.at(index);
}

std::vector<AscTensor *> AscNodeInputs::operator()() {
  std::vector<AscTensor *> tensors;
  for (auto &tensor : tensors_) {
    tensors.emplace_back(&tensor);
  }
  return tensors;
}

uint32_t AscNodeInputs::Size() {
  return static_cast<uint32_t>(tensors_.size());
}

AscTensor &AscNodeOutputs::operator[](uint32_t index) {
  return tensors_.at(index);
}

std::vector<AscTensor *> AscNodeOutputs::operator()() {
  std::vector<AscTensor *> tensors;
  for (auto &tensor : tensors_) {
    tensors.emplace_back(&tensor);
  }
  return tensors;
}

AscNodeIter::AscNodeIter(ComputeGraph::Vistor<NodePtr>::Iterator &&iter) : impl_(std::move(iter)) {}

AscNodeIter &AscNodeIter::operator++() {
  ++impl_;
  return *this;
}

AscNodePtr AscNodeIter::operator*() {
  return std::dynamic_pointer_cast<AscNode>(*impl_);
}

bool AscNodeIter::operator!=(const AscNodeIter &other) const {
  return impl_ != other.impl_;
}

AscNodeIter AscNodeVisitor::begin() {
  return AscNodeIter(impl_.begin());
}

AscNodeIter AscNodeVisitor::end() {
  return AscNodeIter(impl_.end());
}

AscNodeVisitor::AscNodeVisitor(ComputeGraph::Vistor<NodePtr> &&visitor) : impl_(std::move(visitor)) {}

AscGraph::AscGraph(const char *name) {
  (void)name;
}

AscGraph::~AscGraph() = default;

AscNodeVisitor AscGraph::GetAllNodes() const {
  return AscNodeVisitor(GetEmptyComputeGraph()->GetAllNodes());
}

AscNodeVisitor AscGraph::GetInputNodes() const {
  return AscNodeVisitor(GetEmptyComputeGraph()->GetDirectNode());
}

std::vector<AxisPtr> AscGraph::GetAllAxis() const {
  return {};
}

std::string AscGraph::GetName() const {
  return "aihac_empty_graph";
}

bool AscGraph::CopyFrom(const AscGraph &graph) {
  (void)graph;
  return true;
}

AscNodePtr AscGraphAddSplitNode(AscGraph &asc_graph, const char *name, uint32_t out_num) {
  (void)asc_graph;
  (void)name;
  (void)out_num;
  return nullptr;
}

AscNodePtr AscGraphAddAscirNodeByType(AscGraph &asc_graph, const char *op_type, const char *name,
                                      size_t dynamic_input_num, size_t dynamic_output_num) {
  (void)asc_graph;
  (void)op_type;
  (void)name;
  (void)dynamic_input_num;
  (void)dynamic_output_num;
  return nullptr;
}

AxisId AscGraphCreateAxisBySerializedExpr(AscGraph &asc_graph, const char *name, const char *serialized_expr) {
  (void)asc_graph;
  (void)name;
  (void)serialized_expr;
  return kIdNone;
}

bool IsScalarInputBySerializedExprs(const std::vector<std::string> &serialized_exprs) {
  (void)serialized_exprs;
  return false;
}

ComputeGraphPtr AscGraphUtils::GetComputeGraph(const AscGraph &asc_graph) {
  (void)asc_graph;
  return GetEmptyComputeGraph();
}

graphStatus AscGraphUtils::SerializeToReadable(const AscGraph &asc_graph, std::string &output) {
  (void)asc_graph;
  output.clear();
  return GRAPH_SUCCESS;
}

graphStatus AscNodeAttr::SerializeAttr(ascendc_ir::proto::AscNodeAttrGroupsDef &asc_node_group) const {
  (void)asc_node_group;
  return GRAPH_SUCCESS;
}

graphStatus AscNodeAttr::DeserializeAttr(const ascendc_ir::proto::AscNodeAttrGroupsDef &asc_node_group) {
  (void)asc_node_group;
  return GRAPH_SUCCESS;
}

graphStatus AscNodeAttr::Serialize(proto::AttrGroupDef &attr_group_def) {
  (void)attr_group_def;
  return GRAPH_SUCCESS;
}

graphStatus AscNodeAttr::Deserialize(const proto::AttrGroupDef &attr_group_def, AttrHolder *attr_holder) {
  (void)attr_group_def;
  (void)attr_holder;
  return GRAPH_SUCCESS;
}

AscNodeAttr &AscNodeAttr::operator=(const AscNodeAttr &other) {
  if (this == &other) {
    return *this;
  }
  name = other.name;
  type = other.type;
  sched = other.sched;
  api = other.api;
  ir_attr = other.ir_attr ? other.ir_attr->Clone() : nullptr;
  tmp_buffers = other.tmp_buffers;
  return *this;
}

AscNodeAttr *AscNodeAttr::Create(Operator &op) {
  return CreateImpl(op);
}

AscNodeAttr *AscNodeAttr::CreateImpl(Operator &op) {
  (void)op;
  return new (std::nothrow) AscNodeAttr();
}

std::unique_ptr<AfAttrGroupsBase> AscNodeAttr::CloneAf() {
  return std::unique_ptr<AfAttrGroupsBase>(new (std::nothrow) AscNodeAttr(*this));
}

graphStatus AscGraphAttr::SerializeAttr(ascendc_ir::proto::AscGraphAttrGroupsDef &asc_graph_group) {
  (void)asc_graph_group;
  return GRAPH_SUCCESS;
}

graphStatus AscGraphAttr::DeserializeAttr(const ascendc_ir::proto::AscGraphAttrGroupsDef &asc_graph_group) {
  (void)asc_graph_group;
  return GRAPH_SUCCESS;
}

std::unique_ptr<AfAttrGroupsBase> AscGraphAttr::CloneAf() {
  return std::unique_ptr<AfAttrGroupsBase>(new (std::nothrow) AscGraphAttr(*this));
}

graphStatus AscGraphAttr::Serialize(proto::AttrGroupDef &attr_group_def) {
  (void)attr_group_def;
  return GRAPH_SUCCESS;
}

graphStatus AscGraphAttr::Deserialize(const proto::AttrGroupDef &attr_group_def, AttrHolder *attr_holder) {
  (void)attr_group_def;
  (void)attr_holder;
  return GRAPH_SUCCESS;
}

AscTensorAttr &AscTensorAttr::GetTensorAttr(Operator *op, const uint32_t index) {
  return *GetTensorAttrPtr(op, index);
}

AscTensorAttr &AscTensorAttr::GetTensorAttr(const OutDataAnchor &output) {
  return *GetTensorAttrPtr(output);
}

AscTensorAttr *AscTensorAttr::GetTensorAttrPtr(Operator *op, const uint32_t index) {
  (void)op;
  (void)index;
  return new (std::nothrow) AscTensorAttr();
}

AscTensorAttr *AscTensorAttr::GetTensorAttrPtr(const OutDataAnchor &output) {
  (void)output;
  return new (std::nothrow) AscTensorAttr();
}

graphStatus AscTensorAttr::SerializeAttr(ascendc_ir::proto::AscTensorAttrGroupsDef &asc_tensor_group) {
  (void)asc_tensor_group;
  return GRAPH_SUCCESS;
}

graphStatus AscTensorAttr::DeserializeAttr(const ascendc_ir::proto::AscTensorAttrGroupsDef &asc_tensor_group,
                                           GeTensorDesc *tensor_desc) {
  (void)asc_tensor_group;
  (void)tensor_desc;
  return GRAPH_SUCCESS;
}

std::unique_ptr<AfAttrGroupsBase> AscTensorAttr::CloneAf() {
  return std::unique_ptr<AfAttrGroupsBase>(new (std::nothrow) AscTensorAttr(*this));
}

graphStatus AscTensorAttr::Serialize(proto::AttrGroupDef &attr_group_def) {
  (void)attr_group_def;
  return GRAPH_SUCCESS;
}

graphStatus AscTensorAttr::Deserialize(const proto::AttrGroupDef &attr_group_def, AttrHolder *attr_holder) {
  (void)attr_group_def;
  (void)attr_holder;
  return GRAPH_SUCCESS;
}
}  // namespace af

namespace ascgen_utils {
bool IsNodeSupportsScalarInput(const af::AscNodePtr &node, const std::vector<bool> &is_scalar_list) {
  (void)node;
  (void)is_scalar_list;
  return false;
}
}  // namespace ascgen_utils
