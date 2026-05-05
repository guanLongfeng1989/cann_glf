/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include "graph/graph.h"
#include "ge_common/ge_api_types.h"
#include "fusion/subgraph_boundary.h"

#ifndef INC_EXTERNAL_GRAPH_ENGINE_GE_UTILS_H
#define INC_EXTERNAL_GRAPH_ENGINE_GE_UTILS_H

namespace ge {
class GeUtils {
 public:
  /**
   * 给定输入 shape，对传入的 graph 做全图 shape/dtype 推导。
   * 本接口只做推导，不对图做任何其他优化（如常量折叠、死边消除等）。
   * 注意：仅覆盖各输入 tensor 的 shape，dtype/format 沿用图中 Data 节点已有的值。
   *
   * @param graph        待推导的图
   * @param input_shape  各输入 tensor 的 shape，顺序与图中 Data 节点的 ATTR_NAME_INDEX 对应
   * @return SUCCESS 或错误码
   */
  static Status InferShape(const Graph &graph, const std::vector<Shape> &input_shape);

  /**
   * 给定原图上的子图边界，对传入的 graph 做全图 shape/dtype 推导。
   * 本接口只做 shape/dtype 推导，不对图做任何其他优化（如常量折叠、死边消除等）。
   * 支持 graph 中含值依赖算子的场景：若边界输入的 producer 是 const 节点，其常量值会通过
   * ATTR_NAME_VALUE 传播到 graph 中对应算子的输入描述，使值依赖算子能在推导时正确读取。
   *
   * 前提条件：
   *   - subgraph_boundary 的输入按 index 0..N-1 连续编号，且每个输入均有有效的 tensor producer
   *   - graph 中每个 Data 节点须携带 ATTR_NAME_INDEX 属性，其值与边界输入 index 一一对应
   *   - graph 的 Data 节点数量须与 subgraph_boundary 的输入数量相等
   *
   * @param graph              待做 shape 推导的图
   * @param subgraph_boundary  原图上标定的子图边界，提供各输入 tensor 的 shape/dtype/format 及常量值信息
   * @return SUCCESS 或错误码
   */
  static Status InferShape(const Graph &graph, const fusion::SubgraphBoundary &subgraph_boundary);

  /**
   * 對传入的node做校验，校验其是否支持在aicore上执行
   * @param node
   * @param unsupported_reason
   */
  static Status CheckNodeSupportOnAicore(const GNode &node, bool &is_supported, AscendString &unsupported_reason);
};
} // namespace ge
#endif  // INC_EXTERNAL_GRAPH_ENGINE_GE_UTILS_H
