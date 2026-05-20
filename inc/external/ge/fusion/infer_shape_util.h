/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INC_EXTERNAL_GE_FUSION_INFER_SHAPE_UTIL_H_
#define INC_EXTERNAL_GE_FUSION_INFER_SHAPE_UTIL_H_
#include "graph/graph.h"
#include "ge_common/ge_api_types.h"
#include "ge/fusion/subgraph_boundary.h"
#include "ge/fusion/match_result.h"

namespace ge {
namespace fusion {
/**
 * 融合 pass 在 Replacement 阶段对新构建的 replacement graph 做 shape/dtype 推导的工具类。
 *
 * 【使用场景】
 *   注册在 CustomPassStage::kAfterInferShape 及以后阶段的 pass，
 *   PatternFusionPass / DecomposePass 子类在 Replacement() 中构建完 replacement graph 后，
 *   调用本工具做 shape 推导，使得：
 *   - replacement graph 中各算子 output desc 携带正确 shape/dtype
 *   - 后续可基于推导结果做 CheckSupport 等
 *
 * 【值依赖推导机制】
 *   问题：replacement graph 中位于边界的值依赖算子（如 Reshape），
 *        其输入来自边界外的 Const 节点。因 Const 不在 replacement graph 内，
 *        值依赖算子无法直接获取常量值，导致 InferShape 推导出动态 shape。
 *
 *   方案：本工具通过 subgraph_boundary 定位边界外 Const 节点，提取其常量值，
 *        写入 replacement graph 中对应 Data 节点所有消费者的 input desc 上暂存。
 *        replacement graph 中的值依赖算子在 InferShape 时可正确读取。
 *
 *   示例：
 *     原图：Const(weight=[2,3]) -> VDep(Reshape) -> ...
 *     边界：VDep 在边界内，Const 在边界外
 *     Replacement：Data(index=0) -> NewVDep
 *
 *     本工具会将 Const 的 weight 写入 NewVDep input desc，
 *     NewVDep InferShape 时可读取到 [2,3] 并推导 output shape = {2,3}。
 *
 * 【前提条件，replacement_graph 是合法替换图】
 *   - replacement_graph 中 Data 节点按 ATTR_NAME_INDEX 从 0..N-1 连续编号
 *   - Data 节点数量与对应输入数量相等
 */
class InferShapeUtil {
 public:
  /**
   * 以 SubgraphBoundary 为输入源做 InferShape。
   * 从 boundary 中各 SubgraphInput 的 producer output desc 取 shape/dtype/format，
   * 复制到 replacement_graph 对应 Data 节点的 input/output desc；
   * 若 producer 是 const，提取常量值并按上述【值依赖推导机制】传播；
   * 最后对 replacement_graph 做全图 shape/dtype 推导。
   *
   * @param replacement_graph  待做 shape 推导的 replacement graph
   * @param subgraph_boundary  原图子图边界，提供输入 tensor 的 shape/dtype/format 及常量值
   * @return SUCCESS 或错误码
   */
  static Status InferShape(const Graph &replacement_graph, const SubgraphBoundary &subgraph_boundary);

  /**
   * PatternFusionPass 场景的便利重载。
   * 内部从 match_result 构造 SubgraphBoundary 后委托给上述 SubgraphBoundary 重载。
   *
   * @param replacement_graph  待做 shape 推导的 replacement graph
   * @param match_result       匹配结果，用于自动构建子图边界
   * @return SUCCESS 或错误码
   */
  static Status InferShape(const Graph &replacement_graph, const MatchResult &match_result);

  /**
   * DecomposePass 场景的便利重载。
   * 以 matched_node 作为单节点边界构造 SubgraphBoundary 后委托给 SubgraphBoundary 重载。
   *
   * @param replacement_graph  待做 shape 推导的 replacement graph
   * @param matched_node       原图中匹配到的节点，携带 shape/format 等信息
   * @return SUCCESS 或错误码
   */
  static Status InferShape(const Graph &replacement_graph, const GNode &matched_node);
};
}  // namespace fusion
}  // namespace ge
#endif  // INC_EXTERNAL_GE_FUSION_INFER_SHAPE_UTIL_H_
