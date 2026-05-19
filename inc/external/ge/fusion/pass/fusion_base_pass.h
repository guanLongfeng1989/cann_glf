/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INC_EXTERNAL_GE_GRAPH_FUSION_FUSION_BASE_PASS_H
#define INC_EXTERNAL_GE_GRAPH_FUSION_FUSION_BASE_PASS_H
#include "graph/graph.h"
#include "ge_common/ge_api_types.h"
#include "register/register_custom_pass.h"
#include "ge/fusion/subgraph_boundary.h"

namespace ge {
namespace fusion {
/**
 * 融合pass基类
 */
class FusionBasePass {
 public:
  /**
   * fusion类pass的执行入口函数
   * @param graph 目标图
   * @param pass_context 上下文，可用于传递error msg等信息
   * @return
   */
  virtual Status Run(GraphPtr &graph, CustomPassContext &pass_context) = 0;
  virtual ~FusionBasePass() = default;

protected:
  /**
   * 在融合 pass 的 Replacement 阶段，对新构建的 replacement graph 做 shape/dtype 推导。
   *
   * 【使用场景】
   *   注册在CustomPassStage::kAfterInferShape及以后阶段的pass，
   *   PatternFusionPass/DecomposePass子类在 Replacement() 中构建完 replacement graph 后，调用本接口做 shape 推导，使得：
   *   - replacement graph 中各算子 output desc 携带正确 shape/dtype
   *   - 后续可基于推导结果做 CheckSupport等
   *
   * 【接口行为】
   *   1. 从 subgraph_boundary 获取各输入的 producer output desc（shape/dtype/format）
   *   2. 复制到 replacement_graph 对应 Data 节点的 input/output desc
   *   3. 若 producer 是 const，提取常量值并传播（见值依赖推导机制）
   *   4. 对 replacement_graph 做全图shape/dtype推导
   *   5. 返回推导结果
   *
   * 【值依赖推导机制】
   *   问题：replacement graph 中位于边界的值依赖算子（如Reshape），
   *        其输入来自边界外的 Const 节点。因 Const 不在 replacement graph 内，
   *        值依赖算子无法直接获取常量值，导致 InferShape 推导出动态shape。
   *
   *   方案：本接口通过 subgraph_boundary 定位边界外 Const 节点，提取其常量值，
   *        写入 replacement graph 中对应 Data 节点所有消费者的 input desc上暂存。
   *        replacement graph中的值依赖算子在InferShape时可正确读取。
   *
   *   示例：
   *     原图：Const(weight=[2,3]) -> VDep(Reshape) -> ...
   *     边界：VDep 在边界内，Const 在边界外
   *     Replacement：Data(index=0) -> NewVDep
   *
   *     本接口会将 Const 的 weight 写入 NewVDep input desc，
   *     NewVDep InferShape 时可读取到 [2,3] 并推导 output shape = {2,3}。
   *
   * 【前提条件, replacement_graph是合法替换图】
   *   - subgraph_boundary 输入按 index 0..N-1 连续编号
   *   - replacement_graph Data 节点数量与 boundary 输入数量相等
   *   - 每个 Data 节点携带 ATTR_NAME_INDEX，值与 boundary input index 一一对应
   *
   * @param replacement_graph  待做 shape 推导的 replacement graph
   * @param subgraph_boundary  原图子图边界，提供输入 tensor 的 shape/dtype/format 及常量值
   * @return SUCCESS 或错误码
   */
  static Status InferShapeForReplacementGraph(const Graph &replacement_graph, const SubgraphBoundary &subgraph_boundary);
};
} // namespace fusion
} // namespace ge
#endif  // INC_EXTERNAL_GE_GRAPH_FUSION_FUSION_BASE_PASS_H
