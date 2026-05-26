/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INC_EXTERNAL_GE_GRAPH_FUSION_FUSION_PASS_UTILS_H
#define INC_EXTERNAL_GE_GRAPH_FUSION_FUSION_PASS_UTILS_H

#include <vector>
#include "graph/graph.h"
#include "ge_common/ge_api_types.h"

namespace ge {
namespace fusion {
class GraphFuseInspectorUtils {
 public:
  /**
   * 判断待融合节点集合是否可融合
   * 判断条件：
   * 1.节点上的stream lable表达图上的分流策略，当传入节点stream label不一致时，
   *   无法确定用户意图，即无法确定新节点该继承谁的标签，因此传入节点列表的stream label
   *   不一致时，判断为无法融合。
   * 2.如果传入节点列表融合成单个节点出现环，判断为无法融合，
   *   注意传入节点替换为多个节点等其他场景不在此处的成环检测范围内。
   *
   * @param nodes_before_fuse 融合前节点列表（列表内所有节点需连通）
   * @param failed_reason 不支持融合的原因
   * @param history_pass_names 融合前节点上的pass name记录，用于后续ReportFuse拼接
   * @return true: 可融合; false: 不可融合
   */
  static bool CanFuse(const std::vector<GNode> &nodes_before_fuse,
                      AscendString &failed_reason,
                      std::vector<std::string> &history_pass_names);

  /**
   * 上报融合结果
   * 在完成对图的修改后，需要上报融合结果以完成图连接矩阵的更新、维测信息记录等操作。
   * 约束：after_fuse 中传入新节点，如果长度为0，表示没有新节点，即为把传入节点删除的场景，
   *       此时 owner_graph 不能为空。
   * 行为：
   * 1.新节点的opdesc记录pass name。
   * 2.更新在CanFuse中用于检测成环的连接矩阵。
   * 3.记录匹配次数与生效次数，对应信息落盘至fusion_result.json。
   *
   * @param after_fuse 融合后新节点列表（列表内所有节点需连通）
   * @param pass_name pass 名称，用于记录在新节点的op_desc上
   * @param owner_graph 所属图（after_fuse为空时必填）
   * @param history_pass_names 融合前pass name记录，长度为0时视为未传
   * @return true: 上报成功; false: 上报失败
   */
  static bool ReportFuse(const std::vector<GNode> &after_fuse,
                         const AscendString &pass_name,
                         const GraphPtr &owner_graph,
                         const std::vector<std::string> &history_pass_names = {});
};
}  // namespace fusion
}  // namespace ge

#endif  // INC_EXTERNAL_GE_GRAPH_FUSION_FUSION_PASS_UTILS_H
