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
class FusionPassUtils {
 public:
  /**
   * 判断待融合节点集合是否可融合
   * 判断条件：1.流标签是否统一；2.融合后是否成环
   * @param nodes_before_fuse 融合前节点集合
   * @param failed_reason 融合失败原因
   * @return true: 可融合; false: 不可融合
   */
  static bool CanFuse(const std::vector<GNode> &nodes_before_fuse, AscendString &failed_reason);

  /**
   * 上报融合结果（不包含新节点场景）
   * 约束：仅删除原有节点，不引入新节点
   * 行为：1.更新成环矩阵；2.记录匹配次数与生效次数
   * @param nodes_before_fuse 融合前节点集合
   * @param pass_name pass 名称
   * @return true: 上报成功; false: 上报失败
   */
  static bool ReportFuse(const std::vector<GNode> &nodes_before_fuse, const AscendString &pass_name);

  /**
   * 上报融合结果（包含新节点场景）
   * 约束：after_fuse 中传入新节点，如果长度为0，走删除原有节点逻辑。
   * 行为：1.新节点opdesc记录pass name；2.更新成环矩阵；3.记录匹配次数与生效次数
   * @param nodes_before_fuse 融合前节点集合
   * @param after_fuse 融合后新节点集合
   * @param pass_name pass 名称
   * @return true: 上报成功; false: 上报失败
   */
  static bool ReportFuse(const std::vector<GNode> &nodes_before_fuse,
                         const std::vector<GNode> &after_fuse,
                         const AscendString &pass_name);
};
}  // namespace fusion
}  // namespace ge

#endif  // INC_EXTERNAL_GE_GRAPH_FUSION_FUSION_PASS_UTILS_H
