// base struct
#include "common/model/ge_root_model.h"
#include "common/model/ge_model.h"
#include "compute_graph.h"
#include "graph/graph.h"
#include "graph/node.h"
#include "graph/op_desc.h"
// utils
#include "graph/graph_util.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/node_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/anchor_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/enum_attr_utils.h"
#include "graph/utils/type_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/tensor_utils_ex.h"
#include "graph/utils/op_type_utils.h"

namespace ge {

/**
 * 整体来看，图结构的导航设计是
 * 1. 单项为主。ComputeGraph -> Node -> Anchor -> Peer
 * 2. 弱引用回引。Node -> ComputeGraph, Anchor -> Node
 * 3. 间接查找。OpDesc -> Node, Node -> GeModel
 *
 *
 * 工具类：
 * GraphUtils   边操作（分区时插入Placeholder）、在两节点间插入新节点（融合Pass）、隔离并移除节点、跨子图移动节点
 * NodeUtils    快速获取第 i 个数据输入节点、子图操作快捷方法、判断是否子图边界节点
 * OpDescUtils  获取常亮权重数据
 * AnchorUtils  AnchorStatus 操作
 */

void GEL_ComputeGraph() {
  auto compute_graph = MakeShared<ComputeGraph>("g1");

  compute_graph->GetAllNodes();                        /// 拿到图上的所有 node，包括子图 node
  auto direct_nodes = compute_graph->GetDirectNode();  /// 拿到图上的所有 direct node
  for (const auto &node : direct_nodes) {
    auto op_desc = node->GetOpDesc();

    auto op_type = op_desc->GetType();
    auto op_name = op_desc->GetName();

    const auto input_size = op_desc->GetInputsSize();
    for (uint32_t i = 0; i < input_size; i++) {
      const auto tensor_desc = op_desc->GetInputDescPtr(i);
      auto tensor_data_type = tensor_desc->GetDataType();
      auto tensor_shape = tensor_desc->GetShape();
      auto tensor_format = tensor_desc->GetFormat();
      auto tensor_name = tensor_desc->GetName();
      auto tensor_placement = tensor_desc->GetPlacement();
      std::vector<std::pair<int64_t, int64_t>> range;
      tensor_desc->GetValueRange(range);
    }

    for (const auto &in_data_anchor : node->GetAllInDataAnchors()) {
      /// 这里 GetPeerOutAnchor 只有一个，说明 node 的一个输入只有一个 node 相连
      in_data_anchor->GetPeerOutAnchor()->GetOwnerNode();  /// 获取与之相连的上游 node
    }

    for (const auto &out_data_anchor : node->GetAllOutDataAnchors()) {
      /// 输出可以作为多个 node 的输入
      for (const auto &down_in_data_anchor : out_data_anchor->GetPeerInDataAnchors()) {
        down_in_data_anchor->GetOwnerNode();  /// 获取与之相连的下游 node
      }
    }

    node->GetAllInDataAnchorsPtr();
    node->GetAllOutDataAnchorsPtr();

    node->GetInDataNodes();   /// 所有数据输入节点
    node->GetOutDataNodes();  /// 所有数据输出节点

    node->GetInControlNodes();
    node->GetOutControlNodes();

    /// 底层 Anchor 链路
    node->GetInDataAnchor(0U)->GetPeerOutAnchor()->GetOwnerNode();  // 上游 Node
    node->GetInControlAnchor()->GetPeerOutControlAnchors().at(0U)->GetOwnerNode();

    // 跨类型 边
    node->GetInControlAnchor()->GetPeerOutDataAnchors();  // 数据 -> 控制 依赖
    node->GetOutControlAnchor()->GetPeerInDataAnchors();  // 控制 -> 数据 依赖

    node->GetOwnerComputeGraph();               /// Node 所属计算图
    node->GetInDataAnchor(0U)->GetOwnerNode();  /// 根据 Anchor 找到其所属 Node
  }

  compute_graph->GetParentGraph();  /// 父图
  compute_graph->GetParentNode();   /// 挂在父图上的 Node，可能是 If/While/PartitionCall Node

  auto root_graph = GraphUtils::FindRootGraph(compute_graph);
  auto root_graph1 = NodeUtils::FindRootGraph(*(compute_graph->GetDirectNode().at(0U)));

  auto node = compute_graph->GetDirectNode().at(0U);
  auto op_desc = node->GetOpDesc();

  auto sub_graph_names = op_desc->GetSubgraphInstanceNames();  // 子图实例名列表

  auto sub_graph = NodeUtils::GetSubgraph(*node, 0U);

  root_graph->GetSubgraph(sub_graph_names.at(0U));

  NodeUtils::GetParentInput(*node);                       // Data 节点跨子图找实际输入
  NodeUtils::GetParentInputAndAnchorCrossSubgraph(node);  // 多层子图穿越

  Graph graph;
  auto compute_graph2 = GraphUtilsEx::GetComputeGraph(graph);

  auto graph1 = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph2);
}

}  // namespace ge
