/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "lowering/pass/remove_launch_free_edge.h"

#include <gtest/gtest.h>

#include "common/bg_test.h"
#include "common/topo_checker.h"
#include "exe_graph/lowering/value_holder.h"
#include "graph/utils/execute_graph_utils.h"
#include "graph/utils/fast_node_utils.h"

namespace gert {
namespace bg {
namespace {
constexpr const char *kRemoveLaunchFreeEdgeAllocAttr = "remove_launch_free_edge_alloc";

class RemoveLaunchFreeEdgeUT : public BgTestAutoCreateFrame {};

ge::FastNode *FindNodeByType(ge::ExecuteGraph *const graph, const char *const type) {
  auto node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(graph, type);
  EXPECT_NE(node, nullptr) << type;
  return node;
}
}  // namespace

TEST_F(RemoveLaunchFreeEdgeUT, LaunchCriticalNodeToFreeEdgeRemoved) {
  auto size = ValueHolder::CreateFeed(0);
  auto allocator = ValueHolder::CreateFeed(1);
  auto alloc = ValueHolder::CreateSingleDataOutput("AllocMemory", {size, allocator});
  auto stream = ValueHolder::CreateFeed(2);
  auto sync_stream = ValueHolder::CreateVoid<ValueHolder>("SyncStream", {stream});
  auto free = ValueHolder::CreateVoidGuarder("FreeMemory", alloc, {});
  ASSERT_TRUE(ValueHolder::AddDependency(sync_stream, free).IsSuccess());

  auto frame = ValueHolder::PopGraphFrame();
  ASSERT_NE(frame, nullptr);
  auto graph = frame->GetExecuteGraph();
  ASSERT_NE(graph, nullptr);

  bool changed = false;
  ASSERT_EQ(RemoveLaunchFreeEdge().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  ASSERT_TRUE(changed);

  auto alloc_node = FindNodeByType(graph.get(), "AllocMemory");
  auto sync_node = FindNodeByType(graph.get(), "SyncStream");
  auto free_hold_node = FindNodeByType(graph.get(), "FreeMemoryHoldAddr");

  int64_t remove_edge_alloc = 0;
  ASSERT_TRUE(ge::AttrUtils::GetInt(alloc_node->GetOpDescBarePtr(), kRemoveLaunchFreeEdgeAllocAttr,
                                   remove_edge_alloc));
  EXPECT_EQ(remove_edge_alloc, 1);
  EXPECT_EQ(FastNodeTopoChecker(free_hold_node).StrictConnectFrom({{"AllocMemory", 0}}), "success");
  EXPECT_EQ(FastNodeTopoChecker(sync_node).StrictConnectTo(-1, {}), "success");
}
}  // namespace bg
}  // namespace gert
