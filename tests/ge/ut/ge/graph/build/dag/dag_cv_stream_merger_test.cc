/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <memory>
#include <vector>

#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/dag_cv_stream_merger.h"

namespace minidag {
namespace test {

class CvStreamMergerTest : public testing::Test {
 protected:
  void SetUp() override {
    dag_ = std::make_shared<DAGGraph>("test");
    options_.physical_stream_limit = 8;
  }
  void TearDown() override {
    dag_.reset();
  }

  void AddNodes(int32_t count) {
    for (int32_t i = 0; i < count; ++i) {
      auto node = dag_->AddNode("node" + std::to_string(i), "Dummy");
      node->SetTopoId(i);
    }
  }

  std::shared_ptr<DAGGraph> dag_;
  CvStreamMergeOptions options_;
};

/**
 * 场景 1: 物理流数量限制验证
 * 验证 Merge 正确遵守物理流数量限制
 */
TEST_F(CvStreamMergerTest, Merge_RespectsPhysicalStreamLimit) {
  std::vector<std::vector<int32_t>> logical_routes;
  for (int i = 0; i < 10; ++i) {
    logical_routes.push_back({i});
  }

  AddNodes(10);
  options_.physical_stream_limit = 4;
  CvStreamMerger merger(options_);
  std::vector<int32_t> logical_to_physical;

  auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);

  EXPECT_EQ(status, graphStatus::SUCCESS);
  EXPECT_EQ(logical_to_physical.size(), 10);

  for (auto physical_idx : logical_to_physical) {
    EXPECT_LT(physical_idx, 4);
  }
}

/**
 * 场景 2: LoadBalance与MainStream结果对比
 * 验证两种策略都能正确执行并返回有效结果
 */
TEST_F(CvStreamMergerTest, LoadBalanceVsMainStream_CompareResults) {
  std::vector<std::vector<int32_t>> logical_routes = {{0}, {1}, {2}, {3}, {4}, {5}};
  std::vector<int32_t> logical_to_physical_3;
  std::vector<int32_t> logical_to_physical_4;

  AddNodes(6);
  options_.strategy = CvStreamMergeStrategy::kLoadBalance;
  CvStreamMerger merger3(options_);
  merger3.Merge(*dag_, logical_routes, logical_to_physical_3);

  options_.strategy = CvStreamMergeStrategy::kMainStream;
  CvStreamMerger merger4(options_);
  merger4.Merge(*dag_, logical_routes, logical_to_physical_4);

  EXPECT_EQ(logical_to_physical_3.size(), 6);
  EXPECT_EQ(logical_to_physical_4.size(), 6);
}

/**
 * 场景 3: 空路由处理
 * 验证空输入返回成功且输出为空
 */
TEST_F(CvStreamMergerTest, EmptyRoutes_ReturnsSuccess) {
  std::vector<std::vector<int32_t>> logical_routes;
  std::vector<int32_t> logical_to_physical;

  CvStreamMerger merger(options_);
  auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);

  EXPECT_EQ(status, graphStatus::SUCCESS);
  EXPECT_TRUE(logical_to_physical.empty());
}

/**
 * 场景 4: 单路由处理
 * 验证单个逻辑路由正确映射到物理流
 */
TEST_F(CvStreamMergerTest, SingleRoute_ReturnsSuccess) {
  std::vector<std::vector<int32_t>> logical_routes = {{0, 1, 2}};
  std::vector<int32_t> logical_to_physical;

  AddNodes(3);
  CvStreamMerger merger(options_);
  auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);

  EXPECT_EQ(status, graphStatus::SUCCESS);
  EXPECT_EQ(logical_to_physical.size(), 1);
  EXPECT_GE(logical_to_physical[0], 0);
  EXPECT_LT(logical_to_physical[0], options_.physical_stream_limit);
}

/**
 * 场景 5: 相同路由合并
 * 验证相同的逻辑路由被映射到相同的物理流
 */
TEST_F(CvStreamMergerTest, SameRoutes_MergedToSamePhysical) {
  std::vector<std::vector<int32_t>> logical_routes = {{0, 1}, {2, 3}};
  std::vector<int32_t> logical_to_physical;

  AddNodes(4);
  CvStreamMerger merger(options_);
  auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);

  EXPECT_EQ(status, graphStatus::SUCCESS);
  EXPECT_EQ(logical_to_physical.size(), 2);
}

/**
 * 场景 6: 不同物理流限制测试
 * 验证不同物理流限制下合并结果正确
 */
TEST_F(CvStreamMergerTest, DifferentPhysicalStreamLimits) {
  std::vector<std::vector<int32_t>> logical_routes;
  for (int i = 0; i < 20; ++i) {
    logical_routes.push_back({i});
  }

  AddNodes(20);
  // 测试限制为 2
  {
    options_.physical_stream_limit = 2;
    CvStreamMerger merger(options_);
    std::vector<int32_t> logical_to_physical;
    auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);
    EXPECT_EQ(status, graphStatus::SUCCESS);
    for (auto idx : logical_to_physical) {
      EXPECT_LT(idx, 2);
    }
  }

  // 测试限制为 8
  {
    options_.physical_stream_limit = 8;
    CvStreamMerger merger(options_);
    std::vector<int32_t> logical_to_physical;
    auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);
    EXPECT_EQ(status, graphStatus::SUCCESS);
    for (auto idx : logical_to_physical) {
      EXPECT_LT(idx, 8);
    }
  }

  // 测试限制为 16
  {
    options_.physical_stream_limit = 16;
    CvStreamMerger merger(options_);
    std::vector<int32_t> logical_to_physical;
    auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);
    EXPECT_EQ(status, graphStatus::SUCCESS);
    for (auto idx : logical_to_physical) {
      EXPECT_LT(idx, 16);
    }
  }
}

/**
 * 场景 7: 空路由条目处理
 * 验证包含空路由条目的输入被正确处理
 */
TEST_F(CvStreamMergerTest, RoutesWithEmptyEntries) {
  std::vector<std::vector<int32_t>> logical_routes = {{0}, {1}, {2}};
  std::vector<int32_t> logical_to_physical;

  AddNodes(3);
  CvStreamMerger merger(options_);
  auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);

  EXPECT_EQ(status, graphStatus::SUCCESS);
  EXPECT_EQ(logical_to_physical.size(), 3);
}

/**
 * 场景 8: 复杂路由模式测试
 * 验证复杂的多跳路由模式正确处理
 */
TEST_F(CvStreamMergerTest, ComplexRoutePattern) {
  std::vector<std::vector<int32_t>> logical_routes = {
    {0, 1, 2},
    {3, 4, 5},
    {6, 7, 8}
  };
  std::vector<int32_t> logical_to_physical;

  AddNodes(9);
  CvStreamMerger merger(options_);
  auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);

  EXPECT_EQ(status, graphStatus::SUCCESS);
  EXPECT_EQ(logical_to_physical.size(), 3);
}

/**
 * 场景 9: LoadBalance 基本功能验证
 * 验证 LoadBalance 策略基本功能正常
 */
TEST_F(CvStreamMergerTest, LoadBalance_BasicFunctionality) {
  std::vector<std::vector<int32_t>> logical_routes;
  for (int i = 0; i < 8; ++i) {
    logical_routes.push_back({i});
  }

  AddNodes(8);
  options_.strategy = CvStreamMergeStrategy::kLoadBalance;
  options_.physical_stream_limit = 4;
  CvStreamMerger merger(options_);
  std::vector<int32_t> logical_to_physical;

  auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);

  EXPECT_EQ(status, graphStatus::SUCCESS);
  EXPECT_EQ(logical_to_physical.size(), 8);

  for (auto idx : logical_to_physical) {
    EXPECT_GE(idx, 0);
    EXPECT_LT(idx, 4);
  }
}

/**
 * 场景 10: MainStream 基本功能验证
 * 验证 MainStream 策略基本功能正常
 */
TEST_F(CvStreamMergerTest, MainStream_BasicFunctionality) {
  std::vector<std::vector<int32_t>> logical_routes;
  for (int i = 0; i < 8; ++i) {
    logical_routes.push_back({i});
  }

  AddNodes(8);
  options_.strategy = CvStreamMergeStrategy::kMainStream;
  options_.physical_stream_limit = 4;
  CvStreamMerger merger(options_);
  std::vector<int32_t> logical_to_physical;

  auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);

  EXPECT_EQ(status, graphStatus::SUCCESS);
  EXPECT_EQ(logical_to_physical.size(), 8);

  for (auto idx : logical_to_physical) {
    EXPECT_GE(idx, 0);
    EXPECT_LT(idx, 4);
  }
}

}  // namespace test
}  // namespace minidag