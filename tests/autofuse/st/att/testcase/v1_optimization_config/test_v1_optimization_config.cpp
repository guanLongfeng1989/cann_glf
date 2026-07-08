/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "api_perf_register/ascendc_api_perf.h"
#include "api_perf_register/v1/perf_param_v1.h"
#include "base/att_const_values.h"

using namespace att;
using namespace ge::sym;

class STestV1OptimizationConfig : public ::testing::Test {};

namespace {
NodeDetail MakeLoadStoreNode(const std::string &name) {
  NodeDetail node;
  node.name = name;
  node.input_dtype = {kFloat32};
  node.output_dtype = {kFloat32};
  node.repeats = {CreateExpr(16)};
  node.input_dims = {CreateExpr("s0"), CreateExpr(16)};
  node.gm_stride = CreateExpr(1);
  return node;
}

void CheckCacheLineConfig(const std::vector<CacheLineConfig> &configs, CacheLineDirection direction) {
  ASSERT_EQ(configs.size(), 1UL);
  EXPECT_EQ(configs[0].node_name, "v1_load_store");
  EXPECT_EQ(Str(configs[0].cache_line_expr), "64");
  EXPECT_EQ(configs[0].cache_line_size, 512U);
  EXPECT_EQ(configs[0].direction, direction);
  EXPECT_EQ(Str(configs[0].solver_cache_line_expr), "(64 * s0)");
}
}  // namespace

TEST_F(STestV1OptimizationConfig, default_config_matches_selected_optimizations) {
  TilingScheduleConfigTableV1 config_table;
  const auto trade_off_config = config_table.GetTradeOffConfig();

  EXPECT_TRUE(config_table.IsEnableCacheLineCheck());
  EXPECT_TRUE(trade_off_config.is_enable);
  EXPECT_EQ(Str(trade_off_config.ub_ratio), "0.2");
  EXPECT_EQ(Str(trade_off_config.core_num_ratio), "0.4");
  EXPECT_EQ(config_table.GetCacheLineSize(), 512U);
  EXPECT_FALSE(config_table.IsCoreNumThresholdPenaltyEnable());
  EXPECT_DOUBLE_EQ(config_table.GetUbThresholdPerfValEffect(), 0.19);
}

TEST_F(STestV1OptimizationConfig, load_store_generates_cache_line_config) {
  auto load_perf = GetAscendCPerfFunc(kLoad);
  auto store_perf = GetAscendCPerfFunc(kStore);
  ASSERT_NE(load_perf, nullptr);
  ASSERT_NE(store_perf, nullptr);

  std::vector<CacheLineConfig> load_configs;
  PerfOutputInfo load_perf_info;
  load_perf_info.cache_line_config = &load_configs;
  EXPECT_EQ(load_perf(MakeLoadStoreNode("v1_load_store"), load_perf_info), ge::SUCCESS);
  CheckCacheLineConfig(load_configs, CacheLineDirection::kGmToUb);

  std::vector<CacheLineConfig> store_configs;
  PerfOutputInfo store_perf_info;
  store_perf_info.cache_line_config = &store_configs;
  EXPECT_EQ(store_perf(MakeLoadStoreNode("v1_load_store"), store_perf_info), ge::SUCCESS);
  CheckCacheLineConfig(store_configs, CacheLineDirection::kUbToGm);
}
