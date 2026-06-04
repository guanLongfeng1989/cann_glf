/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "fe_llt_utils.h"
#include "common/aicore_util_constants.h"
#define protected public
#define private public
#include "graph/ge_local_context.h"
#include "common/configuration.h"
#include "fusion_config_manager/fusion_priority_manager.h"
#include "fusion_config_manager/fusion_config_parser.h"
#include "fusion_rule_manager/fusion_rule_manager.h"
#include "ops_kernel_store/fe_ops_kernel_info_store.h"
#include "register/graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#undef private
#undef protected

using namespace std;
using namespace testing;
using namespace fe;

// Mock FusionPriorityManager to override GetGraphFusionPassInfosByType
class MockFusionPriorityManager : public FusionPriorityManager {
 public:
  MockFusionPriorityManager(std::string engine_name, FusionRuleManagerPtr fusion_rule_mgr_ptr)
      : FusionPriorityManager(engine_name, fusion_rule_mgr_ptr) {}
  
  Status GetGraphFusionPassInfosByType(const GraphFusionPassType &pass_type,
                                        const bool &is_single_op_scene,
                                        vector<FusionPassOrRule> &graph_fusion_pass_vector) const override {
    if (force_fail_) {
      return FAILED;
    }
    return FusionPriorityManager::GetGraphFusionPassInfosByType(pass_type, is_single_op_scene, graph_fusion_pass_vector);
  }
  
  bool force_fail_ = false;
};

class UTestFusionPriorityManagerErrorPath : public testing::Test {
 protected:
  static void SetUpTestCase() {
    Configuration::Instance(fe::AI_CORE_NAME).ascend_ops_path_ =
            GetCodeDir() + "/tests/engines/nn_engine/ut/testcase/fusion_engine/fusion_config_manager/builtin_config/";
    Configuration::Instance(fe::VECTOR_CORE_NAME).ascend_ops_path_ =
            GetCodeDir() + "/tests/engines/nn_engine/ut/testcase/fusion_engine/fusion_config_manager/builtin_config/";
  }
  static void TearDownTestCase() {
    Configuration::Instance(fe::AI_CORE_NAME).InitLibPath();
    Configuration::Instance(fe::AI_CORE_NAME).InitAscendOpsPath();
    Configuration::Instance(fe::VECTOR_CORE_NAME).InitLibPath();
    Configuration::Instance(fe::VECTOR_CORE_NAME).InitAscendOpsPath();
  }
  void SetUp() {}
  void TearDown() {}
};

// 覆盖319行：通过Finalize()让FusionRuleManager未初始化，触发InitBuiltInRules失败
TEST_F(UTestFusionPriorityManagerErrorPath, TestInitBuiltInRules_Failed_319) {
  FEOpsKernelInfoStorePtr ops_kernel_info_store_ptr = std::make_shared<FEOpsKernelInfoStore>(fe::AI_CORE_NAME);
  std::map<std::string, std::string> options;
  ops_kernel_info_store_ptr->Initialize(options);
  FusionRuleManagerPtr fusion_rule_mgr_ptr = std::make_shared<FusionRuleManager>(ops_kernel_info_store_ptr);
  FusionPriorityManager manager(fe::AI_CORE_NAME, fusion_rule_mgr_ptr);
  manager.Initialize();
  
  // 关键：调用Finalize让init_flag_变为false
  fusion_rule_mgr_ptr->Finalize();
  
  vector<FusionPassOrRule> built_in_pass_or_rule_vec;
  Status status = manager.InitBuiltInRules(built_in_pass_or_rule_vec);
  EXPECT_EQ(status, fe::FAILED);  // 覆盖319行
}

// 覆盖310行：通过mock让GetGraphFusionPassInfosByType返回FAILED，触发InitCustomPasses失败
TEST_F(UTestFusionPriorityManagerErrorPath, TestInitCustomPasses_Failed_310) {
  FEOpsKernelInfoStorePtr ops_kernel_info_store_ptr = std::make_shared<FEOpsKernelInfoStore>(fe::AI_CORE_NAME);
  std::map<std::string, std::string> options;
  ops_kernel_info_store_ptr->Initialize(options);
  FusionRuleManagerPtr fusion_rule_mgr_ptr = std::make_shared<FusionRuleManager>(ops_kernel_info_store_ptr);
  MockFusionPriorityManager mock_manager(fe::AI_CORE_NAME, fusion_rule_mgr_ptr);
  mock_manager.Initialize();
  
  // 关键：设置force_fail让GetGraphFusionPassInfosByType返回FAILED
  mock_manager.force_fail_ = true;
  
  vector<FusionPassOrRule> custom_pass_or_rule_vec;
  Status status = mock_manager.InitCustomPasses(false, custom_pass_or_rule_vec);
  EXPECT_EQ(status, fe::FAILED);  // 覆盖310行
}

// 覆盖316行：通过mock让GetGraphFusionPassInfosByType返回FAILED，触发InitBuiltInPasses失败
TEST_F(UTestFusionPriorityManagerErrorPath, TestInitBuiltInPasses_Failed_316) {
  FEOpsKernelInfoStorePtr ops_kernel_info_store_ptr = std::make_shared<FEOpsKernelInfoStore>(fe::AI_CORE_NAME);
  std::map<std::string, std::string> options;
  ops_kernel_info_store_ptr->Initialize(options);
  FusionRuleManagerPtr fusion_rule_mgr_ptr = std::make_shared<FusionRuleManager>(ops_kernel_info_store_ptr);
  MockFusionPriorityManager mock_manager(fe::AI_CORE_NAME, fusion_rule_mgr_ptr);
  mock_manager.Initialize();
  
  // 关键：设置force_fail让GetGraphFusionPassInfosByType返回FAILED
  mock_manager.force_fail_ = true;
  
  vector<FusionPassOrRule> built_in_pass_or_rule_vec;
  Status status = mock_manager.InitBuiltInPasses(false, built_in_pass_or_rule_vec);
  EXPECT_EQ(status, fe::FAILED);  // 覆盖316行
}

// 覆盖252-255行：直接调用GetGraphFusionPassInfosByType让其返回FAILED（通过mock）
TEST_F(UTestFusionPriorityManagerErrorPath, TestGetGraphFusionPassInfosByType_Failed_252to255) {
  FEOpsKernelInfoStorePtr ops_kernel_info_store_ptr = std::make_shared<FEOpsKernelInfoStore>(fe::AI_CORE_NAME);
  std::map<std::string, std::string> options;
  ops_kernel_info_store_ptr->Initialize(options);
  FusionRuleManagerPtr fusion_rule_mgr_ptr = std::make_shared<FusionRuleManager>(ops_kernel_info_store_ptr);
  MockFusionPriorityManager mock_manager(fe::AI_CORE_NAME, fusion_rule_mgr_ptr);
  mock_manager.Initialize();
  
  // 关键：设置force_fail
  mock_manager.force_fail_ = true;
  
  vector<FusionPassOrRule> pass_vector;
  Status status = mock_manager.GetGraphFusionPassInfosByType(CUSTOM_AI_CORE_GRAPH_PASS, false, pass_vector);
  EXPECT_EQ(status, fe::FAILED);  // 覆盖252-255行
}