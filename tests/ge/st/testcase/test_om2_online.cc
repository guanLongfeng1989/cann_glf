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

#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "common/env_path.h"
#include "common/om2/om2_model_data.h"
#include "common/om2/om2_utils.h"
#include "common/path_utils.h"
#include "framework/common/helper/om2_package_helper.h"
#include "graph/ge_local_context.h"
#include "graph/utils/graph_utils.h"
#include "graph/graph.h"
#include "graph/op_desc.h"
#include "graph/utils/file_utils.h"
#include "init_ge.h"
#include "mmpa/mmpa_api.h"
#include "common/model/ge_root_model.h"

#include "ge_runtime_stub/include/common/share_graph.h"
#include "ge_runtime_stub/include/faker/aicore_taskdef_faker.h"
#include "ge_runtime_stub/include/faker/ge_model_builder.h"

namespace ge {
namespace {

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char *name, const char *value) : name_(name) {
    const char *old_value = getenv(name);
    if (old_value != nullptr) {
      old_value_ = old_value;
      has_old_value_ = true;
    }
    (void)setenv(name, value, 1);
  }

  ~ScopedEnvVar() {
    if (has_old_value_) {
      (void)setenv(name_.c_str(), old_value_.c_str(), 1);
      return;
    }
    (void)unsetenv(name_.c_str());
  }

 private:
  std::string name_;
  std::string old_value_;
  bool has_old_value_ = false;
};

GeRootModelPtr CreateSimpleGeRootModel() {
  auto compute_graph = std::make_shared<ComputeGraph>("test_graph");
  auto data_op = std::make_shared<OpDesc>("data1", "Data");
  data_op->AddInputDesc(GeTensorDesc(GeShape({2, 16}), FORMAT_ND, DT_FLOAT));
  data_op->AddOutputDesc(GeTensorDesc(GeShape({2, 16}), FORMAT_ND, DT_FLOAT));
  auto data_node = compute_graph->AddNode(data_op);

  auto output_op = std::make_shared<OpDesc>("output1", "NetOutput");
  output_op->AddInputDesc(GeTensorDesc(GeShape({2, 16}), FORMAT_ND, DT_FLOAT));
  auto output_node = compute_graph->AddNode(output_op);

  (void)ge::GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), output_node->GetInDataAnchor(0));

  auto ge_root_model = std::make_shared<GeRootModel>();
  (void)ge_root_model->Initialize(compute_graph);
  auto ge_model = std::make_shared<GeModel>();
  ge_model->SetGraph(compute_graph);
  ge_root_model->SetSubgraphInstanceNameToModel(compute_graph->GetName(), ge_model);
  return ge_root_model;
}
}  // namespace

class Om2OnlineSessionTest : public testing::Test {
 protected:
  void SetUp() override {
    test_work_dir_ = EnvPath().GetOrCreateCaseTmpPath("Om2OnlineSessionTest");
    setenv("ASCEND_WORK_PATH", test_work_dir_.c_str(), 1);
    const auto ascend_install_path = EnvPath().GetAscendInstallPath();
    setenv("ASCEND_HOME_PATH", ascend_install_path.c_str(), 1);
  }

  void TearDown() override {
    unsetenv("ASCEND_WORK_PATH");
    unsetenv("ASCEND_HOME_PATH");
    unsetenv("ENABLE_RUNTIME_OM2");
    std::error_code ec;
    (void)std::filesystem::remove_all(test_work_dir_, ec);
  }

  std::string test_work_dir_;
};

// Test: OM2 online mode detection via env var
TEST_F(Om2OnlineSessionTest, Om2ModeDetection) {
  unsetenv("ENABLE_RUNTIME_OM2");
  EXPECT_FALSE(IsOm2OnlineMode());

  setenv("ENABLE_RUNTIME_OM2", "1", 1);
  EXPECT_TRUE(IsOm2OnlineMode());

  unsetenv("ENABLE_RUNTIME_OM2");
  EXPECT_FALSE(IsOm2OnlineMode());
}

// Test: GeRootModel OM2 data lifecycle
TEST_F(Om2OnlineSessionTest, GeRootModel_Om2DataLifecycle) {
  auto ge_root_model = CreateSimpleGeRootModel();
  ASSERT_NE(ge_root_model, nullptr);

  // Initially no OM2 data
  EXPECT_FALSE(ge_root_model->HasOm2ModelData());

  // Set OM2 data
  auto om2_data = std::make_shared<gert::Om2ModelData>();
  om2_data->model_meta.model_name = "test_model";
  om2_data->model_meta.work_size = 2048U;
  ge_root_model->SetOm2ModelData(om2_data);

  EXPECT_TRUE(ge_root_model->HasOm2ModelData());
  EXPECT_EQ(ge_root_model->GetOm2ModelData().model_meta.model_name, "test_model");
  EXPECT_EQ(ge_root_model->GetOm2ModelData().model_meta.work_size, 2048U);

  // Clear OM2 data
  ge_root_model->SetOm2ModelData(nullptr);
  EXPECT_FALSE(ge_root_model->HasOm2ModelData());
}

// Test: Om2ModelData structure integrity
TEST_F(Om2OnlineSessionTest, Om2ModelData_StructureIntegrity) {
  gert::Om2ModelData model_data;

  model_data.program_body.so_artifact.file_name = "libtest.so";
  model_data.program_body.so_artifact.data = {0x7f, 0x45, 0x4c, 0x46};

  // Populate model meta
  model_data.model_meta.model_name = "test_model";
  model_data.model_meta.root_graph_name = "root_graph";
  model_data.model_meta.work_size = 4096U;

  // Populate kernel binaries
  gert::Om2KernelBinary kernel;
  kernel.name = "test_kernel";
  kernel.data = {0x01, 0x02, 0x03};
  model_data.kernel_binaries.push_back(kernel);

  model_data.constants_data.weight_data = {0xAA, 0xBB, 0xCC, 0xDD};

  EXPECT_EQ(model_data.program_body.so_artifact.file_name, "libtest.so");
  EXPECT_EQ(model_data.program_body.so_artifact.data.size(), 4U);
  EXPECT_EQ(model_data.model_meta.work_size, 4096U);
  EXPECT_EQ(model_data.kernel_binaries.size(), 1U);
  EXPECT_EQ(model_data.kernel_binaries[0].name, "test_kernel");
  EXPECT_EQ(model_data.constants_data.weight_data.size(), 4U);
}

// Test: Multiple GeRootModel instances with OM2 data
TEST_F(Om2OnlineSessionTest, MultipleGeRootModels_IndependentOm2Data) {
  auto model1 = CreateSimpleGeRootModel();
  auto model2 = CreateSimpleGeRootModel();
  ASSERT_NE(model1, nullptr);
  ASSERT_NE(model2, nullptr);

  auto data1 = std::make_shared<gert::Om2ModelData>();
  data1->model_meta.model_name = "model_1";
  model1->SetOm2ModelData(data1);

  auto data2 = std::make_shared<gert::Om2ModelData>();
  data2->model_meta.model_name = "model_2";
  model2->SetOm2ModelData(data2);

  // Each model has its own independent OM2 data
  EXPECT_TRUE(model1->HasOm2ModelData());
  EXPECT_TRUE(model2->HasOm2ModelData());
  EXPECT_EQ(model1->GetOm2ModelData().model_meta.model_name, "model_1");
  EXPECT_EQ(model2->GetOm2ModelData().model_meta.model_name, "model_2");

  // Clearing one doesn't affect the other
  model1->SetOm2ModelData(nullptr);
  EXPECT_FALSE(model1->HasOm2ModelData());
  EXPECT_TRUE(model2->HasOm2ModelData());
}

// Test: Om2ModelData shared_ptr semantics (Fork scenario)
TEST_F(Om2OnlineSessionTest, Om2ModelData_SharedPtrFork) {
  auto ge_root_model = CreateSimpleGeRootModel();
  ASSERT_NE(ge_root_model, nullptr);

  auto om2_data = std::make_shared<gert::Om2ModelData>();
  om2_data->model_meta.model_name = "shared_model";
  om2_data->constants_data.weight_data = {0x01, 0x02, 0x03};
  ge_root_model->SetOm2ModelData(om2_data);

  // Simulate fork: shared_ptr copy
  auto forked_data = om2_data;  // shared_ptr copy, same underlying data

  EXPECT_TRUE(ge_root_model->HasOm2ModelData());
  EXPECT_EQ(forked_data->model_meta.model_name, "shared_model");
  EXPECT_EQ(forked_data->constants_data.weight_data.size(), 3U);

  // Both point to the same data
  EXPECT_EQ(&ge_root_model->GetOm2ModelData(), forked_data.get());
}

}  // namespace ge
