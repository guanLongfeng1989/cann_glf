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
#include <string>

#include "api/aclgrph/option_utils.h"
#include "graph/optimize/autofuse/autofuse/common/autofuse_backend_spec_api.h"
#include "autofuse_backend_spec_stub.h"

namespace {
class AutofuseOpenUT : public testing::Test {
 protected:
  void SetUp() override {
    unsetenv("AUTOFUSE_FLAGS");
    ge::ResetAutofuseBackendSpec();
  }
  void TearDown() override {
    unsetenv("AUTOFUSE_FLAGS");
    ge::ResetAutofuseBackendSpec();
  }
};
}  // namespace

TEST_F(AutofuseOpenUT, BackendSpecNull_ReturnsFalse) {
  ge::SetAutofuseBackendSpecNull();
  EXPECT_FALSE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenUT, BackendSpecNull_IgnoresExplicitEnable) {
  ge::SetAutofuseBackendSpecNull();
  setenv("AUTOFUSE_FLAGS", "--enable_autofuse=true", 1);
  EXPECT_FALSE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenUT, ExplicitDisable_ReturnsFalse) {
  setenv("AUTOFUSE_FLAGS", "--enable_autofuse=false", 1);
  EXPECT_FALSE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenUT, ExplicitEnable_ReturnsTrue) {
  setenv("AUTOFUSE_FLAGS", "--enable_autofuse=true", 1);
  EXPECT_TRUE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenUT, DefaultEnabled_ReturnsTrue) {
  EXPECT_TRUE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenUT, DefaultDisabled_NotEnabled_ReturnsFalse) {
  ge::SetAutofuseBackendSpecDefaultEnabled(false);
  EXPECT_FALSE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenUT, ExplicitEnable_OverridesDefaultDisabled) {
  ge::SetAutofuseBackendSpecDefaultEnabled(false);
  setenv("AUTOFUSE_FLAGS", "--enable_autofuse=true", 1);
  EXPECT_TRUE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenUT, ExplicitDisable_OverridesDefaultEnabled) {
  setenv("AUTOFUSE_FLAGS", "--enable_autofuse=false", 1);
  EXPECT_TRUE(ge::IsAutofuseOpen() == false);
}

TEST_F(AutofuseOpenUT, IsDisableAutofuse_True) {
  setenv("AUTOFUSE_FLAGS", "--enable_autofuse=false", 1);
  EXPECT_TRUE(ge::IsDisableAutofuse());
}

TEST_F(AutofuseOpenUT, IsDisableAutofuse_False) {
  setenv("AUTOFUSE_FLAGS", "--enable_autofuse=true", 1);
  EXPECT_FALSE(ge::IsDisableAutofuse());
}

TEST_F(AutofuseOpenUT, IsEnableAutofuse_True) {
  setenv("AUTOFUSE_FLAGS", "--enable_autofuse=true", 1);
  EXPECT_TRUE(ge::IsEnableAutofuse());
}

TEST_F(AutofuseOpenUT, IsEnableAutofuse_False) {
  setenv("AUTOFUSE_FLAGS", "--enable_autofuse=false", 1);
  EXPECT_FALSE(ge::IsEnableAutofuse());
}
