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
#include "common/autofuse_backend_spec_api.h"
#include "autofuse_backend_spec_stub.h"
#include "mmpa/mmpa_api.h"

namespace {
class AutofuseOpenST : public testing::Test {
 protected:
  void SetUp() override {
    mmSetEnv("AUTOFUSE_FLAGS", "", 1);
    ge::ResetAutofuseBackendSpec();
  }
  void TearDown() override {
    mmSetEnv("AUTOFUSE_FLAGS", "--enable_autofuse=false", 1);
    ge::ResetAutofuseBackendSpec();
  }
};

TEST_F(AutofuseOpenST, BackendSpecNull_ReturnsFalse) {
  ge::SetAutofuseBackendSpecNull();
  EXPECT_FALSE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenST, BackendSpecNull_IgnoresExplicitEnable) {
  ge::SetAutofuseBackendSpecNull();
  mmSetEnv("AUTOFUSE_FLAGS", "--enable_autofuse=true", 1);
  EXPECT_FALSE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenST, ExplicitDisable_ReturnsFalse) {
  mmSetEnv("AUTOFUSE_FLAGS", "--enable_autofuse=false", 1);
  EXPECT_FALSE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenST, ExplicitEnable_ReturnsTrue) {
  mmSetEnv("AUTOFUSE_FLAGS", "--enable_autofuse=true", 1);
  EXPECT_TRUE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenST, DefaultEnabled_ReturnsTrue) {
  EXPECT_TRUE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenST, DefaultDisabled_NotEnabled_ReturnsFalse) {
  ge::SetAutofuseBackendSpecDefaultEnabled(false);
  EXPECT_FALSE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenST, ExplicitEnable_OverridesDefaultDisabled) {
  ge::SetAutofuseBackendSpecDefaultEnabled(false);
  mmSetEnv("AUTOFUSE_FLAGS", "--enable_autofuse=true", 1);
  EXPECT_TRUE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenST, ExplicitDisable_OverridesDefaultEnabled) {
  mmSetEnv("AUTOFUSE_FLAGS", "--enable_autofuse=false", 1);
  EXPECT_FALSE(ge::IsAutofuseOpen());
}

TEST_F(AutofuseOpenST, DisableTakesPriorityOverEnable) {
  mmSetEnv("AUTOFUSE_FLAGS", "--enable_autofuse=false;--enable_autofuse=true", 1);
  EXPECT_FALSE(ge::IsAutofuseOpen());
}
}  // namespace
