/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl_rt.h"
#include "ge/ge_api_v2.h"
#include <iostream>
#include <map>

int main() {
  const std::string kDeviceId = "0";

  aclError acl_ret = aclInit(nullptr);
  if (acl_ret != ACL_SUCCESS) {
    std::cerr << "[Error] aclInit failed, aclError=" << acl_ret << std::endl;
    return -1;
  }

  std::map<ge::AscendString, ge::AscendString> options = {
    {"ge.exec.deviceId", kDeviceId.c_str()},
    {"ge.graphRunMode", "0"}
  };
  ge::Status ge_ret = ge::GEInitializeV2(options);
  if (ge_ret != ge::SUCCESS) {
    std::cerr << "[Error] GEInitializeV2 failed, status=" << ge_ret << std::endl;
    (void)aclFinalize();
    return -1;
  }
  std::cout << "[Info] GEInitializeV2 succeeded (deviceId=" << kDeviceId << ")" << std::endl;

  ge_ret = ge::GEFinalizeV2();
  if (ge_ret != ge::SUCCESS) {
    std::cerr << "[Error] GEFinalizeV2 failed, status=" << ge_ret << std::endl;
    (void)aclFinalize();
    return -1;
  }
  std::cout << "[Info] GEFinalizeV2 succeeded" << std::endl;

  acl_ret = aclrtSetDevice(std::stoi(kDeviceId));
  if (acl_ret != ACL_SUCCESS) {
    std::cerr << "[Error] aclrtSetDevice failed, aclError=" << acl_ret << std::endl;
    (void)aclFinalize();
    return -1;
  }
  std::cout << "[Info] aclrtSetDevice(" << kDeviceId << ") succeeded" << std::endl;

  acl_ret = aclFinalize();
  if (acl_ret != ACL_SUCCESS) {
    std::cerr << "[Error] aclFinalize failed, aclError=" << acl_ret << std::endl;
    return -1;
  }
  std::cout << "[Info] aclFinalize succeeded" << std::endl;

  std::cout << "[Info] All done." << std::endl;
  return 0;
}
