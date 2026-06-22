/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "src/es_showcase.h"

#include <iostream>
#include <map>
#include <string>

#include "ge/ge_api.h"

int main(int argc, char **argv) {
  if (argc < 2) {
    es_showcase::MakeHostCpuShapeGraphByEsAndDump();
    return 0;
  }

  const std::string command = argv[1];
  if (command == "dump") {
    es_showcase::MakeHostCpuShapeGraphByEsAndDump();
    return 0;
  }

  if (command == "run") {
    std::map<ge::AscendString, ge::AscendString> config = {
        {"ge.exec.deviceId", "0"},
        {"ge.graphRunMode", "0"}};
    const auto ret = ge::GEInitialize(config);
    if (ret != ge::SUCCESS) {
      std::cerr << "GE 初始化失败" << std::endl;
      return -1;
    }

    const int result = es_showcase::MakeHostCpuShapeGraphByEsAndRun();
    ge::GEFinalize();
    std::cout << "执行结束" << std::endl;
    return result;
  }

  std::cout << "错误: 未知命令 '" << command << "'" << std::endl;
  return -1;
}
