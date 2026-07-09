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

#include <exception>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>

#include "ge/ge_api.h"

namespace {
void PrintUsage(const char *program) {
  std::cout << "Usage:\n"
            << "  " << program << " dump\n"
            << "  " << program << " bench [repeat_count] [warmup_count]\n";
}

bool ParseSize(const char *arg, size_t &value) {
  try {
    size_t pos = 0U;
    const auto parsed = std::stoull(arg, &pos);
    if (arg[pos] != '\0') {
      return false;
    }
    value = static_cast<size_t>(parsed);
    return true;
  } catch (const std::exception &) {
    return false;
  }
}
}  // namespace

int main(int argc, char **argv) {
  const std::string command = (argc < 2) ? "dump" : argv[1];
  if (command == "dump") {
    es_showcase::DumpMatmulTransposeConstGraphs();
    std::cout << "Dump before-pass and after-pass graphs finished" << std::endl;
    return 0;
  }

  if (command == "bench" || command == "run") {
    size_t repeat_count = 1000U;
    size_t warmup_count = 5U;
    const char *device_id = std::getenv("ASCEND_DEVICE_ID");
    if (device_id == nullptr) {
      device_id = "0";
    }
    if ((argc >= 3) && !ParseSize(argv[2], repeat_count)) {
      std::cerr << "Invalid repeat_count: " << argv[2] << std::endl;
      PrintUsage(argv[0]);
      return -1;
    }
    if ((argc >= 4) && !ParseSize(argv[3], warmup_count)) {
      std::cerr << "Invalid warmup_count: " << argv[3] << std::endl;
      PrintUsage(argv[0]);
      return -1;
    }

    std::map<ge::AscendString, ge::AscendString> config = {
        {"ge.exec.deviceId", device_id},
        {"ge.graphRunMode", "0"},
    };
    const auto init_ret = ge::GEInitialize(config);
    if (init_ret != ge::SUCCESS) {
      std::cerr << "GEInitialize failed, ret: " << init_ret << std::endl;
      return -1;
    }
    const int result = es_showcase::BenchmarkMatmulTransposeConst(repeat_count, warmup_count);
    const auto finalize_ret = ge::GEFinalize();
    if (finalize_ret != ge::SUCCESS) {
      std::cerr << "GEFinalize failed, ret: " << finalize_ret << std::endl;
      return -1;
    }
    return result;
  }

  PrintUsage(argv[0]);
  return -1;
}
