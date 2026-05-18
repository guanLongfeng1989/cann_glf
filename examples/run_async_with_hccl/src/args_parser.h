/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ARGS_PARSER_H
#define ARGS_PARSER_H

#include <string>
#include <vector>
#include "model_inference.h"

namespace gerec {
struct Args {
  std::string model_path;
  ModelType model_type;
  std::vector<gert::StorageShape> input_shapes;
  std::vector<gert::StorageShape> output_shapes;
  int64_t device_id{0L};
  bool is_static_model{true};
  int64_t rank_size{1L};
  bool help{false};
};

bool ParseArgs(Args &args, int argc, char **argv);
void PrintHelpInfo();
}


#endif