/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "args_parser.h"
#include <acl.h>
#include <getopt.h>
#include <iostream>

namespace gerec {
namespace {
std::vector<std::string> Split(const std::string &str, const std::string &pattern) {
  std::vector<std::string> res_vec;
  if (str.empty()) {
    return res_vec;
  }
  std::string str_and_pattern = str + pattern;
  size_t pos = str_and_pattern.find(pattern);
  size_t size = str_and_pattern.size();
  while (pos != std::string::npos) {
    std::string sub_str = str_and_pattern.substr(0, pos);
    res_vec.push_back(sub_str);
    str_and_pattern = str_and_pattern.substr(pos + pattern.size(), size);
    pos = str_and_pattern.find(pattern);
  }
  return res_vec;
}
bool ParserStorageShapes(const std::string &shapes_strs, std::vector<gert::StorageShape> &results) {
  auto shapes_str_vec = Split(shapes_strs, ";");
  results.resize(shapes_str_vec.size());
  for (const auto &str : shapes_str_vec) {
    auto shape_pair = Split(str, ":");
    if (shape_pair.size() != 2) {
      std::cerr << "shape_str is invalid" << std::endl;
      return false;
    }
    auto index = std::stoll(shape_pair[0]);
    if (index >= results.size()) {
      std::cerr << "shape_str is invalid" << std::endl;
      return false;
    }
    // Shape的字符串至少有2个[]字符, 校验shape是否由[]包括
    auto shape_str = shape_pair[1];
    if (shape_str.length() < 2 || shape_str.front() != '[' || shape_str.back() != ']') {
      std::cerr << "shape_str is invalid" << std::endl;
      return false;
    }
    // 去除中括号
    auto shape_dims_str = shape_str.substr(1, shape_str.length() - 2);
    auto dim_strs = Split(shape_dims_str, ",");
    gert::Shape shape;
    shape.SetDimNum(0UL);
    for (auto &str : dim_strs) {
      if (str.empty()) {
        continue;
      }
      int64_t dim = std::stoll(str);
      if (dim < 0) {
        std::cerr << "shape_str is invalid, shape cannot be -1" << std::endl;
        return false;
      }
      shape.AppendDim(dim);
    }
    results[index].MutableStorageShape() = shape;
    results[index].MutableOriginShape() = shape;
  }
  return true;
}
}
bool ParseArgs(Args &args, int argc, char **argv) {
  static struct option long_options[] = {
    {"help", no_argument, 0, 'h'},
    {"model_path", required_argument, 0, 'm'},
    {"model_type", required_argument, 0, 't'},
    {"device_id", required_argument, 0, 'd'},
    {"input_shapes", required_argument, 0, 'i'},
    {"output_shapes", required_argument, 0, 'o'},
    {"is_static_model", required_argument, 0, 's'},
    {"rank_table", required_argument, 0, 'r'},
    {nullptr, 0, nullptr, 0}
  };
  std::string input_shapes_str;
  std::string output_shapes_str;
  while (true) {
    int option_index = 0;
    int arg = getopt_long(argc, argv, "hm:t:d:i:o:s:r", long_options, &option_index);
    if (arg == -1) break;
    switch (arg) {
      case 'h':
        args.help = true;
        return true;
      case 'm':
        args.model_path = optarg;
        break;
      case 'r':
        args.rank_table = optarg;
        break;
      case 't':
        args.model_type = static_cast<ModelType>(std::stoi(optarg));
        break;
      case 'd':
        args.device_id = std::stoi(optarg);
        break;
      case 'i':
        input_shapes_str = optarg;
        if (!ParserStorageShapes(input_shapes_str, args.input_shapes)) {
          return false;
        }
        break;
      case 's':
        args.is_static_model = (optarg == "true") ? true : false;
        break;
      case 'o':
        output_shapes_str = optarg;
        if (!ParserStorageShapes(output_shapes_str, args.output_shapes)) {
          return false;
        }
        break;
      default:
        return false;
    }
  }
  if (args.is_static_model && output_shapes_str.empty()) {
    std::cout << "Static model should set output_shape which used to allocate output memory." << std::endl;
    return false;
  }
  std::cout << "model config: model_path=" << args.model_path
      << ", rank_table=" << args.rank_table
      << ", model_type=" << static_cast<int32_t>(args.model_type)
      << ", device_id=" << args.device_id
      << ", is_static_model=" << args.is_static_model
      << ", input_shapes=" << input_shapes_str
      << ", output_shapes=" << output_shapes_str
      << std::endl;
  return true;
}

void PrintHelpInfo() {
  std::cout << "Usage: ./run_graph_async [-h or --help] [-m or --model_path=<model path>]" << std::endl;
  std::cout << "  --model_path         model path" << std::endl;
  std::cout << "  --model_type         model type (0: tensorflow; 1: air; 2: onnx)" << std::endl;
  std::cout << "  --device_id          device_id (default: 0)" << std::endl;
  std::cout << "  --input_shapes       model input shape, example: 0:[1,2];1:[2,2]" << std::endl;
  std::cout << "  --output_shapes      model output shape, example: 0:[1,2];1:[2,2]" << std::endl;
  std::cout << "  --is_static_model    dyanmic model: false, static model: true" << std::endl;
  std::cout << "  --rank_table         set rank table used to create hcom" << std::endl;
  std::cout << "  --help               Show this help message" << std::endl;
  std::cout << std::endl;
  std::cout << "Examples:" << std::endl;
  std::cout << "  ./run_graph_async --model_path=\"../model/conv2d.onnx\" --model_type=2 --device_id=1 --input_shapes=\"0:[1,1,5,5]\" --output_shapes=\"0:[1,1,5,5]\" --is_static_model=true" << std::endl;
  std::cout << "  ./run_graph_async --model_path=\"../model/dynamic_conv2d.onnx\" --model_type=2 --device_id=1 --input_shapes=\"0:[1,3,5,5]\" --is_static_model=false" << std::endl;
  std::cout << "  ./recomand_exec --help" << std::endl;
}
}