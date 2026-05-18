/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MODELINFERENCE_H
#define MODELINFERENCE_H

#include <acl_base.h>
#include <acl_rt.h>
#include <condition_variable>
#include "ge/ge_api.h"
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <queue>
#include <thread>
#include <map>
#include <atomic>
#include <hccl_comm.h>

namespace gerec {
enum class ModelType {
  kTensorflow,
  kAir,
  kOnnx,
  kEnd
};

class ModelInference {
 public:
  explicit ModelInference(const std::string &model_path, ModelType model_type,
      uint64_t device_id, const std::string &rank_table);
  ~ModelInference();
  ge::Status Init();
  ge::Status Compile();
  ge::Status RunGraph(const std::vector<gert::Tensor> &host_inputs,
                      std::vector<gert::Tensor> &host_outputs);
 private:
  std::unique_ptr<ge::Graph> ParseGraph();
  std::string model_path_;
  ModelType model_type_{ModelType::kAir};
  uint64_t device_id_{0UL};
  uint32_t graph_id_{0UL};
  std::string rank_table_;
  // 用户需要自己管理通信域的生命周期
  HcclComm hccl_comm_;
  void *tilelang_so_handle_ = nullptr;
  void *codegen_so_handle_ = nullptr;
  std::shared_ptr<ge::Session> session_;
};
} // namespace gerec

#endif  // MODELINFERENCE_H