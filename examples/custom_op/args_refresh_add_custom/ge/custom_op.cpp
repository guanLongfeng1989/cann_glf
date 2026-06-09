/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include "acl/acl_rt.h"
#include "graph/custom_op.h"
#include "add_custom.h"

namespace {
constexpr size_t kInputX = 0U;
constexpr size_t kInputY = 1U;
constexpr size_t kOutputZ = 0U;
constexpr int32_t kBlockSize = 1024;

std::vector<char> LoadFile(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) { return {}; }
  file.seekg(0, std::ios::end);
  const size_t size = file.tellg();
  file.seekg(0, std::ios::beg);
  if (size == 0) { return {}; }
  std::vector<char> buffer(size);
  file.read(buffer.data(), size);
  if (!file && !file.eof()) { return {}; }
  return buffer;
}

struct TritonLaunchContext {
  aclrtBinHandle bin_handle = nullptr;
  aclrtFuncHandle func_handle = nullptr;

  aclError Load(const std::vector<char> &bin_data) {
    aclrtBinaryLoadOption load_opt;
    load_opt.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
    load_opt.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
    aclrtBinaryLoadOptions load_opts;
    load_opts.numOpt = 1;
    load_opts.options = &load_opt;
    aclError ret = aclrtBinaryLoadFromData(bin_data.data(), bin_data.size(), &load_opts, &bin_handle);
    if (ret != ACL_ERROR_NONE) { return ret; }
    return aclrtBinaryGetFunction(bin_handle, "add_kernel", &func_handle);
  }

  ~TritonLaunchContext() {
    if (bin_handle != nullptr) { aclrtBinaryUnload(bin_handle); }
  }
};

struct __attribute__((packed)) TritonAddArgs {
  void *sync_block_lock __attribute__((aligned(8)));
  void *workspace_addr __attribute__((aligned(8)));
  const void *x_ptr __attribute__((aligned(8)));
  const void *y_ptr __attribute__((aligned(8)));
  void *z_ptr __attribute__((aligned(8)));
  int32_t n_elements __attribute__((aligned(4)));
  int32_t grid_x __attribute__((aligned(4)));
  int32_t grid_y __attribute__((aligned(4)));
  int32_t grid_z __attribute__((aligned(4)));
};
}  // namespace

namespace ge {

class AddRefreshOp : public EagerExecuteOp, public ArgsUpdater, public ShapeInferOp, public PortableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    if (ctx == nullptr) { return GRAPH_FAILED; }

    if (launch_ctx_.func_handle == nullptr) {
      auto bin_data = LoadFile(bin_path_);
      if (bin_data.empty()) {
        std::cerr << "Failed to load npubin: " << bin_path_ << std::endl;
        return GRAPH_FAILED;
      }
      if (launch_ctx_.Load(bin_data) != ACL_ERROR_NONE) {
        std::cerr << "Failed to load kernel from npubin" << std::endl;
        return GRAPH_FAILED;
      }
    }

    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    if (input_x == nullptr || input_y == nullptr) { return GRAPH_FAILED; }

    gert::Tensor *output_z = ctx->MallocOutputTensor(kOutputZ, input_x->GetShape(),
                                                      input_x->GetFormat(), input_x->GetDataType());
    if (output_z == nullptr) { return GRAPH_FAILED; }

    const int32_t n_elements = static_cast<int32_t>(input_x->GetShapeSize());
    const int32_t grid_x = static_cast<int32_t>(std::ceil(static_cast<double>(n_elements) / kBlockSize));

    TritonAddArgs args = {
        nullptr, nullptr,
        input_x->GetAddr(), input_y->GetAddr(), output_z->GetAddr(),
        n_elements, grid_x, 1, 1};

    const gert::KernelArgs *dev_args = ctx->MallocReadOnlyDevArgs(&args, sizeof(args));
    if (dev_args == nullptr) {
      std::cerr << "MallocReadOnlyDevArgs failed" << std::endl;
      return GRAPH_FAILED;
    }

    aclError ret = aclrtLaunchKernelWithHostArgs(launch_ctx_.func_handle,
                                                  static_cast<uint32_t>(grid_x),
                                                  ctx->GetStream(), nullptr,
                                                  dev_args->args_data, dev_args->args_size,
                                                  nullptr, 0);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "aclrtLaunchKernelWithHostArgs failed: " << ret << std::endl;
      return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
  }

  graphStatus UpdateHostArgs(gert::UpdateArgsContext *ctx) override {
    update_count_++;
    const gert::KernelArgs *host_args = ctx->GetKernelArgs(gert::Placement::kPlacementHost, 0);
    if (host_args == nullptr || host_args->args_size < sizeof(TritonAddArgs)) {
      return GRAPH_SUCCESS;
    }
    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    const gert::Tensor *output_z = ctx->GetOutputTensor(kOutputZ);
    if (input_x == nullptr || input_y == nullptr || output_z == nullptr) {
      return GRAPH_SUCCESS;
    }
    auto *args = static_cast<TritonAddArgs *>(host_args->args_data);
    args->x_ptr = input_x->GetAddr();
    args->y_ptr = input_y->GetAddr();
    args->z_ptr = output_z->GetAddr();
    return GRAPH_SUCCESS;
  }

  graphStatus InferShape(gert::InferShapeContext *ctx) override {
    const auto *input_shape = ctx->GetInputShape(kInputX);
    auto *output_shape = ctx->GetOutputShape(kOutputZ);
    if (input_shape == nullptr || output_shape == nullptr) { return GRAPH_FAILED; }
    for (size_t i = 0; i < input_shape->GetDimNum(); ++i) {
      output_shape->AppendDim(input_shape->GetDim(i));
    }
    output_shape->SetDimNum(input_shape->GetDimNum());
    return GRAPH_SUCCESS;
  }

  graphStatus InferDataType(gert::InferDataTypeContext *ctx) override {
    return ctx->SetOutputDataType(kOutputZ, ctx->GetInputDataType(kInputX));
  }

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    auto data = LoadFile(bin_path_);
    if (data.empty()) { return GRAPH_FAILED; }
    buffer.assign(data.begin(), data.end());
    return GRAPH_SUCCESS;
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    std::vector<char> data(buffer.begin(), buffer.end());
    if (launch_ctx_.Load(data) != ACL_ERROR_NONE) { return GRAPH_FAILED; }
    return GRAPH_SUCCESS;
  }

  static int GetUpdateCount() { return update_count_; }
  static void ResetUpdateCount() { update_count_ = 0; }

 private:
  TritonLaunchContext launch_ctx_;
  std::string bin_path_ = "./add_kernel.npubin";
  static int update_count_;
};
int AddRefreshOp::update_count_ = 0;

REG_AUTO_MAPPING_OP(AddRefreshOp);

class AddNoRefreshOp : public EagerExecuteOp, public ShapeInferOp, public PortableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    if (ctx == nullptr) { return GRAPH_FAILED; }

    if (launch_ctx_.func_handle == nullptr) {
      auto bin_data = LoadFile(bin_path_);
      if (bin_data.empty()) {
        std::cerr << "Failed to load npubin: " << bin_path_ << std::endl;
        return GRAPH_FAILED;
      }
      if (launch_ctx_.Load(bin_data) != ACL_ERROR_NONE) {
        std::cerr << "Failed to load kernel from npubin" << std::endl;
        return GRAPH_FAILED;
      }
    }

    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    if (input_x == nullptr || input_y == nullptr) { return GRAPH_FAILED; }

    gert::Tensor *output_z = ctx->MallocOutputTensor(kOutputZ, input_x->GetShape(),
                                                      input_x->GetFormat(), input_x->GetDataType());
    if (output_z == nullptr) { return GRAPH_FAILED; }

    const int32_t n_elements = static_cast<int32_t>(input_x->GetShapeSize());
    const int32_t grid_x = static_cast<int32_t>(std::ceil(static_cast<double>(n_elements) / kBlockSize));

    TritonAddArgs args = {
        nullptr, nullptr,
        input_x->GetAddr(), input_y->GetAddr(), output_z->GetAddr(),
        n_elements, grid_x, 1, 1};

    const gert::KernelArgs *dev_args = ctx->MallocReadOnlyDevArgs(&args, sizeof(args));
    if (dev_args == nullptr) {
      std::cerr << "MallocReadOnlyDevArgs failed" << std::endl;
      return GRAPH_FAILED;
    }

    aclError ret = aclrtLaunchKernelWithHostArgs(launch_ctx_.func_handle,
                                                  static_cast<uint32_t>(grid_x),
                                                  ctx->GetStream(), nullptr,
                                                  dev_args->args_data, dev_args->args_size,
                                                  nullptr, 0);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "aclrtLaunchKernelWithHostArgs failed: " << ret << std::endl;
      return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
  }

  graphStatus InferShape(gert::InferShapeContext *ctx) override {
    const auto *input_shape = ctx->GetInputShape(kInputX);
    auto *output_shape = ctx->GetOutputShape(kOutputZ);
    if (input_shape == nullptr || output_shape == nullptr) { return GRAPH_FAILED; }
    for (size_t i = 0; i < input_shape->GetDimNum(); ++i) {
      output_shape->AppendDim(input_shape->GetDim(i));
    }
    output_shape->SetDimNum(input_shape->GetDimNum());
    return GRAPH_SUCCESS;
  }

  graphStatus InferDataType(gert::InferDataTypeContext *ctx) override {
    return ctx->SetOutputDataType(kOutputZ, ctx->GetInputDataType(kInputX));
  }

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    auto data = LoadFile(bin_path_);
    if (data.empty()) { return GRAPH_FAILED; }
    buffer.assign(data.begin(), data.end());
    return GRAPH_SUCCESS;
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    std::vector<char> data(buffer.begin(), buffer.end());
    if (launch_ctx_.Load(data) != ACL_ERROR_NONE) { return GRAPH_FAILED; }
    return GRAPH_SUCCESS;
  }

 private:
  TritonLaunchContext launch_ctx_;
  std::string bin_path_ = "./add_kernel.npubin";
};

REG_AUTO_MAPPING_OP(AddNoRefreshOp);

}  // namespace ge
