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
#include <iostream>
#include <sstream>
#include <vector>
#include <fstream>
#include <dlfcn.h>
#include "acl/acl_rt.h"
#include "acl/acl_rt_compile.h"
#include "graph/custom_op.h"
#include "add_custom.h"

namespace {
constexpr size_t kInputX = 0U;
constexpr size_t kInputY = 1U;
constexpr size_t kOutputZ = 0U;
constexpr uint32_t kBlockSize = 1024;
constexpr uint32_t kMaxBlocks = 65535;
constexpr const char *kKernelName = "add_custom";
constexpr const char *kKernelSourceFile = "add_custom.asc";

std::string GetCurrentLibraryDir() {
  Dl_info info{};
  if ((dladdr(reinterpret_cast<void *>(&GetCurrentLibraryDir), &info) == 0) || (info.dli_fname == nullptr)) {
    return {};
  }
  const std::string library_path = info.dli_fname;
  const auto pos = library_path.find_last_of('/');
  if (pos == std::string::npos) {
    return ".";
  }
  if (pos == 0) {
    return "/";
  }
  return library_path.substr(0, pos);
}

std::string LoadTextFromFile(const std::string &file_path) {
  std::ifstream file(file_path, std::ios::in);
  if (!file) {
    return {};
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

aclrtBinHandle g_bin_handle = nullptr;
aclrtFuncHandle g_func_handle = nullptr;

ge::graphStatus LoadKernel() {
  if (g_func_handle != nullptr) {
    return ge::GRAPH_SUCCESS;
  }

  const auto lib_dir = GetCurrentLibraryDir();
  const auto source_path = lib_dir + "/" + kKernelSourceFile;
  const auto source = LoadTextFromFile(source_path);
  if (source.empty()) {
    std::cerr << "Failed to load kernel source from: " << source_path << std::endl;
    return ge::GRAPH_FAILED;
  }

  aclrtcProg prog = nullptr;
  aclError ret = aclrtcCreateProg(&prog, source.c_str(), kKernelName, 0, nullptr, nullptr);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtcCreateProg failed, error: " << ret << std::endl;
    return ge::GRAPH_FAILED;
  }

  const char *options[] = {"--npu-arch=dav-2201"};
  ret = aclrtcCompileProg(prog, 1, options);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtcCompileProg failed, error: " << ret << std::endl;
    aclrtcDestroyProg(&prog);
    return ge::GRAPH_FAILED;
  }

  size_t bin_size = 0;
  ret = aclrtcGetBinDataSize(prog, &bin_size);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtcGetBinDataSize failed, error: " << ret << std::endl;
    aclrtcDestroyProg(&prog);
    return ge::GRAPH_FAILED;
  }

  std::vector<char> bin_data(bin_size);
  ret = aclrtcGetBinData(prog, bin_data.data());
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtcGetBinData failed, error: " << ret << std::endl;
    aclrtcDestroyProg(&prog);
    return ge::GRAPH_FAILED;
  }
  aclrtcDestroyProg(&prog);

  aclrtBinaryLoadOption binary_load_option;
  aclrtBinaryLoadOptions binary_load_options;
  binary_load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
  binary_load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
  binary_load_options.numOpt = 1;
  binary_load_options.options = &binary_load_option;

  ret = aclrtBinaryLoadFromData(bin_data.data(), bin_size, &binary_load_options, &g_bin_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtBinaryLoadFromData failed, error: " << ret << std::endl;
    return ge::GRAPH_FAILED;
  }

  ret = aclrtBinaryGetFunction(g_bin_handle, kKernelName, &g_func_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtBinaryGetFunction failed, error: " << ret << std::endl;
    aclrtBinaryUnLoad(g_bin_handle);
    g_bin_handle = nullptr;
    return ge::GRAPH_FAILED;
  }

  std::cerr << "[DEBUG] Kernel compiled and loaded via RTC: " << kKernelName << ", binary size: " << bin_size
            << std::endl;
  return ge::GRAPH_SUCCESS;
}

void UnloadKernel() {
  if (g_bin_handle != nullptr) {
    aclrtBinaryUnLoad(g_bin_handle);
    g_bin_handle = nullptr;
    g_func_handle = nullptr;
  }
}
}  // namespace

namespace ge {

class AddRefreshOp : public EagerExecuteOp, public ArgsUpdater, public ShapeInferOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    if (LoadKernel() != GRAPH_SUCCESS) {
      return GRAPH_FAILED;
    }

    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    if (input_x == nullptr || input_y == nullptr) {
      return GRAPH_FAILED;
    }

    gert::Tensor *output_z =
        ctx->MallocOutputTensor(kOutputZ, input_x->GetShape(), input_x->GetFormat(), input_x->GetDataType());
    if (output_z == nullptr) {
      return GRAPH_FAILED;
    }

    const uint32_t n_elements = static_cast<uint32_t>(input_x->GetShapeSize());
    const uint32_t num_blocks = std::min((n_elements + kBlockSize - 1) / kBlockSize, kMaxBlocks);

    struct __attribute__((packed)) AddArgs {
      const void *x_ptr __attribute__((aligned(8)));
      const void *y_ptr __attribute__((aligned(8)));
      void *z_ptr __attribute__((aligned(8)));
    };

    AddArgs args = {input_x->GetAddr(), input_y->GetAddr(), const_cast<void *>(output_z->GetAddr())};

    // 使用 MallocReadOnlyDevArgs 注册 args，让 GE 框架能够跟踪地址变化并调用 UpdateHostArgs
    const gert::KernelArgs *registered_args = ctx->MallocReadOnlyDevArgs(&args, sizeof(args));
    if (registered_args == nullptr) {
      std::cerr << "MallocReadOnlyDevArgs failed" << std::endl;
      return GRAPH_FAILED;
    }

    // 直接使用 MallocReadOnlyDevArgs 返回的 device args
    aclError ret = aclrtLaunchKernelV2(g_func_handle, num_blocks, registered_args->args_data,
                                       registered_args->args_size, nullptr, ctx->GetStream());
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "aclrtLaunchKernelV2 failed, error: " << ret << std::endl;
      return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
  }

  graphStatus UpdateHostArgs(gert::UpdateArgsContext *ctx) override {
    update_count_++;
    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    const gert::Tensor *output_z = ctx->GetOutputTensor(kOutputZ);

    if (input_x == nullptr || input_y == nullptr || output_z == nullptr) {
      return GRAPH_SUCCESS;
    }

    const gert::KernelArgs *host_args = ctx->GetKernelArgs(gert::Placement::kPlacementHost, 0);
    if (host_args == nullptr) {
      return GRAPH_SUCCESS;
    }

    struct __attribute__((packed)) AddArgs {
      const void *x_ptr __attribute__((aligned(8)));
      const void *y_ptr __attribute__((aligned(8)));
      void *z_ptr __attribute__((aligned(8)));
    };

    auto *args = static_cast<AddArgs *>(host_args->args_data);
    args->x_ptr = input_x->GetAddr();
    args->y_ptr = input_y->GetAddr();
    args->z_ptr = const_cast<void *>(output_z->GetAddr());

    return GRAPH_SUCCESS;
  }

  graphStatus InferShape(gert::InferShapeContext *ctx) override {
    const auto *input_shape = ctx->GetInputShape(kInputX);
    auto *output_shape = ctx->GetOutputShape(kOutputZ);
    if (input_shape == nullptr || output_shape == nullptr) {
      return GRAPH_FAILED;
    }
    output_shape->SetDimNum(input_shape->GetDimNum());
    for (size_t i = 0; i < input_shape->GetDimNum(); ++i) {
      output_shape->SetDim(i, input_shape->GetDim(i));
    }
    return GRAPH_SUCCESS;
  }

  graphStatus InferDataType(gert::InferDataTypeContext *ctx) override {
    return ctx->SetOutputDataType(kOutputZ, ctx->GetInputDataType(kInputX));
  }

  static int GetUpdateCount() {
    return update_count_;
  }

  static void ResetUpdateCount() {
    update_count_ = 0;
  }

 private:
  static int update_count_;
};

int AddRefreshOp::update_count_ = 0;

REG_AUTO_MAPPING_OP(AddRefreshOp);

class AddNoRefreshOp : public EagerExecuteOp, public ShapeInferOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    if (LoadKernel() != GRAPH_SUCCESS) {
      return GRAPH_FAILED;
    }

    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    if (input_x == nullptr || input_y == nullptr) {
      return GRAPH_FAILED;
    }

    gert::Tensor *output_z =
        ctx->MallocOutputTensor(kOutputZ, input_x->GetShape(), input_x->GetFormat(), input_x->GetDataType());
    if (output_z == nullptr) {
      return GRAPH_FAILED;
    }

    std::cerr << "[DEBUG] AddNoRefreshOp::Execute - input_x=" << input_x->GetAddr() << " input_y=" << input_y->GetAddr()
              << " output_z=" << output_z->GetAddr() << std::endl;

    const uint32_t n_elements = static_cast<uint32_t>(input_x->GetShapeSize());
    const uint32_t num_blocks = std::min((n_elements + kBlockSize - 1) / kBlockSize, kMaxBlocks);

    struct __attribute__((packed)) AddArgs {
      const void *x_ptr __attribute__((aligned(8)));
      const void *y_ptr __attribute__((aligned(8)));
      void *z_ptr __attribute__((aligned(8)));
    };

    AddArgs args = {input_x->GetAddr(), input_y->GetAddr(), const_cast<void *>(output_z->GetAddr())};

    // 分配 device memory 并拷贝 args
    void *dev_args = nullptr;
    aclError ret = aclrtMalloc(&dev_args, sizeof(args), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "Failed to allocate dev_args, error: " << ret << std::endl;
      return GRAPH_FAILED;
    }

    ret = aclrtMemcpy(dev_args, sizeof(args), &args, sizeof(args), ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "Failed to copy args to device, error: " << ret << std::endl;
      aclrtFree(dev_args);
      return GRAPH_FAILED;
    }

    std::cerr << "[DEBUG] AddNoRefreshOp::Execute - launching kernel with n_elements=" << n_elements
              << " num_blocks=" << num_blocks << std::endl;

    ret = aclrtLaunchKernelV2(g_func_handle, num_blocks, dev_args, sizeof(args), nullptr, ctx->GetStream());
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "aclrtLaunchKernelV2 failed, error: " << ret << std::endl;
      aclrtFree(dev_args);
      return GRAPH_FAILED;
    }

    std::cerr << "[DEBUG] AddNoRefreshOp::Execute - kernel launched successfully" << std::endl;
    return GRAPH_SUCCESS;
  }

  graphStatus InferShape(gert::InferShapeContext *ctx) override {
    const auto *input_shape = ctx->GetInputShape(kInputX);
    auto *output_shape = ctx->GetOutputShape(kOutputZ);
    if (input_shape == nullptr || output_shape == nullptr) {
      return GRAPH_FAILED;
    }
    output_shape->SetDimNum(input_shape->GetDimNum());
    for (size_t i = 0; i < input_shape->GetDimNum(); ++i) {
      output_shape->SetDim(i, input_shape->GetDim(i));
    }
    return GRAPH_SUCCESS;
  }

  graphStatus InferDataType(gert::InferDataTypeContext *ctx) override {
    return ctx->SetOutputDataType(kOutputZ, ctx->GetInputDataType(kInputX));
  }
};

REG_AUTO_MAPPING_OP(AddNoRefreshOp);

}  // namespace ge
