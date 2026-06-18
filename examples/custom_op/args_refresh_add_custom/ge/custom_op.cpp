/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include <dlfcn.h>
#include "acl/acl_rt.h"
#include "acl/acl_rt_compile.h"
#include "graph/custom_op.h"
#include "add_custom.h"

template <typename... Args>
void LogError(const char *file, int line, Args &&...args) {
  std::cerr << "[ERROR] " << file << ":" << line << " ";
  (std::cerr << ... << std::forward<Args>(args)) << std::endl;
}

template <typename... Args>
void LogWarning(const char *file, int line, Args &&...args) {
  std::cerr << "[WARNING] " << file << ":" << line << " ";
  (std::cerr << ... << std::forward<Args>(args)) << std::endl;
}

#define LOG_ERROR(...) LogError(__FILE__, __LINE__, __VA_ARGS__)
#define LOG_WARNING(...) LogWarning(__FILE__, __LINE__, __VA_ARGS__)

namespace {
constexpr size_t kInputX = 0U;
constexpr size_t kInputY = 1U;
constexpr size_t kOutputZ = 0U;
constexpr uint32_t kBlockSize = 1024;
constexpr uint32_t kMaxBlocks = 65535;
constexpr const char *kKernelName = "add_custom";
constexpr const char *kKernelSourceFile = "add_custom.asc";

struct __attribute__((packed)) AddArgs {
  const void *x_ptr __attribute__((aligned(8)));
  const void *y_ptr __attribute__((aligned(8)));
  void *z_ptr __attribute__((aligned(8)));
};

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

std::string GetRtcCompileOption() {
  int32_t device_id = 0;
  aclrtGetDevice(&device_id);

  int64_t npu_arch = 0;
  aclError ret = aclrtGetDeviceInfo(device_id, ACL_DEV_ATTR_NPU_ARCH, &npu_arch);
  if (ret != ACL_ERROR_NONE) {
    LOG_WARNING("Failed to get NPU arch, error: ", ret, ", using default dav-2201");
    return "--npu-arch=dav-2201";
  }

  return "--npu-arch=dav-" + std::to_string(npu_arch);
}

ge::graphStatus LoadKernel() {
  if (g_func_handle != nullptr) {
    return ge::GRAPH_SUCCESS;
  }

  const auto lib_dir = GetCurrentLibraryDir();
  const auto source_path = lib_dir + "/" + kKernelSourceFile;
  const auto source = LoadTextFromFile(source_path);
  if (source.empty()) {
    LOG_ERROR("Failed to load kernel source from: ", source_path);
    return ge::GRAPH_FAILED;
  }

  aclrtcProg prog = nullptr;
  aclError ret = aclrtcCreateProg(&prog, source.c_str(), kKernelName, 0, nullptr, nullptr);
  if (ret != ACL_ERROR_NONE) {
    LOG_ERROR("aclrtcCreateProg failed, error: ", ret);
    return ge::GRAPH_FAILED;
  }

  const std::string compile_option = GetRtcCompileOption();
  const char *options[] = {compile_option.c_str()};
  ret = aclrtcCompileProg(prog, 1, options);
  if (ret != ACL_ERROR_NONE) {
    LOG_ERROR("aclrtcCompileProg failed, error: ", ret);
    aclrtcDestroyProg(&prog);
    return ge::GRAPH_FAILED;
  }

  size_t bin_size = 0;
  ret = aclrtcGetBinDataSize(prog, &bin_size);
  if (ret != ACL_ERROR_NONE) {
    LOG_ERROR("aclrtcGetBinDataSize failed, error: ", ret);
    aclrtcDestroyProg(&prog);
    return ge::GRAPH_FAILED;
  }

  std::vector<char> bin_data(bin_size);
  ret = aclrtcGetBinData(prog, bin_data.data());
  if (ret != ACL_ERROR_NONE) {
    LOG_ERROR("aclrtcGetBinData failed, error: ", ret);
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
    LOG_ERROR("aclrtBinaryLoadFromData failed, error: ", ret);
    return ge::GRAPH_FAILED;
  }

  ret = aclrtBinaryGetFunction(g_bin_handle, kKernelName, &g_func_handle);
  if (ret != ACL_ERROR_NONE) {
    LOG_ERROR("aclrtBinaryGetFunction failed, error: ", ret);
    aclrtBinaryUnLoad(g_bin_handle);
    g_bin_handle = nullptr;
    return ge::GRAPH_FAILED;
  }

  return ge::GRAPH_SUCCESS;
}

uint32_t CalcNumBlocks(uint32_t n_elements) {
  return std::min((n_elements + kBlockSize - 1) / kBlockSize, kMaxBlocks);
}
}  // namespace

namespace ge {

class AddRefreshOp : public EagerExecuteOp, public ArgsUpdater, public ShapeInferOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    if (LoadKernel() != GRAPH_SUCCESS) {
      LOG_ERROR("LoadKernel failed");
      return GRAPH_FAILED;
    }

    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    if (input_x == nullptr || input_y == nullptr) {
      LOG_ERROR("GetInputTensor failed, input_x=", input_x, " input_y=", input_y);
      return GRAPH_FAILED;
    }

    gert::Tensor *output_z =
        ctx->MallocOutputTensor(kOutputZ, input_x->GetShape(), input_x->GetFormat(), input_x->GetDataType());
    if (output_z == nullptr) {
      LOG_ERROR("MallocOutputTensor failed");
      return GRAPH_FAILED;
    }

    const uint32_t num_blocks = CalcNumBlocks(static_cast<uint32_t>(input_x->GetShapeSize()));
    AddArgs args = {input_x->GetAddr(), input_y->GetAddr(), const_cast<void *>(output_z->GetAddr())};

    const gert::KernelArgs *registered_args = ctx->MallocReadOnlyDevArgs(&args, sizeof(args));
    if (registered_args == nullptr) {
      LOG_ERROR("MallocReadOnlyDevArgs failed");
      return GRAPH_FAILED;
    }

    aclError ret = aclrtLaunchKernelV2(g_func_handle, num_blocks, registered_args->args_data,
                                       registered_args->args_size, nullptr, ctx->GetStream());
    if (ret != ACL_ERROR_NONE) {
      LOG_ERROR("aclrtLaunchKernelV2 failed, error: ", ret);
      return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
  }

  graphStatus UpdateHostArgs(gert::UpdateArgsContext *ctx) override {
    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    const gert::Tensor *output_z = ctx->GetOutputTensor(kOutputZ);

    if (input_x == nullptr || input_y == nullptr || output_z == nullptr) {
      LOG_ERROR("UpdateHostArgs failed, input_x=", input_x, " input_y=", input_y, " output_z=", output_z);
      return GRAPH_FAILED;
    }

    const gert::KernelArgs *host_args = ctx->GetKernelArgs(gert::Placement::kPlacementHost, 0);
    if (host_args == nullptr) {
      LOG_ERROR("UpdateHostArgs failed, host_args is null");
      return GRAPH_FAILED;
    }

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
      LOG_ERROR("InferShape failed, input_shape=", input_shape, " output_shape=", output_shape);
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

REG_AUTO_MAPPING_OP(AddRefreshOp);

class AddNoRefreshOp : public EagerExecuteOp, public ShapeInferOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    if (LoadKernel() != GRAPH_SUCCESS) {
      LOG_ERROR("LoadKernel failed");
      return GRAPH_FAILED;
    }

    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    if (input_x == nullptr || input_y == nullptr) {
      LOG_ERROR("GetInputTensor failed, input_x=", input_x, " input_y=", input_y);
      return GRAPH_FAILED;
    }

    gert::Tensor *output_z =
        ctx->MallocOutputTensor(kOutputZ, input_x->GetShape(), input_x->GetFormat(), input_x->GetDataType());
    if (output_z == nullptr) {
      LOG_ERROR("MallocOutputTensor failed");
      return GRAPH_FAILED;
    }

    const uint32_t num_blocks = CalcNumBlocks(static_cast<uint32_t>(input_x->GetShapeSize()));
    AddArgs args = {input_x->GetAddr(), input_y->GetAddr(), const_cast<void *>(output_z->GetAddr())};

    void *dev_args = nullptr;
    aclError ret = aclrtMalloc(&dev_args, sizeof(args), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_ERROR_NONE) {
      LOG_ERROR("aclrtMalloc failed, error: ", ret);
      return GRAPH_FAILED;
    }

    ret = aclrtMemcpy(dev_args, sizeof(args), &args, sizeof(args), ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_ERROR_NONE) {
      LOG_ERROR("aclrtMemcpy failed, error: ", ret);
      aclrtFree(dev_args);
      return GRAPH_FAILED;
    }

    ret = aclrtLaunchKernelV2(g_func_handle, num_blocks, dev_args, sizeof(args), nullptr, ctx->GetStream());
    if (ret != ACL_ERROR_NONE) {
      LOG_ERROR("aclrtLaunchKernelV2 failed, error: ", ret);
      aclrtFree(dev_args);
      return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
  }

  graphStatus InferShape(gert::InferShapeContext *ctx) override {
    const auto *input_shape = ctx->GetInputShape(kInputX);
    auto *output_shape = ctx->GetOutputShape(kOutputZ);
    if (input_shape == nullptr || output_shape == nullptr) {
      LOG_ERROR("InferShape failed, input_shape=", input_shape, " output_shape=", output_shape);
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
