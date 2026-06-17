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
#include <vector>
#include <fstream>
#include "acl/acl_rt.h"
#include "graph/custom_op.h"
#include "add_custom.h"

namespace {
constexpr size_t kInputX = 0U;
constexpr size_t kInputY = 1U;
constexpr size_t kOutputZ = 0U;
constexpr uint32_t kBlockSize = 1024;
constexpr uint32_t kMaxBlocks = 65535;
constexpr const char *kKernelName = "add_custom";

// 动态获取 npubin 路径
std::string GetNpubinPath() {
  // 从环境变量获取 OPP 路径
  const char *opp_path = std::getenv("ASCEND_CUSTOM_OPP_PATH");
  if (opp_path != nullptr) {
    std::string path = opp_path;
    // 如果路径包含多个目录（用冒号分隔），取第一个
    size_t colon_pos = path.find(':');
    if (colon_pos != std::string::npos) {
      path = path.substr(0, colon_pos);
    }
    return path + "/op_graph/lib/linux/aarch64/add_custom.npubin";
  }
  // 默认路径
  return "add_custom.npubin";
}

aclrtBinHandle g_bin_handle = nullptr;
aclrtFuncHandle g_func_handle = nullptr;

ge::graphStatus LoadKernel() {
  if (g_func_handle != nullptr) {
    return ge::GRAPH_SUCCESS;
  }

  std::string npubin_path = GetNpubinPath();

  // 读取文件到内存
  std::ifstream file(npubin_path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    std::cerr << "Failed to open npubin file: " << npubin_path << std::endl;
    return ge::GRAPH_FAILED;
  }

  std::streamsize size = file.tellg();
  file.seekg(0, std::ios::beg);

  std::vector<uint8_t> buffer(size);
  if (!file.read(reinterpret_cast<char *>(buffer.data()), size)) {
    std::cerr << "Failed to read npubin file: " << npubin_path << std::endl;
    return ge::GRAPH_FAILED;
  }
  file.close();

  // 使用与 compilable_add_custom 相同的加载选项
  aclrtBinaryLoadOption binary_load_option;
  aclrtBinaryLoadOptions binary_load_options;

  binary_load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
  binary_load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;

  binary_load_options.numOpt = 1;
  binary_load_options.options = &binary_load_option;

  aclError ret = aclrtBinaryLoadFromData(buffer.data(), size, &binary_load_options, &g_bin_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to load npubin data from: " << npubin_path << ", error: " << ret << std::endl;
    return ge::GRAPH_FAILED;
  }

  ret = aclrtBinaryGetFunction(g_bin_handle, kKernelName, &g_func_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to get function: " << kKernelName << ", error: " << ret << std::endl;
    aclrtBinaryUnLoad(g_bin_handle);
    g_bin_handle = nullptr;
    return ge::GRAPH_FAILED;
  }

  std::cerr << "[DEBUG] Kernel loaded successfully: " << kKernelName << " from " << npubin_path << std::endl;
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

    const gert::Tensor *output_z_const = ctx->GetOutputTensor(kOutputZ);
    gert::Tensor *output_z = nullptr;
    if (output_z_const != nullptr && output_z_const->GetAddr() != nullptr) {
      output_z = const_cast<gert::Tensor *>(output_z_const);
      std::cerr << "[DEBUG] AddRefreshOp::Execute - using provided output_z=" << output_z->GetAddr() << std::endl;
    } else {
      output_z = ctx->MallocOutputTensor(kOutputZ, input_x->GetShape(), input_x->GetFormat(), input_x->GetDataType());
      std::cerr << "[DEBUG] AddRefreshOp::Execute - allocated new output_z="
                << (output_z ? output_z->GetAddr() : nullptr) << std::endl;
    }
    if (output_z == nullptr) {
      return GRAPH_FAILED;
    }

    std::cerr << "[DEBUG] AddRefreshOp::Execute - input_x=" << input_x->GetAddr() << " input_y=" << input_y->GetAddr()
              << " output_z=" << output_z->GetAddr() << std::endl;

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

    std::cerr << "[DEBUG] UpdateHostArgs called - input_x=" << (input_x ? input_x->GetAddr() : nullptr)
              << " input_y=" << (input_y ? input_y->GetAddr() : nullptr)
              << " output_z=" << (output_z ? output_z->GetAddr() : nullptr) << std::endl;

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
    std::cerr << "[DEBUG] UpdateHostArgs - old: x=" << args->x_ptr << " y=" << args->y_ptr << " z=" << args->z_ptr
              << std::endl;

    const void *new_x = input_x->GetAddr();
    const void *new_y = input_y->GetAddr();
    void *new_z = const_cast<void *>(output_z->GetAddr());

    bool addr_changed = (args->x_ptr != new_x) || (args->y_ptr != new_y) || (args->z_ptr != new_z);

    args->x_ptr = new_x;
    args->y_ptr = new_y;
    args->z_ptr = new_z;
    std::cerr << "[DEBUG] UpdateHostArgs - new: x=" << args->x_ptr << " y=" << args->y_ptr << " z=" << args->z_ptr
              << " changed=" << addr_changed << std::endl;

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

    const gert::Tensor *output_z_const = ctx->GetOutputTensor(kOutputZ);
    gert::Tensor *output_z = nullptr;
    if (output_z_const != nullptr && output_z_const->GetAddr() != nullptr) {
      output_z = const_cast<gert::Tensor *>(output_z_const);
      std::cerr << "[DEBUG] AddNoRefreshOp::Execute - using provided output_z=" << output_z->GetAddr() << std::endl;
    } else {
      output_z = ctx->MallocOutputTensor(kOutputZ, input_x->GetShape(), input_x->GetFormat(), input_x->GetDataType());
      std::cerr << "[DEBUG] AddNoRefreshOp::Execute - allocated new output_z="
                << (output_z ? output_z->GetAddr() : nullptr) << std::endl;
    }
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
