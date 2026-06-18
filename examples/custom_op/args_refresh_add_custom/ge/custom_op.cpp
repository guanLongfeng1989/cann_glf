/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file custom_op.cpp
 * @brief ArgsUpdater 地址刷新自定义算子示例
 *
 * 本文件实现两个功能相同的自定义算子：
 * - AddRefreshOp: 实现 ArgsUpdater 接口，支持地址刷新优化
 * - AddNoRefreshOp: 不实现 ArgsUpdater，每次执行重新分配 device args
 *
 * 核心机制：
 * - MallocReadOnlyDevArgs: 在 device 侧分配只读 kernel args 内存
 * - UpdateHostArgs: 后续执行时仅刷新 args 中的地址字段，避免重新分配
 * - aclrtLaunchKernelV2: 使用 device 侧 args 启动 kernel
 *
 * 性能收益：
 * - 避免每轮执行的 device 内存分配和 H2D 拷贝开销
 * - 在高频执行场景下可带来约 1.18x 加速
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

/**
 * @brief 日志宏，自动附加文件名和行号
 *
 * 使用 variadic template 实现，支持逗号分隔的参数拼接
 * LOG_ERROR: 错误日志，用于致命错误
 * LOG_WARNING: 警告日志，用于非致命问题
 */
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
/**
 * @brief 常量定义
 *
 * kInputX/kInputY: 输入张量索引
 * kOutputZ: 输出张量索引
 * kBlockSize: 每个 block 处理的元素数量
 * kMaxBlocks: 最大 block 数量
 * kKernelName: kernel 函数名称
 * kKernelSourceFile: kernel 源码文件名
 */
constexpr size_t kInputX = 0U;
constexpr size_t kInputY = 1U;
constexpr size_t kOutputZ = 0U;
constexpr uint32_t kBlockSize = 1024;
constexpr uint32_t kMaxBlocks = 65535;
constexpr const char *kKernelName = "add_custom";
constexpr const char *kKernelSourceFile = "add_custom.asc";

/**
 * @brief Kernel 参数结构体
 *
 * packed 属性确保结构体紧凑排列，避免 padding
 * aligned(8) 确保每个指针 8 字节对齐
 *
 * 字段说明：
 * - x_ptr: 输入 x 的设备内存地址
 * - y_ptr: 输入 y 的设备内存地址
 * - z_ptr: 输出 z 的设备内存地址
 */
struct __attribute__((packed)) AddArgs {
  const void *x_ptr __attribute__((aligned(8)));
  const void *y_ptr __attribute__((aligned(8)));
  void *z_ptr __attribute__((aligned(8)));
};

/**
 * @brief 获取当前动态库所在目录
 *
 * 使用 dladdr 获取当前函数的地址信息，从而推断出动态库的路径
 * kernel 源码文件与动态库在同一目录
 *
 * @return 动态库目录路径，失败返回空字符串
 */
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

/**
 * @brief 从文件加载文本内容
 *
 * @param file_path 文件路径
 * @return 文件内容，失败返回空字符串
 */
std::string LoadTextFromFile(const std::string &file_path) {
  std::ifstream file(file_path, std::ios::in);
  if (!file) {
    return {};
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

/**
 * @brief 全局变量：kernel binary 句柄和函数句柄
 *
 * g_bin_handle: 加载的 kernel binary 句柄
 * g_func_handle: kernel 函数句柄，用于启动 kernel
 */
aclrtBinHandle g_bin_handle = nullptr;
aclrtFuncHandle g_func_handle = nullptr;

/**
 * @brief 获取 RTC 编译选项
 *
 * 从设备信息中动态获取 NPU 架构，生成编译选项
 * 例如：--npu-arch=dav-2201
 *
 * @return RTC 编译选项字符串
 */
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

/**
 * @brief 加载 kernel
 *
 * 执行流程：
 * 1. 从动态库目录加载 kernel 源码
 * 2. 使用 RTC (Runtime Compile) 编译 kernel
 * 3. 获取编译后的 binary 数据
 * 4. 加载 binary 并获取函数句柄
 *
 * 使用全局变量缓存句柄，避免重复加载
 *
 * @return GRAPH_SUCCESS 表示成功，GRAPH_FAILED 表示失败
 */
ge::graphStatus LoadKernel() {
  // 已加载则直接返回
  if (g_func_handle != nullptr) {
    return ge::GRAPH_SUCCESS;
  }

  // 加载 kernel 源码
  const auto lib_dir = GetCurrentLibraryDir();
  const auto source_path = lib_dir + "/" + kKernelSourceFile;
  const auto source = LoadTextFromFile(source_path);
  if (source.empty()) {
    LOG_ERROR("Failed to load kernel source from: ", source_path);
    return ge::GRAPH_FAILED;
  }

  // 创建 RTC 编译程序
  aclrtcProg prog = nullptr;
  aclError ret = aclrtcCreateProg(&prog, source.c_str(), kKernelName, 0, nullptr, nullptr);
  if (ret != ACL_ERROR_NONE) {
    LOG_ERROR("aclrtcCreateProg failed, error: ", ret);
    return ge::GRAPH_FAILED;
  }

  // 编译 kernel
  const std::string compile_option = GetRtcCompileOption();
  const char *options[] = {compile_option.c_str()};
  ret = aclrtcCompileProg(prog, 1, options);
  if (ret != ACL_ERROR_NONE) {
    LOG_ERROR("aclrtcCompileProg failed, error: ", ret);
    aclrtcDestroyProg(&prog);
    return ge::GRAPH_FAILED;
  }

  // 获取编译后的 binary 大小
  size_t bin_size = 0;
  ret = aclrtcGetBinDataSize(prog, &bin_size);
  if (ret != ACL_ERROR_NONE) {
    LOG_ERROR("aclrtcGetBinDataSize failed, error: ", ret);
    aclrtcDestroyProg(&prog);
    return ge::GRAPH_FAILED;
  }

  // 获取 binary 数据
  std::vector<char> bin_data(bin_size);
  ret = aclrtcGetBinData(prog, bin_data.data());
  if (ret != ACL_ERROR_NONE) {
    LOG_ERROR("aclrtcGetBinData failed, error: ", ret);
    aclrtcDestroyProg(&prog);
    return ge::GRAPH_FAILED;
  }
  aclrtcDestroyProg(&prog);

  // 配置 binary 加载选项
  aclrtBinaryLoadOption binary_load_option;
  aclrtBinaryLoadOptions binary_load_options;
  binary_load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
  binary_load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
  binary_load_options.numOpt = 1;
  binary_load_options.options = &binary_load_option;

  // 加载 binary
  ret = aclrtBinaryLoadFromData(bin_data.data(), bin_size, &binary_load_options, &g_bin_handle);
  if (ret != ACL_ERROR_NONE) {
    LOG_ERROR("aclrtBinaryLoadFromData failed, error: ", ret);
    return ge::GRAPH_FAILED;
  }

  // 获取 kernel 函数句柄
  ret = aclrtBinaryGetFunction(g_bin_handle, kKernelName, &g_func_handle);
  if (ret != ACL_ERROR_NONE) {
    LOG_ERROR("aclrtBinaryGetFunction failed, error: ", ret);
    aclrtBinaryUnLoad(g_bin_handle);
    g_bin_handle = nullptr;
    return ge::GRAPH_FAILED;
  }

  return ge::GRAPH_SUCCESS;
}

/**
 * @brief 计算 kernel 启动的 block 数量
 *
 * 根据元素总数计算需要的 block 数量，上限为 kMaxBlocks
 * 公式：ceil(n_elements / kBlockSize)，但不超过 kMaxBlocks
 *
 * @param n_elements 元素总数
 * @return block 数量
 */
uint32_t CalcNumBlocks(uint32_t n_elements) {
  return std::min((n_elements + kBlockSize - 1) / kBlockSize, kMaxBlocks);
}
}  // namespace

namespace ge {

/**
 * @brief 带 ArgsUpdater 的 Add 算子
 *
 * 继承关系：
 * - EagerExecuteOp: 提供 Execute 接口，支持在线执行
 * - ArgsUpdater: 提供 UpdateHostArgs 接口，支持地址刷新优化
 * - ShapeInferOp: 提供 InferShape/InferDataType 接口
 *
 * 核心优化：
 * - 首次执行时通过 MallocReadOnlyDevArgs 在 device 侧分配只读 args 内存
 * - 后续执行时 GE 框架调用 UpdateHostArgs，仅刷新 args 中的地址字段
 * - 避免每轮执行的 device 内存分配和 H2D 拷贝开销
 */
class AddRefreshOp : public EagerExecuteOp, public ArgsUpdater, public ShapeInferOp {
 public:
  /**
   * @brief 执行算子
   *
   * 执行流程：
   * 1. 加载 kernel（首次执行时）
   * 2. 获取输入输出张量
   * 3. 计算 block 数量
   * 4. 通过 MallocReadOnlyDevArgs 注册 args
   * 5. 使用 aclrtLaunchKernelV2 启动 kernel
   */
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    // 加载 kernel（首次执行时编译并缓存）
    if (LoadKernel() != GRAPH_SUCCESS) {
      LOG_ERROR("LoadKernel failed");
      return GRAPH_FAILED;
    }

    // 获取输入张量
    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    if (input_x == nullptr || input_y == nullptr) {
      LOG_ERROR("GetInputTensor failed, input_x=", input_x, " input_y=", input_y);
      return GRAPH_FAILED;
    }

    // 分配输出张量（与输入相同的 shape/format/datatype）
    gert::Tensor *output_z =
        ctx->MallocOutputTensor(kOutputZ, input_x->GetShape(), input_x->GetFormat(), input_x->GetDataType());
    if (output_z == nullptr) {
      LOG_ERROR("MallocOutputTensor failed");
      return GRAPH_FAILED;
    }

    // 计算 kernel 启动参数
    const uint32_t num_blocks = CalcNumBlocks(static_cast<uint32_t>(input_x->GetShapeSize()));
    AddArgs args = {input_x->GetAddr(), input_y->GetAddr(), const_cast<void *>(output_z->GetAddr())};

    // 关键优化：通过 MallocReadOnlyDevArgs 注册 args
    // - 首次执行：在 device 侧分配只读内存并拷贝 args
    // - 后续执行：GE 框架调用 UpdateHostArgs 刷新地址，避免重新分配
    const gert::KernelArgs *registered_args = ctx->MallocReadOnlyDevArgs(&args, sizeof(args));
    if (registered_args == nullptr) {
      LOG_ERROR("MallocReadOnlyDevArgs failed");
      return GRAPH_FAILED;
    }

    // 使用 device 侧的 args 启动 kernel
    aclError ret = aclrtLaunchKernelV2(g_func_handle, num_blocks, registered_args->args_data,
                                       registered_args->args_size, nullptr, ctx->GetStream());
    if (ret != ACL_ERROR_NONE) {
      LOG_ERROR("aclrtLaunchKernelV2 failed, error: ", ret);
      return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
  }

  /**
   * @brief 更新 host 侧 args
   *
   * 由 GE 框架在后续执行时调用，仅刷新 args 中的地址字段
   * GE 框架会自动将更新后的 host args 同步到 device 侧
   *
   * 这是 ArgsUpdater 的核心优化点：
   * - 避免每轮执行重新分配 device 内存
   * - 避免每轮执行完整的 H2D 拷贝
   * - 仅更新变化的地址字段
   */
  graphStatus UpdateHostArgs(gert::UpdateArgsContext *ctx) override {
    // 获取输入输出张量的最新地址
    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    const gert::Tensor *output_z = ctx->GetOutputTensor(kOutputZ);

    if (input_x == nullptr || input_y == nullptr || output_z == nullptr) {
      LOG_ERROR("UpdateHostArgs failed, input_x=", input_x, " input_y=", input_y, " output_z=", output_z);
      return GRAPH_FAILED;
    }

    // 获取 host 侧 args 指针
    const gert::KernelArgs *host_args = ctx->GetKernelArgs(gert::Placement::kPlacementHost, 0);
    if (host_args == nullptr) {
      LOG_ERROR("UpdateHostArgs failed, host_args is null");
      return GRAPH_FAILED;
    }

    // 记录旧地址和新地址，用于验证地址刷新是否正确
    auto *args = static_cast<AddArgs *>(host_args->args_data);
    const void *old_x = args->x_ptr;
    const void *old_y = args->y_ptr;
    const void *old_z = args->z_ptr;
    const void *new_x = input_x->GetAddr();
    const void *new_y = input_y->GetAddr();
    const void *new_z = output_z->GetAddr();

    std::cout << "[UpdateHostArgs] old: x=" << old_x << " y=" << old_y << " z=" << old_z << " -> new: x=" << new_x
              << " y=" << new_y << " z=" << new_z << std::endl;

    // 仅刷新 args 中的地址字段
    args->x_ptr = new_x;
    args->y_ptr = new_y;
    args->z_ptr = const_cast<void *>(new_z);

    return GRAPH_SUCCESS;
  }

  /**
   * @brief 推导输出 shape
   *
   * Add 算子的输出 shape 与输入相同
   */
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

  /**
   * @brief 推导输出数据类型
   *
   * Add 算子的输出数据类型与输入相同
   */
  graphStatus InferDataType(gert::InferDataTypeContext *ctx) override {
    return ctx->SetOutputDataType(kOutputZ, ctx->GetInputDataType(kInputX));
  }
};

REG_AUTO_MAPPING_OP(AddRefreshOp);

/**
 * @brief 不带 ArgsUpdater 的 Add 算子
 *
 * 继承关系：
 * - EagerExecuteOp: 提供 Execute 接口，支持在线执行
 * - ShapeInferOp: 提供 InferShape/InferDataType 接口
 *
 * 与 AddRefreshOp 的区别：
 * - 不实现 ArgsUpdater 接口
 * - 每次执行都重新分配 device 内存并拷贝 args
 * - 无法享受地址刷新优化
 *
 * 用途：作为性能对比的 baseline
 */
class AddNoRefreshOp : public EagerExecuteOp, public ShapeInferOp {
 public:
  /**
   * @brief 执行算子
   *
   * 执行流程：
   * 1. 加载 kernel（首次执行时）
   * 2. 获取输入输出张量
   * 3. 计算 block 数量
   * 4. 每次执行都重新分配 device 内存并拷贝 args
   * 5. 使用 aclrtLaunchKernelV2 启动 kernel
   */
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    // 加载 kernel（首次执行时编译并缓存）
    if (LoadKernel() != GRAPH_SUCCESS) {
      LOG_ERROR("LoadKernel failed");
      return GRAPH_FAILED;
    }

    // 获取输入张量
    const gert::Tensor *input_x = ctx->GetInputTensor(kInputX);
    const gert::Tensor *input_y = ctx->GetInputTensor(kInputY);
    if (input_x == nullptr || input_y == nullptr) {
      LOG_ERROR("GetInputTensor failed, input_x=", input_x, " input_y=", input_y);
      return GRAPH_FAILED;
    }

    // 分配输出张量（与输入相同的 shape/format/datatype）
    gert::Tensor *output_z =
        ctx->MallocOutputTensor(kOutputZ, input_x->GetShape(), input_x->GetFormat(), input_x->GetDataType());
    if (output_z == nullptr) {
      LOG_ERROR("MallocOutputTensor failed");
      return GRAPH_FAILED;
    }

    // 计算 kernel 启动参数
    const uint32_t num_blocks = CalcNumBlocks(static_cast<uint32_t>(input_x->GetShapeSize()));
    AddArgs args = {input_x->GetAddr(), input_y->GetAddr(), const_cast<void *>(output_z->GetAddr())};

    // 每次执行都重新分配 device 内存（无优化）
    void *dev_args = nullptr;
    aclError ret = aclrtMalloc(&dev_args, sizeof(args), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_ERROR_NONE) {
      LOG_ERROR("aclrtMalloc failed, error: ", ret);
      return GRAPH_FAILED;
    }

    // 每次执行都完整拷贝 args 到 device（无优化）
    ret = aclrtMemcpy(dev_args, sizeof(args), &args, sizeof(args), ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_ERROR_NONE) {
      LOG_ERROR("aclrtMemcpy failed, error: ", ret);
      aclrtFree(dev_args);
      return GRAPH_FAILED;
    }

    // 使用 device 侧的 args 启动 kernel
    ret = aclrtLaunchKernelV2(g_func_handle, num_blocks, dev_args, sizeof(args), nullptr, ctx->GetStream());
    if (ret != ACL_ERROR_NONE) {
      LOG_ERROR("aclrtLaunchKernelV2 failed, error: ", ret);
      aclrtFree(dev_args);
      return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
  }

  /**
   * @brief 推导输出 shape
   *
   * Add 算子的输出 shape 与输入相同
   */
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

  /**
   * @brief 推导输出数据类型
   *
   * Add 算子的输出数据类型与输入相同
   */
  graphStatus InferDataType(gert::InferDataTypeContext *ctx) override {
    return ctx->SetOutputDataType(kOutputZ, ctx->GetInputDataType(kInputX));
  }
};

REG_AUTO_MAPPING_OP(AddNoRefreshOp);

}  // namespace ge
