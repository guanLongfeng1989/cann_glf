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
 * @file main.cc
 * @brief 独立测试程序：验证自定义算子 kernel 的正确性
 *
 * 本程序独立于 GE 框架运行，直接调用 ACL API 测试 kernel：
 * 1. 初始化 ACL 环境
 * 2. 使用 RTC 编译 kernel
 * 3. 分配设备内存并准备测试数据
 * 4. 启动 kernel 执行计算
 * 5. 验证计算结果精度
 *
 * 用途：
 * - 快速验证 kernel 逻辑正确性
 * - 不依赖 GE 框架，便于调试
 */

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include "acl/acl.h"
#include "acl/acl_rt_compile.h"

namespace {
/**
 * @brief 常量定义
 *
 * kDim0/kDim1: 输入张量维度 [4096, 4096]
 * kNumElements: 总元素数量
 * kDataSizeBytes: 数据总字节数 (64MB)
 * kBlockSize: 每个 block 处理的元素数量
 * kMaxBlocks: 最大 block 数量
 * kKernelName: kernel 函数名称
 * kKernelSourceFile: kernel 源码文件名
 */
constexpr int64_t kDim0 = 4096;
constexpr int64_t kDim1 = 4096;
constexpr int64_t kNumElements = kDim0 * kDim1;
constexpr size_t kDataSizeBytes = static_cast<size_t>(kNumElements) * sizeof(float);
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
 * @brief ACL 上下文管理器
 *
 * 使用 RAII 模式管理 ACL 资源，确保异常安全
 * 析构时自动释放所有资源，避免内存泄漏
 *
 * 管理的资源：
 * - device_id: NPU 设备 ID
 * - stream: ACL 执行流
 * - bin_handle: kernel binary 句柄
 * - func_handle: kernel 函数句柄
 * - x_ptr/y_ptr/z_ptr: 输入输出设备内存
 * - dev_args: kernel 参数设备内存
 */
struct AclContext {
  int32_t device_id = -1;
  aclrtStream stream = nullptr;
  aclrtBinHandle bin_handle = nullptr;
  aclrtFuncHandle func_handle = nullptr;
  void *x_ptr = nullptr;
  void *y_ptr = nullptr;
  void *z_ptr = nullptr;
  void *dev_args = nullptr;

  /**
   * @brief 析构函数：自动释放所有资源
   *
   * 释放顺序（与分配顺序相反）：
   * 1. dev_args
   * 2. z_ptr, y_ptr, x_ptr
   * 3. bin_handle
   * 4. stream
   * 5. reset device
   * 6. finalize ACL
   */
  ~AclContext() {
    if (dev_args != nullptr) {
      aclrtFree(dev_args);
    }
    if (z_ptr != nullptr) {
      aclrtFree(z_ptr);
    }
    if (y_ptr != nullptr) {
      aclrtFree(y_ptr);
    }
    if (x_ptr != nullptr) {
      aclrtFree(x_ptr);
    }
    if (bin_handle != nullptr) {
      aclrtBinaryUnLoad(bin_handle);
    }
    if (stream != nullptr) {
      aclrtDestroyStream(stream);
    }
    if (device_id >= 0) {
      aclrtResetDevice(device_id);
    }
    aclFinalize();
  }
};

/**
 * @brief 获取 kernel 源码文件路径
 *
 * 从环境变量 ASCEND_CUSTOM_OPP_PATH 获取自定义算子包路径
 * kernel 源码位于：{opp_path}/op_graph/lib/linux/aarch64/add_custom.asc
 *
 * @return kernel 源码文件路径
 */
std::string GetKernelSourcePath() {
  const char *opp_path = std::getenv("ASCEND_CUSTOM_OPP_PATH");
  if (opp_path != nullptr) {
    std::string path = opp_path;
    size_t colon_pos = path.find(':');
    if (colon_pos != std::string::npos) {
      path = path.substr(0, colon_pos);
    }
    return path + "/op_graph/lib/linux/aarch64/" + kKernelSourceFile;
  }
  return kKernelSourceFile;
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
 * @brief 检测可用的 NPU 设备
 *
 * 优先使用环境变量 ASCEND_DEVICE_ID 指定的设备
 * 否则遍历所有设备，返回第一个可用的设备 ID
 *
 * @return 设备 ID，失败返回 -1
 */
int32_t DetectDevice() {
  const char *env_dev = std::getenv("ASCEND_DEVICE_ID");
  if (env_dev != nullptr) {
    return std::atoi(env_dev);
  }
  uint32_t dev_count = 0;
  aclrtGetDeviceCount(&dev_count);
  for (uint32_t i = 0; i < dev_count; ++i) {
    if (aclrtSetDevice(static_cast<int32_t>(i)) == ACL_ERROR_NONE) {
      aclrtResetDevice(static_cast<int32_t>(i));
      return static_cast<int32_t>(i);
    }
  }
  return -1;
}

/**
 * @brief 初始化 ACL 环境
 *
 * 执行流程：
 * 1. 初始化 ACL
 * 2. 检测并设置 NPU 设备
 * 3. 创建执行流
 *
 * @param ctx ACL 上下文
 * @return true 表示成功，false 表示失败
 */
bool InitAcl(AclContext &ctx) {
  if (aclInit(nullptr) != ACL_ERROR_NONE) {
    std::cerr << "Failed to init ACL" << std::endl;
    return false;
  }

  ctx.device_id = DetectDevice();
  if (ctx.device_id < 0) {
    std::cerr << "No available NPU device found" << std::endl;
    return false;
  }

  if (aclrtSetDevice(ctx.device_id) != ACL_ERROR_NONE) {
    std::cerr << "Failed to set device " << ctx.device_id << std::endl;
    return false;
  }

  if (aclrtCreateStream(&ctx.stream) != ACL_ERROR_NONE) {
    std::cerr << "Failed to create stream" << std::endl;
    return false;
  }

  return true;
}

/**
 * @brief 编译 kernel
 *
 * 执行流程：
 * 1. 加载 kernel 源码
 * 2. 获取 NPU 架构信息
 * 3. 使用 RTC 编译 kernel
 * 4. 获取编译后的 binary 数据
 * 5. 加载 binary 并获取函数句柄
 *
 * @param ctx ACL 上下文
 * @return true 表示成功，false 表示失败
 */
bool CompileKernel(AclContext &ctx) {
  // 加载 kernel 源码
  const auto source_path = GetKernelSourcePath();
  const auto source = LoadTextFromFile(source_path);
  if (source.empty()) {
    std::cerr << "Failed to load kernel source from: " << source_path << std::endl;
    return false;
  }

  // 创建 RTC 编译程序
  aclrtcProg prog = nullptr;
  if (aclrtcCreateProg(&prog, source.c_str(), kKernelName, 0, nullptr, nullptr) != ACL_ERROR_NONE) {
    std::cerr << "aclrtcCreateProg failed" << std::endl;
    return false;
  }

  // 获取 NPU 架构信息，生成编译选项
  int64_t npu_arch = 0;
  aclError ret = aclrtGetDeviceInfo(ctx.device_id, ACL_DEV_ATTR_NPU_ARCH, &npu_arch);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to get NPU arch, error: " << ret << ", using default dav-2201" << std::endl;
    npu_arch = 2201;
  }

  // 编译 kernel
  const std::string compile_option = "--npu-arch=dav-" + std::to_string(npu_arch);
  const char *options[] = {compile_option.c_str()};
  ret = aclrtcCompileProg(prog, 1, options);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtcCompileProg failed, error: " << ret << std::endl;
    aclrtcDestroyProg(&prog);
    return false;
  }

  // 获取编译后的 binary 大小
  size_t bin_size = 0;
  ret = aclrtcGetBinDataSize(prog, &bin_size);
  if (ret != ACL_ERROR_NONE) {
    aclrtcDestroyProg(&prog);
    return false;
  }

  // 获取 binary 数据
  std::vector<char> bin_data(bin_size);
  ret = aclrtcGetBinData(prog, bin_data.data());
  aclrtcDestroyProg(&prog);
  if (ret != ACL_ERROR_NONE) {
    return false;
  }

  // 配置 binary 加载选项
  aclrtBinaryLoadOption binary_load_option;
  aclrtBinaryLoadOptions binary_load_options;
  binary_load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
  binary_load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
  binary_load_options.numOpt = 1;
  binary_load_options.options = &binary_load_option;

  // 加载 binary
  ret = aclrtBinaryLoadFromData(bin_data.data(), bin_size, &binary_load_options, &ctx.bin_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtBinaryLoadFromData failed, error: " << ret << std::endl;
    return false;
  }

  // 获取 kernel 函数句柄
  ret = aclrtBinaryGetFunction(ctx.bin_handle, kKernelName, &ctx.func_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtBinaryGetFunction failed, error: " << ret << std::endl;
    return false;
  }

  return true;
}

/**
 * @brief 分配设备内存
 *
 * 分配输入 x、输入 y、输出 z 和 kernel 参数的设备内存
 * 使用 ACL_MEM_MALLOC_HUGE_FIRST 策略优先分配大页内存
 *
 * @param ctx ACL 上下文
 * @return true 表示成功，false 表示失败
 */
bool AllocateMemory(AclContext &ctx) {
  if (aclrtMalloc(&ctx.x_ptr, kDataSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE ||
      aclrtMalloc(&ctx.y_ptr, kDataSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE ||
      aclrtMalloc(&ctx.z_ptr, kDataSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE ||
      aclrtMalloc(&ctx.dev_args, sizeof(AddArgs), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE) {
    std::cerr << "Failed to allocate device memory" << std::endl;
    return false;
  }
  return true;
}

/**
 * @brief 验证计算结果精度
 *
 * 逐元素比较 host_z[i] 与预期值 (host_x[i] + host_y[i])
 * 容差阈值为 1e-5，超过阈值的元素计为错误
 *
 * @param host_x 输入 x 的主机数据
 * @param host_y 输入 y 的主机数据
 * @param host_z 输出 z 的主机数据（从设备拷贝回来）
 * @return true 表示精度校验通过，false 表示失败
 */
bool VerifyResult(const std::vector<float> &host_x, const std::vector<float> &host_y,
                  const std::vector<float> &host_z) {
  int error_count = 0;
  float max_error = 0.0f;

  // 逐元素计算误差
  for (int i = 0; i < kNumElements; ++i) {
    float expected = host_x[i] + host_y[i];
    float error = std::abs(host_z[i] - expected);
    max_error = std::max(max_error, error);

    // 超过容差阈值则计为错误
    if (error > 1e-5f) {
      error_count++;
      if (error_count <= 10) {
        std::cerr << "[DEBUG] Error at [" << i << "]: expected=" << expected << ", got=" << host_z[i] << std::endl;
      }
    }
  }

  // 输出校验结果
  if (error_count > 0) {
    std::cerr << "[ERROR] Precision check failed: " << error_count << " errors out of " << kNumElements
              << " elements, max_error=" << max_error << std::endl;
    return false;
  }
  std::cout << "[INFO] Precision check passed, max_error=" << max_error << std::endl;
  return true;
}
}  // namespace

/**
 * @brief 主函数
 *
 * 执行流程：
 * 1. 初始化 ACL 环境
 * 2. 编译 kernel
 * 3. 分配设备内存
 * 4. 准备测试数据并拷贝到设备
 * 5. 启动 kernel 执行计算
 * 6. 等待执行完成
 * 7. 拷贝结果回主机
 * 8. 验证计算结果精度
 * 9. 清理资源（由 AclContext 析构函数自动完成）
 */
int main() {
  std::cout << "=== Standalone Kernel Test ===" << std::endl;

  // 初始化环境（RAII 管理资源）
  AclContext ctx;
  if (!InitAcl(ctx) || !CompileKernel(ctx) || !AllocateMemory(ctx)) {
    return 1;
  }

  // 准备主机测试数据
  std::vector<float> host_x(kNumElements);
  std::vector<float> host_y(kNumElements);
  std::vector<float> host_z(kNumElements);

  // 生成测试数据：简单的模式数据便于验证
  for (int i = 0; i < kNumElements; ++i) {
    host_x[i] = static_cast<float>(i % 100) / 100.0f;
    host_y[i] = static_cast<float>((i + 50) % 100) / 100.0f;
  }

  // 将输入数据拷贝到设备
  if (aclrtMemcpy(ctx.x_ptr, kDataSizeBytes, host_x.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE) !=
          ACL_ERROR_NONE ||
      aclrtMemcpy(ctx.y_ptr, kDataSizeBytes, host_y.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE) !=
          ACL_ERROR_NONE) {
    std::cerr << "Failed to copy input data to device" << std::endl;
    return 1;
  }

  // 计算 kernel 启动参数
  const uint32_t num_blocks = std::min((static_cast<uint32_t>(kNumElements) + kBlockSize - 1) / kBlockSize, kMaxBlocks);
  AddArgs args = {ctx.x_ptr, ctx.y_ptr, ctx.z_ptr};

  // 将 kernel 参数拷贝到设备
  if (aclrtMemcpy(ctx.dev_args, sizeof(args), &args, sizeof(args), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_ERROR_NONE) {
    std::cerr << "Failed to copy args to device" << std::endl;
    return 1;
  }

  // 启动 kernel
  aclError ret = aclrtLaunchKernelV2(ctx.func_handle, num_blocks, ctx.dev_args, sizeof(args), nullptr, ctx.stream);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to launch kernel, error: " << ret << std::endl;
    return 1;
  }

  // 等待执行完成
  if (aclrtSynchronizeStream(ctx.stream) != ACL_ERROR_NONE) {
    std::cerr << "Failed to synchronize stream" << std::endl;
    return 1;
  }

  // 拷贝结果回主机
  if (aclrtMemcpy(host_z.data(), kDataSizeBytes, ctx.z_ptr, kDataSizeBytes, ACL_MEMCPY_DEVICE_TO_HOST) !=
      ACL_ERROR_NONE) {
    std::cerr << "Failed to copy output data from device" << std::endl;
    return 1;
  }

  // 验证计算结果
  bool success = VerifyResult(host_x, host_y, host_z);
  std::cout << "=== Test completed ===" << std::endl;
  return success ? 0 : 1;
}
