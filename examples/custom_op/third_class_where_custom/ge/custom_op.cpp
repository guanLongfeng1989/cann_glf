/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "where_like_custom.h"

#include <dlfcn.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "acl/acl_rt.h"
#include "acl/acl_rt_compile.h"
#include "graph/custom_op.h"

using KernelBinary = std::vector<uint8_t>;


namespace custom_op_compile_context_utils {
ge::graphStatus BuildRtcCompileOptionFromContext(gert::OpCompileContext *ctx, std::string &rtc_compile_option);
void DumpComputeNodeInfo(gert::OpCompileContext *ctx);
void DumpCompileOption(gert::OpCompileContext *ctx, const char *option_key);
void DumpPlatformInfos(gert::OpCompileContext *ctx);
}  // namespace custom_op_compile_context_utils

#define CHECK_ACL(x)                                                                  \
  do {                                                                                \
    aclError __ret = x;                                                               \
    if (__ret != ACL_ERROR_NONE) {                                                    \
      std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << __ret << std::endl; \
      return ge::GRAPH_FAILED;                                                        \
    }                                                                                 \
  } while (0)

namespace {
constexpr const char *kKernelSourceFileName = "where_like_custom_kernel.asc";
constexpr const char *kKernelFuncName = "where_like_custom";
constexpr const char *kCompileOptionDeviceId = "ge.exec.deviceId";
constexpr const char *kCompileOptionJitCompile = "ge.jit_compile";
constexpr size_t kInputIndex = 0U;
constexpr size_t kOutputIndex = 0U;
constexpr int64_t kUnknownDim = -1;
constexpr int64_t kIndexRank = 1;
constexpr size_t kShapeBufferSlots = 26U;
constexpr uint64_t kShapeBufferDtypeFlag = 1ULL << 31U;

bool IsUnknownRank(const gert::Shape *shape) {
  return (shape == nullptr) || (shape->GetDimNum() == 0U);
}

int64_t GetIndexRank(const gert::Shape *shape) {
  if (IsUnknownRank(shape)) {
    return kUnknownDim;
  }
  return static_cast<int64_t>(shape->GetDimNum());
}

void SetWhereOutputShape(gert::Shape *shape, int64_t first_dim) {
  if (shape == nullptr) {
    return;
  }
  shape->SetDimNum(0U);
  shape->AppendDim(first_dim);
  shape->AppendDim(kIndexRank);
}

ge::graphStatus UpdateOutputShapeFromDeviceBuffer(gert::Tensor *output, const void *shape_buffer) {
  if ((output == nullptr) || (shape_buffer == nullptr)) {
    return ge::GRAPH_FAILED;
  }

  uint64_t host_shape_buffer[kShapeBufferSlots] = {};
  CHECK_ACL(aclrtMemcpy(host_shape_buffer, sizeof(host_shape_buffer), shape_buffer, sizeof(host_shape_buffer),
                        ACL_MEMCPY_DEVICE_TO_HOST));

  const uint64_t dim_num = host_shape_buffer[0] & ~kShapeBufferDtypeFlag;
  if (dim_num >= kShapeBufferSlots) {
    std::cerr << __FILE__ << ":" << __LINE__ << " invalid output dim num: " << dim_num << std::endl;
    return ge::GRAPH_FAILED;
  }

  gert::Shape actual_shape;
  for (uint64_t i = 0U; i < dim_num; ++i) {
    actual_shape.AppendDim(static_cast<int64_t>(host_shape_buffer[i + 1U]));
  }

  const int64_t actual_size = ge::GetSizeInBytes(actual_shape.GetShapeSize(), output->GetDataType());
  if ((actual_size < 0) || (static_cast<size_t>(actual_size) > output->GetSize())) {
    std::cerr << __FILE__ << ":" << __LINE__ << " invalid actual output size: " << actual_size
              << ", max output size: " << output->GetSize() << std::endl;
    return ge::GRAPH_FAILED;
  }

  output->MutableOriginShape() = actual_shape;
  output->MutableStorageShape() = actual_shape;
  output->MutableTensorData().SetSize(static_cast<size_t>(actual_size));
  return ge::GRAPH_SUCCESS;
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

std::string GetCurrentLibraryDir() {
  Dl_info info {};
  if ((dladdr(reinterpret_cast<void *>(&GetCurrentLibraryDir), &info) == 0) || (info.dli_fname == nullptr)) {
    return {};
  }
  const std::string library_path = info.dli_fname;
  const auto pos = library_path.find_last_of('/');
  if (pos == std::string::npos) {
    return ".";
  }
  if (pos == 0U) {
    return "/";
  }
  return library_path.substr(0U, pos);
}

std::string GetKernelSourcePath() {
  const auto library_dir = GetCurrentLibraryDir();
  if (library_dir.empty()) {
    return {};
  }
  if (library_dir == "/") {
    return library_dir + kKernelSourceFileName;
  }
  return library_dir + "/" + kKernelSourceFileName;
}

}  // namespace

namespace ge {
class WhereLikeCustom : public EagerExecuteOp, public CompilableOp, public ShapeInferOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    if ((ctx == nullptr) || device_elf_.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " invalid execute state, ctx: " << ctx
                << ", kernel binary size: " << device_elf_.size() << std::endl;
      return GRAPH_FAILED;
    }

    const gert::Tensor *input_x = ctx->GetInputTensor(kInputIndex);
    if (input_x == nullptr) {
      std::cerr << __FILE__ << ":" << __LINE__ << " input tensor is null" << std::endl;
      return GRAPH_FAILED;
    }
    const int64_t element_count = input_x->GetShapeSize();
    if (element_count < 0) {
      std::cerr << __FILE__ << ":" << __LINE__ << " invalid input shape size: " << element_count << std::endl;
      return GRAPH_FAILED;
    }
    long origin_dim_num = input_x->GetOriginShape().GetDimNum();
    long storage_dim_num = input_x->GetStorageShape().GetDimNum();
    const gert::StorageShape max_shape({element_count, origin_dim_num}, {element_count, storage_dim_num});
    const gert::StorageFormat &format = input_x->GetFormat();
    gert::Tensor *output_y = ctx->MallocOutputTensor(kOutputIndex, max_shape, format, DT_INT64);
    void *shape_buffer = ctx->MallocWorkSpace(kShapeBufferSlots * sizeof(uint64_t));
    if ((output_y == nullptr) || (shape_buffer == nullptr)) {
      std::cerr << __FILE__ << ":" << __LINE__ << " failed to prepare output, output_y: " << output_y
                << ", shape_buffer: " << shape_buffer << std::endl;
      return GRAPH_FAILED;
    }

    aclrtBinHandle bin_handle = nullptr;
    aclrtFuncHandle func_handle = nullptr;
    aclrtBinaryLoadOption binary_load_option;
    aclrtBinaryLoadOptions binary_load_options;
    binary_load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
    binary_load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
    binary_load_options.numOpt = 1U;
    binary_load_options.options = &binary_load_option;

    CHECK_ACL(aclrtBinaryLoadFromData(device_elf_.data(), device_elf_.size(), &binary_load_options, &bin_handle));
    CHECK_ACL(aclrtBinaryGetFunction(bin_handle, kKernelFuncName, &func_handle));

    struct __attribute__((packed)) {
      const void *arg0 __attribute__((aligned(8)));
      void *arg1 __attribute__((aligned(8)));
      void *arg2 __attribute__((aligned(8)));
      uint64_t arg3 __attribute__((aligned(8)));
    } args = {input_x->GetAddr(), output_y->GetAddr(), shape_buffer, static_cast<uint64_t>(element_count)};

    constexpr uint32_t kBlockNum = 1U;
    CHECK_ACL(aclrtLaunchKernelWithHostArgs(func_handle, kBlockNum, ctx->GetStream(), nullptr,
                                            static_cast<void *>(&args), sizeof(args), nullptr, 0U));
    CHECK_ACL(aclrtSynchronizeStream(ctx->GetStream()));
    const graphStatus update_shape_ret = UpdateOutputShapeFromDeviceBuffer(output_y, shape_buffer);
    CHECK_ACL(aclrtBinaryUnLoad(bin_handle));
    return update_shape_ret;
  }

  graphStatus Compile(gert::OpCompileContext *ctx) override {
    if (ctx == nullptr) {
      std::cerr << __FILE__ << ":" << __LINE__ << " Compile context is null" << std::endl;
      return GRAPH_FAILED;
    }
    custom_op_compile_context_utils::DumpCompileOption(ctx, kCompileOptionDeviceId);
    custom_op_compile_context_utils::DumpCompileOption(ctx, kCompileOptionJitCompile);
    custom_op_compile_context_utils::DumpComputeNodeInfo(ctx);
    custom_op_compile_context_utils::DumpPlatformInfos(ctx);

    const auto source_path = GetKernelSourcePath();
    const auto source = LoadTextFromFile(source_path);
    if (source.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " invalid compile input, source_path: " << source_path << std::endl;
      return GRAPH_FAILED;
    }

    std::string rtc_compile_option;
    const auto build_option_ret =
        custom_op_compile_context_utils::BuildRtcCompileOptionFromContext(ctx, rtc_compile_option);
    if (build_option_ret != GRAPH_SUCCESS) {
      return build_option_ret;
    }

    aclrtcProg prog = nullptr;
    CHECK_ACL(aclrtcCreateProg(&prog, source.c_str(), kKernelFuncName, 0U, nullptr, nullptr));
    const char *options[] = {rtc_compile_option.c_str()};
    CHECK_ACL(aclrtcCompileProg(prog, sizeof(options) / sizeof(options[0]), options));

    size_t bin_data_size = 0U;
    CHECK_ACL(aclrtcGetBinDataSize(prog, &bin_data_size));
    KernelBinary device_elf(bin_data_size);
    CHECK_ACL(aclrtcGetBinData(prog, reinterpret_cast<char *>(device_elf.data())));

    device_elf_ = std::move(device_elf);
    CHECK_ACL(aclrtcDestroyProg(&prog));
    return GRAPH_SUCCESS;
  }

  graphStatus InferShape(gert::InferShapeContext *ctx) override {
    const auto *const input_shape = ctx->GetInputShape(kInputIndex);
    auto *const output_shape = ctx->GetOutputShape(kOutputIndex);
    if (output_shape == nullptr) {
      return GRAPH_FAILED;
    }

    // The exact number of matched indices depends on runtime data, so dim[0] always stays unknown.
    SetWhereOutputShape(output_shape, kUnknownDim);
    output_shape->SetDim(1U, GetIndexRank(input_shape));
    return GRAPH_SUCCESS;
  }

  graphStatus InferDataType(gert::InferDataTypeContext *ctx) override {
    return ctx->SetOutputDataType(kOutputIndex, DT_INT64);
  }

 private:
  KernelBinary device_elf_;
};

REG_AUTO_MAPPING_OP(WhereLikeCustom);
}  // namespace ge
