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
#include "acl/acl_rt.h"
#include "graph/custom_op.h"
#include "add_custom.h"
#include "add_custom_kernel.h"

namespace {
constexpr size_t kInputX = 0U;
constexpr size_t kInputY = 1U;
constexpr size_t kOutputZ = 0U;
constexpr uint32_t kBlockSize = 1024;
constexpr uint32_t kMaxBlocks = 65535;
}  // namespace

namespace ge {

class AddRefreshOp : public EagerExecuteOp, public ArgsUpdater, public ShapeInferOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    if (ctx == nullptr) {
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
      void *x_ptr __attribute__((aligned(8)));
      void *y_ptr __attribute__((aligned(8)));
      void *z_ptr __attribute__((aligned(8)));
      uint32_t n_elements __attribute__((aligned(4)));
    };

    AddArgs args = {const_cast<void *>(input_x->GetAddr()), const_cast<void *>(input_y->GetAddr()),
                    const_cast<void *>(output_z->GetAddr()), n_elements};

    const gert::KernelArgs *dev_args = ctx->MallocReadOnlyDevArgs(&args, sizeof(args));
    if (dev_args == nullptr) {
      std::cerr << "MallocReadOnlyDevArgs failed" << std::endl;
      return GRAPH_FAILED;
    }

    launch_add_custom(static_cast<uint8_t *>(const_cast<void *>(input_x->GetAddr())),
                      static_cast<uint8_t *>(const_cast<void *>(input_y->GetAddr())),
                      static_cast<uint8_t *>(const_cast<void *>(output_z->GetAddr())), n_elements, num_blocks,
                      ctx->GetStream());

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
      void *x_ptr __attribute__((aligned(8)));
      void *y_ptr __attribute__((aligned(8)));
      void *z_ptr __attribute__((aligned(8)));
      uint32_t n_elements __attribute__((aligned(4)));
    };

    auto *args = static_cast<AddArgs *>(host_args->args_data);
    args->x_ptr = const_cast<void *>(input_x->GetAddr());
    args->y_ptr = const_cast<void *>(input_y->GetAddr());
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
    if (ctx == nullptr) {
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

    launch_add_custom(static_cast<uint8_t *>(const_cast<void *>(input_x->GetAddr())),
                      static_cast<uint8_t *>(const_cast<void *>(input_y->GetAddr())),
                      static_cast<uint8_t *>(const_cast<void *>(output_z->GetAddr())), n_elements, num_blocks,
                      ctx->GetStream());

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
