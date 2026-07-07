/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <string>
#include <vector>
#include "acl/acl.h"

#define INFO_LOG(fmt, ...) printf("[INFO] " fmt "\n", ##__VA_ARGS__)
#define ERROR_LOG(fmt, ...) printf("[ERROR] " fmt "\n", ##__VA_ARGS__)

constexpr int kExpectedArgc = 3;

struct ModelContext {
  uint32_t modelId{0};
  aclmdlDesc *modelDesc{nullptr};
  aclmdlDataset *inputDataset{nullptr};
  aclmdlDataset *outputDataset{nullptr};
  void *devPtrOut{nullptr};
  size_t outputBufferSize{0};
  std::string label;
};

struct ModelResult {
  bool success{false};
  float first_element{0.0f};
};

bool LoadModel(const char *model_path, ModelContext &ctx) {
  aclError ret = aclmdlLoadFromFile(model_path, &ctx.modelId);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("[%s] Failed to load model: %s, error: %d", ctx.label.c_str(), model_path, ret);
    return false;
  }
  INFO_LOG("[%s] Model loaded: %s, modelId: %u", ctx.label.c_str(), model_path, ctx.modelId);

  ctx.modelDesc = aclmdlCreateDesc();
  aclmdlGetDesc(ctx.modelDesc, ctx.modelId);

  ctx.inputDataset = aclmdlCreateDataset();
  size_t numInputs = aclmdlGetNumInputs(ctx.modelDesc);
  for (size_t i = 0; i < numInputs; ++i) {
    size_t bufferSize = aclmdlGetInputSizeByIndex(ctx.modelDesc, i);
    void *devPtr = nullptr;
    aclrtMalloc(&devPtr, bufferSize, ACL_MEM_MALLOC_NORMAL_ONLY);

    std::vector<float> hostData(bufferSize / sizeof(float), 1.0f);
    aclrtMemcpy(devPtr, bufferSize, hostData.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE);

    aclDataBuffer *inputData = aclCreateDataBuffer(devPtr, bufferSize);
    aclmdlAddDatasetBuffer(ctx.inputDataset, inputData);
  }

  ctx.outputBufferSize = aclmdlGetOutputSizeByIndex(ctx.modelDesc, 0);
  aclrtMalloc(&ctx.devPtrOut, ctx.outputBufferSize, ACL_MEM_MALLOC_NORMAL_ONLY);
  ctx.outputDataset = aclmdlCreateDataset();
  aclDataBuffer *outputData = aclCreateDataBuffer(ctx.devPtrOut, ctx.outputBufferSize);
  aclmdlAddDatasetBuffer(ctx.outputDataset, outputData);

  return true;
}

ModelResult ExecuteModel(const ModelContext &ctx) {
  ModelResult result{false, 0.0f};
  aclError ret = aclmdlExecute(ctx.modelId, ctx.inputDataset, ctx.outputDataset);
  if (ret == ACL_SUCCESS) {
    INFO_LOG("[%s] Model executed successfully!", ctx.label.c_str());
    std::vector<float> hostOut(ctx.outputBufferSize / sizeof(float));
    aclrtMemcpy(hostOut.data(), ctx.outputBufferSize, ctx.devPtrOut, ctx.outputBufferSize,
                ACL_MEMCPY_DEVICE_TO_HOST);
    INFO_LOG("[%s] First element of output: %f", ctx.label.c_str(), hostOut[0]);
    result.success = true;
    result.first_element = hostOut[0];
  } else {
    ERROR_LOG("[%s] Model execution failed, error code: %d", ctx.label.c_str(), ret);
  }
  return result;
}

void UnloadModel(ModelContext &ctx) {
  if (ctx.modelDesc != nullptr) {
    aclmdlDestroyDesc(ctx.modelDesc);
    ctx.modelDesc = nullptr;
  }
  aclmdlUnload(ctx.modelId);
  INFO_LOG("[%s] Model unloaded, modelId: %u", ctx.label.c_str(), ctx.modelId);
}

int main(int argc, char *argv[]) {
  if (argc != kExpectedArgc) {
    ERROR_LOG("Usage: %s <model_a_path> <model_b_path>", argv[0]);
    return 1;
  }
  const char *modelPathA = argv[1];
  const char *modelPathB = argv[2];

  aclInit(nullptr);
  int32_t deviceId = 0;
  aclrtSetDevice(deviceId);

  INFO_LOG("========== Concurrent loading of two models in one process ==========");

  ModelContext ctxA;
  ctxA.label = "ModelA";
  ModelContext ctxB;
  ctxB.label = "ModelB";

  INFO_LOG("---------- Step 1: Load both models ----------");
  bool loadA = LoadModel(modelPathA, ctxA);
  bool loadB = LoadModel(modelPathB, ctxB);
  if (!loadA || !loadB) {
    ERROR_LOG("Failed to load one or both models.");
    if (loadA) { UnloadModel(ctxA); }
    if (loadB) { UnloadModel(ctxB); }
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 1;
  }
  INFO_LOG("Both models loaded concurrently, modelId A: %u, modelId B: %u", ctxA.modelId, ctxB.modelId);

  INFO_LOG("---------- Step 2: Execute both models ----------");
  const auto resultA = ExecuteModel(ctxA);
  const auto resultB = ExecuteModel(ctxB);

  INFO_LOG("---------- Step 3: Unload both models ----------");
  UnloadModel(ctxA);
  UnloadModel(ctxB);

  INFO_LOG("========== Results ==========");
  if (resultA.success && resultB.success) {
    INFO_LOG("ModelA output: %f (expected 3.000000)", resultA.first_element);
    INFO_LOG("ModelB output: %f (expected 7.000000)", resultB.first_element);
    if (resultA.first_element != resultB.first_element) {
      INFO_LOG("SUCCESS: Two models with same op name 'AddCustom' produced different outputs, "
               "model-level registry isolation is working!");
    } else {
      ERROR_LOG("FAILURE: Two models produced the same output, registry isolation may not be working.");
    }
  } else {
    ERROR_LOG("One or both models failed to execute.");
  }

  aclrtResetDevice(deviceId);
  aclFinalize();

  return (resultA.success && resultB.success) ? 0 : 1;
}
