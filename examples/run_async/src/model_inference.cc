/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "model_inference.h"
#include <dlfcn.h>
#include <acl.h>
#include <iostream>
#include <utility>
#include <tensorflow_parser.h>
#include <onnx_parser.h>
#include "tensor_utils.h"

namespace gerec {
namespace {
inline void FreeDevice(std::vector<gert::Tensor> &device_tensors) {
  for (auto &t : device_tensors) {
    if (t.GetAddr() != nullptr) {
      aclrtFree(t.GetAddr());
    }
  }
}

inline bool CopySingle(const std::vector<gert::Tensor> &src, std::vector<gert::Tensor> &dst, aclrtMemcpyKind kind) {
  if (src.size() != dst.size()) {
    std::cout << "src size: " << src.size() << " is not equal to dst size: " << dst.size() << std::endl;
    return false;
  }
  for (size_t i = 0; i < src.size(); ++i) {
    size_t bytes = src[i].GetSize();
    aclError acl_ret = aclrtMemcpy(dst[i].GetAddr(), bytes, src[i].GetAddr(), bytes, kind);
    if (acl_ret != ACL_ERROR_NONE) {
      std::cout << "CopySingle failed at index " << i << ", ret=" << acl_ret << std::endl;
      return false;
    }
  }
  return true;
}

inline bool CopyH2D(const std::vector<gert::Tensor> &host, std::vector<gert::Tensor> &dev) {
  return CopySingle(host, dev, ACL_MEMCPY_HOST_TO_DEVICE);
}

inline bool CopyD2H(const std::vector<gert::Tensor> &dev, std::vector<gert::Tensor> &host) {
  return CopySingle(dev, host, ACL_MEMCPY_DEVICE_TO_HOST);
}

inline bool ConstructHostOutputs(const std::vector<gert::Tensor> &dev, std::vector<gert::Tensor> &host) {
  host.resize(dev.size());
  for (size_t i = 0UL; i < host.size(); i++) {
    host[i].GetShape() = dev[i].GetShape();
    host[i].MutableFormat() = dev[i].GetFormat();
    host[i].SetDataType(dev[i].GetDataType());
    if (AllocateBufferForHostTensor(host[i]) != ge::SUCCESS) {
      return false;
    }
  }
  return true;
}

inline bool MakeDeviceTensorFromHost(const std::vector<gert::Tensor> &host_tensors,
                                     std::vector<gert::Tensor> &device_tensors) {
  device_tensors.clear();
  device_tensors.reserve(host_tensors.size());
  for (const auto &ht : host_tensors) {
    const size_t bytes = ht.GetSize();
    void *dev = nullptr;
    aclError acl_ret = aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (acl_ret != ACL_ERROR_NONE) {
      std::cout << "aclrtMalloc failed, ret=" << acl_ret << std::endl;
      return false;
    }
    gert::TensorData td(dev, nullptr, bytes, gert::kOnDeviceHbm);
    gert::Tensor dt;
    dt.SetDataType(ht.GetDataType());
    dt.GetShape() = ht.GetShape();
    dt.MutableFormat() = ht.GetFormat();
    dt.SetData(std::move(td));
    device_tensors.emplace_back(std::move(dt));
  }
  return true;
}

ge::Status ConstructInputDeviceTensor(
    const std::vector<gert::Tensor> &host_inputs,
    std::vector<gert::Tensor> &device_inputs) {
  if (!MakeDeviceTensorFromHost(host_inputs, device_inputs)) {
    return ge::FAILED;
  }
  if (!CopyH2D(host_inputs, device_inputs)) {
    FreeDevice(device_inputs);
    return ge::FAILED;
  }
  return ge::SUCCESS;
}
}

ModelInference::ModelInference(const std::string &model_path, ModelType model_type,
    uint64_t device_id, const std::string &rank_table)
    : model_path_(model_path), model_type_(model_type), device_id_(device_id), rank_table_(rank_table) {}

ModelInference::~ModelInference() {
  if (!rank_table_.empty()) {
    HcclCommDestroy(hccl_comm_);
  }
  ge::GEFinalize();
  aclFinalize();
  dlclose(tilelang_so_handle_);
  dlclose(codegen_so_handle_);
}

ge::Status ModelInference::Init() {
  std::map<ge::AscendString, ge::AscendString> session_options = {
      {ge::AscendString("ge.exec.precision_mode"), ge::AscendString("allow_fp32_to_fp16")},
      // 设置dieId
      {ge::AscendString("ge.session_device_id"), ge::AscendString(std::to_string(device_id_).c_str())}
  };
  std::map<ge::AscendString, ge::AscendString> global_options = {
      {ge::AscendString("ge.graphRunMode"), ge::AscendString("0")},
      // 设置deviceid就可以
      {ge::AscendString("ge.exec.deviceId"), ge::AscendString(std::to_string(device_id_).c_str())}
  };
  // 在GE初始化前，dlopen tilelang的so
  tilelang_so_handle_ = dlopen("/home/aotg_model/rope_bin/libtilelange_kernels_torch.so", RTLD_NOW | RTLD_GLOBAL);
  if (tilelang_so_handle_ == nullptr) {
    std::cout << "dlopen tilelang so failed, msg: " << dlerror() << std::endl;
    return ge::FAILED;
  }
  codegen_so_handle_ = dlopen("/home/aotg_model/rope_tilelang_custom/libtilelang_rope_ge_codegen.so",
      RTLD_NOW | RTLD_GLOBAL);
  if (codegen_so_handle_ == nullptr) {
    std::cout << "dlopen codegen so failed, msg: " << dlerror() << std::endl;
    return ge::FAILED;
  }

  // 初始化GE资源
  ge::Status ret = ge::GEInitialize(global_options);
  if (ret != ge::SUCCESS) {
    std::cout << "GEInitialize failed!" << std::endl;
    return ge::FAILED;
  }
  aclError acl_ret = aclInit(nullptr);
  if (acl_ret != ACL_ERROR_NONE) {
    std::cout << "Failed to init ACL, error=" << acl_ret << std::endl;
    return ge::FAILED;
  }
  std::cout << "GE Initialize success!" << std::endl;
  // 创建session资源，此资源可以共享
  session_ = std::make_shared<ge::Session>(session_options);
  // 初始化通信域
  // 指定集合通信操作使用的设备
  if (!rank_table_.empty()) {
    // 创建并初始化通信域配置项
    HcclCommConfig config;
    HcclCommConfigInit(&config);
    // 按需修改通信域配置
    std::strcpy(config.hcclCommName, "group_name_0");
    // 初始化通信域
    // 此样例以devId作为当前rank的rank id
    HcclCommInitClusterInfoConfig(rank_table_.c_str(), device_id_, &config, &hccl_comm_);
  }
  std::cout << "ModelInference Init success." << std::endl;
  return ge::SUCCESS;
}

std::unique_ptr<ge::Graph> ModelInference::ParseGraph() {
  auto graph = std::make_unique<ge::Graph>();
  // 加载air模型
  if (model_type_ == ModelType::kAir) {
    if (graph->LoadFromFile(model_path_.c_str()) != ge::GRAPH_SUCCESS) {
      std::cout << "Failed to parse Air graph" << std::endl;
      return nullptr;
    }
    return graph;
  }
  // 解析onnx模型
  if (model_type_ == ModelType::kOnnx) {
    ge::graphStatus ge_ret = ge::aclgrphParseONNX(model_path_.c_str(), {}, *graph);
    if (ge_ret != ge::GRAPH_SUCCESS) {
      std::cout << "Failed to parse onnx graph, status=" << ge_ret << std::endl;
      return nullptr;
    }
    return graph;
  }
  // 读取tensorflow模型
  if (model_type_ == ModelType::kTensorflow) {
    ge::graphStatus ge_ret = ge::aclgrphParseTensorFlow(model_path_.c_str(), {}, *graph);
    if (ge_ret != ge::GRAPH_SUCCESS) {
      std::cout << "Failed to parse TF graph, status=" << ge_ret << std::endl;
      return nullptr;
    }
    return graph;
  }
  return nullptr;
}

ge::Status ModelInference::Compile() {
  auto graph = ParseGraph();
  uint32_t graph_id_ = 0;
  auto ret = session_->AddGraph(graph_id_, *graph);
  if (ret != ge::SUCCESS) {
    std::cout << "AddGraph failed for graph " << graph_id_ << std::endl;
    return ge::FAILED;
  }
  ret = session_->CompileGraph(graph_id_);
  if (ret != ge::SUCCESS) {
    std::cout << "Compile failed for graph " << graph_id_ << std::endl;
    return ge::FAILED;
  }
  std::cout << "Graph[" << graph_id_ << "] compiled successfully!" << std::endl;
  std::cout << "ModelInference Compile success." << std::endl;
  return ge::SUCCESS;
}

ge::Status ModelInference::RunGraph(const std::vector<gert::Tensor> &host_inputs,
                                    std::vector<gert::Tensor> &host_outputs) {
  if (!session_) {
    std::cout << "Session not initialized!" << std::endl;
    return ge::FAILED;
  }
  // 执行时初始化device资源
  // 设置dieId
  aclError acl_ret = aclrtSetDevice(device_id_);
  if (acl_ret != ACL_ERROR_NONE) {
    std::cout << "aclrtSetDevice failed, ret=" << acl_ret << std::endl;
    return ge::FAILED;
  }
  // 创建流
  aclrtStream stream;
  acl_ret = aclrtCreateStream(&stream);
  if (acl_ret != ACL_ERROR_NONE) {
    std::cout << "aclrtCreateStream failed, ret=" << acl_ret << std::endl;
    return ge::FAILED;
  }

  // 加载模型
  ge::Status ret = session_->LoadGraph(graph_id_, {}, stream);
  if (ret != ge::SUCCESS) {
    std::cout << "LoadGraph failed!" << std::endl;
    return ge::FAILED;
  }
  std::cout << "LoadGraph [" << graph_id_ << "] success!" << std::endl;
  // h2d拷贝
  std::vector<gert::Tensor> device_inputs;
  if (ConstructInputDeviceTensor(host_inputs, device_inputs) != ge::SUCCESS) {
    std::cout << "Construct input device tensor failed" << std::endl;
    return ge::FAILED;
  }
  std::vector<gert::Tensor> device_outputs;

  // 静态shape的时候，需要构造输出的tensor
  if (!host_outputs.empty()) {
    if (!MakeDeviceTensorFromHost(host_outputs, device_outputs)) {
      return ge::FAILED;
    }
  }
  // 模型异步执行
  ret = session_->ExecuteGraphWithStreamAsync(graph_id_, stream, device_inputs, device_outputs);
  if (ret != ge::SUCCESS) {
    std::cout << "ExecuteGraphWithStreamAsync failed!. status: " << ret << std::endl;
    FreeDevice(device_inputs);
    FreeDevice(device_outputs);
    return ge::FAILED;
  }
  // 流同步
  acl_ret = aclrtSynchronizeStream(stream);
  if (acl_ret != ACL_ERROR_NONE) {
    std::cout << "Synchronize stream failed after executeGraphWithStreamAsync, ret=" << acl_ret << std::endl;
    FreeDevice(device_inputs);
    FreeDevice(device_outputs);
    return ge::FAILED;
  }
  // 动态shape时,可以不设置输出tensor，ExecuteGraphWithStreamAsync会自动申请输出内存并填写到device_outputs中
  // 此时需要基于device侧的执行结果申请host输出内存
  if (host_outputs.empty()) {
    if (!ConstructHostOutputs(device_outputs, host_outputs)) {
      FreeDevice(device_inputs);
      FreeDevice(device_outputs);
      return ge::FAILED;
    }
  }
  // 将device_outputs中的数据拷贝到host_outputs中
  if (!CopySingle(device_outputs, host_outputs, ACL_MEMCPY_DEVICE_TO_HOST)) {
    FreeDevice(device_inputs);
    FreeDevice(device_outputs);
    return ge::FAILED;
  }
  FreeDevice(device_inputs);
  FreeDevice(device_outputs);
  if (stream != nullptr) {
    aclrtDestroyStream(stream);
  }
  aclrtResetDevice(device_id_);
  return ge::SUCCESS;
}
} // namespace gerec