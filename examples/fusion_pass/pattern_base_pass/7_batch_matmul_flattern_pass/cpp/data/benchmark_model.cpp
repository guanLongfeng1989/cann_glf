/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * BatchMatMul融合Pass性能对比测试
 * 对比禁用融合vs启用融合的OM模型执行性能
 */
#include "acl/acl.h"
#include "acl/acl_mdl.h"
#include "acl/acl_rt.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <cstring>
#include <iomanip>

namespace {
constexpr uint32_t kDeviceId = 0;
constexpr int kWarmupIterations = 50;
constexpr int kBenchmarkIterations = 1000;
constexpr int kBatchSize = 4;
constexpr int kM = 3;
constexpr int kK = 5;
constexpr int kN = 2;

struct ModelBuffers {
    aclmdlDataset *input_dataset = nullptr;
    aclmdlDataset *output_dataset = nullptr;
    std::vector<void*> input_dev_ptrs;
    std::vector<void*> output_dev_ptrs;
    std::vector<size_t> input_sizes;
    std::vector<size_t> output_sizes;
};

void ReleaseBuffers(ModelBuffers &buffers) {
    if (buffers.input_dataset) {
        size_t num = aclmdlGetDatasetNumBuffers(buffers.input_dataset);
        for (size_t i = 0; i < num; ++i) {
            aclDataBuffer *buf = aclmdlGetDatasetBuffer(buffers.input_dataset, i);
            if (buf) {
                void *dev = aclGetDataBufferAddr(buf);
                if (dev) aclrtFree(dev);
                aclDestroyDataBuffer(buf);
            }
        }
        aclmdlDestroyDataset(buffers.input_dataset);
    }
    if (buffers.output_dataset) {
        size_t num = aclmdlGetDatasetNumBuffers(buffers.output_dataset);
        for (size_t i = 0; i < num; ++i) {
            aclDataBuffer *buf = aclmdlGetDatasetBuffer(buffers.output_dataset, i);
            if (buf) {
                void *dev = aclGetDataBufferAddr(buf);
                if (dev) aclrtFree(dev);
                aclDestroyDataBuffer(buf);
            }
        }
        aclmdlDestroyDataset(buffers.output_dataset);
    }
}

int CreateBuffers(aclmdlDesc *model_desc, ModelBuffers &buffers) {
    buffers.input_dataset = aclmdlCreateDataset();
    buffers.output_dataset = aclmdlCreateDataset();
    
    if (!buffers.input_dataset || !buffers.output_dataset) {
        std::cerr << "[Error] Failed to create datasets" << std::endl;
        return -1;
    }
    
    size_t input_num = aclmdlGetNumInputs(model_desc);
    for (size_t i = 0; i < input_num; ++i) {
        size_t size = aclmdlGetInputSizeByIndex(model_desc, i);
        void *dev = nullptr;
        aclError err = aclrtMalloc(&dev, size, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (err != ACL_SUCCESS) {
            std::cerr << "[Error] aclrtMalloc failed for input " << i << std::endl;
            return -1;
        }
        aclDataBuffer *buf = aclCreateDataBuffer(dev, size);
        if (!buf) {
            aclrtFree(dev);
            return -1;
        }
        err = aclmdlAddDatasetBuffer(buffers.input_dataset, buf);
        if (err != ACL_SUCCESS) {
            aclDestroyDataBuffer(buf);
            aclrtFree(dev);
            return -1;
        }
        buffers.input_dev_ptrs.push_back(dev);
        buffers.input_sizes.push_back(size);
    }
    
    size_t output_num = aclmdlGetNumOutputs(model_desc);
    for (size_t i = 0; i < output_num; ++i) {
        size_t size = aclmdlGetOutputSizeByIndex(model_desc, i);
        void *dev = nullptr;
        aclError err = aclrtMalloc(&dev, size, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (err != ACL_SUCCESS) {
            std::cerr << "[Error] aclrtMalloc failed for output " << i << std::endl;
            return -1;
        }
        aclDataBuffer *buf = aclCreateDataBuffer(dev, size);
        if (!buf) {
            aclrtFree(dev);
            return -1;
        }
        err = aclmdlAddDatasetBuffer(buffers.output_dataset, buf);
        if (err != ACL_SUCCESS) {
            aclDestroyDataBuffer(buf);
            aclrtFree(dev);
            return -1;
        }
        buffers.output_dev_ptrs.push_back(dev);
        buffers.output_sizes.push_back(size);
    }
    
    return 0;
}

int PrepareInputData(ModelBuffers &buffers) {
    std::vector<float> x_data(kBatchSize * kM * kK);
    std::vector<float> w_data(kK * kN);
    
    for (size_t i = 0; i < x_data.size(); ++i) {
        x_data[i] = static_cast<float>(i % 10) * 0.1f;
    }
    for (size_t i = 0; i < w_data.size(); ++i) {
        w_data[i] = static_cast<float>(i % 5) * 0.2f;
    }
    
    if (buffers.input_dev_ptrs.size() >= 2) {
        aclError err = aclrtMemcpy(buffers.input_dev_ptrs[0], buffers.input_sizes[0],
                                    x_data.data(), x_data.size() * sizeof(float),
                                    ACL_MEMCPY_HOST_TO_DEVICE);
        if (err != ACL_SUCCESS) {
            std::cerr << "[Error] Failed to copy x data to device" << std::endl;
            return -1;
        }
        
        err = aclrtMemcpy(buffers.input_dev_ptrs[1], buffers.input_sizes[1],
                          w_data.data(), w_data.size() * sizeof(float),
                          ACL_MEMCPY_HOST_TO_DEVICE);
        if (err != ACL_SUCCESS) {
            std::cerr << "[Error] Failed to copy w data to device" << std::endl;
            return -1;
        }
    }
    
    return 0;
}

int LoadAndExecuteModel(const char *om_path, const char *model_name) {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "Testing Model: " << model_name << std::endl;
    std::cout << "OM Path: " << om_path << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    
    uint32_t model_id = 0;
    aclError err = aclmdlLoadFromFile(om_path, &model_id);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] Failed to load model from " << om_path 
                  << ", error=" << err << std::endl;
        return -1;
    }
    std::cout << "[Info] Model loaded successfully, model_id=" << model_id << std::endl;
    
    aclmdlDesc *model_desc = aclmdlCreateDesc();
    if (!model_desc) {
        std::cerr << "[Error] Failed to create model desc" << std::endl;
        aclmdlUnload(model_id);
        return -1;
    }
    
    err = aclmdlGetDesc(model_desc, model_id);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] Failed to get model desc" << std::endl;
        aclmdlDestroyDesc(model_desc);
        aclmdlUnload(model_id);
        return -1;
    }
    
    std::cout << "\n[Info] Model Information:" << std::endl;
    std::cout << "  Input count: " << aclmdlGetNumInputs(model_desc) << std::endl;
    std::cout << "  Output count: " << aclmdlGetNumOutputs(model_desc) << std::endl;
    
    for (size_t i = 0; i < aclmdlGetNumInputs(model_desc); ++i) {
        aclmdlIODims dims;
        aclmdlGetInputDims(model_desc, i, &dims);
        std::cout << "  Input[" << i << "] dims: ";
        for (size_t d = 0; d < dims.dimCount; ++d) {
            std::cout << (d > 0 ? ", " : "") << dims.dims[d];
        }
        std::cout << std::endl;
    }
    
    for (size_t i = 0; i < aclmdlGetNumOutputs(model_desc); ++i) {
        aclmdlIODims dims;
        aclmdlGetOutputDims(model_desc, i, &dims);
        std::cout << "  Output[" << i << "] dims: ";
        for (size_t d = 0; d < dims.dimCount; ++d) {
            std::cout << (d > 0 ? ", " : "") << dims.dims[d];
        }
        std::cout << std::endl;
    }
    
    ModelBuffers buffers;
    if (CreateBuffers(model_desc, buffers) != 0) {
        std::cerr << "[Error] Failed to create buffers" << std::endl;
        aclmdlDestroyDesc(model_desc);
        aclmdlUnload(model_id);
        return -1;
    }
    
    if (PrepareInputData(buffers) != 0) {
        std::cerr << "[Error] Failed to prepare input data" << std::endl;
        ReleaseBuffers(buffers);
        aclmdlDestroyDesc(model_desc);
        aclmdlUnload(model_id);
        return -1;
    }
    
    aclrtStream stream = nullptr;
    err = aclrtCreateStream(&stream);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] Failed to create stream" << std::endl;
        ReleaseBuffers(buffers);
        aclmdlDestroyDesc(model_desc);
        aclmdlUnload(model_id);
        return -1;
    }
    
    std::cout << "\n[Info] Warmup (" << kWarmupIterations << " iterations)..." << std::endl;
    for (int i = 0; i < kWarmupIterations; ++i) {
        err = aclmdlExecute(model_id, buffers.input_dataset, buffers.output_dataset);
        if (err != ACL_SUCCESS) {
            std::cerr << "[Error] Warmup execution failed at iteration " << i << std::endl;
        }
    }
    err = aclrtSynchronizeStream(stream);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] Failed to synchronize stream after warmup" << std::endl;
    }
    std::cout << "[Info] Warmup completed" << std::endl;
    
    std::cout << "\n[Info] Benchmark (" << kBenchmarkIterations << " iterations)..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kBenchmarkIterations; ++i) {
        err = aclmdlExecute(model_id, buffers.input_dataset, buffers.output_dataset);
        if (err != ACL_SUCCESS) {
            std::cerr << "[Error] Benchmark execution failed at iteration " << i << std::endl;
        }
    }
    err = aclrtSynchronizeStream(stream);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] Failed to synchronize stream after benchmark" << std::endl;
    }
    auto end = std::chrono::high_resolution_clock::now();
    
    double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    double avg_ms = total_ms / kBenchmarkIterations;
    
    std::cout << "\n[Info] Performance Results:" << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  Total time: " << total_ms << " ms" << std::endl;
    std::cout << "  Average time per iteration: " << avg_ms << " ms" << std::endl;
    std::cout << "  Throughput: " << (1000.0 / avg_ms) << " iterations/sec" << std::endl;
    
    aclrtDestroyStream(stream);
    ReleaseBuffers(buffers);
    aclmdlDestroyDesc(model_desc);
    aclmdlUnload(model_id);
    
    std::cout << "[Info] Model " << model_name << " test completed" << std::endl;
    return 0;
}

}

int main(int argc, char *argv[]) {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "BatchMatMul Fusion Pass Performance Benchmark" << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    
    aclError err = aclInit(nullptr);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] aclInit failed, error=" << err << std::endl;
        return -1;
    }
    std::cout << "[Info] ACL initialized successfully" << std::endl;
    
    err = aclrtSetDevice(kDeviceId);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] aclrtSetDevice failed, error=" << err << std::endl;
        aclFinalize();
        return -1;
    }
    std::cout << "[Info] Device " << kDeviceId << " set successfully" << std::endl;
    
    const char *no_fusion_path = "model_no_fusion.om";
    const char *with_fusion_path = "model_with_fusion.om";
    
    int ret1 = LoadAndExecuteModel(no_fusion_path, "No Fusion (BatchMatMul)");
    int ret2 = LoadAndExecuteModel(with_fusion_path, "With Fusion (MatMul)");
    
    if (ret1 == 0 && ret2 == 0) {
        std::cout << "\n" << std::string(80, '=') << std::endl;
        std::cout << "Performance Comparison Summary" << std::endl;
        std::cout << std::string(80, '=') << std::endl;
        std::cout << "Both models executed successfully!" << std::endl;
        std::cout << "Use 'msprof' tool for detailed operator-level profiling" << std::endl;
    }
    
    aclrtResetDevice(kDeviceId);
    aclFinalize();
    
    std::cout << "\n[Info] ACL finalized, benchmark completed" << std::endl;
    return (ret1 == 0 && ret2 == 0) ? 0 : -1;
}