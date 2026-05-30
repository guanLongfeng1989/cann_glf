/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * BatchMatMul Flatten Pass performance benchmark
 * Tests fused model execution performance only
 */
#include "acl/acl.h"
#include "acl/acl_mdl.h"
#include "acl/acl_rt.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <iomanip>

namespace {
constexpr uint32_t kDeviceId = 0;
constexpr int kWarmupIterations = 50;
constexpr int kBenchmarkIterations = 1000;

struct ModelBuffers {
    aclmdlDataset *input_dataset = nullptr;
    aclmdlDataset *output_dataset = nullptr;
    std::vector<void*> input_dev_ptrs;
    std::vector<void*> output_dev_ptrs;
    std::vector<size_t> input_sizes;
    std::vector<size_t> output_sizes;
};

void ReleaseBuffers(ModelBuffers &buffers) {
    if (buffers.input_dataset != nullptr) {
        size_t num = aclmdlGetDatasetNumBuffers(buffers.input_dataset);
        for (size_t i = 0; i < num; ++i) {
            aclDataBuffer *buf = aclmdlGetDatasetBuffer(buffers.input_dataset, i);
            if (buf != nullptr) {
                void *dev = aclGetDataBufferAddr(buf);
                if (dev != nullptr) {
                    (void)aclrtFree(dev);
                }
                (void)aclDestroyDataBuffer(buf);
            }
        }
        (void)aclmdlDestroyDataset(buffers.input_dataset);
        buffers.input_dataset = nullptr;
    }
    if (buffers.output_dataset != nullptr) {
        size_t num = aclmdlGetDatasetNumBuffers(buffers.output_dataset);
        for (size_t i = 0; i < num; ++i) {
            aclDataBuffer *buf = aclmdlGetDatasetBuffer(buffers.output_dataset, i);
            if (buf != nullptr) {
                void *dev = aclGetDataBufferAddr(buf);
                if (dev != nullptr) {
                    (void)aclrtFree(dev);
                }
                (void)aclDestroyDataBuffer(buf);
            }
        }
        (void)aclmdlDestroyDataset(buffers.output_dataset);
        buffers.output_dataset = nullptr;
    }
    buffers.input_dev_ptrs.clear();
    buffers.output_dev_ptrs.clear();
    buffers.input_sizes.clear();
    buffers.output_sizes.clear();
}

int CreateBuffers(aclmdlDesc *model_desc, ModelBuffers &buffers) {
    buffers.input_dataset = aclmdlCreateDataset();
    buffers.output_dataset = aclmdlCreateDataset();

    if (buffers.input_dataset == nullptr || buffers.output_dataset == nullptr) {
        std::cerr << "[Error] Failed to create datasets" << std::endl;
        ReleaseBuffers(buffers);
        return -1;
    }

    size_t input_num = aclmdlGetNumInputs(model_desc);
    for (size_t i = 0; i < input_num; ++i) {
        size_t size = aclmdlGetInputSizeByIndex(model_desc, i);
        void *dev = nullptr;
        aclError err = aclrtMalloc(&dev, size, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (err != ACL_SUCCESS) {
            std::cerr << "[Error] aclrtMalloc failed for input " << i << std::endl;
            ReleaseBuffers(buffers);
            return -1;
        }
        aclDataBuffer *buf = aclCreateDataBuffer(dev, size);
        if (buf == nullptr) {
            (void)aclrtFree(dev);
            ReleaseBuffers(buffers);
            return -1;
        }
        err = aclmdlAddDatasetBuffer(buffers.input_dataset, buf);
        if (err != ACL_SUCCESS) {
            (void)aclDestroyDataBuffer(buf);
            (void)aclrtFree(dev);
            ReleaseBuffers(buffers);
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
            ReleaseBuffers(buffers);
            return -1;
        }
        aclDataBuffer *buf = aclCreateDataBuffer(dev, size);
        if (buf == nullptr) {
            (void)aclrtFree(dev);
            ReleaseBuffers(buffers);
            return -1;
        }
        err = aclmdlAddDatasetBuffer(buffers.output_dataset, buf);
        if (err != ACL_SUCCESS) {
            (void)aclDestroyDataBuffer(buf);
            (void)aclrtFree(dev);
            ReleaseBuffers(buffers);
            return -1;
        }
        buffers.output_dev_ptrs.push_back(dev);
        buffers.output_sizes.push_back(size);
    }

    return 0;
}

int LoadAndExecuteModel(const char *om_path, int warmup_iters, int bench_iters) {
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "Testing Fused Model (Reshape+MatMulV2+Reshape)" << std::endl;
    std::cout << "OM Path: " << om_path << std::endl;
    std::cout << "Warmup: " << warmup_iters << " iterations" << std::endl;
    std::cout << "Benchmark: " << bench_iters << " iterations" << std::endl;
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
    if (model_desc == nullptr) {
        std::cerr << "[Error] Failed to create model desc" << std::endl;
        (void)aclmdlUnload(model_id);
        return -1;
    }

    err = aclmdlGetDesc(model_desc, model_id);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] Failed to get model desc" << std::endl;
        (void)aclmdlDestroyDesc(model_desc);
        (void)aclmdlUnload(model_id);
        return -1;
    }

    std::cout << "\n[Info] Model Information:" << std::endl;
    std::cout << "  Input count: " << aclmdlGetNumInputs(model_desc) << std::endl;
    std::cout << "  Output count: " << aclmdlGetNumOutputs(model_desc) << std::endl;

    for (size_t i = 0; i < aclmdlGetNumInputs(model_desc); ++i) {
        aclmdlIODims dims;
        (void)aclmdlGetInputDims(model_desc, i, &dims);
        std::cout << "  Input[" << i << "] dims: ";
        for (size_t d = 0; d < dims.dimCount; ++d) {
            std::cout << (d > 0 ? ", " : "") << dims.dims[d];
        }
        std::cout << std::endl;
    }

    for (size_t i = 0; i < aclmdlGetNumOutputs(model_desc); ++i) {
        aclmdlIODims dims;
        (void)aclmdlGetOutputDims(model_desc, i, &dims);
        std::cout << "  Output[" << i << "] dims: ";
        for (size_t d = 0; d < dims.dimCount; ++d) {
            std::cout << (d > 0 ? ", " : "") << dims.dims[d];
        }
        std::cout << std::endl;
    }

    ModelBuffers buffers;
    if (CreateBuffers(model_desc, buffers) != 0) {
        std::cerr << "[Error] Failed to create buffers" << std::endl;
        ReleaseBuffers(buffers);
        (void)aclmdlDestroyDesc(model_desc);
        (void)aclmdlUnload(model_id);
        return -1;
    }

    aclrtStream stream = nullptr;
    err = aclrtCreateStream(&stream);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] Failed to create stream" << std::endl;
        ReleaseBuffers(buffers);
        (void)aclmdlDestroyDesc(model_desc);
        (void)aclmdlUnload(model_id);
        return -1;
    }

    std::cout << "\n[Info] Warmup (" << warmup_iters << " iterations)..." << std::endl;
    for (int i = 0; i < warmup_iters; ++i) {
        (void)aclmdlExecuteAsync(model_id, buffers.input_dataset, buffers.output_dataset, stream);
    }
    (void)aclrtSynchronizeStream(stream);
    std::cout << "[Info] Warmup completed" << std::endl;

    std::cout << "\n[Info] Benchmark (" << bench_iters << " iterations)..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < bench_iters; ++i) {
        (void)aclmdlExecuteAsync(model_id, buffers.input_dataset, buffers.output_dataset, stream);
    }
    (void)aclrtSynchronizeStream(stream);
    auto end = std::chrono::high_resolution_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    double avg_ms = total_ms / bench_iters;

    std::cout << "\n[Info] Performance Results:" << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  Total time: " << total_ms << " ms" << std::endl;
    std::cout << "  Average time per iteration: " << avg_ms << " ms" << std::endl;
    std::cout << "  Throughput: " << (1000.0 / avg_ms) << " iterations/sec" << std::endl;

    (void)aclrtDestroyStream(stream);
    ReleaseBuffers(buffers);
    (void)aclmdlDestroyDesc(model_desc);
    (void)aclmdlUnload(model_id);

    std::cout << "[Info] Model test completed" << std::endl;
    return 0;
}

}

int main(int argc, char *argv[]) {
    int warmup_iters = kWarmupIterations;
    int bench_iters = kBenchmarkIterations;

    if (argc >= 2) {
        char *endptr = nullptr;
        errno = 0;
        long val = strtol(argv[1], &endptr, 10);
        if (endptr == argv[1] || *endptr != '\0' || errno != 0 || val <= 0) {
            std::cerr << "[Error] Invalid benchmark iterations: " << argv[1] << std::endl;
            return -1;
        }
        bench_iters = static_cast<int>(val);
    }
    if (argc >= 3) {
        char *endptr = nullptr;
        errno = 0;
        long val = strtol(argv[2], &endptr, 10);
        if (endptr == argv[2] || *endptr != '\0' || errno != 0 || val <= 0) {
            std::cerr << "[Error] Invalid warmup iterations: " << argv[2] << std::endl;
            return -1;
        }
        warmup_iters = static_cast<int>(val);
    }

    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "BatchMatMul Flatten Pass Performance Benchmark" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    aclError err = aclInit(nullptr);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] aclInit failed, error=" << err << std::endl;
        return -1;
    }

    err = aclrtSetDevice(kDeviceId);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] aclrtSetDevice failed, error=" << err << std::endl;
        (void)aclFinalize();
        return -1;
    }

    int ret = LoadAndExecuteModel("model_fused.om", warmup_iters, bench_iters);

    (void)aclrtResetDevice(kDeviceId);
    (void)aclFinalize();

    std::cout << "\n[Info] ACL finalized, benchmark completed" << std::endl;
    return ret;
}