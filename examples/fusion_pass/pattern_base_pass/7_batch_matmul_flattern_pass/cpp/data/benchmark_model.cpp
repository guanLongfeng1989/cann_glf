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
constexpr int kSeparatorWidth = 80;  // display banner separator width in characters
constexpr int kStrtolBase = 10;      // decimal base for strtol string-to-integer conversion
constexpr double kMsPerSec = 1000.0; // milliseconds per second, for throughput calculation

struct ModelBuffers {
    aclmdlDataset *input_dataset = nullptr;
    aclmdlDataset *output_dataset = nullptr;
    std::vector<void*> input_dev_ptrs;
    std::vector<void*> output_dev_ptrs;
    std::vector<size_t> input_sizes;
    std::vector<size_t> output_sizes;
};

struct BenchResult {
    double total_ms;
    double avg_ms;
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

int AddBuffersToDataset(aclmdlDesc *model_desc, aclmdlDataset *dataset,
                        bool is_input, std::vector<void*> &dev_ptrs,
                        std::vector<size_t> &sizes) {
    size_t num = is_input ? aclmdlGetNumInputs(model_desc) : aclmdlGetNumOutputs(model_desc);
    for (size_t i = 0; i < num; ++i) {
        size_t size = is_input ? aclmdlGetInputSizeByIndex(model_desc, i)
                                : aclmdlGetOutputSizeByIndex(model_desc, i);
        void *dev = nullptr;
        aclError err = aclrtMalloc(&dev, size, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (err != ACL_SUCCESS) {
            std::cerr << "[Error] aclrtMalloc failed for "
                      << (is_input ? "input" : "output") << " " << i << std::endl;
            return -1;
        }
        aclDataBuffer *buf = aclCreateDataBuffer(dev, size);
        if (buf == nullptr) {
            (void)aclrtFree(dev);
            return -1;
        }
        err = aclmdlAddDatasetBuffer(dataset, buf);
        if (err != ACL_SUCCESS) {
            (void)aclDestroyDataBuffer(buf);
            (void)aclrtFree(dev);
            return -1;
        }
        dev_ptrs.push_back(dev);
        sizes.push_back(size);
    }
    return 0;
}

int CreateBuffers(aclmdlDesc *model_desc, ModelBuffers &buffers) {
    buffers.input_dataset = aclmdlCreateDataset();
    buffers.output_dataset = aclmdlCreateDataset();

    if (buffers.input_dataset == nullptr || buffers.output_dataset == nullptr) {
        std::cerr << "[Error] Failed to create datasets" << std::endl;
        ReleaseBuffers(buffers);
        return -1;
    }

    if (AddBuffersToDataset(model_desc, buffers.input_dataset, true,
                            buffers.input_dev_ptrs, buffers.input_sizes) != 0) {
        ReleaseBuffers(buffers);
        return -1;
    }
    if (AddBuffersToDataset(model_desc, buffers.output_dataset, false,
                            buffers.output_dev_ptrs, buffers.output_sizes) != 0) {
        ReleaseBuffers(buffers);
        return -1;
    }

    return 0;
}

void PrintBanner(const char *om_path, int warmup_iters, int bench_iters) {
    std::cout << "\n" << std::string(kSeparatorWidth, '=') << std::endl;
    std::cout << "Testing Fused Model (Reshape+MatMulV2+Reshape)" << std::endl;
    std::cout << "OM Path: " << om_path << std::endl;
    std::cout << "Warmup: " << warmup_iters << " iterations" << std::endl;
    std::cout << "Benchmark: " << bench_iters << " iterations" << std::endl;
    std::cout << std::string(kSeparatorWidth, '=') << std::endl;
}

int LoadModelFromFile(const char *om_path, uint32_t &model_id, aclmdlDesc *&model_desc) {
    aclError err = aclmdlLoadFromFile(om_path, &model_id);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] Failed to load model from " << om_path
                  << ", error=" << err << std::endl;
        return -1;
    }
    std::cout << "[Info] Model loaded successfully, model_id=" << model_id << std::endl;

    model_desc = aclmdlCreateDesc();
    if (model_desc == nullptr) {
        std::cerr << "[Error] Failed to create model desc" << std::endl;
        (void)aclmdlUnload(model_id);
        return -1;
    }

    err = aclmdlGetDesc(model_desc, model_id);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] Failed to get model desc" << std::endl;
        (void)aclmdlDestroyDesc(model_desc);
        model_desc = nullptr;
        (void)aclmdlUnload(model_id);
        return -1;
    }

    return 0;
}

void PrintModelInfo(aclmdlDesc *model_desc) {
    std::cout << "\n[Info] Model Information:" << std::endl;
    std::cout << "  Input count: " << aclmdlGetNumInputs(model_desc) << std::endl;
    std::cout << "  Output count: " << aclmdlGetNumOutputs(model_desc) << std::endl;

    size_t input_num = aclmdlGetNumInputs(model_desc);
    for (size_t i = 0; i < input_num; ++i) {
        aclmdlIODims dims;
        (void)aclmdlGetInputDims(model_desc, i, &dims);
        std::cout << "  Input[" << i << "] dims: ";
        for (size_t d = 0; d < dims.dimCount; ++d) {
            std::cout << (d > 0 ? ", " : "") << dims.dims[d];
        }
        std::cout << std::endl;
    }

    size_t output_num = aclmdlGetNumOutputs(model_desc);
    for (size_t i = 0; i < output_num; ++i) {
        aclmdlIODims dims;
        (void)aclmdlGetOutputDims(model_desc, i, &dims);
        std::cout << "  Output[" << i << "] dims: ";
        for (size_t d = 0; d < dims.dimCount; ++d) {
            std::cout << (d > 0 ? ", " : "") << dims.dims[d];
        }
        std::cout << std::endl;
    }
}

void RunWarmup(uint32_t model_id, ModelBuffers &buffers, aclrtStream stream, int warmup_iters) {
    std::cout << "\n[Info] Warmup (" << warmup_iters << " iterations)..." << std::endl;
    for (int i = 0; i < warmup_iters; ++i) {
        (void)aclmdlExecuteAsync(model_id, buffers.input_dataset, buffers.output_dataset, stream);
    }
    (void)aclrtSynchronizeStream(stream);
    std::cout << "[Info] Warmup completed" << std::endl;
}

BenchResult RunBenchmark(uint32_t model_id, ModelBuffers &buffers, aclrtStream stream, int bench_iters) {
    std::cout << "\n[Info] Benchmark (" << bench_iters << " iterations)..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < bench_iters; ++i) {
        (void)aclmdlExecuteAsync(model_id, buffers.input_dataset, buffers.output_dataset, stream);
    }
    (void)aclrtSynchronizeStream(stream);
    auto end = std::chrono::high_resolution_clock::now();

    BenchResult result;
    result.total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    result.avg_ms = result.total_ms / bench_iters;
    return result;
}

void PrintResults(const BenchResult &result) {
    std::cout << "\n[Info] Performance Results:" << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  Total time: " << result.total_ms << " ms" << std::endl;
    std::cout << "  Average time per iteration: " << result.avg_ms << " ms" << std::endl;
    std::cout << "  Throughput: " << (kMsPerSec / result.avg_ms) << " iterations/sec" << std::endl;
}

int LoadAndExecuteModel(const char *om_path, int warmup_iters, int bench_iters) {
    PrintBanner(om_path, warmup_iters, bench_iters);

    uint32_t model_id = 0;
    aclmdlDesc *model_desc = nullptr;
    if (LoadModelFromFile(om_path, model_id, model_desc) != 0) {
        return -1;
    }

    PrintModelInfo(model_desc);

    ModelBuffers buffers;
    if (CreateBuffers(model_desc, buffers) != 0) {
        std::cerr << "[Error] Failed to create buffers" << std::endl;
        ReleaseBuffers(buffers);
        (void)aclmdlDestroyDesc(model_desc);
        (void)aclmdlUnload(model_id);
        return -1;
    }

    aclrtStream stream = nullptr;
    aclError err = aclrtCreateStream(&stream);
    if (err != ACL_SUCCESS) {
        std::cerr << "[Error] Failed to create stream" << std::endl;
        ReleaseBuffers(buffers);
        (void)aclmdlDestroyDesc(model_desc);
        (void)aclmdlUnload(model_id);
        return -1;
    }

    RunWarmup(model_id, buffers, stream, warmup_iters);

    BenchResult result = RunBenchmark(model_id, buffers, stream, bench_iters);
    PrintResults(result);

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
        long val = strtol(argv[1], &endptr, kStrtolBase);
        if (endptr == argv[1] || *endptr != '\0' || errno != 0 || val <= 0) {
            std::cerr << "[Error] Invalid benchmark iterations: " << argv[1] << std::endl;
            return -1;
        }
        bench_iters = static_cast<int>(val);
    }
    if (argc >= 3) {
        char *endptr = nullptr;
        errno = 0;
        long val = strtol(argv[2], &endptr, kStrtolBase);
        if (endptr == argv[2] || *endptr != '\0' || errno != 0 || val <= 0) {
            std::cerr << "[Error] Invalid warmup iterations: " << argv[2] << std::endl;
            return -1;
        }
        warmup_iters = static_cast<int>(val);
    }

    std::cout << "\n" << std::string(kSeparatorWidth, '=') << std::endl;
    std::cout << "BatchMatMul Flatten Pass Performance Benchmark" << std::endl;
    std::cout << std::string(kSeparatorWidth, '=') << std::endl;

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