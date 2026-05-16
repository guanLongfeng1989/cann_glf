#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#include "acl/acl.h"
#include "acl/ops/acl_cblas.h"
// #include "aclnn/acl_meta.h"
// #include "aclnnop/aclnn_gemm.h"
// #include "aclnnop/aclnn_addmv.h"

// 全局变量
aclrtStream g_stream = nullptr;

// 辅助函数：FP16 随机数生成（转换为 uint16_t 存储）
static uint16_t RandomFp16() {
    float f = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;  // [-1, 1]
    return aclFloatToFloat16(f);
}

// 辅助函数：计算两个 FP16 数组的最大绝对误差
static float CheckPrecision(const uint16_t* a, const uint16_t* b, int count) {
    float maxErr = 0.0f;
    for (int i = 0; i < count; i++) {
        float fa = aclFloat16ToFloat(a[i]);
        float fb = aclFloat16ToFloat(b[i]);
        float err = fabs(fa - fb);
        if (err > maxErr) {
            maxErr = err;
        }
    }
    return maxErr;
}

// ACL 初始化
static bool InitializeAcl(const char* omModelPath) {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[ERROR] aclInit failed, ret=" << ret << std::endl;
        return false;
    }

    int deviceId = 0;
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[ERROR] aclrtSetDevice failed, ret=" << ret << std::endl;
        aclFinalize();
        return false;
    }

    ret = aclrtCreateStream(&g_stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[ERROR] aclrtCreateStream failed, ret=" << ret << std::endl;
        aclrtResetDevice(deviceId);
        aclFinalize();
        return false;
    }

    // 初始化 ACLNN 框架（暂时注释掉，等待后续实现）
    // aclnnStatus nnRet = aclnnInit(nullptr);
    // if (nnRet != OK) {
    //     std::cerr << "[ERROR] aclnnInit failed, ret=" << nnRet << std::endl;
    //     aclrtDestroyStream(g_stream);
    //     aclrtResetDevice(deviceId);
    //     aclFinalize();
    //     return false;
    // }
    // std::cout << "[INFO] ACLNN initialized" << std::endl;

    // 加载 ACLBLAS OM 模型目录
    if (omModelPath != nullptr && strlen(omModelPath) > 0) {
        ret = aclopSetModelDir(omModelPath);
        if (ret != ACL_SUCCESS) {
            std::cerr << "[ERROR] aclopSetModelDir failed, path=" << omModelPath
                      << ", ret=" << ret << std::endl;
            std::cerr << "[WARN] ACLBLAS may not work without OM models" << std::endl;
        } else {
            std::cout << "[INFO] ACLBLAS OM models loaded from: " << omModelPath << std::endl;
        }
    }

    std::cout << "[INFO] ACL initialized successfully" << std::endl;
    return true;
}

// ACL 清理
static void CleanupAcl() {
    if (g_stream) {
        aclrtDestroyStream(g_stream);
        g_stream = nullptr;
    }
    // aclnnFinalize();  // 暂时注释掉，等待后续实现
    aclrtResetDevice(0);
    aclFinalize();
}

int main(int argc, char** argv) {
    std::string omPath = "om_output/op_models";
    if (argc > 1) {
        omPath = argv[1];
    }

    std::cout << "=== ACLBLAS vs ACLNN 性能对比 ===" << std::endl << std::endl;

    if (!InitializeAcl(omPath.c_str())) {
        return 1;
    }

    // TODO: 执行 GEMM 测试
    // TODO: 执行 GEMV 测试

    CleanupAcl();
    std::cout << "[INFO] All done" << std::endl;
    return 0;
}
