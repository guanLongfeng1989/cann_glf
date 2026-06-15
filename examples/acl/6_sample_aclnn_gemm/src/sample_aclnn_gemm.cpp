#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sys/stat.h>
#include <vector>
#include <algorithm>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"

static constexpr int64_t kM = 64;
static constexpr int64_t kN = 64;
static constexpr int64_t kK = 64;
static constexpr float kAlpha = 2.0F;
static constexpr float kBeta = 2.0F;
static constexpr float kOne = 1.0F;
static constexpr uint32_t kSeed = 42U;
static constexpr const char *kOutputDir = "../output";
static constexpr const char *kOutputPath = "../output/result.bin";

static bool CheckAcl(aclError ret, const char *message) {
  if (ret != ACL_SUCCESS) {
    std::cerr << "[ERROR] " << message << " failed, ret=" << ret << std::endl;
    return false;
  }
  return true;
}

static bool CheckAclnn(aclnnStatus ret, const char *message) {
  if (ret != OK) {
    std::cerr << "[ERROR] " << message << " failed, ret=" << ret << std::endl;
    return false;
  }
  return true;
}

static bool EnsureDir(const char *path) {
  if (mkdir(path, 0750) != 0 && errno != EEXIST) {
    std::cerr << "[ERROR] create directory failed: " << path << ", errno=" << errno << std::endl;
    return false;
  }
  return true;
}

static void GenerateInputs(std::vector<uint16_t> &a, std::vector<uint16_t> &b, std::vector<uint16_t> &c) {
  srand(kSeed);
  for (auto &value : a) {
    const float fp32 = static_cast<float>(rand() % 2001 - 1000) / 1000.0F;
    value = aclFloatToFloat16(fp32);
  }
  for (auto &value : b) {
    const float fp32 = static_cast<float>(rand() % 2001 - 1000) / 1000.0F;
    value = aclFloatToFloat16(fp32);
  }
  for (auto &value : c) {
    const float fp32 = static_cast<float>(rand() % 2001 - 1000) / 1000.0F;
    value = aclFloatToFloat16(fp32);
  }
}

static bool WriteResult(const std::vector<uint16_t> &result) {
  if (!EnsureDir(kOutputDir)) {
    return false;
  }

  std::ofstream output(kOutputPath, std::ios::binary | std::ios::trunc);
  if (!output.is_open()) {
    std::cerr << "[ERROR] open result file failed: " << kOutputPath << std::endl;
    return false;
  }
  output.write(reinterpret_cast<const char *>(result.data()),
               static_cast<std::streamsize>(result.size() * sizeof(uint16_t)));
  if (!output.good()) {
    std::cerr << "[ERROR] write result file failed: " << kOutputPath << std::endl;
    return false;
  }
  return true;
}

static void FreeDeviceMem(void *&devPtr) {
  if (devPtr != nullptr) {
    (void)aclrtFree(devPtr);
    devPtr = nullptr;
  }
}

static void DestroyTensor(aclTensor *&tensor) {
  if (tensor != nullptr) {
    (void)aclDestroyTensor(tensor);
    tensor = nullptr;
  }
}

static void DestroyScalar(aclScalar *&scalar) {
  if (scalar != nullptr) {
    (void)aclDestroyScalar(scalar);
    scalar = nullptr;
  }
}

static void DestroyExecutor(aclOpExecutor *&executor) {
  if (executor != nullptr) {
    (void)aclDestroyAclOpExecutor(executor);
    executor = nullptr;
  }
}

int main() {
  std::cout << "[INFO] ACLNN GEMM sample starts" << std::endl;

  bool aclInitialized = false;
  bool deviceSet = false;
  aclrtStream stream = nullptr;
  void *devA = nullptr;
  void *devB = nullptr;
  void *devC = nullptr;
  void *devOut = nullptr;
  void *devMulAlpha = nullptr;
  void *devMulBeta = nullptr;
  void *workspace = nullptr;
  aclTensor *tensorA = nullptr;
  aclTensor *tensorB = nullptr;
  aclTensor *tensorC = nullptr;
  aclTensor *tensorOut = nullptr;
  aclTensor *tensorMulAlpha = nullptr;
  aclTensor *tensorMulBeta = nullptr;
  aclScalar *scalarAlpha = nullptr;
  aclScalar *scalarBeta = nullptr;
  aclScalar *scalarOne = nullptr;
  aclOpExecutor *execMatmul = nullptr;
  aclOpExecutor *execMulsAlpha = nullptr;
  aclOpExecutor *execMulsBeta = nullptr;
  aclOpExecutor *execAdd = nullptr;
  bool ok = true;

  do {
    ok = CheckAcl(aclInit(nullptr), "aclInit");
    if (!ok) {
      break;
    }
    aclInitialized = true;

    ok = CheckAcl(aclrtSetDevice(0), "aclrtSetDevice");
    if (!ok) {
      break;
    }
    deviceSet = true;

    ok = CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");
    if (!ok) {
      break;
    }

    std::vector<uint16_t> hostA(kM * kK);
    std::vector<uint16_t> hostB(kK * kN);
    std::vector<uint16_t> hostC(kM * kN);
    std::vector<uint16_t> result(kM * kN);
    GenerateInputs(hostA, hostB, hostC);

    const size_t bytesA = hostA.size() * sizeof(uint16_t);
    const size_t bytesB = hostB.size() * sizeof(uint16_t);
    const size_t bytesC = hostC.size() * sizeof(uint16_t);

    ok = CheckAcl(aclrtMalloc(&devA, bytesA, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devA") &&
         CheckAcl(aclrtMalloc(&devB, bytesB, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devB") &&
         CheckAcl(aclrtMalloc(&devC, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devC") &&
         CheckAcl(aclrtMalloc(&devOut, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devOut") &&
         CheckAcl(aclrtMalloc(&devMulAlpha, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devMulAlpha") &&
         CheckAcl(aclrtMalloc(&devMulBeta, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devMulBeta");
    if (!ok) {
      break;
    }

    ok = CheckAcl(aclrtMemcpy(devA, bytesA, hostA.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devA") &&
         CheckAcl(aclrtMemcpy(devB, bytesB, hostB.data(), bytesB, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devB") &&
         CheckAcl(aclrtMemcpy(devC, bytesC, hostC.data(), bytesC, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devC");
    if (!ok) {
      break;
    }

    int64_t shapeA[2] = {kM, kK};
    int64_t shapeB[2] = {kK, kN};
    int64_t shapeC[2] = {kM, kN};
    int64_t stride[2] = {64, 1};
    tensorA = aclCreateTensor(shapeA, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeA, 2, devA);
    tensorB = aclCreateTensor(shapeB, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeB, 2, devB);
    tensorC = aclCreateTensor(shapeC, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeC, 2, devC);
    tensorOut = aclCreateTensor(shapeC, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeC, 2, devOut);
    tensorMulAlpha = aclCreateTensor(shapeC, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeC, 2, devMulAlpha);
    tensorMulBeta = aclCreateTensor(shapeC, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeC, 2, devMulBeta);
    if (tensorA == nullptr || tensorB == nullptr || tensorC == nullptr || tensorOut == nullptr ||
        tensorMulAlpha == nullptr || tensorMulBeta == nullptr) {
      std::cerr << "[ERROR] aclCreateTensor failed" << std::endl;
      ok = false;
      break;
    }

    float alpha = kAlpha;
    float beta = kBeta;
    float one = kOne;
    scalarAlpha = aclCreateScalar(&alpha, ACL_FLOAT);
    scalarBeta = aclCreateScalar(&beta, ACL_FLOAT);
    scalarOne = aclCreateScalar(&one, ACL_FLOAT);
    if (scalarAlpha == nullptr || scalarBeta == nullptr || scalarOne == nullptr) {
      std::cerr << "[ERROR] aclCreateScalar failed" << std::endl;
      ok = false;
      break;
    }

    uint64_t wsMatmul = 0;
    uint64_t wsMulsAlpha = 0;
    uint64_t wsMulsBeta = 0;
    uint64_t wsAdd = 0;
    ok = CheckAclnn(aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut, 0, &wsMatmul, &execMatmul),
                    "aclnnMatmulGetWorkspaceSize") &&
         CheckAclnn(aclnnMulsGetWorkspaceSize(tensorOut, scalarAlpha, tensorMulAlpha, &wsMulsAlpha, &execMulsAlpha),
                    "aclnnMulsGetWorkspaceSize alpha") &&
         CheckAclnn(aclnnMulsGetWorkspaceSize(tensorC, scalarBeta, tensorMulBeta, &wsMulsBeta, &execMulsBeta),
                    "aclnnMulsGetWorkspaceSize beta") &&
         CheckAclnn(aclnnAddGetWorkspaceSize(tensorMulAlpha, tensorMulBeta, scalarOne, tensorOut, &wsAdd, &execAdd),
                    "aclnnAddGetWorkspaceSize");
    if (!ok) {
      break;
    }

    const uint64_t maxWorkspace = std::max(std::max(wsMatmul, wsMulsAlpha), std::max(wsMulsBeta, wsAdd));
    if (maxWorkspace > 0) {
      ok = CheckAcl(aclrtMalloc(&workspace, maxWorkspace, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace");
      if (!ok) {
        break;
      }
    }

    ok = CheckAclnn(aclnnMatmul(workspace, wsMatmul, execMatmul, stream), "aclnnMatmul") &&
         CheckAclnn(aclnnMuls(workspace, wsMulsAlpha, execMulsAlpha, stream), "aclnnMuls alpha") &&
         CheckAclnn(aclnnMuls(workspace, wsMulsBeta, execMulsBeta, stream), "aclnnMuls beta") &&
         CheckAclnn(aclnnAdd(workspace, wsAdd, execAdd, stream), "aclnnAdd");
    if (!ok) {
      break;
    }

    ok = CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    if (!ok) {
      break;
    }

    ok = CheckAcl(aclrtMemcpy(result.data(), bytesC, devOut, bytesC, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy result");
    if (!ok) {
      break;
    }

    ok = WriteResult(result);
  } while (0);

  DestroyExecutor(execMatmul);
  DestroyExecutor(execMulsAlpha);
  DestroyExecutor(execMulsBeta);
  DestroyExecutor(execAdd);
  DestroyScalar(scalarAlpha);
  DestroyScalar(scalarBeta);
  DestroyScalar(scalarOne);
  DestroyTensor(tensorA);
  DestroyTensor(tensorB);
  DestroyTensor(tensorC);
  DestroyTensor(tensorOut);
  DestroyTensor(tensorMulAlpha);
  DestroyTensor(tensorMulBeta);
  FreeDeviceMem(workspace);
  FreeDeviceMem(devA);
  FreeDeviceMem(devB);
  FreeDeviceMem(devC);
  FreeDeviceMem(devOut);
  FreeDeviceMem(devMulAlpha);
  FreeDeviceMem(devMulBeta);
  if (stream != nullptr) {
    (void)aclrtDestroyStream(stream);
  }
  if (deviceSet) {
    (void)aclrtResetDevice(0);
  }
  if (aclInitialized) {
    (void)aclFinalize();
  }

  std::cout << (ok ? "[INFO] SAMPLE PASSED" : "[ERROR] SAMPLE FAILED") << std::endl;
  return ok ? 0 : 1;
}
