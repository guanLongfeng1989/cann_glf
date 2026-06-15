#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "acl/acl.h"
#include "acl/acl_op.h"

static constexpr int64_t kM = 64;
static constexpr int64_t kN = 64;
static constexpr int64_t kK = 64;
static constexpr float kAlpha = 2.0F;
static constexpr float kBeta = 2.0F;
static constexpr uint32_t kSeed = 42U;
static constexpr const char *kModelDir = "../model";
static constexpr const char *kJsonPath = "../model/gemm_fp16.json";
static constexpr const char *kOutputPath = "../output/result.bin";

static bool CheckAcl(aclError ret, const char *message) {
  if (ret != ACL_SUCCESS) {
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

static bool WriteGemmJson() {
  if (!EnsureDir(kModelDir)) {
    return false;
  }

  std::ofstream json(kJsonPath, std::ios::trunc);
  if (!json.is_open()) {
    std::cerr << "[ERROR] open json failed: " << kJsonPath << std::endl;
    return false;
  }

  json << "[\n"
       << "  {\n"
       << "    \"op\": \"GEMM\",\n"
       << "    \"input_desc\": [\n"
       << "      { \"format\": \"ND\", \"shape\": [64, 64], \"type\": \"float16\" },\n"
       << "      { \"format\": \"ND\", \"shape\": [64, 64], \"type\": \"float16\" },\n"
       << "      { \"format\": \"ND\", \"shape\": [64, 64], \"type\": \"float16\" },\n"
       << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float16\" },\n"
       << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float16\" }\n"
       << "    ],\n"
       << "    \"output_desc\": [\n"
       << "      { \"format\": \"ND\", \"shape\": [64, 64], \"type\": \"float16\" }\n"
       << "    ],\n"
       << "    \"attr\": [\n"
       << "      { \"name\": \"transpose_a\", \"type\": \"bool\", \"value\": false },\n"
       << "      { \"name\": \"transpose_b\", \"type\": \"bool\", \"value\": false }\n"
       << "    ]\n"
       << "  }\n"
       << "]\n";
  if (!json.good()) {
    std::cerr << "[ERROR] write json failed: " << kJsonPath << std::endl;
    return false;
  }
  return true;
}

static bool IsValidSocVersion(const std::string &socVersion) {
  if (socVersion.empty()) {
    return false;
  }
  for (const char ch : socVersion) {
    if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' ||
        ch == '.' || ch == '-') {
      continue;
    }
    return false;
  }
  return true;
}

static bool CompileSingleOpOm() {
  if (!WriteGemmJson()) {
    return false;
  }

  const char *socVersion = std::getenv("SOC_VERSION");
  const std::string soc = (socVersion == nullptr || std::strlen(socVersion) == 0) ? "Ascend910B3" : socVersion;
  if (!IsValidSocVersion(soc)) {
    std::cerr << "[ERROR] invalid SOC_VERSION: " << soc << std::endl;
    return false;
  }

  std::stringstream command;
  command << "atc --singleop=" << kJsonPath
          << " --soc_version=" << soc
          << " --op_select_implmode=high_precision"
          << " --precision_mode=must_keep_origin_dtype"
          << " --output=" << kModelDir;
  std::cout << "[INFO] " << command.str() << std::endl;

  const int ret = std::system(command.str().c_str());
  if (ret != 0) {
    std::cerr << "[ERROR] atc failed, ret=" << ret << std::endl;
    return false;
  }
  return true;
}

static uint16_t FloatToFp16(float value) {
  return aclFloatToFloat16(value);
}

static void GenerateInputs(std::vector<uint16_t> &a, std::vector<uint16_t> &b, std::vector<uint16_t> &c) {
  srand(kSeed);
  for (auto &value : a) {
    const float fp32 = static_cast<float>(rand() % 2001 - 1000) / 1000.0F;
    value = FloatToFp16(fp32);
  }
  for (auto &value : b) {
    const float fp32 = static_cast<float>(rand() % 2001 - 1000) / 1000.0F;
    value = FloatToFp16(fp32);
  }
  for (auto &value : c) {
    const float fp32 = static_cast<float>(rand() % 2001 - 1000) / 1000.0F;
    value = FloatToFp16(fp32);
  }
}

static bool WriteResult(const std::vector<uint16_t> &result) {
  if (!EnsureDir("../output")) {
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

static void DestroyDataBuffer(aclDataBuffer *&buffer) {
  if (buffer != nullptr) {
    (void)aclDestroyDataBuffer(buffer);
    buffer = nullptr;
  }
}

static void DestroyTensorDesc(aclTensorDesc *&desc) {
  if (desc != nullptr) {
    (void)aclDestroyTensorDesc(desc);
    desc = nullptr;
  }
}

int main() {
  std::cout << "[INFO] ACLOP GEMM sample starts" << std::endl;
  if (!CompileSingleOpOm()) {
    return 1;
  }

  bool aclInitialized = false;
  bool deviceSet = false;
  aclrtStream stream = nullptr;
  void *devA = nullptr;
  void *devB = nullptr;
  void *devC = nullptr;
  void *devAlpha = nullptr;
  void *devBeta = nullptr;
  aclTensorDesc *descA = nullptr;
  aclTensorDesc *descB = nullptr;
  aclTensorDesc *descC = nullptr;
  aclTensorDesc *descAlpha = nullptr;
  aclTensorDesc *descBeta = nullptr;
  aclDataBuffer *bufA = nullptr;
  aclDataBuffer *bufB = nullptr;
  aclDataBuffer *bufC = nullptr;
  aclDataBuffer *bufAlpha = nullptr;
  aclDataBuffer *bufBeta = nullptr;
  aclopAttr *attr = nullptr;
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

    ok = CheckAcl(aclopSetModelDir(kModelDir), "aclopSetModelDir");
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
    const uint16_t alpha = FloatToFp16(kAlpha);
    const uint16_t beta = FloatToFp16(kBeta);

    ok = CheckAcl(aclrtMalloc(&devA, bytesA, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devA") &&
         CheckAcl(aclrtMalloc(&devB, bytesB, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devB") &&
         CheckAcl(aclrtMalloc(&devC, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devC") &&
         CheckAcl(aclrtMalloc(&devAlpha, sizeof(uint16_t), ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devAlpha") &&
         CheckAcl(aclrtMalloc(&devBeta, sizeof(uint16_t), ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devBeta");
    if (!ok) {
      break;
    }

    ok = CheckAcl(aclrtMemcpy(devA, bytesA, hostA.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devA") &&
         CheckAcl(aclrtMemcpy(devB, bytesB, hostB.data(), bytesB, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devB") &&
         CheckAcl(aclrtMemcpy(devC, bytesC, hostC.data(), bytesC, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devC") &&
         CheckAcl(aclrtMemcpy(devAlpha, sizeof(uint16_t), &alpha, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE),
                  "aclrtMemcpy devAlpha") &&
         CheckAcl(aclrtMemcpy(devBeta, sizeof(uint16_t), &beta, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE),
                  "aclrtMemcpy devBeta");
    if (!ok) {
      break;
    }

    int64_t shapeA[2] = {kM, kK};
    int64_t shapeB[2] = {kK, kN};
    int64_t shapeC[2] = {kM, kN};
    descA = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeA, ACL_FORMAT_ND);
    descB = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeB, ACL_FORMAT_ND);
    descC = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeC, ACL_FORMAT_ND);
    descAlpha = aclCreateTensorDesc(ACL_FLOAT16, 0, nullptr, ACL_FORMAT_ND);
    descBeta = aclCreateTensorDesc(ACL_FLOAT16, 0, nullptr, ACL_FORMAT_ND);
    if (descA == nullptr || descB == nullptr || descC == nullptr || descAlpha == nullptr || descBeta == nullptr) {
      std::cerr << "[ERROR] create tensor desc failed" << std::endl;
      ok = false;
      break;
    }

    bufA = aclCreateDataBuffer(devA, bytesA);
    bufB = aclCreateDataBuffer(devB, bytesB);
    bufC = aclCreateDataBuffer(devC, bytesC);
    bufAlpha = aclCreateDataBuffer(devAlpha, sizeof(uint16_t));
    bufBeta = aclCreateDataBuffer(devBeta, sizeof(uint16_t));
    if (bufA == nullptr || bufB == nullptr || bufC == nullptr || bufAlpha == nullptr || bufBeta == nullptr) {
      std::cerr << "[ERROR] create data buffer failed" << std::endl;
      ok = false;
      break;
    }

    attr = aclopCreateAttr();
    if (attr == nullptr) {
      std::cerr << "[ERROR] create aclop attr failed" << std::endl;
      ok = false;
      break;
    }
    ok = CheckAcl(aclopSetAttrBool(attr, "transpose_a", false), "aclopSetAttrBool transpose_a") &&
         CheckAcl(aclopSetAttrBool(attr, "transpose_b", false), "aclopSetAttrBool transpose_b");
    if (!ok) {
      break;
    }

    aclTensorDesc *inputDescs[5] = {descA, descB, descC, descAlpha, descBeta};
    aclDataBuffer *inputs[5] = {bufA, bufB, bufC, bufAlpha, bufBeta};
    aclTensorDesc *outputDescs[1] = {descC};
    aclDataBuffer *outputs[1] = {bufC};
    ok = CheckAcl(aclopExecuteV2("GEMM", 5, inputDescs, inputs, 1, outputDescs, outputs, attr, stream),
                  "aclopExecuteV2 GEMM");
    if (!ok) {
      break;
    }

    ok = CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    if (!ok) {
      break;
    }

    ok = CheckAcl(aclrtMemcpy(result.data(), bytesC, devC, bytesC, ACL_MEMCPY_DEVICE_TO_HOST),
                  "aclrtMemcpy result");
    if (!ok) {
      break;
    }

    ok = WriteResult(result);
  } while (0);

  if (attr != nullptr) {
    (void)aclopDestroyAttr(attr);
  }
  DestroyDataBuffer(bufA);
  DestroyDataBuffer(bufB);
  DestroyDataBuffer(bufC);
  DestroyDataBuffer(bufAlpha);
  DestroyDataBuffer(bufBeta);
  DestroyTensorDesc(descA);
  DestroyTensorDesc(descB);
  DestroyTensorDesc(descC);
  DestroyTensorDesc(descAlpha);
  DestroyTensorDesc(descBeta);
  FreeDeviceMem(devA);
  FreeDeviceMem(devB);
  FreeDeviceMem(devC);
  FreeDeviceMem(devAlpha);
  FreeDeviceMem(devBeta);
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
