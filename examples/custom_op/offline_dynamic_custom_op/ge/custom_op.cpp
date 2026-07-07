#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <cmath>

#include "add_custom.h"
#include "acl/acl_rt.h"
#include "acl/acl_rt_compile.h"
#include "graph/custom_op.h"

using namespace ge;
using KernelBinary = std::vector<uint8_t>;
using KernelBinaryMap = std::map<std::string, KernelBinary>;

namespace kernel_binary_map_utils {
graphStatus Serialize(const KernelBinaryMap &kernel_binary_map, std::vector<uint8_t> &buffer);
graphStatus Deserialize(const std::vector<uint8_t> &buffer, KernelBinaryMap &kernel_binary_map);
}

namespace compile_utils {
graphStatus BuildRtcCompileOptionFromContext(gert::OpCompileContext *ctx, std::string &rtc_compile_option);
void DumpCompileInputTensor(gert::OpCompileContext *ctx, size_t index);
std::string BuildBinaryKey(const gert::Shape &shape);
void DumpComputeNodeInfo(gert::OpCompileContext *ctx);
void DumpCompileOption(gert::OpCompileContext *ctx, const char *option_key);
void DumpPlatformInfos(gert::OpCompileContext *ctx);
std::string GetKernelSourcePath();
std::string LoadTextFromFile(const std::string &file_path);
}

#define CHECK_ACL(x)                                                                  \
  do {                                                                                \
    aclError __ret = x;                                                               \
    if (__ret != ACL_ERROR_NONE) {                                                    \
      std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << __ret << std::endl; \
      return GRAPH_FAILED;                                                            \
    }                                                                                 \
  } while (0)

namespace {
constexpr const char *kCompileOptionJitCompile = "ge.jit_compile";
}

class AddCustom : public EagerExecuteOp, public CompilableOp, public PortableOp, public ShapeInferOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    std::cout << __FILE__ << ":" << __LINE__ << " Execute started, kernel binary count: " << device_elves_.size()
              << std::endl;
    if (device_elves_.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " device_elves_ is empty " << std::endl;
      return GRAPH_FAILED;
    }
    const gert::Tensor *input_x = ctx->GetInputTensor(0);
    const gert::Tensor *input_y = ctx->GetInputTensor(1);
    if ((input_x == nullptr) || (input_y == nullptr)) {
      std::cerr << __FILE__ << ":" << __LINE__ << " input tensor is null" << std::endl;
      return GRAPH_FAILED;
    }
    std::cout << __FILE__ << ":" << __LINE__ << " input elements: " << input_x->GetShapeSize() << std::endl;

    const gert::StorageShape &output_shape = input_x->GetShape();
    DataType data_type = input_x->GetDataType();
    const gert::StorageFormat &format = input_x->GetFormat();
    gert::Tensor *output_z = ctx->MallocOutputTensor(0, output_shape, format, data_type);

    const auto key = std::string("dynamic_shape");
    if (key.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " failed to build runtime binary key" << std::endl;
      return GRAPH_FAILED;
    }
    const auto binary_it = device_elves_.find(key);
    if (binary_it == device_elves_.end()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " failed to find kernel binary for key: " << key << std::endl;
      return GRAPH_FAILED;
    }
    const auto &device_elf = binary_it->second;
    std::cout << __FILE__ << ":" << __LINE__ << " selected kernel binary key: " << key
              << ", bin size: " << device_elf.size() << std::endl;

    aclrtBinHandle bin_handle = nullptr;
    aclrtFuncHandle func_handle = nullptr;
    aclrtBinaryLoadOption binary_load_option;
    aclrtBinaryLoadOptions binary_load_options;
    binary_load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
    binary_load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
    binary_load_options.numOpt = 1;
    binary_load_options.options = &binary_load_option;

    CHECK_ACL(aclrtBinaryLoadFromData(device_elf.data(), device_elf.size(), &binary_load_options, &bin_handle));
    CHECK_ACL(aclrtBinaryGetFunction(bin_handle, "add_custom", &func_handle));

    const int64_t n_elements = static_cast<int64_t>(input_x->GetSize() / sizeof(float));
    const uint32_t total_length = static_cast<uint32_t>(n_elements);
    struct __attribute__((packed)) {
      const void *arg0 __attribute__((aligned(8)));
      const void *arg1 __attribute__((aligned(8)));
      void *arg2 __attribute__((aligned(8)));
      uint32_t arg3 __attribute__((aligned(8)));
    } args = {input_x->GetAddr(), input_y->GetAddr(), output_z->GetAddr(), total_length};

    const int32_t BLOCK_SIZE_VALUE = 1024;
    const int32_t grid_x = std::ceil(static_cast<double>(n_elements) / BLOCK_SIZE_VALUE);
    const int32_t block_num = grid_x;

    void *stream = ctx->GetStream();
    CHECK_ACL(aclrtLaunchKernelWithHostArgs(func_handle, static_cast<uint32_t>(block_num), stream, nullptr,
                                            static_cast<void *>(&args), sizeof(args), nullptr, 0));
    std::cout << __FILE__ << ":" << __LINE__ << " kernel launched with block_num: " << block_num
              << ", totalLength: " << total_length << std::endl;
    return GRAPH_SUCCESS;
  }

  graphStatus Compile(gert::OpCompileContext *ctx) override {
    if (ctx == nullptr) {
      std::cerr << __FILE__ << ":" << __LINE__ << " Compile context is null" << std::endl;
      return GRAPH_FAILED;
    }
    compile_utils::DumpComputeNodeInfo(ctx);
    compile_utils::DumpPlatformInfos(ctx);
    const auto *const input_x = ctx->GetInputTensor(0U);
    if (input_x == nullptr) {
      std::cerr << __FILE__ << ":" << __LINE__ << " input_x tensor is null" << std::endl;
      return GRAPH_FAILED;
    }
    compile_utils::DumpCompileInputTensor(ctx, 0U);
    const auto key = std::string("dynamic_shape");
    if (key.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " failed to build compile binary key" << std::endl;
      return GRAPH_FAILED;
    }
    const auto source_path = compile_utils::GetKernelSourcePath();
    const auto source = compile_utils::LoadTextFromFile(source_path);
    if (source.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " failed to load kernel source from: " << source_path << std::endl;
      return GRAPH_FAILED;
    }
    std::cout << __FILE__ << ":" << __LINE__ << " Compile started" << std::endl;
    std::string rtc_compile_option;
    const auto build_option_ret = compile_utils::BuildRtcCompileOptionFromContext(ctx, rtc_compile_option);
    if (build_option_ret != GRAPH_SUCCESS) {
      return build_option_ret;
    }
    aclrtcProg prog = nullptr;
    CHECK_ACL(aclrtcCreateProg(&prog, source.c_str(), "add_custom", 0, nullptr, nullptr));
    const char *options[] = {rtc_compile_option.c_str()};
    CHECK_ACL(aclrtcCompileProg(prog, 1, options));

    size_t binDataSizeRet;
    CHECK_ACL(aclrtcGetBinDataSize(prog, &binDataSizeRet));
    KernelBinary device_elf(binDataSizeRet);
    CHECK_ACL(aclrtcGetBinData(prog, reinterpret_cast<char *>(device_elf.data())));
    const auto existing_binary = device_elves_.find(key);
    if (existing_binary == device_elves_.end()) {
      device_elves_.emplace(key, std::move(device_elf));
      std::cout << __FILE__ << ":" << __LINE__ << " stored new kernel binary, key: " << key
                << ", count: " << device_elves_.size() << std::endl;
    } else {
      std::cout << __FILE__ << ":" << __LINE__ << " duplicated compile for key: " << key << std::endl;
    }
    aclrtcDestroyProg(&prog);
    std::cout << __FILE__ << ":" << __LINE__ << " Compile completed" << std::endl;
    return GRAPH_SUCCESS;
  }

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    return kernel_binary_map_utils::Serialize(device_elves_, buffer);
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    return kernel_binary_map_utils::Deserialize(buffer, device_elves_);
  }

  graphStatus InferShape(gert::InferShapeContext *ctx) override {
    const gert::Shape *x1_shape = ctx->GetInputShape(0);
    gert::Shape *y1_shape = ctx->GetOutputShape(0);
    *y1_shape = *x1_shape;
    return GRAPH_SUCCESS;
  }

  graphStatus InferDataType(gert::InferDataTypeContext *ctx) override {
    const auto inputDataType = ctx->GetInputDataType(0);
    ctx->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
  }

 private:
  KernelBinaryMap device_elves_;
};

REG_AUTO_MAPPING_OP(AddCustom);
