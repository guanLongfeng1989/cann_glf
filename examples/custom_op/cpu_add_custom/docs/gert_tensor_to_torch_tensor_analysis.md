# gert::Tensor 到 torch::Tensor 转换分析文档

## 1. 概述

本文档详细分析了从 `gert::Tensor` 构造 `torch::Tensor` 的实现方案，重点探讨零拷贝构造的可行性和实现方法。

## 2. 核心类定义分析

### 2.1 gert::Tensor 核心特性

**定义位置**: `/home/hugo/code/metadef-dev/inc/external/exe_graph/runtime/tensor.h`

**关键成员变量**:
```cpp
class Tensor {
private:
  StorageShape storage_shape_;      // 包含原始和存储形状
  StorageFormat storage_format_;      // 包含原始和存储格式
  TensorVersion version_;            // 版本信息（V1/V2）
  uint8_t reserved_[3];             // 保留字段
  ge::DataType data_type_;          // 数据类型
  TensorData tensor_data_;          // 数据地址、大小、placement
  uint8_t reserved_field_[40];      // 保留字段
};
```

**核心接口**:
- `GetAddr()` / `GetAddr()` - 获取数据地址
- `GetSize()` - 获取内存大小
- `GetDataType()` - 获取数据类型
- `GetStorageShape()` / `GetOriginShape()` - 获取形状信息
- `GetStorageFormat()` / `GetOriginFormat()` - 获取格式信息
- `GetPlacement()` - 获取内存位置类型

**TensorPlacement 枚举**:
```cpp
enum TensorPlacement : int32_t {
    kOnDeviceHbm,  // Tensor位于Device上的HBM内存
    kOnHost,        // Tensor位于Host
    kFollowing,     // Tensor位于Host，且数据紧跟在结构体后面
    kOnDeviceP2p,  // Tensor位于Device上的P2p内存
    kTensorPlacementEnd
};
```

### 2.2 torch::Tensor 核心特性

**定义位置**: `/home/hugo/tools/libtorch-shared-with-deps-2.10.0+cpu/libtorch/include/ATen/core/TensorBody.h`

**核心机制**:
```cpp
class TORCH_API Tensor: public TensorBase {
  // 使用智能指针管理底层实现
  explicit Tensor(
      c10::intrusive_ptr<TensorImpl, UndefinedTensorImpl> tensor_impl)
      : TensorBase(std::move(tensor_impl)) {}
};
```

**关键特性**:
- 基于 `c10::intrusive_ptr<TensorImpl>` 的引用计数管理
- 支持多种设备类型（CPU、CUDA、NPU等）
- 支持通过 strides 实现非连续内存视图
- 提供工厂方法：`from_blob()`, `empty()`, `zeros()` 等

## 3. 数据类型映射

### 3.1 ge::DataType 到 torch::ScalarType 映射

| ge::DataType | torch::ScalarType | 说明 |
|-------------|------------------|------|
| DT_FLOAT | kFloat32 | 32位浮点数 |
| DT_FLOAT16 | kFloat16 | 16位浮点数 |
| DT_DOUBLE | kFloat64 | 64位浮点数 |
| DT_INT8 | kInt8 | 8位整数 |
| DT_INT16 | kInt16 | 16位整数 |
| DT_INT32 | kInt32 | 32位整数 |
| DT_INT64 | kInt64 | 64位整数 |
| DT_UINT8 | kUInt8 | 8位无符号整数 |
| DT_BOOL | kBool | 布尔类型 |
| DT_BF16 | kBFloat16 | BFloat16 |

### 3.2 数据类型转换实现

```cpp
torch::ScalarType ConvertDataType(ge::DataType gert_dtype) {
    switch (gert_dtype) {
        case ge::DT_FLOAT: return torch::kFloat32;
        case ge::DT_FLOAT16: return torch::kFloat16;
        case ge::DT_DOUBLE: return torch::kFloat64;
        case ge::DT_INT8: return torch::kInt8;
        case ge::DT_INT16: return torch::kInt16;
        case ge::DT_INT32: return torch::kInt32;
        case ge::DT_INT64: return torch::kInt64;
        case ge::DT_UINT8: return torch::kUInt8;
        case ge::DT_BOOL: return torch::kBool;
        case ge::DT_BF16: return torch::kBFloat16;
        default:
            throw std::runtime_error("Unsupported data type");
    }
}
```

## 4. 零拷贝构造可行性分析

### 4.1 理论可行性

**结论**: 理论上可以实现零拷贝构造，但存在重要的约束条件。

### 4.2 内存布局兼容性分析

#### gert::Tensor 内存特性
- ✅ 支持多种存储格式（ND、NC1HWC0、FRACTAL_NZ 等）
- ✅ 支持非连续内存（通过 TensorV2 的 stride 和 offset）
- ✅ 支持多种 placement（Device HBM、Host、Following、P2P）
- ✅ 支持自定义内存管理器

#### torch::Tensor 内存特性
- ✅ 主要支持连续内存布局（contiguous）
- ✅ 通过 strides 支持非连续内存视图
- ✅ 要求内存对齐和特定的数据布局
- ✅ 支持自定义内存释放器

### 4.3 零拷贝适用条件

#### ✅ 可以零拷贝的情况

1. **Host 内存**（kOnHost 或 kFollowing）
   - 内存位于主机端，可直接访问
   - 无需设备间数据传输

2. **ND 格式**（标准多维数组格式）
   - 与 torch 的默认内存布局兼容
   - 无需格式转换

3. **连续内存布局**
   - 或者 torch 支持的 stride 模式
   - 可以通过 TensorV2 的 stride 信息构造

4. **数据类型兼容**
   - gert 和 torch 都支持的基本类型
   - 无需类型转换

#### ❌ 不能零拷贝的情况

1. **Device 内存**（kOnDeviceHbm、kOnDeviceP2p）
   - 需要 torch-npu 特定支持
   - 或者需要设备间内存映射

2. **特殊格式**（NC1HWC0、FRACTAL_NZ 等）
   - 这些是 NPU 特有的优化格式
   - torch 不直接支持，需要格式转换

3. **不兼容的内存对齐**
   - 可能导致性能问题或访问错误
   - 需要重新对齐内存

## 5. 实现方案

### 5.1 基础类型转换工具

```cpp
#include <torch/torch.h>
#include "exe_graph/runtime/tensor.h"
#include "graph/types.h"

namespace gert_to_torch {

// 设备类型转换
torch::Device ConvertDevice(gert::TensorPlacement placement) {
    switch (placement) {
        case gert::kOnDeviceHbm:
            return torch::Device(torch::kPrivateUse1);  // NPU设备
        case gert::kOnHost:
        case gert::kFollowing:
            return torch::Device(torch::kCPU);
        case gert::kOnDeviceP2p:
            return torch::Device(torch::kPrivateUse1);  // P2P也视为NPU设备
        default:
            throw std::runtime_error("Unknown tensor placement");
    }
}

// 形状转换
std::vector<int64_t> ConvertShape(const gert::Shape& shape) {
    std::vector<int64_t> torch_shape;
    torch_shape.reserve(shape.GetDimNum());
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        torch_shape.push_back(shape.GetDim(i));
    }
    return torch_shape;
}

// 检查内存连续性
bool IsContiguousMemory(const gert::Tensor& tensor) {
    const auto& shape = tensor.GetStorageShape();
    int64_t expected_stride = 1;
    
    for (int i = shape.GetDimNum() - 1; i >= 0; --i) {
        if (shape.GetDim(i) > 1) {
            // 对于 TensorV2，需要检查 stride
            if (tensor.GetVersion() == gert::kTensorV2) {
                const auto* tensor_v2 = static_cast<const gert::TensorV2*>(&tensor);
                const auto& stride = tensor_v2->GetStride();
                if (stride.GetStride(i) != expected_stride) {
                    return false;
                }
            }
        }
        expected_stride *= shape.GetDim(i);
    }
    return true;
}

} // namespace gert_to_torch
```

### 5.2 方案一：基础零拷贝实现（Host 内存）

```cpp
torch::Tensor ZeroCopyGertToTorch(const gert::Tensor& gert_tensor) {
    // 1. 检查 placement
    if (gert_tensor.GetPlacement() != gert::kOnHost &&
        gert_tensor.GetPlacement() != gert::kFollowing) {
        throw std::runtime_error("Zero-copy only supported for host memory");
    }
    
    // 2. 检查格式兼容性
    if (gert_tensor.GetStorageFormat() != ge::FORMAT_ND) {
        throw std::runtime_error("Zero-copy requires ND format");
    }
    
    // 3. 检查连续性
    if (!gert_to_torch::IsContiguousMemory(gert_tensor)) {
        throw std::runtime_error("Zero-copy requires contiguous memory");
    }
    
    // 4. 转换基本信息
    auto torch_dtype = gert_to_torch::ConvertDataType(gert_tensor.GetDataType());
    auto torch_shape = gert_to_torch::ConvertShape(gert_tensor.GetStorageShape());
    void* data_ptr = const_cast<void*>(gert_tensor.GetAddr());
    
    // 5. 直接使用现有指针创建 tensor，不拷贝内存
    return torch::from_blob(
        data_ptr,
        torch_shape,
        torch_dtype
    );
}
```

### 5.3 方案二：带自定义内存管理器的零拷贝

```cpp
torch::Tensor ZeroCopyWithCustomDeleter(
    const gert::Tensor& gert_tensor,
    std::shared_ptr<void> memory_holder) {
    
    auto torch_dtype = gert_to_torch::ConvertDataType(gert_tensor.GetDataType());
    auto torch_shape = gert_to_torch::ConvertShape(gert_tensor.GetStorageShape());
    void* data_ptr = const_cast<void*>(gert_tensor.GetAddr());
    
    // 使用 shared_ptr 管理内存生命周期
    return torch::from_blob(
        data_ptr,
        torch_shape,
        [memory_holder](void*) mutable {
            // 当 torch tensor 销毁时，shared_ptr 会自动管理内存
            memory_holder.reset();
        },
        torch_dtype
    );
}

// 使用 gert::Tensor 的 manager 函数
torch::Tensor ZeroCopyWithGertManager(const gert::Tensor& gert_tensor) {
    auto torch_dtype = gert_to_torch::ConvertDataType(gert_tensor.GetDataType());
    auto torch_shape = gert_to_torch::ConvertShape(gert_tensor.GetStorageShape());
    void* data_ptr = const_cast<void*>(gert_tensor.GetAddr());
    auto manager = gert_tensor.GetTensorData().GetManager();
    
    if (manager == nullptr) {
        // 没有 manager，直接创建
        return torch::from_blob(data_ptr, torch_shape, torch_dtype);
    }
    
    // 使用 gert 的 manager 管理内存
    return torch::from_blob(
        data_ptr,
        torch_shape,
        [manager](void* ptr) {
            void* out = nullptr;
            manager(ptr, gert::kFreeTensor, &out);
        },
        torch_dtype
    );
}
```

### 5.4 方案三：TensorV2 非连续内存支持

```cpp
torch::Tensor ZeroCopyForTensorV2(const gert::TensorV2& gert_tensor_v2) {
    auto torch_dtype = gert_to_torch::ConvertDataType(gert_tensor_v2.GetDataType());
    auto torch_shape = gert_to_torch::ConvertShape(gert_tensor_v2.GetStorageShape());
    
    // 获取 stride 信息
    const auto& gert_stride = gert_tensor_v2.GetStride();
    std::vector<int64_t> torch_strides;
    torch_strides.reserve(gert_stride.GetDimNum());
    for (size_t i = 0; i < gert_stride.GetDimNum(); ++i) {
        torch_strides.push_back(gert_stride.GetStride(i));
    }
    
    void* data_ptr = const_cast<void*>(gert_tensor_v2.GetAddr());
    int64_t offset = gert_tensor_v2.GetOffset();
    
    // 创建带 strides 的 tensor（torch 支持非连续视图）
    return torch::from_blob(
        static_cast<uint8_t*>(data_ptr) + offset,  // 处理 offset
        torch_shape,
        torch_strides,
        torch_dtype
    );
}
```

### 5.5 方案四：NPU 设备内存零拷贝（需要 torch-npu 支持）

```cpp
#ifdef USE_TORCH_NPU
torch::Tensor ZeroCopyNpuToTorch(const gert::Tensor& gert_tensor) {
    if (gert_tensor.GetPlacement() != gert::kOnDeviceHbm) {
        throw std::runtime_error("Expected NPU device memory");
    }
    
    auto torch_dtype = gert_to_torch::ConvertDataType(gert_tensor.GetDataType());
    auto torch_shape = gert_to_torch::ConvertShape(gert_tensor.GetStorageShape());
    void* npu_ptr = const_cast<void*>(gert_tensor.GetAddr());
    
    // 创建 NPU 设备的 DataPtr
    c10::DataPtr data_ptr(
        npu_ptr,
        npu_ptr,  // 同一个指针用于 ctx
        [](void* ptr) {
            // NPU 内存由外部管理，不释放
        },
        torch::kPrivateUse1  // NPU 设备类型
    );
    
    // 计算 strides
    auto strides = c10::TensorImpl::StridesFromShape(torch_shape);
    
    // 创建 tensor
    return torch::Tensor(
        c10::make_intrusive<c10::TensorImpl>(
            std::move(data_ptr),
            strides,
            torch_dtype
        )
    );
}
#endif
```

### 5.6 方案五：回退到拷贝方式

```cpp
torch::Tensor CopyGertToTorch(const gert::Tensor& gert_tensor) {
    auto torch_dtype = gert_to_torch::ConvertDataType(gert_tensor.GetDataType());
    auto torch_shape = gert_to_torch::ConvertShape(gert_tensor.GetStorageShape());
    auto torch_device = gert_to_torch::ConvertDevice(gert_tensor.GetPlacement());
    
    // 1. 创建目标 tensor
    torch::Tensor torch_tensor = torch::empty(torch_shape, torch_dtype, torch_device);
    
    // 2. 处理不同 placement 的拷贝
    if (gert_tensor.GetPlacement() == gert::kOnHost ||
        gert_tensor.GetPlacement() == gert::kFollowing) {
        // Host 到 Host/CPU 拷贝
        std::memcpy(
            torch_tensor.data_ptr(),
            gert_tensor.GetAddr(),
            gert_tensor.GetSize()
        );
    } else {
        // Device 到 Device 拷贝
        // 使用 ACL 或 RT 接口进行设备间拷贝
        void* dst_ptr = torch_tensor.data_ptr();
        void* src_ptr = const_cast<void*>(gert_tensor.GetAddr());
        size_t size = gert_tensor.GetSize();
        
        // aclrtMemcpy(dst_ptr, size, src_ptr, size, ACL_MEMCPY_DEVICE_TO_DEVICE);
    }
    
    return torch_tensor;
}
```

### 5.7 统一转换接口

```cpp
torch::Tensor ConvertGertToTorch(const gert::Tensor& gert_tensor) {
    // 优先尝试零拷贝
    try {
        return ZeroCopyGertToTorch(gert_tensor);
    } catch (const std::runtime_error& e) {
        // 零拷贝失败，尝试其他方案
    }
    
    // 检查是否为 TensorV2
    if (gert_tensor.GetVersion() == gert::kTensorV2) {
        try {
            const auto& tensor_v2 = static_cast<const gert::TensorV2&>(gert_tensor);
            return ZeroCopyForTensorV2(tensor_v2);
        } catch (const std::runtime_error& e) {
            // 继续尝试其他方案
        }
    }
    
    // 检查是否为 NPU 设备且支持 torch-npu
#ifdef USE_TORCH_NPU
    if (gert_tensor.GetPlacement() == gert::kOnDeviceHbm) {
        try {
            return ZeroCopyNpuGetToTorch(gert_tensor);
        } catch (const std::runtime_error& e) {
            // 继续尝试其他方案
        }
    }
#endif
    
    // 最后回退到拷贝方式
    return CopyGertToTorch(gert_tensor);
}
```

## 6. 使用示例

### 6.1 基础使用

```cpp
// 假设有一个 gert::Tensor
gert::Tensor* gert_tensor = ...;  // 从某个上下文获取

// 转换为 torch::Tensor
torch::Tensor torch_tensor = gert_to_torch::ConvertGertToTorch(*gert_tensor);

// 使用 torch tensor
auto result = torch_tensor * 2.0f;
```

### 6.2 带内存管理的使用

```cpp
// 创建共享的内存 holder
auto memory_holder = std::make_shared<std::vector<float>>(1024);

// 填充数据
std::fill(memory_holder->begin(), memory_holder->end(), 1.0f);

// 创建 gert::Tensor（假设）
gert::Tensor gert_tensor(
    gert::StorageShape({1024}),
    gert::StorageFormat(ge::FORMAT_ND),
    gert::kOnHost,
    ge::DT_FLOAT,
    memory_holder->data()
);

// 转换为 torch::Tensor，使用自定义 deleter
torch::Tensor torch_tensor = gert_to_torch::ZeroCopyWithCustomDeleter(
    gert_tensor,
    memory_holder
);

// 使用 torch tensor
auto result = torch_tensor.sum();

// 当 torch_tensor 销毁时，memory_holder 会被正确释放
```

### 6.3 TensorV2 非连续内存使用

```cpp
// 创建 TensorV2（假设）
gert::TensorV2 tensor_v2(
    gert::StorageShape({2, 3}),
    gert::StorageFormat(ge::FORMAT_ND),
    gert::kOnHost,
    ge::DT_FLOAT,
    data_ptr,
    nullptr,
    gert::Stride({3, 1}),  // 非连续的 stride
    0
);

// 转换为 torch::Tensor
torch::Tensor torch_tensor = gert_to_torch::ZeroCopyForTensorV2(tensor_v2);

// torch_tensor 会保持相同的 stride 视图
```

## 7. 性能考虑

### 7.1 零拷贝优势

1. **内存效率**: 避免额外的内存分配
2. **性能**: 消除内存拷贝开销
3. **延迟**: 减少数据传输时间

### 7.2 零拷贝限制

1. **内存布局约束**: 必须兼容 torch 的内存布局
2. **生命周期管理**: 需要仔细管理内存生命周期
3. **线程安全**: 多线程访问需要同步机制

### 7.3 性能优化建议

1. **预分配内存**: 对于频繁转换的场景
2. **内存池**: 减少内存分配开销
3. **批量转换**: 一次处理多个 tensor
4. **延迟拷贝**: 只在需要时才进行拷贝

## 8. 最佳实践

### 8.1 内存安全

```cpp
// ✅ 好的做法：使用自定义 deleter
torch::Tensor safe_tensor = torch::from_blob(
    data_ptr,
    shape,
    [memory_holder](void*) { memory_holder.reset(); },
    dtype
);

// ❌ 不好的做法：直接使用原始指针
torch::Tensor unsafe_tensor = torch::from_blob(data_ptr, shape, dtype);
// 如果 memory_holder 被提前释放，unsafe_tensor 会变成悬垂指针
```

### 8.2 错误处理

```cpp
torch::Tensor SafeConvertGertToTorch(const gert::Tensor& gert_tensor) {
    try {
        // 尝试零拷贝
        return ZeroCopyGertToTorch(gert_tensor);
    } catch (const std::runtime_error& e) {
        // 记录错误并回退到拷贝方式
        std::cerr << "Zero-copy failed: " << e.what() 
                  << ", falling back to copy" << std::endl;
        return CopyGertToTorch(gert_tensor);
    }
}
```

### 8.3 设备兼容性检查

```cpp
bool IsZeroCopyCompatible(const gert::Tensor& gert_tensor) {
    // 检查 placement
    auto placement = gert_tensor.GetPlacement();
    if (placement != gert::kOnHost && placement != gert::kFollowing) {
#ifdef USE_TORCH_NPU
        if (placement != gert::kOnDeviceHbm) {
            return false;
        }
#else
        return false;
#endif
    }
    
    // 检查格式
    if (gert_tensor.GetStorageFormat() != ge::FORMAT_ND) {
        return false;
    }
    
    // 检查数据类型
    auto dtype = gert_tensor.GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 &&
        dtype != ge::DT_INT32 && dtype != ge::DT_INT64) {
        return false;
    }
    
    return true;
}
```

## 9. 总结

### 9.1 零拷贝构造结论

**答案**: 可以实现零拷贝构造，但需要满足特定条件：

- ✅ **Host 内存 + ND 格式**: 可以直接零拷贝
- ✅ **支持 strides 的非连续内存**: 可以通过 TensorV2 实现
- ⚠️ **Device 内存**: 需要 torch-npu 支持或特殊处理
- ❌ **特殊格式**: 必须进行格式转换和拷贝

### 9.2 关键要点

1. **内存布局兼容性**是零拷贝的前提条件
2. **生命周期管理**是零拷贝的关键挑战
3. **错误处理**和**回退机制**确保健壮性
4. **性能优化**需要根据具体场景选择策略

### 9.3 实现建议

1. 优先尝试零拷贝，失败时回退到拷贝
2. 使用自定义 deleter 管理内存生命周期
3. 充分利用 TensorV2 的 stride 信息
4. 考虑设备特性选择最优策略

## 10. 附录

### 10.1 相关文件路径

- gert::Tensor 定义: `/home/hugo/code/metadef-dev/inc/external/exe_graph/runtime/tensor.h`
- gert::TensorData 定义: `/home/hugo/code/metadef-dev/inc/external/exe_graph/runtime/tensor_data.h`
- torch::Tensor 定义: `/home/hugo/tools/libtorch-shared-with-deps-2.10.0+cpu/libtorch/include/ATen/core/TensorBody.h`
- torch::TensorImpl 定义: `/home/hugo/tools/libtorch-shared-with-deps-2.10.0+cpu/libtorch/include/c10/core/TensorImpl.h`

### 10.2 参考示例

- AscendC 自定义算子示例: `/home/hugo/code/ge_open/examples/custom_op/ascendc_add_custom/`
- GE Runtime 测试示例: `/home/hugo/code/ge_open/runtime/v2/core/utils/tensor_utils.h`

---

**文档版本**: 1.0
**创建日期**: 2026-03-26
**作者**: AI Assistant
**适用范围**: gert::Tensor 到 torch::Tensor 转换场景