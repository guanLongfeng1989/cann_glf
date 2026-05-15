# TensorRT Plugin API 详细分析

## 核心设计

**Device Sink 执行 + 序列化机制**

TensorRT 采用 IPluginV3 接口设计，核心特点：

- **序列化支持**：`serialize()` / `deserialize()` 方法支持引擎持久化
- **版本兼容**：`getPluginVersion()` 确保向后兼容
- **Shape 推导**：`getOutputDimensions()` 在编译期计算输出形状
- **执行模式**：Task Sink，所有操作预加载到 GPU，Host 零调度开销

## 接口示例（C++）

```cpp
class IPluginV3 {
    // 核心接口
    virtual int getNbOutputs() const = 0;
    virtual Dims getOutputDimensions(int index, const Dims* inputs, int nbInputDims) = 0;
    virtual size_t getWorkspaceSize(int) const = 0;
    virtual int enqueue(int batchSize, const void* const* inputs, void* const* outputs, 
                        void* workspace, cudaStream_t stream) = 0;
    
    // 序列化（关键设计点）
    virtual size_t getSerializationSize() const = 0;
    virtual void serialize(void* buffer) const = 0;
    virtual void deserialize(const void* buffer, size_t size) = 0;
    
    // 版本兼容
    virtual const char* getPluginType() const = 0;
    virtual const char* getPluginVersion() const = 0;
};
```

## 设计借鉴点（GE 方案参考）

| 借鉴点 | 说明 |
|--------|------|
| ✅ **序列化机制** | TensorRT 的序列化设计使得编译产物可复用，GE OM 文件已有类似机制 |
| ✅ **版本兼容** | Plugin Version 确保 ABI 兼容，GE 应考虑算子版本管理 |
| ⚠️ **Sink 模式** | TensorRT 的 Task Sink 适合静态 shape，但动态 shape 场景受限 |

## 关键对比维度

| 维度 | TensorRT | GE |
|------|----------|-----|
| **注册机制** | Plugin Registry（全局注册表） | Operator Factory |
| **Schema 定义** | C++ 接口描述 | ATen schema 解析 |
| **Shape 推导** | getOutputDimensions | Meta key（复用 PyTorch） |
| **执行模式** | Device Sink（Task Sink） | Dispatcher 回调 |
| **序列化** | serialize/deserialize | OM 文件 |
| **版本兼容** | Plugin Version | 待增强 |

## 适用场景

- ✅ **推理优化**：TensorRT 专为推理场景设计
- ⚠️ **动态 shape**：Task Sink 模式不适合动态 shape 场景
- ✅ **离线部署**：序列化机制支持离线部署

## 参考文献

- [TensorRT Custom Layers](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#extending-custom-layers)
- [TensorRT Plugin API](https://docs.nvidia.com/deeplearning/tensorrt/api/c++/classnvinfer1_1_1_i_plugin_v3.html)