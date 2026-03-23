# XXX 软件需求规格和设计说明书



# 一、简介

## 1.1 目的

**当前现状**

当前 atc 与 amct 之间存在硬编码耦合。

1. so名硬编码

   ```c++
   const char *const kAmctSo = "libamctacl.so";
   ```

2. 函数名硬编码

   ```c++
   mmDlsym(handle, "amctGraphCalibration")
   ```

3. 签名硬编码

   ```c++
   reinterpret_cast<amctStatus (*)(ge::Graph &, const std::map<std::string, std::string> &)>(mmDlsym(handle, "amctGraphCalibration"));
   ```



业务使用流程

```mermaid
flowchart LR
	A[ATC] -->|dlopen| B[libamct.so]
	A -->|dlsym| C[amctGraphCalibration]

```

**缺点**：耦合度过高，不利于后续功能演进。



**所以为了架构原则的一致性和后续演进，使用依赖注入(DI) 来重构 atc 与 amct 之间的交互逻辑。**



## 1.2 范围

atc 使能 amct 的场景



# 二、总体概述

## 2.1 软件概述

### 2.1.1 项目介绍

通过依赖注入的方式重构 atc 与上层组件 amct 之间的交互逻辑。



### 2.1.2 产品功能介绍



## 2.2 软件功能

服务于架构原则一致性。



## 2.3 设计约束

**重点**：由 atc 侧定义上层抽象接口



## 2.4 假设和依赖关系



# 三、特性1需求分析&设计

## 3.1 整体介绍

**当前交互逻辑：**

```mermaid
flowchart LR
	A[ATC] -->|dlopen| B[libamct.so]
	A -->|dlsym| C[amctGraphCalibration]
```

atc 侧 dlopen libamctacl.so，然后通过 dlsym 直接获取并调用 amct 业务函数 amctGraphCalibration。



**基于依赖注入重构后的交互逻辑：**

```mermaid
flowchart LR
	A[ATC侧定义上层抽象接口] --> B[AMCT侧继承并实现AMCT业务功能函数]
	C[ATC侧通过注册表管理AMCT业务类，并提供AMCT业务类注册接口] --> D[AMCT侧调用注册接口以实现自动注册]
```

```mermaid
flowchart TD
	E[ATC] -->|dlopen| F[libamctacl.so] --> G[通过注册表获取AMCT业务类实例] -->|获取到| H[直接调用业务类方法]
    G -->|未获取到| I[走原流程] -->|dlsym| J[amctGraphCalibration]
```



## 3.2 功能需求

### 3.2.1 功能需求1

这是 通过 ATC 使能 AMCT 的，本次重构不影响原本 ATC 的使能方式，用户不感知。



## 3.3 非功能需求

### 3.3.1 可维护性

更易于后续演进和维护。



### 3.3.2 可测试性



### 3.3.3 可移植性



### 3.3.4 可靠性

可靠

### 3.3.5 平台化要求

### 3.3.6 特性交叉设计



## 3.4 性能（各模块根据自己业务特点定制）

### 3.4.1 模型编译时长

### 3.4.2 OM大小和加载占用内存

### 3.4.3 执行性能



## 3.5 接口设计

### 3.5.1 新增 / 修改接口描述

……

### 3.5.2 接口检查项

……



## 3.6 软件设计

### 3.6.1 关键数据结构

#### 上层抽象接口

```c++
class IAmctCalibration {
public:
  virtual ~IAmctCalibration() = default;

  virtual graphStatus Calibrate(Graph& graph, const std::map<std::string, std::string>& options) = 0;
};
```

### 3.6.2 关键技术 / 算法

依赖注入 DI 

### 3.6.3 流程设计

#### 1. 定义上层抽象接口（atc侧）

```c++
// inc/graph_metadef/external/register/amct_interface.h

namespace ge {
class IAmctCalibration {
public:
  virtual ~IAmctCalibration() = default;

  virtual graphStatus Calibrate(Graph& graph, const std::map<std::string, std::string>& options) = 0;
};
} // namespace ge
```



#### 2. 注册管理

- 方式1：atc 提供 注册接口，amct 内部自注册。（当atc中dlopen so时就会自动注册）

- ~~方式2：atc 提供 注册接口，amct 调用注册接口同时提供接口给 atc，atc 侧手动进行注册~~

当前选择方式1。

```c++
// inc/graph_metadef/external/register/amct_registry.h

using IAmctCalibrationPtr = std::shared_ptr<IAmctCalibration>;

class GeAmctRegistry {
public:
  ~GeAmctRegistry() = default;

  static GeAmctRegistry& GetInstance();

  void Register(const IAmctCalibrationPtr& calibration);

  graphStatus Invoke(Graph& graph, std::map<std::string, std::string>& options) const;

private:
  GeAmctRegistry() = default;

  IAmctCalibrationPtr calibration_;
};


class GeAmctRegistrar {
public:
  explicit GeAmctRegistrar(const IAmctCalibrationPtr& calibration);
};

} // namespace ge

#define REG_AMCT_CALIBRATION(DERIVED) \
  static __attribute__((unused)) ge::GeAmctRegistrar ge_amct_registrar##DERIVED = \
  ge::GeAmctRegistrar(std::make_shared<DERIVED>());
```



#### 3. amct 实现（继承上层抽象接口）

```c++
class AmctCalibration : public IAmctCalibration {
public:  
};

REG_AMCT_CALIBRATION(AmctCalibration);
```



#### 4. 原流程修改

```mermaid
flowchart LR
	A[ATC] --> B[从注册管理器中查找] -->|找到| C[直接调用即可]
	B -->|没有| D[处于过渡期。暂时走旧流程,即dlopen]
```

```c++
// api/atc/main_impl.cc

Status CallAmctInterface(Graph &graph, std::map<std::string, std::string> &options) {
  const auto it = options.find(std::string(ge::COMPRESSION_OPTIMIZE_CONF));
  if ((it == options.end()) || (it->second.empty())) {
    GELOGI("not enable amct");
    return SUCCESS;
  }

  options.insert(std::pair<std::string, std::string>("build_graph_already_initialized", "1"));
  // dlopen amct so成功后，amct自动就会注册
  void* handle = mmDlopen(kAmctSo, static_cast<int32_t>(MMPA_RTLD_NOW));
  GE_CHECK_NOTNULL(handle);
  GE_MAKE_GUARD(close_handle, [&handle]() {
    (void)mmDlclose(handle);
  });

  /**
   * 当前流程：dlopen libamctacl.so -> dlsym amctGraphCalibration -> call amctGraphCalibration
   *
   * 优化后的流程：dlopen libamctacl.so -> amct自动注册 -> call 上层抽象接口 IAmctCalibration::Fn()
   */
  graphStatus amct_ret = GeAmctRegistry::GetInstance().Invoke(graph, options);
  if (amct_ret != GRAPH_PARAM_INVALID) {
    if ((amct_ret != GRAPH_NOT_CHANGED) && (amct_ret != GRAPH_SUCCESS)) {
      DOMI_LOGE("ATC call amct graph calibration interface failed");
      return FAILED;
    }
    return SUCCESS;
  }

  // 保留原方式
  const auto amctGraphCalibration = reinterpret_cast<amctStatus (*)
          (ge::Graph &, const std::map<std::string, std::string> &)>(mmDlsym(handle, "amctGraphCalibration"));
  if (amctGraphCalibration == nullptr) {
    DOMI_LOGE("[Check][Param] Symbol amctGraphCalibration can't find in %s", kAmctSo);
    return FAILED;
  }

  amct_ret = static_cast<graphStatus>(amctGraphCalibration(graph, options));
  if ((amct_ret != GRAPH_NOT_CHANGED) && (amct_ret != GRAPH_SUCCESS)) {
    DOMI_LOGE("ATC call amctGraphCalibration interface failed");
    return FAILED;
  }

  return SUCCESS;
}

```



### 3.6.4 对子模块的修改

需要 上层组件 AMCT 继承 ATC 提供的抽象接口。



**问题**：注册接口应该放到哪个 SO 里呢？

当前穿刺方案是：放到 libregister.so 里的。



**当前 libamctacl.so 的依赖有：**

```cmake
    target_link_libraries(amctacl
        PRIVATE
            $<BUILD_INTERFACE:intf_pub>
            stdc++
            pthread
            ascend_protobuf
            stub_ascendcl
            graph
            graph_base
            # 需要添加对 register 的依赖，看是否可行？
            register
            fwk_stub_ge_runner
            c_sec
            dl
            error_manager
            mmpa
        PUBLIC
            amct_headers
    )
```



## 3.7 安全检查

### 3.7.1 编码军规

### 3.7.2 编码检查项

本次需要对外开放两个头文件，需要严格检视



## 3.8 兼容性检查

不存在兼容性问题。



## 3.9 DT设计

### 3.9.1 测试边界

### 3.9.2 测试设计

### 3.9.3 测试框架设计



## 3.10 验收标准

由于本次依然会保留原流程，所以需要通过日志确认是否走新流程。

1. ATC 使能 AMCT 功能正常
2. 日志确认是走的新流程



