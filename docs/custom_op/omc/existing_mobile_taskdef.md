# omc taskdef 与 KernelBin 承载现状（现有实现走读）

> **用途**：作为 `custom_op_in_omc` 设计的依赖参考文档；同时沉淀 mobile/omc 编译期产物结构。
> **范围**：仅描述 ge_open 仓库内的编译期产物，不涉及端侧加载/执行（端侧团队维护）。

## 1. 概览：omc 产物落点链路

```
GeRootModel + GeModel (含 domi::ModelTaskDef)
  │
  ▼
MobileModelHelper::SaveToOmRootModel (base/common/helper/mobile_model_helper.cc)
  │  - 校验 unknown shape → 拒绝
  ▼
SaveToOmModel
  └── ConstructCompiledModel
        ├── SetGeModel             ← MODEL_DEF
        ├── AddWeight              ← WEIGHTS_DATA
        └── ConstructCompiledTarget (CompiledTarget 内多 section)
              ├── ConvertTaskDef        ← domi::ModelTaskDef → mobile::proto::ModelTaskDef
              ├── AddCompatibleInfoV2   ← SECTION_TYPE_COMPATIBLEV2
              └── AddKernelBinToManager ← TBE kernel raw bin 进 KernelBinManager → SECTION_TYPE_BIN
  │
  ▼
ModelFileSaver::SaveCompiledModelToFile  → .omc 文件
```

## 2. proto schema（`graph_metadef/proto/task_mobile.proto`）

```proto
package ge.mobile.proto;

message ModelTaskDef {
    string                     version = 1;
    map<string, string>        attr = 9;        // 可扩展键值容器
    repeated TaskDef           task = 10;
    uint64 memory_size = 11;
    uint32 stream_num  = 12;
    uint32 event_num   = 13;
    uint64 weight_size = 14;
    repeated bytes             op = 15;         // input/output opdef in bytes
    uint64 base_addr   = 16;                    // 端侧加载时 args 内地址偏移的基址
    uint64 weight_addr = 17;
    uint32 batch_num   = 18;
    repeated bytes             layer = 30;
    uint32 label_num = 31;
    repeated DumpDef           dumpDef = 32;
    repeated bytes             dumpTensor = 33;
}

message TaskDef {
    uint32 id = 1;
    uint32 type = 2;          // 当前只填 RT_MODEL_TASK_KERNEL (= 0)
    uint32 stream_id = 10;
    uint32 event_id  = 11;
    // 一个 task 内只填以下五个之一：
    KernelDef     kernel       = 20;
    KernelExDef   kernel_ex    = 21;
    KernelHcclDef kernel_hccl  = 25;
    EventExDef    event_ex     = 26;
    LabelDef      label        = 30;
}

message KernelDef {
    KernelContext context = 1;
    string  stub_func = 10;          // 注意：填的是 KernelBin.stub_name 字符串，运行时查表索引
    uint32  block_dim = 11;
    uint32  args_size = 12;
    bytes   args      = 13;          // 8 字节对齐 raw buffer
    bytes   sm_desc   = 14;
    bytes   flowtable = 15;
    // 下列为运行时加载器回填字段，编译期不写：
    uint64  module_addr = 16;
    uint32  module_size = 17;
    uint64  task_offset = 18;
    uint64  kernel_addr = 19;
    uint32  kernel_size = 20;
    uint64  binary_addr = 21;
    uint32  binary_size = 22;
}

message KernelContext {
    uint32 kernel_type     = 1;      // ASCENDC_AI_CORE = 6
    uint32 op_id           = 2;
    uint32 kernel_func_id  = 3;
    uint32 op_index        = 4;
    bool   is_flowtable    = 5;      // 动态 shape 二级地址标记
    bytes  args_offset     = 6;      // omc 路径下被强制覆盖为 args_count * 2 字节全 0
    uint32 args_count      = 7;      // args buffer 内 8 字节 slot 数量
    repeated uint32 origin_op_index = 8;
}
```

## 3. om vs omc 的 KernelDef 字段差异

| 字段 | om (`domi::`) | omc (`mobile::proto::`) | 含义 |
|------|---------------|------------------------|------|
| `context` | KernelContext | KernelContext | 见 §4 |
| `stub_func` | ✓ | ✓ | omc 中实为 KernelBin.stub_name 索引字符串 |
| `block_dim` | ✓ | ✓ | |
| `args_size` / `args` | ✓ | ✓ | omc 直接 raw buffer，无 ArgsInfo 描述 |
| `sm_desc` / `flowtable` | ✓ | ✓ | |
| `is_block_task_prefetch` | ✓ | ✗ | |
| `so_name` | ✓ | **✗** | omc 不跑 so |
| `kernel_name` | ✓ | **✗** | 已合并到 `stub_func` |
| `kernel_ext_info` / `size` | ✓ | ✗ | |
| `args_info` (`ArgsInfo[]`) | ✓ | **✗** | **关键差异：omc 不暴露 args 内输入/输出/二级指针描述** |
| `schedule_mode` | ✓ | ✗ | |
| `block_dim_offset` | ✓ | ✗ | |

### KernelContext 差异

| 字段 | om | omc |
|------|----|----|
| `args_format` | ✓ | **✗** —— omc 不解析 args_format，动态 shape 处理在 ATC 阶段消化完毕 |
| 其他字段 | 同名同义 | 同名同义 |

→ **核心约束**：omc 端侧加载器拿到 `args` 后，按 `args_size / 8` 个 slot 整块灌给 kernel 函数；它**不知道哪些 slot 是输入地址、哪些是输出地址**。ATC 阶段必须把所有地址值直接拼进 args buffer。

## 4. KernelBin wrapper（`base/common/helper/mobile/kernelbin_info.h`）

omc 中 kernel 二进制走独立 section（`SECTION_TYPE_BIN`），与 taskdef section 解耦：

```cpp
struct KernelInfo {
    uint32_t func_mode;
    uint32_t magic;         // = MOBILE_RT_DEV_BINARY_MAGIC_ELF (0x43554245, 命名误导，非真正 ELF magic)
    uint32_t kernel_size;
    uint32_t kernel_offset;
};

struct KernelBin {
    KernelInfo    kernel_info;
    const void*   stub_func;        // ← raw bin 数据指针
    std::string   stub_name;        // ← 与 proto::KernelDef.stub_func 字符串匹配，端侧查表用
    ReCompileInfo re_compile_info;
};
```

序列化布局（`KernelBinManager::SaveKernelBinToBuffer`）：
```
SECTION_TYPE_BIN 内含两个 TLV：
  BIN_SECTION_TYPE_KERNEL_INFO  (TLV)
    └── 每个 kernel: KernelInfo + stub_name (变长 + \0)
  BIN_SECTION_TYPE_BINARY       (TLV)
    └── 每个 kernel: stub_func 指向的 raw bin（256 字节对齐）
```

**stub_func 字段重名陷阱**：
- `KernelBin.stub_func`（C++ 结构体字段）：raw bin 数据指针
- `mobile::proto::KernelDef.stub_func`（proto 字段）：字符串，等于 `KernelBin.stub_name`

## 5. args 布局规则（`mobile_model_helper.cc::ConvertKernelDef`）

| 规则 | 说明 |
|------|------|
| **PER_ARG_BYTES = 8** | args buffer 严格按 8 字节 slot 划分 |
| **args_count = args_size / 8** | 由 GE 在 ConvertKernelDef 中按 args_size 计算后回填 |
| **args_offset 全 0** | omc 路径下 `args_offset` 强制写 `args_count * sizeof(uint16_t)` 字节的全 0 数组（端侧约定：不做 args 内重定位） |
| **地址槽内容** | GE 编译期已分配的 tensor 在 mem 内的 offset（端侧加载时 base_addr + offset 解引用） |
| **二级地址槽**（动态 shape only） | 替换为 `0x6B6B6B6B00000000UL \| flowtable_offset`，配合 `flowtable` 字段。omc 现状已拒绝动态 shape，此场景不会出现 |

`args_offset` 字段在 om 路径下的语义详情：

- 实际仅读前 2 字节（`uint16_t`），值 = "args 内输入/输出地址区域起始的字节偏移"
- 之前是 tiling/前导参数（如 `aclrtGetHardwareSyncAddr` 注入的硬件同步地址），之后是地址数组
- 用法：`runtime/v1/hybrid/node_executor/aicore/aicore_op_task.cc:205-218`、`runtime/v1/single_op/task/tbe_task_builder.cc:301`
- omc 路径上端侧 launcher 按全 0 解读 → 等价于"args 起手就是地址区域，无前导"

## 6. ConvertKernelDef 字段映射全表

`base/common/helper/mobile_model_helper.cc::ConvertKernelDef` 把每条 `domi::KernelDef` 翻译为 `mobile::proto::KernelDef`：

| 目标字段 (mobile) | 源 | 备注 |
|-------------------|----|----|
| `stub_func` | `kernel.stub_func()` | 初始为 node_name；后续 `AddKernelBinToManager` 把它替换为 KernelBin 的 `stub_name`（= `_kernelname` OpDesc attr） |
| `block_dim` | `kernel.block_dim()` | |
| `args` | `kernel.args()` | 动态 shape secondary addr slot 被替换为 flowtable offset；其它原样拷贝 |
| `args_size` | 重算 = `args_index_new * 8` | 二级地址 slot 合并后总长度 |
| `flowtable` | 重新构造 | 由 `ConstructSecondaryAddrContext` 按动态输入/输出 shape 生成 |
| `context.kernel_type` | 固定 `ASCENDC_AI_CORE` (6) | |
| `context.kernel_func_id` | `kernel.context().kernel_func_id()` | |
| `context.is_flowtable` | true（含二级地址）/ false | |
| `context.args_offset` | **全 0**，长度 `args_count * 2` | 覆盖 om 源值 |
| `context.args_count` | = `args_size / 8` | |
| **未填字段** | — | `sm_desc`, `args_offset` 之外的 KernelContext fields, op_id 等保持 proto 默认值 |

## 7. 关键文件索引

| 文件 | 职责 |
|------|------|
| `graph_metadef/proto/task_mobile.proto` | omc 路径 task/kernel proto schema |
| `graph_metadef/proto/task.proto` | om 路径完整 task proto schema |
| `inc/framework/common/helper/mobile_model_helper.h` | `MobileModelHelper` 类（ModelSaveHelper 子类，注册类型 `OM_FORMAT_MOBILE`） |
| `base/common/helper/mobile_model_helper.cc` | 全部编译期转换逻辑：`SaveToOmRootModel`/`SaveToOmModel`/`ConstructCompiledTarget`/`ConvertTaskDef`/`AddKernelBinToManager` 等 |
| `base/common/helper/mobile/compiled_model.h/.cc` | CompiledModel（顶层产物结构） |
| `base/common/helper/mobile/compiled_target.h/.cc` | CompiledTarget + SectionType 枚举 |
| `base/common/helper/mobile/kernelbin_info.h/.cc` | `KernelBin`/`KernelBinManager` |
| `base/common/helper/mobile/model_file_saver.h/.cc` | `ModelFileSaver` 落盘 |
| `base/common/helper/mobile/compatible_info_v2.h/.cc` | `CompatibleInfoV2`（SECTION_TYPE_COMPATIBLEV2） |

## 8. 现状能力边界（与本特性相关）

- **支持**：纯 AICore TBE kernel 的静态 shape 模型
- **不支持**：动态 shape（`SaveToOmRootModel` 显式拒绝）；任何自定义算子（流程根本未触达 `ModelHelper::SaveCustomOpsPartition`/`SaveCustomOpSoBin`）
- **不支持**：非 `RT_MODEL_TASK_KERNEL` 类型的 task（`ConvertTaskDef` 内 task type 固定填 0）
