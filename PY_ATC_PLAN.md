# pyatc 模块实施计划

## 1. 使用说明

- `[x]` 已完成
- `[ ]` 未完成
- `PLAN.md` 只维护阶段目标、checklist 和完成状态
- 设计边界、接口约束详见 `docs/ge_python/design/pyatc_design.md`（待建）

## 2. 总目标

- [ ] 阶段 1：基础框架搭建（枚举、配置类、异常、校验器）
- [ ] 阶段 2：CLI 封装模式（subprocess 调用 atc.bin）
- [ ] 阶段 3：API 模式（直接调用 C++ 接口）
- [ ] 阶段 4：模型转换和查看
- [ ] 阶段 5：高级特性（单算子、AIPP、量化、动态 shape、自定义算子）
- [ ] 阶段 6：集成和测试

## 3. 当前最高优先级

- [ ] 创建 pyatc 目录结构和基础文件
- [ ] 定义枚举类型和 AtcOptions 配置类
- [ ] 实现 CLI 模式编译器主类

## 4. 阶段 1：基础框架搭建

### 4.1 阶段完成定义

- [ ] `pyatc` 子模块目录结构已创建，`__init__.py` 导出公共 API
- [ ] 全部枚举类型已定义（`FrameworkType`, `RunMode`, `PrecisionMode`, `PrecisionModeV2`, `OpSelectImplMode`, `BufferOptimize`, `LogLevel`, `CoreType`）
- [ ] `AtcOptions` dataclass 已定义，包含全部 ATC 参数的字段映射
- [ ] 异常类体系已建立（`AtcError`, `AtcParamError`, `AtcCompileError`, `AtcRuntimeError`）
- [ ] `validate_options()` 参数校验器已实现

### 4.2 具体任务

- [ ] 创建 `api/python/ge/ge/pyatc/__init__.py` 模块入口
- [ ] 创建 `api/python/ge/ge/pyatc/enums.py`，定义全部枚举类型
- [ ] 创建 `api/python/ge/ge/pyatc/atc_options.py`，定义 `AtcOptions` dataclass
- [ ] 创建 `api/python/ge/ge/pyatc/errors.py`，定义异常类体系
- [ ] 创建 `api/python/ge/ge/pyatc/validators.py`，实现参数校验逻辑

## 5. 阶段 2：CLI 封装模式

### 5.1 阶段完成定义

- [ ] `PyAtcCompiler` 类已实现，提供 `compile()`, `convert_to_json()`, `display_info()`, `pre_check()` 方法
- [ ] atc.bin 路径自动发现机制已实现
- [ ] `AtcOptions` → 命令行参数序列化已完成
- [ ] subprocess 调用封装已完成（支持超时、输出捕获、错误解析）
- [ ] atc.bin 输出解析已完成

### 5.2 具体任务

- [ ] 实现 atc.bin 路径发现（从 `ASCEND_HOME_PATH`、`LD_LIBRARY_PATH`、`PATH` 环境变量推断）
- [ ] 实现 `AtcOptions` → 命令行参数列表的转换逻辑
- [ ] 实现 `subprocess.run()` 封装，支持超时、输出捕获、错误解析
- [ ] 实现 atc.bin 的 stdout/stderr 解析，提取成功/失败信息和错误详情
- [ ] 实现 `PyAtcCompiler` CLI 编译器主类

## 6. 阶段 3：API 模式

### 6.1 阶段完成定义

- [ ] `ApiAtcCompiler` 类已实现，内部调用 `ge.offline_compile` 模块
- [ ] `AtcOptions` → `build_options` 映射已完成
- [ ] 便捷函数 `build_and_save()` 已提供

### 6.2 具体任务

- [ ] 实现 `AtcOptions` → `aclgrphBuildInitialize` / `aclgrphBuildModel` 的 options 字典映射
- [ ] 实现 `ApiAtcCompiler` 类
- [ ] 实现 `build_and_save(graph, soc_version, output_file, ...)` 便捷函数
- [ ] （可选）新增 `ParseGraph` 相关 C wrapper，支持从模型文件路径直接编译

## 7. 阶段 4：模型转换和查看

### 7.1 阶段完成定义

- [ ] OM → JSON 转换已实现
- [ ] 模型信息展示已实现
- [ ] pbtxt → JSON 转换已实现
- [ ] 预检查模式已实现

### 7.2 具体任务

- [ ] 实现 `convert_model_to_json(om_file, json_file)`
- [ ] 实现 `display_model_info(om_file)`
- [ ] 实现 `convert_pbtxt_to_json(pbtxt_file, json_file)`
- [ ] 实现 `pre_check(model, ...)` 编译前参数检查

## 8. 阶段 5：高级特性

### 8.1 阶段完成定义

- [ ] 单算子编译已支持
- [ ] AIPP 预处理配置已支持
- [ ] 量化校准配置已支持
- [ ] 动态 shape 已支持
- [ ] 自定义算子库路径配置已支持

### 8.2 具体任务

- [ ] 支持通过 JSON 定义文件编译单算子
- [ ] 支持 `insert_op_conf` AIPP 预处理配置
- [ ] 支持 `cal_conf` 量化校准配置
- [ ] 支持 `dynamic_batch_size`, `dynamic_image_size`, `dynamic_dims`
- [ ] 支持自定义算子库路径配置

## 9. 阶段 6：集成和测试

### 9.1 阶段完成定义

- [ ] `ge-py` wheel 包正确包含 `pyatc` 子模块
- [ ] 单元测试全部通过
- [ ] 集成测试全部通过（需 CANN 环境）
- [ ] API 参考文档已完成

### 9.2 具体任务

- [ ] 在 `__init__.py` 中导出公共 API
- [ ] 确认 `setup.py` 的 `find_packages()` 自动包含 `pyatc`
- [ ] 如需新增 C wrapper，更新 `CMakeLists.txt`
- [ ] 编写参数校验、序列化、路径发现等单元测试 → `tests/ut/python/pyatc/`
- [ ] 编写端到端编译集成测试 → `tests/st/python/pyatc/`
- [ ] 编写 API 参考文档和使用示例 → `docs/ge_python/pyatc.md`

## 10. 依赖关系

- 阶段 1（基础框架）— 无外部依赖，可独立开发
- 阶段 2（CLI 封装）— 依赖阶段 1
- 阶段 3（API 模式）— 依赖阶段 1，依赖现有 `offline_compile` 模块
- 阶段 4（模型转换）— 依赖阶段 2
- 阶段 5（高级特性）— 依赖阶段 2
- 阶段 6（集成测试）— 依赖全部阶段
- **可并行**：阶段 2 和阶段 3（都仅依赖阶段 1）；阶段 4 和阶段 5（都仅依赖阶段 2）

## 11. 新增文件清单

- [ ] `api/python/ge/ge/pyatc/__init__.py` — 模块入口
- [ ] `api/python/ge/ge/pyatc/enums.py` — 枚举类型定义
- [ ] `api/python/ge/ge/pyatc/atc_options.py` — AtcOptions 参数配置类
- [ ] `api/python/ge/ge/pyatc/errors.py` — 异常类定义
- [ ] `api/python/ge/ge/pyatc/validators.py` — 参数校验器
- [ ] `api/python/ge/ge/pyatc/compiler.py` — CLI 模式编译器
- [ ] `api/python/ge/ge/pyatc/api_compiler.py` — API 模式编译器
- [ ] `api/python/ge/ge/pyatc/converter.py` — 模型转换/查看
- [ ] `api/python/ge/ge/pyatc/_capi/__init__.py` — ctypes 扩展
- [ ] `api/python/ge/ge/pyatc/_capi/pyatc_wrapper.py` — ATC C API ctypes 声明
- [ ] `tests/ut/python/pyatc/test_validators.py` — 校验器单元测试
- [ ] `tests/ut/python/pyatc/test_compiler.py` — 编译器单元测试
- [ ] `tests/ut/python/pyatc/test_options.py` — 参数序列化单元测试
- [ ] `docs/ge_python/pyatc.md` — API 参考文档

## 12. 风险和缓解

| 风险 | 缓解措施 |
|------|---------|
| atc.bin 路径不可预测 | 提供环境变量配置接口，支持用户手动指定路径 |
| ATC 参数变更频繁 | 参数映射设计为数据驱动，便于批量更新 |
| C wrapper 扩展工作量大 | 优先完成 CLI 模式，API 模式分阶段扩展 |
| 错误信息解析困难 | 解析 ATC 错误码 + 正则提取关键信息，提供友好提示 |
| 不同 CANN 版本 ATC 参数差异 | 版本检测 + 参数兼容层 |
