# 自定义算子入图样例

本目录提供自定义算子入图相关样例，覆盖不同构图入口、算子编成语言和模型下沉链路。

## 样例总览

| 样例 | 场景                            | 构图入口 | 算子编成语言 | 算子编译方式        | 模型下沉能力 | 链接 |
| --- |-------------------------------| --- | --- |---------------| --- | --- |
| `ascendc_add_custom` | Ascend C 算子通过 GE 入图           | PyTorch + TorchAir | Ascend C | CMake编译       | 不涉及 | [README](./ascendc_add_custom/README.md) |
| `triton_add_custom` | Triton 算子通过 GE 入图             | TensorFlow        | Triton | 预编译为 `npubin` | 不涉及 | [README](./triton_add_custom/README.md) |
| `compilable_add_custom` | Ascend C 算子通过 GE 入图并生成 om离线模型 | GE构图 + ATC离线编译 | Ascend C | RTC算子运行时编译    | 支持模型下沉到 om离线模型 | [README](./compilable_add_custom/README.md) |
| `third_class_where_custom` | 三类算子入图                        | Session::RunGraph | Ascend C | CMake编译       | 不涉及 | [README](./third_class_where_custom/README.md) |
