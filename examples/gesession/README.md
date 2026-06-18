# GE Session 样例

本目录包含基于 GE Session API 的样例，展示如何使用 Session 接口进行图构建和执行。

## 样例列表

| 样例名称 | 说明 |
|---------|------|
| sample_dynmaic_batch | 基于 Onnx ResNet-50 网络（单输入、单 Batch）实现多 batch 场景下图片分类 |

## 快速开始

请参考 [环境准备](../docs/zh/build.md#1-环境准备) 安装 CANN 工具包和算子包。

设置环境变量：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

进入样例目录执行：

```bash
cd sample_dynmaic_batch
bash build.sh
bash run.sh
```

## 文档

- [GE Session API 说明](../../docs/zh/api/ge_session_api/README.md)
- [快速安装](../docs/zh/build.md#1-环境准备)
- [构建指南](../../docs/zh/build.md#4-源码编译)
