---
name: cann-ge-docker-build
description: Use when building CANN GE (Graph Engine) project components in Docker, including creating containers, setting up environment, and compiling ge-compiler, ge-executor, and dflow packages.
---

# CANN GE Docker 构建技能

## Overview

在 Docker 容器中编译 CANN GE 项目的完整流程。包括创建容器、环境配置、编译各组件。

## When to Use

- 新环境初始化，需要编译 GE 项目
- 切换到新版本的 CANN Toolkit
- 清理环境后重新编译
- 验证代码修改后的构建结果

## Proactive Trigger (Mac/Windows 用户)

**当用户在 Mac 或 Windows 环境提出编译诉求时，必须主动询问：**

> "检测到您使用的是 Mac/Windows 系统，GE 项目需要 Linux 环境编译。是否需要使用 Docker 容器来编译？"

如果用户确认使用 Docker，按照下方完整流程执行。如果用户拒绝或需要本地编译，说明不支持的原因并建议使用 Docker。

## Prerequisites

- Docker 已安装并运行
- CANN 镜像（首次使用会自动拉取）
- 本地代码目录已挂载到容器

## Build Components

| 组件 | 标志 | 产物 | 典型构建时间 |
|------|------|------|-------------|
| GE Compiler | `--ge_compiler` | cann-ge-compiler_9.0.0_linux-<arch>.run | ~35 min |
| GE Executor | `--ge_executor` | cann-ge-executor_9.0.0_linux-<arch>.run | ~1 min |
| DFlow | `--dflow` | cann-dflow-executor_9.0.0_linux-<arch>.run | ~1.5 min |

> `<arch>` 可选值：`aarch64`（ARM 架构）或 `x86_64`（x86 架构），根据 CANN 镜像架构自动适配。

## Complete Build Flow

### 1. 拉取镜像（如需要）

```bash
docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-beta.1-910-ubuntu22.04-py3.11
```

> Docker `run` 命令会自动拉取镜像，此步骤可选。

### 2. 创建容器

```bash
docker run --name <container_name> -dit -u root --privileged=true -v <host_path>:/home/ge <cann_image> bash
```

参数说明：
- `--name`：容器名称
- `-dit`：后台交互模式
- `--privileged=true`：需要特权模式安装驱动
- `-v <host_path>:/home/ge`：将本地代码目录挂载到容器

### 3. 初始化环境

```bash
docker exec <container_name> bash /home/ge/scripts/init_env.sh
```

此步骤会自动：
- 安装 CANN Toolkit（如需要）
- 配置环境变量
- 安装 Python 依赖（pytest, pytest-cov, pybind11）

### 4. 设置环境变量

```bash
docker exec <container_name> bash -c "source /usr/local/Ascend/cann/set_env.sh"
```

### 5. 编译各组件

```bash
# 编译 GE Compiler（最耗时）
docker exec <container_name> bash -c "cd /home/ge && source /usr/local/Ascend/cann/set_env.sh && bash build.sh -j20 --ge_compiler"

# 编译 GE Executor
docker exec <container_name> bash -c "cd /home/ge && source /usr/local/Ascend/cann/set_env.sh && bash build.sh -j20 --ge_executor"

# 编译 DFlow
docker exec <container_name> bash -c "cd /home/ge && source /usr/local/Ascend/cann/set_env.sh && bash build.sh -j20 --dflow"
```

### 6. 验证产物

```bash
docker exec <container_name> ls -lh /home/ge/build_out/
```

预期产物：
- `cann-ge-compiler_9.0.0_linux-<arch>.run`
- `cann-ge-executor_9.0.0_linux-<arch>.run`
- `cann-dflow-executor_9.0.0_linux-<arch>.run`

## Container Management

```bash
# 进入容器交互式终端
docker exec -it <container_name> bash

# 停止容器
docker stop <container_name>

# 删除容器
docker rm <container_name>

# 重启已存在的容器
docker start <container_name> && docker exec -it <container_name> bash
```

## Quick Reference

| 操作 | 命令 |
|------|------|
| 创建容器 | `docker run --name <name> -dit -u root --privileged=true -v ./:/home/ge <image> bash` |
| 初始化环境 | `docker exec <name> bash /home/ge/scripts/init_env.sh` |
| 设置环境变量 | `docker exec <name> bash -c "source /usr/local/Ascend/cann/set_env.sh"` |
| 编译 GE Compiler | `docker exec <name> bash -c "cd /home/ge && source /usr/local/Ascend/cann/set_env.sh && bash build.sh -j20 --ge_compiler"` |
| 编译 GE Executor | `docker exec <name> bash -c "cd /home/ge && source /usr/local/Ascend/cann/set_env.sh && bash build.sh -j20 --ge_executor"` |
| 编译 DFlow | `docker exec <name> bash -c "cd /home/ge && source /usr/local/Ascend/cann/set_env.sh && bash build.sh -j20 --dflow"` |
| 全量编译 | 依次执行以上三个编译命令 |

## Common Issues

| 问题 | 解决方案 |
|------|----------|
| TTY 错误 | 使用 `-dit` 而非 `-it`，后台运行编译 |
| 环境变量未生效 | 每次 exec 命令中显式 source `set_env.sh` |
| 编译超时 | 增加 `-j` 并行数，或检查容器资源限制 |
| 容器已存在 | 先 `docker rm <name>` 或使用新名称 |

## Notes

- 编译产物在容器内 `/home/ge/build_out/` 目录
- 建议使用后台模式运行编译 (`-dit`)，避免终端断开
- GE Compiler 首次编译较慢（约 35 分钟），后续增量编译会快很多
- 确保挂载的代码目录是最新的代码版本
