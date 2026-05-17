#!/bin/bash

# GitCode PR Scheduler 启动脚本
# 用于启动定时PR创建器

cd "$(dirname "$0")"

echo "================================================================================"
echo "GitCode PR Scheduler 启动"
echo "================================================================================"
echo "工作目录: $(pwd)"
echo "启动时间: $(date)"
echo "================================================================================"
echo ""

# 检查Python是否安装
if ! command -v python &> /dev/null && ! command -v python3 &> /dev/null; then
    echo "错误: 未找到Python，请先安装Python"
    exit 1
fi

# 检查脚本是否存在
if [ ! -f "scheduled_pr_creator.py" ]; then
    echo "错误: scheduled_pr_creator.py 脚本不存在"
    exit 1
fi

# 设置GitCode API Token
export GITCODE_API_TOKEN='L34m7_U5_Nt6Ejm3ttFBxiwU'

# 检查API token
if [ -z "$GITCODE_API_TOKEN" ]; then
    echo "警告: GITCODE_API_TOKEN 环境变量未设置"
    echo "请设置环境变量: export GITCODE_API_TOKEN='your_token'"
    echo ""
fi

# 启动定时PR创建器
echo "启动定时PR创建器..."
echo ""

# 使用python3或python运行脚本
if command -v python3 &> /dev/null; then
    python3 scheduled_pr_creator.py
else
    python scheduled_pr_creator.py
fi

echo ""
echo "================================================================================"
echo "定时PR创建器已停止"
echo "停止时间: $(date)"
echo "================================================================================"
