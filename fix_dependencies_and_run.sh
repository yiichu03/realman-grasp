#!/bin/bash

# 设置错误时退出
set -e

echo "========================================================"
echo "   GraspNet & Perception 自动修复与运行脚本"
echo "========================================================"

# 1. 检查 graspnet-baseline
echo ">>> 检查 graspnet-baseline..."
GRASPNET_DIR="/home/vipuser/realman-grasp/graspnet-baseline"

if [ ! -d "$GRASPNET_DIR" ] || [ -z "$(ls -A $GRASPNET_DIR)" ]; then
    echo "   graspnet-baseline 不存在或为空，正在克隆..."
    rm -rf "$GRASPNET_DIR"
    git clone https://github.com/graspnet/graspnet-baseline.git "$GRASPNET_DIR"
else
    echo "   graspnet-baseline 已存在。"
fi

# 2. 编译 PointNet2 (关键步骤！)
echo ">>> 正在编译 PointNet2 (解决红夹爪问题)..."
cd "$GRASPNET_DIR/pointnet2"

# 检查是否已经编译过 (简单检查 build 目录)
if [ -d "build" ]; then
    echo "   检测到 build 目录，尝试清理以确保重新编译..."
    rm -rf build dist *.egg-info
fi

# 编译
python setup.py install
if [ $? -eq 0 ]; then
    echo "   ✅ PointNet2 编译成功！"
else
    echo "   ❌ PointNet2 编译失败！请检查上方错误信息 (通常是缺少 nvcc)。"
    exit 1
fi

# 3. 安装 graspnetAPI
echo ">>> 正在安装 graspnetAPI..."
pip install graspnetAPI

# 4. 安装感知依赖
echo ">>> 正在安装感知管道依赖 (transformers, timm)..."
pip install transformers timm

# 5. 运行主程序
echo "========================================================"
echo "   所有修复已完成，开始运行主程序..."
echo "========================================================"
cd /home/vipuser/realman-grasp/ppo_my_ok_demo15_all_pipe_ok_only_grasp_to_do
python main_grasp_workflow.py

