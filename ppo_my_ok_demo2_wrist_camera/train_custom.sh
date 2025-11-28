#!/bin/bash
# 简化的训练启动脚本，用于自定义环境的训练

# 设置为可执行
chmod +x run_gen72_ppo.sh

# 切换到当前目录
cd /home/kewei/17robo/ManiSkill/examples/baselines/ppo_my/

# 确保自定义环境模块在Python路径中
export PYTHONPATH=/home/kewei/17robo/ManiSkill:/home/kewei/17robo/ManiSkill/examples/baselines/ppo_my:$PYTHONPATH

# 启动训练
if [ "$1" == "push" ]; then
    echo "启动推箱子任务训练..."
    ./run_gen72_ppo.sh train CustomPushCube-v1 stable
elif [ "$1" == "pick" ]; then
    echo "启动抓取任务训练..."
    ./run_gen72_ppo.sh train CustomPickCube-v1 stable
else
    echo "请指定任务类型: push 或 pick"
    echo "例如: ./train_custom.sh push"
    exit 1
fi 