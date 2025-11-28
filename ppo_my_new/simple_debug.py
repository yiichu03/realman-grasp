#!/usr/bin/env python3
"""
简单的调试脚本，用于检查环境注册
"""

import numpy as np
import gymnasium as gym
import mani_skill.envs
import os
import sys

print("开始简单调试...")

# 获取当前目录
current_dir = os.path.dirname(os.path.abspath(__file__))
print(f"当前目录: {current_dir}")

# 添加当前目录到路径
if current_dir not in sys.path:
    sys.path.append(current_dir)
    print(f"已添加到sys.path: {current_dir}")

# 尝试导入自定义环境
try:
    print("尝试导入custom_env...")
    from custom_env import CustomPushCubeEnv, CustomPickCubeEnv
    print("成功导入CustomPushCubeEnv和CustomPickCubeEnv")
except ImportError as e:
    print(f"导入自定义环境失败: {e}")
    sys.exit(1)

# 尝试注册环境
try:
    print("尝试注册自定义环境...")
    gym.register(
        id="CustomPushCube-v1",
        entry_point="custom_env:CustomPushCubeEnv",
    )
    gym.register(
        id="CustomPickCube-v1",
        entry_point="custom_env:CustomPickCubeEnv",
    )
    print("自定义环境注册完成")
except Exception as e:
    print(f"注册环境失败: {e}")
    sys.exit(1)

# 检查已注册的环境
print("检查已注册的环境...")
registered_envs = [env_spec.id for env_spec in gym.registry.values()]
print(f"已注册环境: {registered_envs}")

# 尝试创建环境
try:
    print("尝试创建环境...")
    env = gym.make("CustomPushCube-v1", robot_uids="gen72_eg2_robot", render_mode="human", control_mode="pd_joint_delta_pos")
    print(f"成功创建环境: {env}")
    
    print("尝试重置环境...")
    obs, info = env.reset()
    print("环境重置成功")
    
    print("获取机器人初始位姿...")
    robot_pose = env.unwrapped.agent.robot.pose
    print(f"机器人位姿: {robot_pose}")
    
    print("获取机器人关节位置...")
    robot_qpos = env.unwrapped.agent.robot.qpos
    print(f"机器人关节位置: {robot_qpos}")
    
    print("获取方块位置...")
    if hasattr(env.unwrapped, "obj"):
        obj_pose = env.unwrapped.obj.pose
        print(f"方块位姿: {obj_pose}")
    
    # 渲染环境
    print("尝试渲染环境...")
    env.render()
    print("渲染成功")
    
except Exception as e:
    print(f"创建或使用环境失败: {e}")
    import traceback
    traceback.print_exc()

print("调试结束") 