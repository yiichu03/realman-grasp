#!/usr/bin/env python3
"""
测试双臂堆叠立方体环境
"""

import numpy as np
import gymnasium as gym
import time
import sys
import os

# 添加必要的路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# 导入环境
try:
    from two_robot_stack_cube_env import TwoRobotStackCubeEnv
    print("成功导入双臂堆叠立方体环境")
except ImportError as e:
    print(f"导入环境失败: {e}")
    sys.exit(1)

def test_random_actions():
    """测试随机动作"""
    print("创建环境...")
    env = TwoRobotStackCubeEnv(render_mode="human", shader_dir="rt-fast")
    
    print("重置环境...")
    try:
        # 新版Gymnasium API
        obs, info = env.reset()
        print("使用新版Gymnasium API (返回obs, info)")
    except ValueError:
        # 旧版API
        obs = env.reset()
        print("使用旧版API (仅返回obs)")
    
    # 获取ManiSkill的机器人UID
    agent_uids = list(env.agent.agents_dict.keys())
    print(f"环境中的智能体UID: {agent_uids}")
    
    # 确定动作空间维度
    action_dim = env.agent.agents[0].action_space.shape[0]
    print(f"每个智能体的动作维度: {action_dim}")
    
    print("开始测试随机动作...")
    for episode in range(5):  # 测试5个回合
        print(f"\n回合 {episode + 1}")
        total_reward = 0
        done = False
        truncated = False
        step = 0
        
        while not (done or truncated) and step < 100:  # 最多100步
            # 生成随机动作 - 为每个智能体创建独立的动作
            # 对于多智能体环境，ManiSkill期望动作是一个字典，键是智能体UID
            action = {}
            for uid in agent_uids:
                # 生成较小的随机动作，避免机器人运动太剧烈
                action[uid] = np.random.uniform(-0.05, 0.05, size=action_dim)
            
            # 执行动作
            try:
                # 新版Gymnasium API返回5个值
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated  # 为了兼容后续代码
                print("使用新版Gymnasium API step (返回5个值)")
            except ValueError:
                try:
                    # 尝试旧版API返回4个值
                    obs, reward, done, info = env.step(action)
                    truncated = False  # 为了兼容后续代码
                    print("使用旧版API step (返回4个值)")
                except ValueError as e:
                    # 输出更详细的错误信息
                    print(f"step方法返回值解包错误: {e}")
                    result = env.step(action)
                    print(f"step方法实际返回: {type(result)}, 长度: {len(result) if isinstance(result, tuple) else 'not a tuple'}")
                    raise
            
            total_reward += reward
            step += 1
            
            # 打印信息
            if step % 10 == 0 or step == 1:  # 添加第一步的打印，帮助调试
                print(f"步骤 {step}, 奖励: {reward}")
                print(f"总奖励: {total_reward}")
                if isinstance(info, dict):
                    if 'success' in info:
                        print(f"成功状态: {info['success']}")
                    else:
                        print(f"信息: {info}")
                else:
                    print(f"信息类型: {type(info)}")
            
            # 渲染环境
            env.render()
            time.sleep(0.1)  # 减慢速度以便观察
            
        print(f"回合 {episode + 1} 结束")
        print(f"总步数: {step}")
        print(f"总奖励: {total_reward}")
        print(f"是否成功完成: {done}")
        
        # 重置环境准备下一轮
        if episode < 4:  # 不是最后一轮
            try:
                # 新版API
                obs, info = env.reset()
            except ValueError:
                # 旧版API
                obs = env.reset()
        
    env.close()

def test_manual_actions():
    """测试手动控制动作"""
    print("创建环境...")
    env = TwoRobotStackCubeEnv(render_mode="human", shader_dir="rt-fast")
    
    print("重置环境...")
    try:
        # 新版Gymnasium API
        obs, info = env.reset()
        print("使用新版Gymnasium API (返回obs, info)")
    except ValueError:
        # 旧版API
        obs = env.reset()
        print("使用旧版API (仅返回obs)")
    
    # 获取ManiSkill的机器人UID
    agent_uids = list(env.agent.agents_dict.keys())
    print(f"环境中的智能体UID: {agent_uids}")
    
    # 确定动作空间维度
    action_dim = env.agent.agents[0].action_space.shape[0]
    print(f"每个智能体的动作维度: {action_dim}")
    
    print("开始测试手动控制...")
    print("按 'q' 退出")
    
    # 初始关节角度 - 为每个智能体创建单独的数组
    agent_joints = {}
    for uid in agent_uids:
        agent_joints[uid] = np.zeros(action_dim)
    
    while True:
        # 构建动作字典
        action = {}
        for uid in agent_uids:
            action[uid] = agent_joints[uid]
        
        # 执行动作
        try:
            # 新版Gymnasium API返回5个值
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated  # 为了兼容后续代码
        except ValueError:
            # 尝试旧版API返回4个值
            obs, reward, done, info = env.step(action)
            truncated = False  # 为了兼容后续代码
        
        # 打印信息
        print(f"\n奖励: {reward}")
        if isinstance(info, dict) and 'success' in info:
            print(f"成功状态: {info['success']}")
        else:
            print(f"信息: {info}")
        
        # 渲染环境
        env.render()
        
        # 检查是否完成
        if done or truncated:
            print("任务已完成或被截断！按任意键重置环境，或 'q' 退出")
            key = input()
            if key.lower() == 'q':
                break
            
            # 重置环境
            try:
                # 新版API
                obs, info = env.reset()
            except ValueError:
                # 旧版API
                obs = env.reset()
            
            # 重置关节角度
            for uid in agent_uids:
                agent_joints[uid] = np.zeros(action_dim)
            continue
        
        # 获取用户输入
        key = input("输入 'q' 退出，或按回车继续: ")
        if key.lower() == 'q':
            break
            
        # 更新关节角度（这里只是示例，实际应该根据用户输入更新）
        for uid in agent_uids:
            # 小幅度随机变化
            agent_joints[uid] += np.random.uniform(-0.02, 0.02, size=action_dim)
        
    env.close()

if __name__ == "__main__":
    print("选择测试模式:")
    print("1. 随机动作测试")
    print("2. 手动控制测试")
    
    choice = input("请输入选择 (1/2): ")
    
    if choice == "1":
        test_random_actions()
    elif choice == "2":
        test_manual_actions()
    else:
        print("无效的选择") 