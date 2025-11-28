#!/usr/bin/env python3
"""
测试双臂堆叠立方体环境
"""

import numpy as np
import gymnasium as gym
import time
import sys
import os
import cv2 # 添加cv2库
import torch # 确保导入 torch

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

    # --- 添加: 手动设置左臂肘部角度 ---
    print("手动设置左臂初始姿态...")
    try:
        left_agent = env.agent.agents[0]
        # 获取当前关节位置 (qpos)
        qpos = left_agent.robot.get_qpos() # 返回的是 (1, N) 的张量，N是关节数

        # 计算目标角度 (向下旋转70度)
        elbow_joint_index = 3 # 假设肘部关节索引是3
        angle_offset = -70.0 * torch.pi / 180.0
        
        # 直接修改qpos张量中的值
        # 确保在正确的设备上操作 (与qpos一致)
        angle_offset_tensor = torch.tensor(angle_offset, device=qpos.device, dtype=qpos.dtype)
        
        # 检查 qpos 形状，通常是 [1, num_joints]
        if qpos.shape[0] == 1 and qpos.shape[1] > elbow_joint_index:
            # 获取当前肘部角度并加上偏移量
            current_elbow_qpos = qpos[0, elbow_joint_index]
            new_elbow_qpos = current_elbow_qpos + angle_offset_tensor
            
            # 检查是否超出关节限制 (可选但推荐)
            qlimits = left_agent.robot.get_qlimits() # 获取关节限制 [num_joints, 2]
            lower_limit = qlimits[elbow_joint_index, 0]
            upper_limit = qlimits[elbow_joint_index, 1]
            
            # 将新角度限制在范围内
            new_elbow_qpos_clamped = torch.clamp(new_elbow_qpos, lower_limit, upper_limit)
            
            # 更新 qpos 张量
            qpos[0, elbow_joint_index] = new_elbow_qpos_clamped
            
            # 设置新的关节位置
            left_agent.robot.set_qpos(qpos)
            
            # (可选) 步进一步模拟以应用更改
            # env.step({}) # 传入空动作字典
            
            print(f"左臂关节 {elbow_joint_index} 已设置为目标角度 (限制在范围内)。")
        else:
            print(f"错误：无法获取或设置左臂 qpos。Shape: {qpos.shape}, Index: {elbow_joint_index}")

    except Exception as e:
        import traceback
        print(f"设置左臂姿态时出错: {e}")
        print(traceback.format_exc())
    # --- 设置结束 ---

    # 创建用于保存图像的目录
    image_save_dir = os.path.join(current_dir, "episode_images")
    os.makedirs(image_save_dir, exist_ok=True)
    print(f"图像将保存在: {image_save_dir}")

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
        
        # --- 添加: 在回合开始时保存腕部相机图像 ---
        try:
            # --- 修改: 使用正确的相机名称 'hand_camera' ---
            camera_name = 'hand_camera'

            # --- 修改：通过 agent.sensors 访问相机 ---
            agent_left = env.agent.agents[0]
            agent_right = env.agent.agents[1]

            # +++ 添加调试打印 +++
            print(f"DEBUG: Left Agent UID: {agent_left.uid}, Type: {type(agent_left)}")
            print(f"DEBUG: Right Agent UID: {agent_right.uid}, Type: {type(agent_right)}")
            # +++ 详细调试 +++
            # print(f"DEBUG: dir(agent_left): {dir(agent_left)}") # 可以注释掉详细的dir打印
            try:
                print(f"DEBUG: agent_left._sensor_configs: {agent_left._sensor_configs}")
            except AttributeError:
                print("DEBUG: agent_left does not have _sensor_configs attribute.")
            # --- 修改: 检查 agent.sensors 属性 --- 
            if hasattr(agent_left, 'sensors'):
                print(f"DEBUG: agent_left.sensors: {agent_left.sensors}")
            else:
                print("DEBUG: agent_left does not have sensors attribute.")
            # +++ 详细调试结束 +++
            # +++ 调试打印结束 +++

            for i, agent in enumerate([agent_left, agent_right]):
                agent_id = f"agent_{i}" # 用于文件名区分
                # --- 修改: 检查 agent.sensors 属性和正确的相机名 --- 
                if hasattr(agent, 'sensors') and camera_name in agent.sensors:
                    # --- 修改: 从 agent.sensors 获取相机 --- 
                    camera = agent.sensors[camera_name]
                    
                    # 确保相机配置包含RGB
                    # 注意：CameraConfig 可能没有 shader_config 属性，直接检查传感器类型或尝试获取
                    try:
                        print(f"正在捕获机器人 {agent_id} 手部相机 '{camera_name}' 图像...")
                        # --- 修改: 调用 Camera 对象的 capture 和 get_obs --- 
                        camera.capture()
                        obs_dict = camera.get_obs(rgb=True, depth=False, segmentation=False)

                        if 'rgb' in obs_dict:
                            rgb_image = obs_dict['rgb']
                            
                            # (NumPy转换和格式检查代码保持不变)
                            if hasattr(rgb_image, 'cpu'): # 检查是否为 PyTorch Tensor
                                rgb_image_np = rgb_image.cpu().numpy()
                            else:
                                rgb_image_np = np.array(rgb_image)

                            if rgb_image_np.ndim == 4 and rgb_image_np.shape[0] == 1: 
                                rgb_image_np = rgb_image_np[0]
                            elif rgb_image_np.ndim != 3:
                                raise ValueError(f"机器人 {agent_id} 获取到的图像维度不正确: {rgb_image_np.shape}")

                            # (颜色转换代码保持不变)
                            if rgb_image_np.dtype == np.uint8:
                                bgr_image = cv2.cvtColor(rgb_image_np, cv2.COLOR_RGB2BGR)
                            else:
                                rgb_image_uint8 = (np.clip(rgb_image_np, 0, 1) * 255).astype(np.uint8)
                                bgr_image = cv2.cvtColor(rgb_image_uint8, cv2.COLOR_RGB2BGR)

                            # --- 修改: 更新保存的文件名 --- 
                            image_filename = os.path.join(image_save_dir, f"episode_{episode + 1}_{agent_id}_hand_camera.png")
                            cv2.imwrite(image_filename, bgr_image)
                            print(f"机器人 {agent_id} 手部相机图像已保存至: {image_filename}")
                        else:
                            print(f"错误: 未能从机器人 {agent_id} 相机 '{camera_name}' 的观测中获取 'rgb' 数据。")
                    except AttributeError as e:
                         print(f"错误: 访问机器人 {agent_id} 相机 '{camera_name}' 属性或方法时出错: {e}")
                    except Exception as e:
                         import traceback
                         print(f"处理机器人 {agent_id} 相机 '{camera_name}' 时发生未知错误: {e}")
                         print(traceback.format_exc())

                else:
                    # --- 修改: 更新警告信息 --- 
                    print(f"警告: 未能在机器人 {agent_id} 上找到名为 '{camera_name}' 的手部相机。检查 agent.sensors 属性。")
                    # 尝试从环境观测字典中获取 (作为备用方案)
                    found_in_obs = False
                    if isinstance(obs, dict):
                        obs_agent_key = agent_id
                        # --- 修改: 在 obs 字典中查找正确的相机名 --- 
                        if obs_agent_key in obs and isinstance(obs[obs_agent_key], dict) and camera_name in obs[obs_agent_key]:
                             cam_obs = obs[obs_agent_key][camera_name]
                             if 'rgb' in cam_obs:
                                 rgb_image = cam_obs['rgb']
                                 # (后续处理同上)
                                 if hasattr(rgb_image, 'cpu'):
                                     rgb_image_np = rgb_image.cpu().numpy()
                                 else:
                                     rgb_image_np = np.array(rgb_image)

                                 if rgb_image_np.ndim == 4 and rgb_image_np.shape[0] == 1:
                                     rgb_image_np = rgb_image_np[0]
                                 elif rgb_image_np.ndim != 3:
                                     raise ValueError(f"从观测字典获取的机器人 {agent_id} 图像维度不正确: {rgb_image_np.shape}")

                                 if rgb_image_np.dtype == np.uint8:
                                     bgr_image = cv2.cvtColor(rgb_image_np, cv2.COLOR_RGB2BGR)
                                 else:
                                     rgb_image_uint8 = (np.clip(rgb_image_np, 0, 1) * 255).astype(np.uint8)
                                     bgr_image = cv2.cvtColor(rgb_image_uint8, cv2.COLOR_RGB2BGR)
                                 # --- 修改: 更新保存的文件名 --- 
                                 image_filename = os.path.join(image_save_dir, f"episode_{episode + 1}_{agent_id}_hand_camera_from_obs.png")
                                 cv2.imwrite(image_filename, bgr_image)
                                 print(f"从观测字典获取的机器人 {agent_id} 手部相机图像已保存至: {image_filename}")
                                 found_in_obs = True
                    if not found_in_obs:
                         # --- 修改: 更新警告信息 --- 
                         print(f"警告: 未能在机器人 {agent_id}.sensors 或环境观测字典中找到名为 '{camera_name}' 的手部相机。")

        except Exception as e:
            import traceback
            print(f"保存腕部相机图像时出错: {e}")
            print(traceback.format_exc()) # 打印详细错误栈

        # --- 保存代码结束 ---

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