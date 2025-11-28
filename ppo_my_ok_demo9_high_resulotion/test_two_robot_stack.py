#!/usr/bin/env python3
"""
测试双臂堆叠立方体环境 - 修改为设置姿态、拍照并保持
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

def test_set_pose_and_capture():
    """设置左臂姿态，拍照并保持渲染"""
    print("创建环境...")
    # 使用 shader_dir="rt" 或 "rt-fast" 通常效果更好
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
        elbow_joint_index = 5 # 假设肘部关节索引是3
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
            # --- 修正: 正确处理批处理维度 (假设形状是 [1, num_joints, 2]) ---
            lower_limit = qlimits[0, elbow_joint_index, 0]
            upper_limit = qlimits[0, elbow_joint_index, 1]
            # --- 修正结束 ---
            
            # 将新角度限制在范围内
            new_elbow_qpos_clamped = torch.clamp(new_elbow_qpos, lower_limit, upper_limit)
            
            # 更新 qpos 张量
            qpos[0, elbow_joint_index] = new_elbow_qpos_clamped
            
            # 设置新的关节位置
            left_agent.robot.set_qpos(qpos)
            
            # (可选) 步进一步模拟以应用更改 - 在拍照前建议步进一下
            env.scene.step() # 直接调用 scene.step() 可能更直接
            
            print(f"左臂关节 {elbow_joint_index} 已设置为目标角度 (限制在范围内)。")
        else:
            print(f"错误：无法获取或设置左臂 qpos。Shape: {qpos.shape}, Index: {elbow_joint_index}")

    except Exception as e:
        import traceback
        print(f"设置左臂姿态时出错: {e}")
        print(traceback.format_exc())
    # --- 设置结束 ---

    # --- 添加: 拍照并保存左臂相机图像 ---
    print("尝试从左臂腕部相机拍照...")
    image_save_dir = os.path.join(current_dir, "capture_images") # 改个目录名
    os.makedirs(image_save_dir, exist_ok=True)
    camera_name = 'hand_camera' 
    agent_left = env.agent.agents[0]
    agent_id = "agent_0" # 左臂 ID

    try:
        if hasattr(agent_left, 'sensors') and camera_name in agent_left.sensors:
            camera = agent_left.sensors[camera_name]
            print(f"正在捕获机器人 {agent_id} 手部相机 '{camera_name}' 图像...")
            
            # 确保相机渲染是更新的
            env.render() # 先渲染一次确保相机视图更新
            camera.capture() # 捕获当前帧
            obs_dict = camera.get_obs(rgb=True, depth=False, segmentation=False)

            if 'rgb' in obs_dict:
                rgb_image = obs_dict['rgb']
                if hasattr(rgb_image, 'cpu'):
                    rgb_image_np = rgb_image.cpu().numpy()
                else:
                    rgb_image_np = np.array(rgb_image)

                if rgb_image_np.ndim == 4 and rgb_image_np.shape[0] == 1: 
                    rgb_image_np = rgb_image_np[0]
                elif rgb_image_np.ndim != 3:
                    raise ValueError(f"机器人 {agent_id} 获取到的图像维度不正确: {rgb_image_np.shape}")

                if rgb_image_np.dtype == np.uint8:
                    bgr_image = cv2.cvtColor(rgb_image_np, cv2.COLOR_RGB2BGR)
                else:
                    rgb_image_uint8 = (np.clip(rgb_image_np, 0, 1) * 255).astype(np.uint8)
                    bgr_image = cv2.cvtColor(rgb_image_uint8, cv2.COLOR_RGB2BGR)

                image_filename = os.path.join(image_save_dir, f"left_arm_capture.png") # 固定文件名
                cv2.imwrite(image_filename, bgr_image)
                print(f"左臂手部相机图像已保存至: {image_filename}")
            else:
                print(f"错误: 未能从机器人 {agent_id} 相机 '{camera_name}' 的观测中获取 'rgb' 数据。")
        else:
             print(f"警告: 未能在机器人 {agent_id} 上找到名为 '{camera_name}' 的手部相机。检查 agent.sensors 属性。")
    except Exception as e:
        import traceback
        print(f"保存腕部相机图像时出错: {e}")
        print(traceback.format_exc())
    # --- 拍照结束 ---

    # --- 添加: 无限渲染循环 ---
    print("进入持续渲染模式，按 Ctrl+C 退出。")
    try:
        while True:
            env.render()
            time.sleep(0.05) # 降低CPU占用
    except KeyboardInterrupt:
        print("接收到退出信号...")
    finally:
        # --- 添加: 关闭环境 ---
        print("关闭环境...")
        env.close()
        print("环境已关闭。")

if __name__ == "__main__":
    # 直接调用新函数
    test_set_pose_and_capture() 