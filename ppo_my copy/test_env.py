#!/usr/bin/env python3
"""
简单的环境和位姿测试脚本，无需GUI
"""

import numpy as np
import gymnasium as gym
import sapien.core as sapien
import mani_skill.envs
from mani_skill.utils.structs import Pose
from mani_skill.utils import common
from transforms3d.euler import euler2quat
import torch
import time
import sys
import os

# 添加必要的路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# 位姿参数 - 根据截图调整
ROBOT_POS = [-0.523, -0.762, -0.03]  # 机器人位置

# 机械臂关节角度 (7个) - 根据截图中的实际值
ARM_JOINT_ANGLES = [
    -0.523,  # joint1 (X坐标: -0.5229850746268657)
    -0.762,  # joint2 (Y坐标: -0.762238805970149)
    -0.03,   # joint3 (Z坐标: -0.02985074626865669)
    0.234,   # joint4 (关节1: 0.2343283582089603)
    0.796,   # joint5 (关节2: 0.7967164179104478)
    -0.68,   # joint6 (关节3: -0.6795522388059703)
    -1.031   # joint7 (关节4: -1.031044776119403)
]

# 夹爪关节角度 (4个) - 按照URDF中的定义顺序
# PDJointPosMimicControllerConfig确保所有夹爪关节同步、对称移动
# 0.04表示完全打开，0.0表示完全闭合
GRIPPER_JOINT_ANGLES = [
    0.04,    # 4C2_Joint1 - 主控制关节，其他关节模仿这个关节的动作
    0.04,    # 4C2_Joint2 - 同步移动
    0.04,    # 4C2_Joint3 - 同步移动 
    0.04     # 4C2_Joint5 - 同步移动
]

# 不同的夹爪设置
GRIPPER_OPEN = [0.04, 0.04, 0.04, 0.04]   # 完全打开
GRIPPER_CLOSED = [0.0, 0.0, 0.0, 0.0]     # 完全闭合
GRIPPER_HALF = [0.02, 0.02, 0.02, 0.02]   # 半开状态

# 方块和目标位置 - 根据截图中的值
CUBE_POS = [-0.111, -0.186, 0.025]  # 方块位置 (X: -0.11194029850746268, Y: -0.18656716417910446, Z: 0.025)
TARGET_POS = [-0.1, 0.0, 0.001]  # 目标位置 (X: -0.1, Y: 0.0, Z: 0.001)

def save_pose_config(robot_pos, arm_angles, gripper_angles, cube_pos, target_pos, filename="pose_config.py"):
    """
    将当前的位姿配置保存到Python文件中，以便后续使用
    """
    with open(filename, "w") as f:
        f.write("# 自动生成的位姿配置文件\n\n")
        f.write("# 机器人位置\n")
        f.write(f"ROBOT_POS = {robot_pos}\n\n")
        f.write("# 机械臂关节角度 (7个)\n")
        f.write("ARM_JOINT_ANGLES = [\n")
        for i, angle in enumerate(arm_angles):
            comment = ""
            if i == 0: comment = "  # joint1 (X坐标)"
            elif i == 1: comment = "  # joint2 (Y坐标) - 肩部关节"
            elif i == 2: comment = "  # joint3 (Z坐标) - 肘部关节"
            elif i == 3: comment = "  # joint4 (关节1)"
            elif i == 4: comment = "  # joint5 (关节2)"
            elif i == 5: comment = "  # joint6 (关节3)"
            elif i == 6: comment = "  # joint7 (关节4)"
            f.write(f"    {angle:.3f},{comment}\n")
        f.write("]\n\n")
        f.write("# 夹爪关节角度 (4个)\n")
        f.write("GRIPPER_JOINT_ANGLES = [\n")
        for i, angle in enumerate(gripper_angles):
            comment = f"  # 4C2_Joint{i+1}"
            if i == 3: comment = "  # 4C2_Joint5"
            f.write(f"    {angle:.3f},{comment}\n")
        f.write("]\n\n")
        f.write("# 方块位置\n")
        f.write(f"CUBE_POS = {cube_pos}\n\n")
        f.write("# 目标位置\n")
        f.write(f"TARGET_POS = {target_pos}\n")
    
    print(f"位姿配置已保存到 {filename}")

def main():
    """
    主函数：创建环境，设置机器人位姿和关节角度，测试夹爪控制
    
    夹爪控制机制：
    - GEN72-EG2夹爪使用PDJointPosMimicControllerConfig控制器
    - 4个夹爪关节（4C2_Joint1, 4C2_Joint2, 4C2_Joint3, 4C2_Joint5）同步移动
    - 夹爪值范围：0.0（完全闭合）到0.04（完全打开）
    - 所有关节同步对称运动，确保夹爪两侧保持对称
    """
    # 导入机器人注册模块
    print("导入GEN72-EG2机器人注册模块...")
    try:
        from register_gen72_robot import GEN72EG2Robot, register_to_envs
        print(f"GEN72-EG2机器人UID: {GEN72EG2Robot.uid}")
        register_to_envs()
    except ImportError as e:
        print(f"导入机器人注册模块失败: {e}")
        sys.exit(1)
    
    # 导入自定义环境
    try:
        from custom_env import CustomPushCubeEnv, CustomPickCubeEnv
        # 注册自定义环境
        gym.register(
            id="CustomPushCube-v1",
            entry_point="custom_env:CustomPushCubeEnv",
        )
        gym.register(
            id="CustomPickCube-v1",
            entry_point="custom_env:CustomPickCubeEnv",
        )
        print("自定义环境注册完成")
        
        # 注册机器人到自定义环境
        if GEN72EG2Robot.uid not in CustomPushCubeEnv.SUPPORTED_ROBOTS:
            CustomPushCubeEnv.SUPPORTED_ROBOTS.append(GEN72EG2Robot.uid)
        
        if GEN72EG2Robot.uid not in CustomPickCubeEnv.SUPPORTED_ROBOTS:
            CustomPickCubeEnv.SUPPORTED_ROBOTS.append(GEN72EG2Robot.uid)
    except ImportError as e:
        print(f"导入自定义环境失败: {e}")
        sys.exit(1)
    
    # 创建环境
    print("创建环境...")
    env = gym.make(
        "CustomPushCube-v1", 
        robot_uids=GEN72EG2Robot.uid, 
        render_mode="human", 
        control_mode="pd_joint_delta_pos"
    )
    
    # 重置环境
    print("重置环境...")
    obs, info = env.reset()
    
    print(f"机器人设备: {env.unwrapped.agent.robot.device}")
    print(f"环境设备: {env.unwrapped.device}")
    
    # 手动调整位姿
    print("\n===== 手动调整位姿 =====")
    b = 1  # 批量大小
    device = env.unwrapped.device
    
    # 1. 调整机器人位置
    print(f"设置机器人位置: {ROBOT_POS}")
    new_pos = torch.tensor([ROBOT_POS], device=device)
    new_quat = [1, 0, 0, 0]
    new_pose = Pose.create_from_pq(p=new_pos, q=new_quat)
    env.unwrapped.agent.robot.set_pose(new_pose)
    
    # 2. 调整关节角度
    print(f"设置关节角度: {ARM_JOINT_ANGLES + GRIPPER_JOINT_ANGLES}")
    joint_count = env.unwrapped.agent.robot.qpos.shape[-1]
    qpos_batch = torch.zeros((b, joint_count), device=device)
    
    # 设置前7个关节
    for i in range(min(7, joint_count)):
        qpos_batch[0, i] = ARM_JOINT_ANGLES[i]
    
    # 设置后4个关节（如果有），但确保不超出GRIPPER_JOINT_ANGLES的长度
    for i in range(7, joint_count):
        gripper_idx = i - 7
        if gripper_idx < len(GRIPPER_JOINT_ANGLES):
            qpos_batch[0, i] = GRIPPER_JOINT_ANGLES[gripper_idx]
        else:
            # 超出范围，使用默认值
            qpos_batch[0, i] = 0.04  # 默认打开状态
    
    # 应用关节角度
    env.unwrapped.agent.robot.set_qpos(qpos_batch)
    
    # 测试不同的夹爪开度
    print("\n===== 测试不同夹爪开度 =====")

    def test_gripper_setting(gripper_setting, name):
        print(f"测试夹爪设置: {name}")
        # 只更新夹爪关节
        for i in range(7, joint_count):
            gripper_idx = i - 7
            if gripper_idx < len(gripper_setting):
                qpos_batch[0, i] = gripper_setting[gripper_idx]
        
        # 应用关节角度
        env.unwrapped.agent.robot.set_qpos(qpos_batch)
        env.unwrapped.scene.step()
        env.render()
        time.sleep(1)  # 暂停1秒查看效果

    # 取消下面的注释可测试不同夹爪开度
    test_gripper_setting(GRIPPER_OPEN, "完全打开")
    test_gripper_setting(GRIPPER_HALF, "半开")  
    test_gripper_setting(GRIPPER_CLOSED, "完全闭合")
    test_gripper_setting(GRIPPER_OPEN, "恢复打开状态")
    
    # 设置控制器动作
    action_dim = env.unwrapped.agent.action_space.shape[0]
    action_zeros = torch.zeros((b, action_dim), device=device)
    env.unwrapped.agent.controller.set_action(action_zeros)
    
    # 3. 调整方块位置
    if hasattr(env.unwrapped, "obj"):
        print(f"设置方块位置: {CUBE_POS}")
        new_cube_pos = torch.tensor([CUBE_POS], device=device)
        cube_quat = [1, 0, 0, 0]
        new_cube_pose = Pose.create_from_pq(p=new_cube_pos, q=cube_quat)
        env.unwrapped.obj.set_pose(new_cube_pose)
    
    # 4. 调整目标位置
    if hasattr(env.unwrapped, "goal_region"):
        print(f"设置目标位置: {TARGET_POS}")
        new_target_pos = torch.tensor([TARGET_POS], device=device)
        target_quat = euler2quat(0, np.pi / 2, 0)
        new_target_pose = Pose.create_from_pq(p=new_target_pos, q=target_quat)
        env.unwrapped.goal_region.set_pose(new_target_pose)
    
    # 更新环境
    env.unwrapped.scene.step()
    env.render()
    
    print("\n===== 位姿调整完成 =====")
    
    # 保存当前配置
    save_pose_config(
        ROBOT_POS,
        ARM_JOINT_ANGLES,
        GRIPPER_JOINT_ANGLES,
        CUBE_POS,
        TARGET_POS,
        filename="current_pose_config.py"
    )
    
    print("观察环境，按Ctrl+C退出...")
    
    # 循环保持渲染
    try:
        while True:
            env.render()
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("用户中断，程序结束")
    
    env.close()

if __name__ == "__main__":
    main() 