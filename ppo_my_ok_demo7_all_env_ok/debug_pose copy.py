#!/usr/bin/env python3
"""
交互式调整机械臂和方块位姿的调试脚本
"""

import numpy as np
import gymnasium as gym
import sapien.core as sapien
import mani_skill.envs
from mani_skill.utils.structs import Pose
from mani_skill.utils import common
from transforms3d.euler import euler2quat
import tkinter as tk
from tkinter import ttk
import torch
import time
from copy import deepcopy
import sys
import os
# 确保SAPIEN可以渲染
os.environ['SAPIEN_HEADLESS'] = '0'

# 添加必要的路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# 位姿参数 - 根据test_env.py中的参数
ROBOT_POS = [-0.523, -0.762, -0.03]  # 机器人位置

# 机械臂关节角度 (7个) - 使用test_env.py中的实际值
ARM_JOINT_ANGLES = [
    -0.523,  # joint1 (X坐标)
    -0.762,  # joint2 (Y坐标) - 肩部关节
    -0.03,   # joint3 (Z坐标) - 肘部关节
    0.234,   # joint4 (关节1)
    0.796,   # joint5 (关节2)
    -0.68,   # joint6 (关节3)
    -1.031   # joint7 (关节4)
]

# 夹爪关节角度 (4个)
GRIPPER_JOINT_ANGLES = [
    0.04,    # 4C2_Joint1 - 主控制关节
    0.04,    # 4C2_Joint2 - 同步移动
    0.04,    # 4C2_Joint3 - 同步移动 
    0.04     # 4C2_Joint5 - 同步移动
]

# 不同的夹爪设置
GRIPPER_OPEN = [0.04, 0.04, 0.04, 0.04]   # 完全打开
GRIPPER_CLOSED = [0.0, 0.0, 0.0, 0.0]     # 完全闭合
GRIPPER_HALF = [0.02, 0.02, 0.02, 0.02]   # 半开状态

# 方块和目标位置
CUBE_POS = [-0.4, 0.0, 0.025]  # 方块位置
TARGET_POS = [-0.1, 0.0, 0.001]  # 目标位置

# 导入GEN72-EG2机器人注册模块
try:
    print("导入GEN72-EG2机器人注册模块...")
    from register_gen72_robot import GEN72EG2Robot, register_to_envs
    print(f"成功导入GEN72-EG2机器人，UID: {GEN72EG2Robot.uid}")
    
    # 注册机器人到环境中
    register_to_envs()
    print("GEN72-EG2机器人已注册到环境中")
except ImportError as e:
    print(f"导入机器人注册模块失败: {e}")
    sys.exit(1)

# 导入自定义环境
try:
    print("导入自定义环境...")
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
        print(f"已将 {GEN72EG2Robot.uid} 添加到 CustomPushCubeEnv 的支持机器人列表中")
    
    if GEN72EG2Robot.uid not in CustomPickCubeEnv.SUPPORTED_ROBOTS:
        CustomPickCubeEnv.SUPPORTED_ROBOTS.append(GEN72EG2Robot.uid)
        print(f"已将 {GEN72EG2Robot.uid} 添加到 CustomPickCubeEnv 的支持机器人列表中")
    
except ImportError as e:
    print(f"导入自定义环境失败: {e}")
    sys.exit(1)

print("环境和机器人注册完成，初始化GUI...")

# 创建GUI
root = tk.Tk()
root.title("机械臂位姿调整器")
root.geometry("800x800")  # 增大窗口以容纳更多控件

# 创建标签框架
robot_frame = ttk.LabelFrame(root, text="机械臂位姿")
robot_frame.pack(fill="both", expand=True, padx=5, pady=5)

arms_frame = ttk.LabelFrame(root, text="机械臂关节")
arms_frame.pack(fill="both", expand=True, padx=5, pady=5)

gripper_frame = ttk.LabelFrame(root, text="夹爪控制")
gripper_frame.pack(fill="both", expand=True, padx=5, pady=5)

cube_frame = ttk.LabelFrame(root, text="方块位姿")
cube_frame.pack(fill="both", expand=True, padx=5, pady=5)

target_frame = ttk.LabelFrame(root, text="目标位姿")
target_frame.pack(fill="both", expand=True, padx=5, pady=5)

# 机械臂位置滑块
robot_pos_x = tk.DoubleVar(value=ROBOT_POS[0])
robot_pos_y = tk.DoubleVar(value=ROBOT_POS[1])
robot_pos_z = tk.DoubleVar(value=ROBOT_POS[2])

ttk.Label(robot_frame, text="X位置:").grid(row=0, column=0, padx=5, pady=5)
ttk.Scale(robot_frame, from_=-1.0, to=1.0, orient="horizontal", length=300, variable=robot_pos_x).grid(row=0, column=1, padx=5, pady=5)
ttk.Label(robot_frame, textvariable=robot_pos_x).grid(row=0, column=2, padx=5, pady=5)

ttk.Label(robot_frame, text="Y位置:").grid(row=1, column=0, padx=5, pady=5)
ttk.Scale(robot_frame, from_=-1.0, to=1.0, orient="horizontal", length=300, variable=robot_pos_y).grid(row=1, column=1, padx=5, pady=5)
ttk.Label(robot_frame, textvariable=robot_pos_y).grid(row=1, column=2, padx=5, pady=5)

ttk.Label(robot_frame, text="Z位置:").grid(row=2, column=0, padx=5, pady=5)
ttk.Scale(robot_frame, from_=-0.5, to=0.5, orient="horizontal", length=300, variable=robot_pos_z).grid(row=2, column=1, padx=5, pady=5)
ttk.Label(robot_frame, textvariable=robot_pos_z).grid(row=2, column=2, padx=5, pady=5)

# 机械臂关节角度滑块 (7个关节)
joint1 = tk.DoubleVar(value=ARM_JOINT_ANGLES[0])
joint2 = tk.DoubleVar(value=ARM_JOINT_ANGLES[1])
joint3 = tk.DoubleVar(value=ARM_JOINT_ANGLES[2])
joint4 = tk.DoubleVar(value=ARM_JOINT_ANGLES[3])
joint5 = tk.DoubleVar(value=ARM_JOINT_ANGLES[4])
joint6 = tk.DoubleVar(value=ARM_JOINT_ANGLES[5])
joint7 = tk.DoubleVar(value=ARM_JOINT_ANGLES[6])

ttk.Label(arms_frame, text="关节1:").grid(row=0, column=0, padx=5, pady=5)
ttk.Scale(arms_frame, from_=-3.14, to=3.14, orient="horizontal", length=300, variable=joint1).grid(row=0, column=1, padx=5, pady=5)
ttk.Label(arms_frame, textvariable=joint1).grid(row=0, column=2, padx=5, pady=5)

ttk.Label(arms_frame, text="关节2:").grid(row=1, column=0, padx=5, pady=5)
ttk.Scale(arms_frame, from_=-3.14, to=3.14, orient="horizontal", length=300, variable=joint2).grid(row=1, column=1, padx=5, pady=5)
ttk.Label(arms_frame, textvariable=joint2).grid(row=1, column=2, padx=5, pady=5)

ttk.Label(arms_frame, text="关节3:").grid(row=2, column=0, padx=5, pady=5)
ttk.Scale(arms_frame, from_=-3.14, to=3.14, orient="horizontal", length=300, variable=joint3).grid(row=2, column=1, padx=5, pady=5)
ttk.Label(arms_frame, textvariable=joint3).grid(row=2, column=2, padx=5, pady=5)

ttk.Label(arms_frame, text="关节4:").grid(row=3, column=0, padx=5, pady=5)
ttk.Scale(arms_frame, from_=-3.14, to=3.14, orient="horizontal", length=300, variable=joint4).grid(row=3, column=1, padx=5, pady=5)
ttk.Label(arms_frame, textvariable=joint4).grid(row=3, column=2, padx=5, pady=5)

ttk.Label(arms_frame, text="关节5:").grid(row=4, column=0, padx=5, pady=5)
ttk.Scale(arms_frame, from_=-3.14, to=3.14, orient="horizontal", length=300, variable=joint5).grid(row=4, column=1, padx=5, pady=5)
ttk.Label(arms_frame, textvariable=joint5).grid(row=4, column=2, padx=5, pady=5)

ttk.Label(arms_frame, text="关节6:").grid(row=5, column=0, padx=5, pady=5)
ttk.Scale(arms_frame, from_=-3.14, to=3.14, orient="horizontal", length=300, variable=joint6).grid(row=5, column=1, padx=5, pady=5)
ttk.Label(arms_frame, textvariable=joint6).grid(row=5, column=2, padx=5, pady=5)

ttk.Label(arms_frame, text="关节7:").grid(row=6, column=0, padx=5, pady=5)
ttk.Scale(arms_frame, from_=-3.14, to=3.14, orient="horizontal", length=300, variable=joint7).grid(row=6, column=1, padx=5, pady=5)
ttk.Label(arms_frame, textvariable=joint7).grid(row=6, column=2, padx=5, pady=5)

# 夹爪控制器
gripper_open_var = tk.DoubleVar(value=GRIPPER_OPEN[0])

def update_all_gripper_joints(val):
    """当夹爪开度滑块变化时，更新所有夹爪关节"""
    gripper_joint1.set(val)
    gripper_joint2.set(val)
    gripper_joint3.set(val)
    gripper_joint4.set(val)

ttk.Label(gripper_frame, text="夹爪开度:").grid(row=0, column=0, padx=5, pady=5)
ttk.Scale(gripper_frame, from_=0.0, to=0.04, orient="horizontal", length=300, 
          variable=gripper_open_var, command=lambda val: update_all_gripper_joints(float(val))).grid(row=0, column=1, padx=5, pady=5)
ttk.Label(gripper_frame, textvariable=gripper_open_var).grid(row=0, column=2, padx=5, pady=5)

# 夹爪关节角度变量
gripper_joint1 = tk.DoubleVar(value=GRIPPER_JOINT_ANGLES[0])
gripper_joint2 = tk.DoubleVar(value=GRIPPER_JOINT_ANGLES[1])
gripper_joint3 = tk.DoubleVar(value=GRIPPER_JOINT_ANGLES[2])
gripper_joint4 = tk.DoubleVar(value=GRIPPER_JOINT_ANGLES[3])

# 夹爪预设按钮
def set_gripper_preset(preset):
    """设置夹爪预设值"""
    gripper_open_var.set(preset[0])
    update_all_gripper_joints(preset[0])

gripper_buttons_frame = ttk.Frame(gripper_frame)
gripper_buttons_frame.grid(row=1, column=0, columnspan=3, pady=5)

ttk.Button(gripper_buttons_frame, text="完全打开", 
           command=lambda: set_gripper_preset(GRIPPER_OPEN)).pack(side=tk.LEFT, padx=5)
ttk.Button(gripper_buttons_frame, text="半开", 
           command=lambda: set_gripper_preset(GRIPPER_HALF)).pack(side=tk.LEFT, padx=5)
ttk.Button(gripper_buttons_frame, text="完全闭合", 
           command=lambda: set_gripper_preset(GRIPPER_CLOSED)).pack(side=tk.LEFT, padx=5)

# 方块位置滑块
cube_pos_x = tk.DoubleVar(value=CUBE_POS[0])
cube_pos_y = tk.DoubleVar(value=CUBE_POS[1])
cube_pos_z = tk.DoubleVar(value=CUBE_POS[2])

ttk.Label(cube_frame, text="X位置:").grid(row=0, column=0, padx=5, pady=5)
ttk.Scale(cube_frame, from_=-1.0, to=1.0, orient="horizontal", length=300, variable=cube_pos_x).grid(row=0, column=1, padx=5, pady=5)
ttk.Label(cube_frame, textvariable=cube_pos_x).grid(row=0, column=2, padx=5, pady=5)

ttk.Label(cube_frame, text="Y位置:").grid(row=1, column=0, padx=5, pady=5)
ttk.Scale(cube_frame, from_=-1.0, to=1.0, orient="horizontal", length=300, variable=cube_pos_y).grid(row=1, column=1, padx=5, pady=5)
ttk.Label(cube_frame, textvariable=cube_pos_y).grid(row=1, column=2, padx=5, pady=5)

ttk.Label(cube_frame, text="Z位置:").grid(row=2, column=0, padx=5, pady=5)
ttk.Scale(cube_frame, from_=0.0, to=0.5, orient="horizontal", length=300, variable=cube_pos_z).grid(row=2, column=1, padx=5, pady=5)
ttk.Label(cube_frame, textvariable=cube_pos_z).grid(row=2, column=2, padx=5, pady=5)

# 目标位置滑块
target_pos_x = tk.DoubleVar(value=TARGET_POS[0])
target_pos_y = tk.DoubleVar(value=TARGET_POS[1])
target_pos_z = tk.DoubleVar(value=TARGET_POS[2])

ttk.Label(target_frame, text="X位置:").grid(row=0, column=0, padx=5, pady=5)
ttk.Scale(target_frame, from_=-1.0, to=1.0, orient="horizontal", length=300, variable=target_pos_x).grid(row=0, column=1, padx=5, pady=5)
ttk.Label(target_frame, textvariable=target_pos_x).grid(row=0, column=2, padx=5, pady=5)

ttk.Label(target_frame, text="Y位置:").grid(row=1, column=0, padx=5, pady=5)
ttk.Scale(target_frame, from_=-1.0, to=1.0, orient="horizontal", length=300, variable=target_pos_y).grid(row=1, column=1, padx=5, pady=5)
ttk.Label(target_frame, textvariable=target_pos_y).grid(row=1, column=2, padx=5, pady=5)

ttk.Label(target_frame, text="Z位置:").grid(row=2, column=0, padx=5, pady=5)
ttk.Scale(target_frame, from_=0.0, to=0.5, orient="horizontal", length=300, variable=target_pos_z).grid(row=2, column=1, padx=5, pady=5)
ttk.Label(target_frame, textvariable=target_pos_z).grid(row=2, column=2, padx=5, pady=5)

# 显示配置按钮
def show_config():
    config_text = f"""
    # 机械臂位置和关节角度
    new_pos[:, 0] = {robot_pos_x.get():.3f}  # X坐标
    new_pos[:, 1] = {robot_pos_y.get():.3f}  # Y坐标
    new_pos[:, 2] = {robot_pos_z.get():.3f}  # Z坐标
    
    # 关节角度 (7个)
    qpos_single[0] = {joint1.get():.3f}  # 第1个关节
    qpos_single[1] = {joint2.get():.3f}  # 第2个关节
    qpos_single[2] = {joint3.get():.3f}  # 第3个关节
    qpos_single[3] = {joint4.get():.3f}  # 第4个关节
    qpos_single[4] = {joint5.get():.3f}  # 第5个关节
    qpos_single[5] = {joint6.get():.3f}  # 第6个关节
    qpos_single[6] = {joint7.get():.3f}  # 第7个关节
    
    # 夹爪关节角度 (4个)
    qpos_single[7] = {gripper_joint1.get():.3f}  # 第1个夹爪关节
    qpos_single[8] = {gripper_joint2.get():.3f}  # 第2个夹爪关节
    qpos_single[9] = {gripper_joint3.get():.3f}  # 第3个夹爪关节
    qpos_single[10] = {gripper_joint4.get():.3f}  # 第4个夹爪关节
    
    # 方块位置
    new_cube_pos[:, 0] = {cube_pos_x.get():.3f}  # X坐标
    new_cube_pos[:, 1] = {cube_pos_y.get():.3f}  # Y坐标
    new_cube_pos[:, 2] = {cube_pos_z.get():.3f}  # Z坐标
    
    # 目标位置
    new_target_pos[:, 0] = {target_pos_x.get():.3f}  # X坐标
    new_target_pos[:, 1] = {target_pos_y.get():.3f}  # Y坐标
    new_target_pos[:, 2] = {target_pos_z.get():.3f}  # Z坐标
    """
    print(config_text)

ttk.Button(root, text="显示当前配置", command=show_config).pack(pady=10)

# 环境相关变量
env = None
render_thread = None
running = False

def init_env():
    global env
    print("创建环境...")
    
    # 使用import_module动态导入环境模块
    import importlib
    import mani_skill
    
    # 确保sapien渲染设置正确
    import os
    os.environ['SAPIEN_HEADLESS'] = '0'
    
    env = gym.make(
        "CustomPushCube-v1", 
        robot_uids=GEN72EG2Robot.uid, 
        render_mode="human", 
        control_mode="pd_joint_delta_pos"
    )
    print("重置环境...")
    env.reset()
    print("应用更改...")
    apply_changes()

def apply_changes():
    global env
    if env is None:
        return
    
    # 获取环境信息
    b = 1  # 批处理大小为1
    # 使用与环境相同的设备，确保所有张量都在同一设备上
    device = env.unwrapped.device
    print(f"使用设备: {device}")
    
    # 设置机械臂位置
    new_pos = torch.zeros((b, 3), device=device)
    new_pos[:, 0] = robot_pos_x.get()
    new_pos[:, 1] = robot_pos_y.get()
    new_pos[:, 2] = robot_pos_z.get()
    
    # 创建四元数 [1,0,0,0]
    new_quat = [1, 0, 0, 0]
    
    # 创建姿势
    new_pose = Pose.create_from_pq(p=new_pos, q=new_quat)
    
    # 设置机械臂位置
    env.unwrapped.agent.robot.set_pose(new_pose)
    
    # 设置关节角度
    joint_count = env.unwrapped.agent.robot.qpos.shape[-1]
    qpos_batch = torch.zeros((b, joint_count), device=device)
    
    # 设置前7个关节角度 (机械臂)
    qpos_batch[0, 0] = joint1.get()
    qpos_batch[0, 1] = joint2.get()
    qpos_batch[0, 2] = joint3.get()
    qpos_batch[0, 3] = joint4.get()
    qpos_batch[0, 4] = joint5.get()
    qpos_batch[0, 5] = joint6.get()
    qpos_batch[0, 6] = joint7.get()
    
    # 设置夹爪关节角度 (如果机器人有夹爪)
    if joint_count > 7:
        grip_start = 7  # 夹爪关节的起始索引
        gripper_values = [
            gripper_joint1.get(),
            gripper_joint2.get(),
            gripper_joint3.get(),
            gripper_joint4.get()
        ]
        
        # 确保不超出关节数量范围
        for i in range(min(4, joint_count - grip_start)):
            qpos_batch[0, grip_start + i] = gripper_values[i]
    
    # 应用关节角度
    env.unwrapped.agent.robot.set_qpos(qpos_batch)
    
    # 确保控制器目标也使用这个位置，注意形状必须是(b, action_dim)
    # 确保与控制器使用相同的设备
    action_dim = env.unwrapped.agent.action_space.shape[0]
    action_zeros = torch.zeros((b, action_dim), device=device)
    print(f"动作张量形状: {action_zeros.shape}, 设备: {action_zeros.device}")
    env.unwrapped.agent.controller.set_action(action_zeros)
    
    # 设置方块位置
    if hasattr(env.unwrapped, "obj"):
        new_cube_pos = torch.zeros((b, 3), device=device)
        new_cube_pos[:, 0] = cube_pos_x.get()
        new_cube_pos[:, 1] = cube_pos_y.get()
        new_cube_pos[:, 2] = cube_pos_z.get()
        
        # 创建四元数
        cube_quat = [1, 0, 0, 0]
        
        # 创建姿势
        new_cube_pose = Pose.create_from_pq(p=new_cube_pos, q=cube_quat)
        env.unwrapped.obj.set_pose(new_cube_pose)
    
    # 设置目标位置
    if hasattr(env.unwrapped, "goal_region"):
        new_target_pos = torch.zeros((b, 3), device=device)
        new_target_pos[:, 0] = target_pos_x.get()
        new_target_pos[:, 1] = target_pos_y.get()
        new_target_pos[:, 2] = target_pos_z.get()
        
        # 创建四元数
        target_quat = euler2quat(0, np.pi / 2, 0)
        
        # 创建姿势
        new_target_pose = Pose.create_from_pq(p=new_target_pos, q=target_quat)
        env.unwrapped.goal_region.set_pose(new_target_pose)
    
    # 更新环境
    env.unwrapped.scene.step()
    
    try:
        env.render()
    except Exception as e:
        print(f"渲染时出错: {e}")
        if "does not support display" in str(e):
            print("提示: 确保您的环境变量设置正确，并且有可用的显示设备。")

def save_config():
    """保存当前配置到文件"""
    config = {
        "robot_pos": [robot_pos_x.get(), robot_pos_y.get(), robot_pos_z.get()],
        "joint_angles": [
            joint1.get(), joint2.get(), joint3.get(), joint4.get(),
            joint5.get(), joint6.get(), joint7.get()
        ],
        "gripper_angles": [
            gripper_joint1.get(), gripper_joint2.get(), 
            gripper_joint3.get(), gripper_joint4.get()
        ],
        "cube_pos": [cube_pos_x.get(), cube_pos_y.get(), cube_pos_z.get()],
        "target_pos": [target_pos_x.get(), target_pos_y.get(), target_pos_z.get()]
    }
    
    # 将配置保存到Python文件
    filename = "current_pose_config.py"
    with open(filename, "w") as f:
        f.write("# 自动生成的位姿配置文件\n\n")
        f.write("# 机器人位置\n")
        f.write(f"ROBOT_POS = {config['robot_pos']}\n\n")
        f.write("# 机械臂关节角度 (7个)\n")
        f.write("ARM_JOINT_ANGLES = [\n")
        for i, angle in enumerate(config['joint_angles']):
            comment = ""
            if i == 0: comment = "  # joint1"
            elif i == 1: comment = "  # joint2"
            elif i == 2: comment = "  # joint3"
            elif i == 3: comment = "  # joint4"
            elif i == 4: comment = "  # joint5"
            elif i == 5: comment = "  # joint6"
            elif i == 6: comment = "  # joint7"
            f.write(f"    {angle:.3f},{comment}\n")
        f.write("]\n\n")
        f.write("# 夹爪关节角度 (4个)\n")
        f.write("GRIPPER_JOINT_ANGLES = [\n")
        for i, angle in enumerate(config['gripper_angles']):
            f.write(f"    {angle:.3f},  # 夹爪关节{i+1}\n")
        f.write("]\n\n")
        f.write("# 方块位置\n")
        f.write(f"CUBE_POS = {config['cube_pos']}\n\n")
        f.write("# 目标位置\n")
        f.write(f"TARGET_POS = {config['target_pos']}\n")
    
    print(f"配置已保存到 {filename}")

# 添加控制按钮
ttk.Button(root, text="初始化环境", command=init_env).pack(pady=5)
ttk.Button(root, text="应用更改", command=apply_changes).pack(pady=5)
ttk.Button(root, text="保存配置", command=save_config).pack(pady=5)

# 控制台信息
console_frame = ttk.LabelFrame(root, text="控制台")
console_frame.pack(fill="both", expand=True, padx=5, pady=5)
console_text = tk.Text(console_frame, height=5, width=70)
console_text.pack(fill="both", expand=True, padx=5, pady=5)
console_text.insert(tk.END, "欢迎使用机械臂位姿调整器\n")
console_text.insert(tk.END, "点击'初始化环境'按钮开始\n")

# 重定向print输出到文本框
import sys
class TextRedirector:
    def __init__(self, text_widget):
        self.text_widget = text_widget
        self.buffer = ""
    
    def write(self, string):
        self.buffer += string
        self.text_widget.insert(tk.END, string)
        self.text_widget.see(tk.END)
    
    def flush(self):
        pass

sys.stdout = TextRedirector(console_text)

# 开始GUI主循环
if __name__ == "__main__":
    print("GUI初始化完成，等待用户操作...")
    try:
        root.mainloop()
    finally:
        # 确保程序结束时清理资源
        if env is not None:
            env.close()
        # 恢复标准输出
        sys.stdout = sys.__stdout__
        print("程序已退出") 