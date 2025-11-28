#!/usr/bin/env python3
"""
简单脚本，创建自定义环境以使用GEN72EG2Robot
"""

import os
import numpy as np
import gymnasium as gym
import sapien
import torch

# 导入ManiSkill
import mani_skill.envs
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.registration import register_agent
from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv
# 导入 ManiSkill 的 make 函数
from mani_skill.utils.registration import register, make as make_mani_skill_env 
from mani_skill.utils.logging_utils import logger

# 机器人URDF路径
URDF_PATH = '/home/kewei/17robo/ManiSkill/urdf_01/GEN72-EG2.urdf'

# 检查URDF文件是否存在
if not os.path.exists(URDF_PATH):
    print(f"错误: URDF文件不存在: {URDF_PATH}")
    exit(1)

print(f"URDF文件存在: {URDF_PATH}")

# 注册GEN72-EG2机器人
@register_agent()
class GEN72EG2Robot(BaseAgent):
    """GEN72-EG2 机器人类，集成了7自由度机械臂和夹爪"""
    uid = "gen72_eg2_robot"
    urdf_path = URDF_PATH
    
    # 设置摩擦力以便抓取物体
    urdf_config = dict(
        _materials=dict(
            gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)
        ),
        link={
            "Link7": dict(material="gripper", patch_radius=0.1, min_patch_radius=0.1),
            "4C2_Link2": dict(material="gripper", patch_radius=0.1, min_patch_radius=0.1),
            "4C2_Link3": dict(material="gripper", patch_radius=0.1, min_patch_radius=0.1),
        },
    )
    
    # 定义关节名称
    arm_joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'joint7']
    gripper_joint_names = ['4C2_Joint1', '4C2_Joint2', '4C2_Joint3', '4C2_Joint5']
    
    # 末端效应器链接名称
    ee_link_name = "Link7"
    
    # 定义初始姿态的关键帧
    keyframes = dict(
        rest=Keyframe(
            qpos=np.array([
                0, -0.1, 0, -1.5, 0, 1.8, 0.8,  # 机械臂
                0.04, 0.04, 0.04, 0.04  # 夹爪
            ]),
            pose=sapien.Pose(p=[0, 0.2, 0], q=[0, 0, 1, 0]),
        )
    )
    
    # 恢复 initialize 方法并添加打印，并显式设置 self.tcp
    def initialize(self, engine, scene):
        """初始化机器人，保存TCP链接"""
        print(f"--- DEBUG: Calling GEN72EG2Robot.initialize for {self.uid} ---")
        super().initialize(engine, scene)
        self._tcp_link = None
        self.tcp = None # 先初始化为 None
        print(f"--- DEBUG: Robot links: {[link.name for link in self.robot.get_links()]} ---")
        print(f"--- DEBUG: Trying to find TCP link: {self.ee_link_name} ---")
        for link in self.robot.get_links():
            if link.name == self.ee_link_name:
                print(f"--- DEBUG: Found TCP link: {link.name} ---")
                self._tcp_link = link
                self.tcp = link # 显式设置 self.tcp
                break
        
        if self.tcp is None:
            logger.error(f"--- DEBUG: TCP link {self.ee_link_name} not found in robot links! ---")
            raise ValueError(f"Could not find EE link {self.ee_link_name} for agent {self.uid}")
        else:
             print(f"--- DEBUG: Set self.tcp and self._tcp_link to {self.tcp.name} ---")

# 创建自定义环境，继承自 PushCubeEnv
class CustomPushCubeEnvWithGEN72(PushCubeEnv):
    # 覆盖 SUPPORTED_ROBOTS 为一个字典，包含我们的机器人
    SUPPORTED_ROBOTS = {"gen72_eg2_robot": GEN72EG2Robot}
    
    # 可以选择性地覆盖其他方法，例如 _initialize_agents 来设置不同的初始姿势
    # def _initialize_agents(self, options: dict):
    #     super()._initialize_agents(options) # 调用父类方法
    #     # 在这里添加针对 GEN72EG2Robot 的特定初始化代码
    #     pass

# 注册自定义环境
register(
    "CustomPushCubeGEN72-v1",
    CustomPushCubeEnvWithGEN72,
    max_episode_steps=50, # 与 PushCube-v1 保持一致
    default_kwargs={}
)

print(f"自定义环境 CustomPushCubeGEN72-v1 已注册")

# 尝试创建和运行自定义环境
try:
    print("创建 CustomPushCubeGEN72-v1 环境...")
    # 使用 ManiSkill 的 make 函数，并明确指定 robot_uids
    env = make_mani_skill_env(
        "CustomPushCubeGEN72-v1",
        robot_uids="gen72_eg2_robot", # 明确指定机器人
        render_mode="human",
        control_mode="pd_joint_delta_pos",
        num_envs=1
    )
    
    print("环境创建成功!")
    print(f"使用的机器人: {env.agent.uid}") # 验证机器人UID
    print(f"观测空间: {env.observation_space}")
    print(f"动作空间: {env.action_space}")
    
    print("重置环境...")
    obs, info = env.reset()
    print("环境重置成功!")
    print(f"Agent TCP link: {env.agent.tcp.name if env.agent.tcp else 'Not Found'}") # 验证 TCP 是否找到
    
    print("执行10个随机动作...")
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"步骤 {i+1} 执行成功")
        
    print("关闭环境...")
    env.close()
    print("环境已关闭")
    
except Exception as e:
    import traceback
    print(f"发生错误: {e}")
    print("详细错误信息:")
    traceback.print_exc()

print("测试完成!") 