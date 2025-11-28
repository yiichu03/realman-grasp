#!/usr/bin/env python3
"""
最简化环境测试脚本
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
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.registration import register, make as make_mani_skill_env
from mani_skill.utils.building import actors
# 导入 TableSceneBuilder
from mani_skill.utils.scene_builder.table import TableSceneBuilder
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
class MinimalGEN72Robot(BaseAgent):
    """用于测试的最简化GEN72机器人定义"""
    uid = "minimal_gen72_robot"
    urdf_path = URDF_PATH
    ee_link_name = "Link7" # 必须指定 ee_link_name
    arm_joint_names = [f'joint{i}' for i in range(1, 8)]
    gripper_joint_names = ['4C2_Joint1', '4C2_Joint2', '4C2_Joint3', '4C2_Joint5']
    
    # 保留 initialize 以便调试
    def initialize(self, engine, scene):
        print(f"--- MINIMAL DEBUG: Calling MinimalGEN72Robot.initialize for {self.uid} ---")
        super().initialize(engine, scene)
        # BaseAgent的initialize应该会设置self.tcp
        if hasattr(self, 'tcp') and self.tcp is not None:
             print(f"--- MINIMAL DEBUG: BaseAgent initialize set self.tcp to {self.tcp.name} ---")
        else:
            print("--- MINIMAL DEBUG: BaseAgent initialize DID NOT set self.tcp ---")

# 最简化环境
class MinimalEnv(BaseEnv):
    SUPPORTED_ROBOTS = {"minimal_gen72_robot": MinimalGEN72Robot}
    SUPPORTED_REWARD_MODES = ["dense"]

    def __init__(self, *args, robot_uids="minimal_gen72_robot", control_mode="pd_joint_delta_pos", robot_init_qpos_noise=0.02, **kwargs):
        # 添加 robot_init_qpos_noise 以便 TableSceneBuilder 使用
        self.robot_init_qpos_noise = robot_init_qpos_noise 
        super().__init__(*args, robot_uids=robot_uids, control_mode=control_mode, **kwargs)

    def _load_scene(self, options: dict):
        # 使用 TableSceneBuilder 创建地面和桌子
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        # 初始化 TableSceneBuilder
        self.table_scene.initialize(env_idx)
        # 在这里可以设置机器人的初始位置，否则会使用 TableSceneBuilder 的默认值
        # 例如，将其放置在桌子附近
        # b = len(env_idx)
        # agent_pose = Pose.create_from_pq(p=torch.tensor([[-0.6, 0, 0]]*b, device=self.device))
        # self.agent.robot.set_pose(agent_pose)
        pass # 暂时使用默认位置

    def _get_obs_extra(self, info: dict):
        # 在这个最简化的环境中，尝试访问 tcp
        if hasattr(self.agent, 'tcp') and self.agent.tcp is not None:
            print("--- MINIMAL DEBUG: _get_obs_extra can access self.agent.tcp ---")
            # pose.p 的形状已经是 [num_envs, 3]
            return self.agent.tcp.pose.p 
        else:
            print("--- MINIMAL DEBUG: _get_obs_extra CANNOT access self.agent.tcp ---")
            # 返回形状为 [num_envs, 3] 的零向量
            return torch.zeros((self.num_envs, 3), device=self.device)

    def evaluate(self):
        return {"success": torch.ones(self.num_envs, dtype=torch.bool, device=self.device)}

    def compute_dense_reward(self, obs, action, info):
        return torch.zeros(self.num_envs, device=self.device)

# 注册环境
register(
    "MinimalGEN72Env-v1",
    MinimalEnv,
    max_episode_steps=10,
    default_kwargs={}
)
print("MinimalGEN72Env-v1 已注册")

# 测试
try:
    print("创建 MinimalGEN72Env-v1 环境...")
    env = make_mani_skill_env(
        "MinimalGEN72Env-v1",
        num_envs=1,
        # render_mode="human" # 暂时不渲染
    )
    print("环境创建成功!")
    print(f"使用的机器人: {env.agent.uid}")
    print("重置环境...")
    obs, info = env.reset()
    print("环境重置成功!")
    if hasattr(env.agent, 'tcp') and env.agent.tcp is not None:
        print(f"Agent TCP link after reset: {env.agent.tcp.name}")
    else:
        print("Agent TCP link after reset: Not Found or None")

    env.close()
except Exception as e:
    import traceback
    print(f"发生错误: {e}")
    traceback.print_exc()

print("测试完成!") 