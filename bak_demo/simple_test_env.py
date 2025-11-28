import os
import numpy as np
import gymnasium as gym
import torch
import sapien

# 导入ManiSkill组件
import mani_skill.envs
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register

# 导入机器人定义和注册函数
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.registration import register_agent

# 机器人URDF路径
URDF_PATH = '/home/kewei/17robo/ManiSkill/urdf_01/GEN72-EG2.urdf'

# 检查文件是否存在
if os.path.exists(URDF_PATH):
    print(f"URDF文件存在: {URDF_PATH}")
else:
    print(f"URDF文件不存在: {URDF_PATH}")
    exit(1)

# 机器人定义
@register_agent()
class SimpleRobot(BaseAgent):
    """简化的机器人类"""
    uid = "simple_robot"
    urdf_path = URDF_PATH
    
    keyframes = dict(
        rest=Keyframe(
            qpos=np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            pose=sapien.Pose(p=[0, 0, 0], q=[1, 0, 0, 0]),
        )
    )

# 创建简单环境
class SimpleEnv(BaseEnv):
    """最简单的环境类"""
    SUPPORTED_ROBOTS = {"simple_robot": SimpleRobot}
    SUPPORTED_REWARD_MODES = ["dense"]
    
    def __init__(self, *args, robot_uids="simple_robot", control_mode="pd_joint_delta_pos", **kwargs):
        super().__init__(*args, robot_uids=[robot_uids], control_mode=control_mode, **kwargs)
    
    def _initialize_sensors(self):
        pass
    
    def _load_scene(self, options):
        self.ground = actors.build_ground(self.scene)
    
    def _initialize_actors(self):
        pass
    
    def _get_obs_extra(self):
        return torch.zeros(0, device=self.device)
    
    def evaluate(self):
        return {"success": torch.ones(self.num_envs, dtype=torch.bool, device=self.device)}
    
    def compute_dense_reward(self, obs, action, info):
        return torch.zeros(self.num_envs, device=self.device)

# 注册环境
print("注册环境...")
register(
    "SimpleEnv-v1",
    SimpleEnv,
    max_episode_steps=10,
    default_kwargs={"robot_uids": "simple_robot"}
)
print("环境注册完成!")

# 测试创建环境
print("测试创建环境...")
try:
    env = gym.make("SimpleEnv-v1", num_envs=1)
    print("环境创建成功!")
    
    obs, info = env.reset()
    print("环境重置成功!")
    
    # 执行一些随机动作
    for i in range(3):
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        print(f"步骤 {i+1} 执行成功")
    
    env.close()
except Exception as e:
    import traceback
    print(f"错误: {e}")
    traceback.print_exc()
    
print("测试完成!") 