import os
import numpy as np
import sapien
import torch
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.registration import register_agent
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.structs.actor import Actor
from copy import deepcopy

# 机器人URDF路径
URDF_PATH = '/home/kewei/17robo/ManiSkill/urdf_01/GEN72-EG2.urdf'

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
            # 夹爪和末端链接的摩擦设置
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
    tcp_link_name = "Link7"
    
    # 定义初始姿态的关键帧
    keyframes = dict(
        rest=Keyframe(
            qpos=np.array([
                0, -0.1, 0, -1.5, 0, 1.8, 0.8,  # 机械臂
                0.04, 0.04, 0.04, 0.04  # 夹爪
            ]),
            pose=sapien.Pose(p=[0, 0.2, 0], q=[0, 0, 1, 0]),
        ),
    )

# 测试机器人注册
if __name__ == "__main__":
    print(f"GEN72EG2Robot UID: {GEN72EG2Robot.uid}")
    print(f"URDF路径: {URDF_PATH}")
    
    # 检查URDF文件是否存在
    if os.path.exists(URDF_PATH):
        print(f"URDF文件存在: {URDF_PATH}")
    else:
        print(f"URDF文件不存在: {URDF_PATH}")

    # 检查是否可以导入ManiSkill环境
    try:
        import mani_skill.envs
        from mani_skill.envs.sapien_env import BaseEnv
        print("ManiSkill环境导入成功!")
    except ImportError as e:
        print(f"导入ManiSkill环境失败: {e}")
    
    print("测试脚本运行完成!") 