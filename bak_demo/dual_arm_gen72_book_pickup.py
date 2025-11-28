import gymnasium as gym
import numpy as np
import sapien
import torch
import os
import json
import time
from PIL import Image
import io
import base64
import requests
import cv2
from typing import List, Dict, Any, Tuple, Optional, Union
from mani_skill.agents.registration import register_agent
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import *
from mani_skill.agents.registration import register_agent # <--- 添加的行
from mani_skill.utils.structs.actor import Actor
from copy import deepcopy

import mani_skill.envs
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building import actors # 可能会被 TableSceneBuilder 替代
# 导入 TableSceneBuilder
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from mani_skill.sensors.camera import CameraConfig
from transforms3d.euler import euler2quat, quat2euler
# 导入 ManiSkill 的 make 函数和注册函数
from mani_skill.utils.registration import register, make as make_mani_skill_env
from mani_skill.utils.wrappers.record import RecordEpisode # 用于视频录制
from mani_skill.utils.logging_utils import logger
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import *
from mani_skill.agents.registration import register_agent
from mani_skill.utils.structs.actor import Actor
from copy import deepcopy
from gymnasium import Wrapper
from gymnasium.vector.utils import batch_space
from functools import cached_property

# OpenAI API 配置
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_API_BASE_URL = os.environ.get("OPENAI_API_BASE_URL", "https://api.openai.com/v1")
GPT_MODEL = "gpt-4-vision-preview"  # 使用具有视觉能力的模型
GPT_MAX_TOKENS = 1000

# 机器人URDF路径
URDF_PATH = '/home/kewei/17robo/ManiSkill/urdf_01/GEN72-EG2.urdf'

# 注册GEN72-EG2机器人
@register_agent()
class GEN72EG2Robot(BaseAgent):
    """GEN72-EG2 机器人类，集成了7自由度机械臂和夹爪"""
    uid = "gen72_eg2_robot"
    urdf_path = URDF_PATH
    
    # 控制器参数
    arm_stiffness = 1000.0
    arm_damping = 100.0
    arm_force_limit = 100.0
    gripper_stiffness = 800.0
    gripper_damping = 80.0
    gripper_force_limit = 50.0
    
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
    
    # 末端效应器链接名称 (BaseAgent 会查找这个)
    ee_link_name = "Link7"
    
    # 定义初始姿态的关键帧
    keyframes = dict(
        rest=Keyframe(
            qpos=np.array([
                0, -0.1, 0, -1.5, 0, 1.8, 0.8,  # 机械臂
                0.04, 0.04, 0.04, 0.04  # 夹爪
            ]),
            pose=sapien.Pose(p=[0, 0.2, 0], q=[0, 0, 1, 0]),
        ),
        push_ready=Keyframe(
            qpos=np.array([
                0, 0.3, 0, -0.9, 0, 1.2, 0.0,  # 更适合推箱子的姿势，手臂更伸直
                0.04, 0.04, 0.04, 0.04  # 夹爪打开
            ]),
            pose=sapien.Pose(p=[0, 0.2, 0], q=[0, 0, 1, 0]),
        ),
        grasp_ready=Keyframe(
            qpos=np.array([
                0, 0.3, 0, -0.8, 0, 1.1, 0.0,  # 更适合抓取的姿势，手臂更伸直向前
                0.04, 0.04, 0.04, 0.04  # 夹爪打开
            ]),
            pose=sapien.Pose(p=[0, 0.2, 0], q=[0, 0, 1, 0]),
        ),
        grasp_close=Keyframe(
            qpos=np.array([
                0, 0.3, 0, -0.8, 0, 1.1, 0.0,  # 与grasp_ready相同的机械臂位置
                0.0, 0.0, 0.0, 0.0  # 夹爪关闭
            ]),
            pose=sapien.Pose(p=[0, 0.2, 0], q=[0, 0, 1, 0]),
        )
    )
    
    def __init__(
        self,
        scene,
        control_freq,
        control_mode=None,
        agent_idx=None,
        initial_pose=None,
        build_separate=False,
        name_prefix=None  # 新增参数，用于设置机器人名称前缀
    ):
        self._name_prefix = name_prefix
        super().__init__(
            scene, 
            control_freq, 
            control_mode=control_mode, 
            agent_idx=agent_idx, 
            initial_pose=initial_pose, 
            build_separate=build_separate
        )

    # 覆盖 _load_articulation 方法，确保每个机器人都有唯一的名称
    def _load_articulation(self, initial_pose: Optional[Union[sapien.Pose, Pose]] = None):
        """覆盖 BaseAgent._load_articulation 方法，提供唯一名称"""
        print(f"--- DEBUG: GEN72EG2Robot._load_articulation 被调用 name_prefix={self._name_prefix} ---")
        
        # 定义内部函数
        def build_articulation(scene_idxs: Optional[List[int]] = None):
            # 从 URDF 文件创建 articulation
            if self.urdf_path is not None:
                loader = self.scene.create_urdf_loader()
                loader.fix_root_link = self.fix_root_link
                loader.load_multiple_collisions = self.load_multiple_collisions
                if self.urdf_config is not None:
                    print(f"--- DEBUG: 应用 URDF 配置 ---")
                    # 检查是否有材质配置
                    if isinstance(self.urdf_config, dict) and '_materials' in self.urdf_config:
                        print(f"--- DEBUG: 有材质配置，使用URDFLoader的set_link_material方法 ---")
                        materials = self.urdf_config.get('_materials', {})
                        # 处理默认材质
                        gripper_material = materials.get('gripper', {})
                        if gripper_material:
                            # 设置默认材质
                            static_f = gripper_material.get('static_friction', 1.0)
                            dynamic_f = gripper_material.get('dynamic_friction', 1.0)
                            restitution = gripper_material.get('restitution', 0.0)
                            loader.set_material(static_f, dynamic_f, restitution)
                            print(f"--- DEBUG: 设置默认材质: static={static_f}, dynamic={dynamic_f}, restitution={restitution} ---")
                    
                    # 处理链接特定配置
                    if isinstance(self.urdf_config, dict) and 'link' in self.urdf_config:
                        print(f"--- DEBUG: 应用链接特定配置 ---")
                        for link_name, link_config in self.urdf_config['link'].items():
                            print(f"--- DEBUG: 配置链接 {link_name} ---")
                            # 设置链接特定材质
                            material_name = link_config.get('material')
                            if material_name and material_name in self.urdf_config.get('_materials', {}):
                                mat = self.urdf_config['_materials'][material_name]
                                loader.set_link_material(
                                    link_name, 
                                    mat.get('static_friction', 1.0),
                                    mat.get('dynamic_friction', 1.0),
                                    mat.get('restitution', 0.0)
                                )
                                print(f"--- DEBUG: 设置链接 {link_name} 的材质为 {material_name} ---")
                            
                            # 设置其他链接属性
                            if 'patch_radius' in link_config:
                                loader.set_link_patch_radius(link_name, link_config['patch_radius'])
                            if 'min_patch_radius' in link_config:
                                loader.set_link_min_patch_radius(link_name, link_config['min_patch_radius'])
                            if 'density' in link_config:
                                loader.set_link_density(link_name, link_config['density'])
                
                if self.disable_self_collisions:
                    loader.disable_self_collisions()
            else:
                raise ValueError("至少需要提供 urdf_path")

            # 直接使用 self.urdf_path 作为 asset_path
            asset_path = self.urdf_path
            if not os.path.exists(asset_path):
                print(f"警告: URDF 文件路径 {asset_path} 不存在，可能需要设置完整路径")
                # 尝试在一些可能的位置查找
                possible_paths = [
                    self.urdf_path,
                    os.path.join('/home/kewei/17robo/ManiSkill', self.urdf_path),
                    os.path.join('/home/kewei/17robo', self.urdf_path),
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        asset_path = path
                        print(f"找到 URDF 文件: {asset_path}")
                        break

            # 解析 URDF 获取 articulation_builders
            print(f"--- DEBUG: 开始解析 URDF: {asset_path} ---")
            parse_result = loader.parse(asset_path)
            
            # 处理 parse_result
            if isinstance(parse_result, dict) and "articulation_builders" in parse_result:
                # ManiSkill 的 URDFLoader 返回字典 {"articulation_builders": [...]}
                builder = parse_result["articulation_builders"][0]
                print(f"--- DEBUG: 从 parse_result 字典获取 articulation builder 成功 ---")
            else:
                # SAPIEN 的 URDFLoader 返回元组 (articulation_builders, actor_builders, cameras)
                try:
                    articulation_builders, _, _ = parse_result
                    builder = articulation_builders[0]
                    print(f"--- DEBUG: 从 parse_result 元组获取 articulation builder 成功 ---")
                except (ValueError, TypeError, IndexError) as e:
                    raise ValueError(f"无法从 parse_result 获取 articulation builder: {e}, {type(parse_result)}")
            
            # 设置唯一名称 - 这是关键步骤
            if self._name_prefix:
                # 使用前缀修改关节体的名称
                builder_name = f"{self._name_prefix}"
                print(f"--- DEBUG: 为 builder 设置名称: {builder_name} ---")
                
                # 设置名称 - 使用 ArticulationBuilder.set_name 方法
                builder.set_name(builder_name)
                print(f"--- DEBUG: Builder name 已设置为: {builder_name} ---")
            
            # 设置初始姿态
            builder.initial_pose = initial_pose
            
            # 设置场景索引，确保不同机器人拥有唯一标识
            if scene_idxs is not None:
                print(f"--- DEBUG: 设置场景索引: {scene_idxs} ---")
                builder.set_scene_idxs(scene_idxs)
            
            # 构建关节体
            robot = builder.build()
            assert robot is not None, f"无法从 {asset_path} 加载 URDF/MJCF"
            return robot

        # 为每个场景创建单独的 articulation
        if self.build_separate:
            print(f"--- DEBUG: 为独立场景构建关节体 ---")
            arts = []
            env_indices = list(range(self.scene.num_envs))
            for scene_idx in env_indices:
                # 为每个场景索引构建单独的 articulation
                robot = build_articulation([scene_idx])
                if robot is not None:
                    self.scene.remove_from_state_dict_registry(robot)
                    arts.append(robot)
                else:
                    print(f"--- ERROR: 为场景 {scene_idx} 构建关节体失败 ---")

            if arts:
                # 使用 _name_prefix 作为 Articulation.merge 的名称
                merge_name = self._name_prefix if self._name_prefix else f"{self.uid}-agent-{self._agent_idx}"
                print(f"--- DEBUG: 合并关节体，使用名称: {merge_name} ---")
                self.robot = Articulation.merge(
                    arts, name=merge_name, merge_links=True
                )
                self.scene.add_to_state_dict_registry(self.robot)
            else:
                raise RuntimeError("没有成功构建的关节体可合并")
        else:
            # 获取所有环境索引
            env_indices = list(range(self.scene.num_envs))
            print(f"--- DEBUG: 在共享场景中构建关节体，环境索引: {env_indices} ---")
            self.robot = build_articulation(env_indices)
        
        # 缓存机器人链接名称
        self.robot_link_names = [link.name for link in self.robot.get_links()]
        print(f"--- DEBUG: 构建完成，机器人链接: {self.robot_link_names[:5]}... (共 {len(self.robot_link_names)} 个链接) ---")
        
        # 创建 tcp (末端执行器工具中心点)
        self._setup_tcp()
    
    def _setup_tcp(self):
        """设置末端执行器工具中心点（TCP）"""
        try:
            # 首先查找末端执行器链接
            ee_link = None
            for link in self.robot.get_links():
                if link.name.endswith(self.ee_link_name):
                    ee_link = link
                    break
            
            if ee_link is None:
                print(f"--- 警告: 找不到末端执行器链接: {self.ee_link_name}，创建虚拟 tcp ---")
                self.tcp = self.robot.get_links()[0]  # 使用第一个链接作为后备
            else:
                print(f"--- DEBUG: 找到末端执行器链接: {ee_link.name}，创建 tcp ---")
                self.tcp = ee_link
        except Exception as e:
            print(f"--- 错误: 设置 tcp 时出错: {e} ---")
            # 创建一个默认的 tcp
            self.tcp = self.robot.get_links()[0]
    
    @property
    def _controller_configs(self):
        """配置机器人控制器"""
        # 关节位置控制
        arm_pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=None,
            upper=None,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            normalize_action=False,
        )
        
        # 关节位置增量控制
        arm_pd_joint_delta_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=-0.1,
            upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            use_delta=True,
        )
        
        # 末端执行器位置增量控制
        arm_pd_ee_delta_pos = PDEEPosControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.05,
            pos_upper=0.05,
            stiffness=self.arm_stiffness*2,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit*3,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        
        # 末端执行器姿态增量控制
        arm_pd_ee_delta_pose = PDEEPoseControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.05,
            pos_upper=0.05,
            rot_lower=-0.1,
            rot_upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        
        # 夹爪位置控制
        gripper_pd_joint_pos = PDJointPosMimicControllerConfig(
            self.gripper_joint_names,
            lower=0.0,
            upper=0.04,
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
        )
        
        # 返回所有控制器配置
        controller_configs = dict(
            pd_joint_delta_pos=dict(
                arm=arm_pd_joint_delta_pos,
                gripper=gripper_pd_joint_pos,
            ),
            pd_joint_pos=dict(
                arm=arm_pd_joint_pos,
                gripper=gripper_pd_joint_pos,
            ),
            pd_ee_delta_pos=dict(
                arm=arm_pd_ee_delta_pos,
                gripper=gripper_pd_joint_pos,
            ),
            pd_ee_delta_pose=dict(
                arm=arm_pd_ee_delta_pose,
                gripper=gripper_pd_joint_pos,
            ),
        )
        
        return deepcopy(controller_configs)
    
    def is_grasping(self, obj: Actor, min_force=0.5, max_angle=85):
        """检查夹爪是否抓取住了物体"""
        q = self.robot.get_qpos()
        gripper_idx = [self.robot.get_active_joints().index(j) for j in self.robot.get_active_joints() 
                      if j.name in self.gripper_joint_names[:1]]
        
        if len(gripper_idx) == 0:
            return torch.zeros(self.count, dtype=torch.bool, device=self.device)
        
        gripper_pos = q[:, gripper_idx[0]]
        return gripper_pos < 0.02

# ---------------------------------------------------------------------------- #
# 环境设置
# ---------------------------------------------------------------------------- #
class DualArmBookPickupEnv(BaseEnv):
    # 设置支持的机器人为字典
    SUPPORTED_ROBOTS = {"gen72_eg2_robot": GEN72EG2Robot}
    SUPPORTED_REWARD_MODES = ["dense", "sparse"]

    # 修复 __init__ 方法，解决 list 不可哈希和 agents 初始化时序问题
    def __init__(self, *args, robot_uids=["gen72_eg2_robot", "gen72_eg2_robot"], robot_init_qpos_noise=0.02, reward_mode="dense", control_mode="pd_ee_delta_pose", **kwargs):
        """
        DualArmBookPickupEnv 初始化
        
        重写 __init__ 方法，解决 BaseEnv 对 robot_uids 类型检查的问题
        """
        print("--- DEBUG: DualArmBookPickupEnv __init__ 被调用 ---")
        print(f"--- DEBUG: 接收到的 robot_uids: {robot_uids} ---")
        self.robot_init_qpos_noise = robot_init_qpos_noise

        # 保存原始的 robot_uids 列表
        self._original_robot_uids = list(robot_uids) # 确保是列表副本
        
        # 使用临时单一 UID 初始化父类，以满足 BaseEnv.__init__ 期间的检查
        temp_uid = "gen72_eg2_robot"  # 使用固定的单一机器人UID
        if temp_uid is None:
             raise ValueError("robot_uids不能为空")
        print(f"--- DEBUG: 使用临时 UID 初始化父类: {temp_uid} ---")

        # 调用父类初始化，使用单一机器人UID
        # 这将触发内部的 reset -> _reconfigure -> _load_agent 流程
        super().__init__(
            *args, 
            robot_uids=temp_uid,  # 使用固定的单一机器人UID
            reward_mode=reward_mode, 
            control_mode=control_mode, 
            **kwargs
        )
        print(f"--- DEBUG: 父类 __init__() 完成 ---")
        
        # 计算每控制步的仿真步数 (确保在父类初始化后进行)
        if hasattr(self, 'control_freq') and self.control_freq > 0 and hasattr(self, 'sim_freq') and self.sim_freq > 0:
             if self.sim_freq % self.control_freq != 0:
                 print(f"警告: sim_freq ({self.sim_freq}) 不是 control_freq ({self.control_freq}) 的整数倍")
             self._sim_steps_per_control = self.sim_freq // self.control_freq
        else:
            # 默认值，如果频率未设置或在父类初始化时尚未设置
            self._sim_steps_per_control = 1
            print(f"警告: control_freq 或 sim_freq 未正确设置，_sim_steps_per_control 设为默认值 1")
            
        print(f"--- DEBUG: _sim_steps_per_control 设置为: {self._sim_steps_per_control} ---")
        
        # 确保 _load_agent 被调用且 agents 已创建
        if not hasattr(self, 'agents') or len(self.agents) != 2:
            print("警告: _load_agent 未能成功创建双臂，请检查 _load_agent 实现")
            # 可以选择在这里强制调用一次，但这可能意味着初始化流程有问题
            # self._load_agent({}) 
            
        print("--- DEBUG: DualArmBookPickupEnv __init__ 完成 ---")

    @property
    def _action_space(self) -> gym.spaces.Box:
        """Defines the combined action space for both arms."""
        # Each robot has 7 DOF (6 pose + 1 gripper)
        # Assume identical action spaces concatenated
        low = np.full(14, -1.0, dtype=np.float32)
        high = np.full(14, 1.0, dtype=np.float32)
        # The shape should be (14,) for a single environment's action space
        return gym.spaces.Box(low, high, shape=(14,), dtype=np.float32)

    @property
    def single_action_space(self) -> gym.spaces.Box:
        """Returns the action space for a single environment instance."""
        return self._action_space

    @property
    def action_space(self) -> gym.spaces.Box:
        """Returns the batched action space for parallel environments."""
        # BaseEnv usually handles batching, but we ensure the correct single space is provided.
        # It will create Box(..., shape=(num_envs, 14), ...)
        return batch_space(self.single_action_space, n=self.num_envs)

    # 覆盖 _load_agent 以确保双臂正确加载
    def _load_agent(self, options: dict):
        """覆盖 _load_agent 以确保双臂正确加载"""
        print(f"--- DEBUG: DualArmBookPickupEnv._load_agent 被调用 ---")
        
        # 使用保存的原始列表，创建两个机器人
        if hasattr(self, '_original_robot_uids') and len(self._original_robot_uids) == 2:
            expected_robot_uids = self._original_robot_uids
        else:
            # 如果没有 _original_robot_uids，使用默认值
            expected_robot_uids = ["gen72_eg2_robot", "gen72_eg2_robot"]
            
        print(f"--- DEBUG: 创建机器人，使用类型: {expected_robot_uids} ---")
        
        # 清空现有的机器人列表
        self.agents = []
        
        # 对每个机器人UID，创建一个实例
        for i, robot_uid in enumerate(expected_robot_uids):
            print(f"--- DEBUG: 创建机器人 {i}: {robot_uid} ---")
            
            # 确保机器人类型在支持列表中
            if robot_uid not in self.SUPPORTED_ROBOTS:
                raise ValueError(f"不支持的机器人类型: {robot_uid}")
                
            robot_cls = self.SUPPORTED_ROBOTS[robot_uid]
            
            # 确保场景已初始化
            if not hasattr(self, 'scene') or self.scene is None:
                 raise RuntimeError("在场景初始化前调用了_load_agent")
            
            # 使用唯一名称创建机器人实例
            unique_name = f"{robot_uid}_arm_{i}"
            print(f"--- DEBUG: 使用名称 {unique_name} 创建机器人 ---")
            
            # 创建机器人实例
            agent = robot_cls(
                self.scene, 
                self._control_freq, 
                self._control_mode,
                agent_idx=str(i),  # 确保索引唯一
                name_prefix=unique_name,  # 使用唯一名称
            )
            
            # 添加到机器人列表
            self.agents.append(agent)
        
        print(f"--- DEBUG: 已创建 {len(self.agents)} 个机器人 ---")
        
        # 设置主机器人（BaseEnv需要这个）
        if self.agents:
            self.agent = self.agents[0]
            
        return True

    def _initialize_sensors(self):
        # 添加固定的场景相机
        scene_cam_pose = sapien_utils.look_at(eye=[0.8, 0, 0.8], target=[0, 0, 0.2])
        self.cameras = [
            CameraConfig(
                "scene_camera",
                pose=scene_cam_pose,
                width=640,
                height=480,
                fov=np.pi / 4,
                near=0.01,
                far=10,
            )
        ]
        # 为每个机器人添加腕部相机
        # 假设 agent[0] 是 pusher, agent[1] 是 catcher
        for i, agent_name in enumerate(["pusher", "catcher"]):
            self.cameras.append(
                CameraConfig(
                    f"{agent_name}_wrist_camera",
                    # 附加到末端执行器链接
                    parent=f"agent{i}/{self.agents[i].robot.ee_link_name}", 
                    # 相机相对于链接的位置和方向 (向前看，略微向下)
                    pose=sapien.Pose(p=[0.08, 0, 0], q=euler2quat(0, np.pi/12, 0)), 
                    width=128,
                    height=128,
                    fov=np.pi / 2,
                    near=0.01,
                    far=10,
                )
            )
            
        self.camera_configs = {cfg.uid: cfg for cfg in self.cameras}
        self.sensor_configs.update(self.camera_configs)

    def _load_scene(self, options: dict):
        print("--- DEBUG: 加载场景 ---")
        # 使用 TableSceneBuilder 创建地面和桌子
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()
        print("--- DEBUG: 表格场景已创建 ---")

        try:
            # 创建书本模型
            print("--- DEBUG: 开始创建书本 ---")
            builder = self.scene.create_actor_builder()
            book_half_size = [0.12, 0.08, 0.015]
            builder.add_box_collision(half_size=book_half_size)

            # 添加基础视觉模型，稍后设置颜色
            builder.add_box_visual(half_size=book_half_size)
            print("--- DEBUG: 书本视觉模型已添加 ---")

            self.book = builder.build(name="book")
            print("--- DEBUG: 书本已创建 ---")

            # 在创建后设置颜色 - 暂时注释掉，因为之前的尝试失败了
            # try:
            #     render_mat = ??? # 需要找到正确的创建方法
            #     render_mat.base_color = [0.6, 0.1, 0.1, 1.0] # 设置颜色 (RGBA)
            #     render_shapes = self.book.get_render_shapes() # 获取渲染形状
            #     if render_shapes:
            #         print(f"--- DEBUG: 找到 {len(render_shapes)} 个渲染形状 ---")
            #         for shape in render_shapes:
            #             shape.set_material(render_mat) # 应用材质
            #         print("--- DEBUG: 书本颜色已设置 ---")
            #     else:
            #          print("--- DEBUG: 未找到书本的渲染形状 ---")
            # except Exception as e:
            #     print(f"--- ERROR: 设置书本颜色时出错: {e} ---")
            print("--- DEBUG: 跳过设置书本颜色步骤 --- ")

            self.book_half_size = torch.tensor(book_half_size, device=self.device)
            print("--- DEBUG: 场景加载完成 ---")
        except Exception as e:
            print(f"--- ERROR: 创建书本时出错: {e} ---")
            import traceback
            traceback.print_exc()

    def _initialize_actors(self):
        # 将书本放在桌子中央靠前的位置
        book_pose = Pose.create_from_pq(p=[0.15, 0, self.book_half_size[2]])
        self.book.set_pose(book_pose)

    def _initialize_agents(self):
        # 初始化 TableSceneBuilder (它会设置默认机器人位置)
        self.table_scene.initialize(self.env_idx)
        # 对称放置两个 GEN72-EG2 机器人 (覆盖 TableSceneBuilder 的默认位置)
        
        # Pusher (左侧)
        qpos1 = self.agents[0].keyframes["push_ready"].qpos.copy()
        qpos1 += self._episode_rng.normal(0, self.robot_init_qpos_noise, len(qpos1))
        self.agents[0].robot.set_qpos(qpos1)
        # 注意：这里的坐标需要相对于 TableSceneBuilder 的桌子位置调整
        # TableSceneBuilder 的桌子中心通常在 [0, 0, table_height]
        # 我们将机器人放在桌子两侧
        self.agents[0].robot.set_pose(Pose.create_from_pq(p=[-0.5, 0.4, 0.0], q=euler2quat(0,0,0))) # 指向+x
        
        # Catcher (右侧)
        qpos2 = self.agents[1].keyframes["grasp_ready"].qpos.copy()
        qpos2 += self._episode_rng.normal(0, self.robot_init_qpos_noise, len(qpos2))
        self.agents[1].robot.set_qpos(qpos2)
        self.agents[1].robot.set_pose(Pose.create_from_pq(p=[-0.5, -0.4, 0.0], q=euler2quat(0,0,np.pi))) # 指向+x (旋转180度)

    def _get_obs_extra(self, info: Optional[Dict] = None) -> torch.Tensor:
        # 保持不变，但需要确保 agent.tcp 可用
        obs_list = [self.book.pose.p, self.book.pose.q]
        # 检查 tcp 是否可用
        if hasattr(self.agents[0], 'tcp') and self.agents[0].tcp is not None: 
            obs_list.append(self.agents[0].tcp.pose.p)
            obs_list.append(self.agents[0].tcp.pose.q)
        else:
            # 如果不可用，添加零向量占位
            obs_list.append(torch.zeros((self.num_envs, 3), device=self.device))
            obs_list.append(torch.zeros((self.num_envs, 4), device=self.device))
            
        if hasattr(self.agents[1], 'tcp') and self.agents[1].tcp is not None: 
            obs_list.append(self.agents[1].tcp.pose.p)
            obs_list.append(self.agents[1].tcp.pose.q)
        else:
            obs_list.append(torch.zeros((self.num_envs, 3), device=self.device))
            obs_list.append(torch.zeros((self.num_envs, 4), device=self.device))
            
        # 确保所有张量都有正确的批次维度 [num_envs, dim]
        return torch.cat(obs_list, dim=-1)

    def evaluate(self):
        """评估任务是否成功 (例如，手臂2抓住了书并且抬起)"""
        try:
            book_pos = self.book.pose.p
            print(f"DEBUG: book_pos shape: {book_pos.shape}, value: {book_pos}")
            
            # 确保agent和tcp可用
            if not hasattr(self, 'agents') or len(self.agents) < 2:
                print("警告: agents数组不完整，无法评估")
                return {"success": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)}
            
            catcher_agent = self.agents[1]
            if not hasattr(catcher_agent, 'tcp') or catcher_agent.tcp is None:
                print("警告: catcher_agent.tcp不可用，无法评估")
                return {"success": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)}
                
            catcher_tcp_pos = catcher_agent.tcp.pose.p  # Catcher TCP
            print(f"DEBUG: catcher_tcp_pos shape: {catcher_tcp_pos.shape}, value: {catcher_tcp_pos}")
            
            # 检查是否抓住了书
            is_grasped = False
            if hasattr(catcher_agent, 'is_grasping'):
                try:
                    is_grasped = catcher_agent.is_grasping(self.book)
                    print(f"DEBUG: is_grasping 返回: {is_grasped}")
                except Exception as e:
                    print(f"警告: 调用is_grasping出错: {e}")
                    is_grasped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            else:
                print("警告: catcher_agent 没有 is_grasping 方法")
                is_grasped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            
            # 书本是否被抬起 - 小心处理张量索引
            # ManiSkill tensor 形状可能是 [num_envs, 3] 或者 [1, 3]
            if book_pos.dim() == 2:
                is_lifted = book_pos[:, 2] > 0.1  # 处理 [num_envs, 3] 形状
                print(f"DEBUG: book_pos[:, 2] = {book_pos[:, 2]}, is_lifted = {is_lifted}")
            else:
                # 如果是标量张量或其他形状，进行保护处理
                print(f"警告: book_pos 形状不是预期的 [num_envs, 3]: {book_pos.shape}")
                is_lifted = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

            # 简单的成功条件：书被抓住并抬起
            success = is_grasped & is_lifted
            return {"success": success}
        except Exception as e:
            print(f"评估时出错: {e}")
            import traceback
            traceback.print_exc()
            return {"success": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)}

    def compute_dense_reward(self, obs, action, info):
        # 可以设计密集的奖励函数引导学习，但这里我们用外部控制
        return torch.zeros(self.num_envs, device=self.device)

    def compute_sparse_reward(self, obs, action, info):
        # 稀疏奖励：任务成功时给予奖励
        success = info["success"]
        reward = success.float()
        return reward

    def _register_controllers(self):
        # 为两个 GEN72-EG2 机器人注册控制器
        # 使用末端姿态增量控制器
        controllers = {}
        for i in range(2):
            controllers[f"agent{i}"] = PDEEPoseController(
                self.agents[i].robot.active_joints,
                pos_lower=-0.05, pos_upper=0.05,
                rot_lower=-0.1, rot_upper=0.1,
                stiffness=1000, damping=100, force_limit=100,
                ee_link=self.agents[i].robot.ee_link_name,
                urdf_path=self.agents[i].robot.urdf_path,
            )
        return controllers

    def _get_default_scene_config(self):
        scene_config = super()._get_default_scene_config()
        # 增加物理步长，让仿真更稳定
        scene_config.solver_iterations = 20
        scene_config.solver_velocity_iterations = 8
        return scene_config 

    def step(self, action: torch.Tensor):
        """覆盖 BaseEnv.step 方法以处理双臂动作"""
        print(f"--- DEBUG [DualArmBookPickupEnv.step]: Received action shape: {action.shape} ---")
        
        # 确保动作维度正确
        if action.shape[-1] != 14:
            raise ValueError(f"动作维度应为 14，但接收到: {action.shape}")
            
        # 将组合动作拆分给两个机器人
        action_pusher = action[..., :7]  # 前7维给 pusher
        action_catcher = action[..., 7:] # 后7维给 catcher
        
        # 为每个机器人设置动作
        print(f"--- DEBUG [DualArmBookPickupEnv.step]: Setting pusher action with shape: {action_pusher.shape} ---")
        self.agents[0].set_action(action_pusher)
        print(f"--- DEBUG [DualArmBookPickupEnv.step]: Setting catcher action with shape: {action_catcher.shape} ---")
        self.agents[1].set_action(action_catcher)
        
        # 执行仿真步骤
        self._before_control_step()
        for _ in range(self._sim_steps_per_control):
            self._before_simulation_step()
            self.agents[0].before_simulation_step()
            self.agents[1].before_simulation_step()
            self.scene.step()
            self._after_simulation_step()
            
        self._after_control_step()
        
        # 获取结果
        info = self.get_info()
        obs = self.get_obs(info)
        reward = self.get_reward(obs=obs, action=action, info=info)
        terminated = self.get_terminated(obs=obs, info=info)
        truncated = self.get_truncated(obs=obs, info=info)
        
        return obs, reward, terminated, truncated, info

    def get_terminated(self, obs: Any, info: Dict) -> torch.Tensor:
        """检查回合是否因任务成功而终止"""
        # 暂时返回 False，可以根据需要实现具体逻辑
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    
    def get_truncated(self, obs: Any, info: Dict) -> torch.Tensor:
        """检查回合是否因超时或其他原因而截断"""
        # 暂时返回 False，可以根据需要实现具体逻辑
        # BaseEnv 中有基于 elapsed_steps 的实现，但我们覆盖了 step，所以需要在这里处理
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

# ---------------------------------------------------------------------------- #
# OpenAI API 集成视觉处理和动作规划
# ---------------------------------------------------------------------------- #
def encode_image_to_base64(image_array):
    """将NumPy数组格式的图像编码为base64字符串"""
    success, buffer = cv2.imencode(".jpg", image_array)
    if not success:
        raise ValueError("无法将图像编码为JPEG格式")
    
    encoded_image = base64.b64encode(buffer).decode("utf-8")
    return encoded_image

def get_book_pose_from_vision(env: DualArmBookPickupEnv):
    """使用OpenAI Vision API分析场景，检测书本位置"""
    # 获取当前相机图像
    obs = env.get_obs()
    
    # 获取顶部和侧面相机的RGB图像
    top_camera_rgb = obs["sensor_data"]["top_camera"]["rgb"]
    side_camera_rgb = obs["sensor_data"]["side_camera"]["rgb"]
    
    # 获取顶部相机的深度图
    top_camera_depth = obs["sensor_data"]["top_camera"]["depth"]
    
    # 准备发送到OpenAI API的图像
    # 将图像从float32 [0,1]转换为uint8 [0,255]
    top_rgb_uint8 = (top_camera_rgb * 255).astype(np.uint8)
    
    # 编码为base64
    top_image_base64 = encode_image_to_base64(top_rgb_uint8)
    
    # 构建向OpenAI发送的请求
    prompt = """
    请分析这张图片中的场景。这是一个机器人仿真环境，有一个桌子和一本红色的书。
    
    1. 请精确地识别出红色书本的位置。它可能是一个长方体。
    2. 标记出书本在图像中的大致坐标(x,y)。
    3. 根据视觉估计，书本距离桌子边缘还有多远？
    
    请用一个JSON结构返回你的分析，格式如下：
    {
        "book_detected": true/false,
        "book_position": {"x": float, "y": float},
        "distance_to_edge": float,  // 估计的书本到桌子边缘的距离（米）
    }
    
    只返回这个JSON结构，不要有其他任何说明文字。
    """
    
    try:
        # 调用OpenAI API
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OPENAI_API_KEY}"
        }
        
        payload = {
            "model": GPT_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{top_image_base64}"}}
                    ]
                }
            ],
            "max_tokens": GPT_MAX_TOKENS
        }
        
        response = requests.post(
            f"{OPENAI_API_BASE_URL}/chat/completions",
            headers=headers,
            json=payload
        )
        
        response_data = response.json()
        print("Vision API Response:", response_data)
        
        # 解析返回的JSON
        try:
            result_content = response_data["choices"][0]["message"]["content"]
            # 从返回的文本中提取JSON部分
            result_json = json.loads(result_content)
            
            # 如果识别到书本，结合深度信息计算3D位置
            if result_json.get("book_detected", False):
                # 使用估计的2D位置获取对应的深度值
                image_height, image_width = top_camera_rgb.shape[:2]
                # 将归一化坐标转换为像素坐标
                pixel_x = int(result_json["book_position"]["x"] * image_width)
                pixel_y = int(result_json["book_position"]["y"] * image_height)
                
                # 确保坐标在有效范围内
                pixel_x = max(0, min(pixel_x, image_width - 1))
                pixel_y = max(0, min(pixel_y, image_height - 1))
                
                # 获取深度值
                depth_value = top_camera_depth[pixel_y, pixel_x]
                
                # 结合深度信息，可以更新实际书本的3D位置
                # 但由于我们用的是仿真，这里直接返回仿真中的真实位置
                print(f"Vision API 检测到书本位置: {result_json}")
                print(f"对应的深度值: {depth_value}")
            
        except (json.JSONDecodeError, KeyError) as e:
            print(f"解析Vision API返回的JSON时出错: {e}")
        
    except Exception as e:
        print(f"调用Vision API时出错: {e}")
    
    # 返回仿真中的真实书本姿态
    # 在实际应用中，这里应该返回视觉API检测到的位置
    return env.book.pose

def plan_actions_with_llm(current_state, goal="pick up the book"):
    """使用OpenAI API进行动作规划"""
    # 提取当前状态信息
    book_pos = current_state['book_pose'].p.cpu().numpy().squeeze()
    pusher_tcp_pos = current_state['pusher_tcp_pose'].p.cpu().numpy().squeeze()
    catcher_tcp_pos = current_state['catcher_tcp_pose'].p.cpu().numpy().squeeze()
    is_catcher_grasping = current_state['is_catcher_grasping']
    current_phase = current_state.get('current_phase', None)
    
    # 构建状态描述
    state_description = f"""
    当前状态:
    - 书本位置: x={book_pos[0]:.3f}, y={book_pos[1]:.3f}, z={book_pos[2]:.3f}
    - 推动机械臂TCP位置: x={pusher_tcp_pos[0]:.3f}, y={pusher_tcp_pos[1]:.3f}, z={pusher_tcp_pos[2]:.3f}
    - 抓取机械臂TCP位置: x={catcher_tcp_pos[0]:.3f}, y={catcher_tcp_pos[1]:.3f}, z={catcher_tcp_pos[2]:.3f}
    - 是否已抓住书本: {"是" if is_catcher_grasping else "否"}
    - 当前执行阶段: {current_phase if current_phase else "初始状态"}
    
    任务目标: {goal}
    
    桌子边缘x坐标大约在: 0.3
    
    请确定下一个动作阶段。可选的阶段有:
    1. move_pusher_to_book - 将推动机械臂移动到书本后方
    2. push - 向前推动书本
    3. wait_for_catch - 书本已接近边缘，推动机械臂等待，抓取机械臂准备接
    4. grasp - 抓取机械臂闭合夹爪抓住书本
    5. lift - 抓取机械臂向上抬起书本
    6. lifted - 任务完成
    
    只返回一个阶段名称，不要有任何其他解释。例如: "push"
    """
    
    try:
        # 调用OpenAI API
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OPENAI_API_KEY}"
        }
        
        payload = {
            "model": "gpt-4",  # 使用文本模型即可
            "messages": [
                {"role": "user", "content": state_description}
            ],
            "max_tokens": 50,  # 只需要简短回答
            "temperature": 0.3  # 降低随机性
        }
        
        response = requests.post(
            f"{OPENAI_API_BASE_URL}/chat/completions",
            headers=headers,
            json=payload
        )
        
        response_data = response.json()
        print("LLM Planning Response:", response_data)
        
        # 解析返回的动作阶段
        try:
            phase = response_data["choices"][0]["message"]["content"].strip().lower()
            # 确保返回的是有效的阶段名称
            valid_phases = ["move_pusher_to_book", "push", "wait_for_catch", "grasp", "lift", "lifted"]
            
            if phase in valid_phases:
                return phase
            else:
                print(f"LLM返回了无效的阶段名称: {phase}，使用备用逻辑")
                
        except (KeyError, IndexError) as e:
            print(f"解析LLM返回结果时出错: {e}")
        
    except Exception as e:
        print(f"调用LLM API时出错: {e}")
    
    # 备用逻辑，如果API调用失败
    table_edge_x = 0.3  # 桌子边缘x坐标
    
    if book_pos[2] > 0.1 and is_catcher_grasping:
        return "lifted"
    elif is_catcher_grasping:
        return "lift"
    elif book_pos[0] > table_edge_x - 0.05 and abs(book_pos[1] - catcher_tcp_pos[1]) < 0.05 and book_pos[2] < catcher_tcp_pos[2] + 0.05:
        return "grasp"
    elif book_pos[0] > table_edge_x - 0.08:
        return "wait_for_catch"
    elif abs(pusher_tcp_pos[0] - book_pos[0]) < 0.05 and pusher_tcp_pos[2] < book_pos[2] + 0.05:
        return "push"
    else:
        return "move_pusher_to_book"


def compute_target_pose_for_action(action_phase, current_state):
    """根据动作阶段计算目标姿态和动作"""
    pusher_agent = current_state['pusher_agent']
    catcher_agent = current_state['catcher_agent']
    book_pose = current_state['book_pose']

    pusher_tcp_pose = pusher_agent.tcp.pose
    catcher_tcp_pose = catcher_agent.tcp.pose

    target_pose_pusher = pusher_tcp_pose  # 默认为当前姿态
    target_pose_catcher = catcher_tcp_pose
    gripper_action_pusher = 0  # 0 = no change, 1 = close, -1 = open
    gripper_action_catcher = 0

    # 目标Z高度
    hover_height = 0.1  # 悬停高度
    push_height = book_pose.p[0, 2] + 0.01  # 推动时高度
    catch_height = 0.01  # 接书高度

    table_edge_x = 0.3  # 桌子边缘x坐标
    catch_y = catcher_tcp_pose.p[0, 1]  # catcher Y坐标

    if action_phase == "move_pusher_to_book":
        # 移动到书本后方准备推
        target_p = book_pose.p + torch.tensor([[-0.1, 0, hover_height - book_pose.p[0,2]]], device=book_pose.device)
        target_q = euler2quat(0, np.pi * 0.6, 0)  # 指向下方
        target_pose_pusher = Pose.create_from_pq(p=target_p, q=target_q)
        gripper_action_pusher = -1  # 打开夹爪

    elif action_phase == "push":
        # 向前推动书本
        target_p = pusher_tcp_pose.p + torch.tensor([[0.03, 0, 0]], device=pusher_tcp_pose.device)
        target_pose_pusher = Pose.create_from_pq(p=target_p, q=pusher_tcp_pose.q)

    elif action_phase == "wait_for_catch":
        # Pusher保持位置
        target_pose_pusher = pusher_tcp_pose

        # Catcher移动到桌子边缘准备接住
        target_p_catcher = torch.tensor([[table_edge_x + 0.02, catch_y, catch_height]], device=catcher_tcp_pose.device)
        target_q_catcher = euler2quat(0, 0, np.pi / 2)  # 夹爪朝上
        target_pose_catcher = Pose.create_from_pq(p=target_p_catcher, q=target_q_catcher)
        gripper_action_catcher = -1  # 打开夹爪

    elif action_phase == "grasp":
        # Catcher闭合夹爪
        target_pose_catcher = catcher_tcp_pose
        gripper_action_catcher = 1  # 闭合夹爪

    elif action_phase == "lift":
        # Catcher向上抬起
        target_p_catcher = catcher_tcp_pose.p + torch.tensor([[0, 0, 0.15]], device=catcher_tcp_pose.device)
        target_pose_catcher = Pose.create_from_pq(p=target_p_catcher, q=catcher_tcp_pose.q)
        gripper_action_catcher = 0  # 保持夹紧

    elif action_phase == "lifted":
        # 任务完成，保持不动
        pass

    # 计算动作增量
    # --- Pusher动作 ---
    delta_p_pusher = target_pose_pusher.p - pusher_tcp_pose.p
    
    # 确保q是numpy数组
    current_q_pusher_np = pusher_tcp_pose.q.cpu().numpy().squeeze()
    target_q_pusher_np = target_pose_pusher.q.cpu().numpy().squeeze() if hasattr(target_pose_pusher.q, 'cpu') else target_pose_pusher.q

    # 将欧拉角转换为NumPy数组
    current_euler_pusher = np.array(quat2euler(current_q_pusher_np))
    target_euler_pusher = np.array(quat2euler(target_q_pusher_np))
    
    delta_rot_pusher = (target_euler_pusher - current_euler_pusher + np.pi) % (2 * np.pi) - np.pi
    delta_rot_pusher_tensor = torch.tensor([delta_rot_pusher], device=pusher_tcp_pose.device)
    action_pusher = torch.cat([delta_p_pusher, delta_rot_pusher_tensor, torch.tensor([[gripper_action_pusher]], device=pusher_tcp_pose.device)], dim=1)

    # --- Catcher动作 ---
    delta_p_catcher = target_pose_catcher.p - catcher_tcp_pose.p
    
    # 确保q是numpy数组
    current_q_catcher_np = catcher_tcp_pose.q.cpu().numpy().squeeze()
    target_q_catcher_np = target_pose_catcher.q.cpu().numpy().squeeze() if hasattr(target_pose_catcher.q, 'cpu') else target_pose_catcher.q

    # 将欧拉角转换为NumPy数组
    current_euler_catcher = np.array(quat2euler(current_q_catcher_np))
    target_euler_catcher = np.array(quat2euler(target_q_catcher_np))
    
    delta_rot_catcher = (target_euler_catcher - current_euler_catcher + np.pi) % (2 * np.pi) - np.pi
    delta_rot_catcher_tensor = torch.tensor([delta_rot_catcher], device=catcher_tcp_pose.device)
    gripper_action_catcher_tensor = torch.tensor([[gripper_action_catcher]], device=catcher_tcp_pose.device)
    action_catcher = torch.cat([delta_p_catcher, delta_rot_catcher_tensor, gripper_action_catcher_tensor], dim=1) # Shape [1, 7]

    # 合并两个机械臂的动作 - 沿批次维度(dim=1)合并
    combined_action = torch.cat([action_pusher, action_catcher], dim=1) # Shape [1, 14]
    
    print(f"阶段: {action_phase}, Pusher目标: {target_pose_pusher.p.cpu().numpy()}, Catcher目标: {target_pose_catcher.p.cpu().numpy() if action_phase in ['wait_for_catch', 'grasp', 'lift'] else 'No Change'}")
    
    return combined_action

# ---------------------------------------------------------------------------- #
# 环境注册
# ---------------------------------------------------------------------------- #
register(
    "DualArmBookPickupGEN72-v1", # 使用新的、明确的ID
    DualArmBookPickupEnv,
    max_episode_steps=1000, 
    default_kwargs={}
)

class CorrectActionSpaceWrapper(Wrapper):
    def __init__(self, env):
        super().__init__(env)
        # Define the correct combined action space here
        low = np.full(14, -1.0, dtype=np.float32)
        high = np.full(14, 1.0, dtype=np.float32)
        # Note: For gym spaces, shape is usually just the dimension for Box
        self._corrected_single_action_space = gym.spaces.Box(low, high, shape=(14,), dtype=np.float32)

    @property
    def single_action_space(self) -> gym.spaces.Box:
        # Override to return the correct 14D space
        return self._corrected_single_action_space

    @property
    def action_space(self) -> gym.spaces.Box:
        # Override to return the batched 14D space
        # Ensure self.num_envs is accessible. Wrapper usually inherits it.
        if hasattr(self.env, 'num_envs'):
            num_envs = self.env.num_envs
        else:
            num_envs = 1 # Default to 1 if not found
            print("Warning: num_envs not found on wrapped env, defaulting to 1 for action space batching.")
        return batch_space(self.single_action_space, n=num_envs)

# ---------------------------------------------------------------------------- #
# 主程序
# ---------------------------------------------------------------------------- #
def main():
    """主函数，设置和运行双臂书本抓取任务"""
    print("==== MAIN FUNCTION STARTED ====")
    print("开始初始化环境...")
    
    # 确认OpenAI API密钥可用
    if not OPENAI_API_KEY:
        print("警告: 未找到OPENAI_API_KEY环境变量，将使用备用逻辑")
        
    # 定义视频保存路径
    video_dir = "videos/dual_arm_pickup"
    os.makedirs(video_dir, exist_ok=True)
    video_path = os.path.join(video_dir, f"run_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
    
    # 创建环境实例，使用 ManiSkill 的 make 函数
    # 注意: render_mode="rgb_array" 用于非交互式渲染，以便录制视频
    env = make_mani_skill_env(
        "DualArmBookPickupGEN72-v1", # 使用我们注册的环境ID
        num_envs=1, 
        robot_uids=["gen72_eg2_robot", "gen72_eg2_robot"], # 明确指定双臂
        control_mode="pd_ee_delta_pose",
        render_mode="rgb_array", # 设置为 rgb_array 以便录制
        # 可以添加相机配置覆盖，例如提高录制质量
        # human_render_camera_configs=dict(width=1920, height=1080)
    )
    
    # 1. Apply the wrapper to correct the action space
    env_wrapped_correct_as = CorrectActionSpaceWrapper(env)
    print(f"动作空间 (after CorrectActionSpaceWrapper): {env_wrapped_correct_as.action_space}")
    
    # 2. Use RecordEpisode wrapper on the correctly wrapped env
    env = RecordEpisode(env_wrapped_correct_as, video_path, info_on_video=True) # 将信息叠加到视频上
    
    print("环境已创建并包装用于录制")
    print(f"使用的机器人: {[agent.uid for agent in env.agents]}")
    print(f"观测空间: {env.observation_space}")
    print(f"动作空间: {env.action_space}")
    
    obs, info = env.reset()
    done = False
    step = 0
    max_steps = 600 # 减少步数以便更快看到结果
    action_phase = None
    simulated_is_grasping = False
    
    print("开始主循环 (将录制视频到 ", video_path, ")...")
    
    try:
        while step < max_steps:
            # 1. 获取状态
            # 注意：在调用 OpenAI 之前，检查 tcp 是否真的可用
            pusher_agent = env.agents[0]
            catcher_agent = env.agents[1]
            book_pose = env.book.pose # 直接用仿真值
            pusher_tcp_pose = pusher_agent.tcp.pose if hasattr(pusher_agent, 'tcp') and pusher_agent.tcp else None
            catcher_tcp_pose = catcher_agent.tcp.pose if hasattr(catcher_agent, 'tcp') and catcher_agent.tcp else None
            
            # 如果 TCP 不可用，无法执行任务，提前退出
            if pusher_tcp_pose is None or catcher_tcp_pose is None:
                print("错误：无法获取必要的 TCP 姿态信息！")
                break

            # 更新模拟抓取状态 (保持不变)
            # ...

            current_state = {
                "book_pose": book_pose,
                "pusher_tcp_pose": pusher_tcp_pose,
                "catcher_tcp_pose": catcher_tcp_pose,
                "pusher_agent": pusher_agent,
                "catcher_agent": catcher_agent,
                "is_catcher_grasping": simulated_is_grasping,
                "current_phase": action_phase,
            }
            
            # 2. LLM 规划
            next_action_phase = plan_actions_with_llm(current_state)
            # print(f"步骤: {step}, 阶段: {next_action_phase}") # 减少打印
            action_phase = next_action_phase
            
            if action_phase == "lifted":
                print("任务成功完成!")
                break
            
            # 3. 计算动作
            action = compute_target_pose_for_action(action_phase, current_state)
            
            # 4. 执行动作
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 渲染帧会被 RecordEpisode 自动处理
            # env.render() # 不需要手动调用
            
            if done:
                print("回合结束。")
                break
            
            step += 1
            # time.sleep(0.01) # 录制时可以移除或减小延迟
    
    except KeyboardInterrupt:
        print("用户中断程序。")
    except Exception as e:
        import traceback
        print(f"发生错误: {e}")
        traceback.print_exc()
    finally:
        # 关闭环境 (RecordEpisode 会自动保存视频)
        env.close()
        print(f"环境已关闭，视频已保存到: {video_path}")

if __name__ == "__main__":
    # 不再需要在 main 外注册环境
    main()

# Simple Wrapper to fix action space reporting
# [Class definition removed] 