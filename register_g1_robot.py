#!/usr/bin/env python3
"""
注册 G1 机器人到ManiSkill环境中

此脚本注册自定义的 G1 机器人（主要配置右臂和右夹爪），配置其物理属性和控制参数，
使其可以在ManiSkill环境中使用。
"""
import os
import sys
import numpy as np
# torch将在实际训练时导入，注册阶段可选
try:
    import torch
except ImportError:
    print("警告: torch未安装，仅在训练时需要")
import sapien
from copy import deepcopy

# 确保可以导入ManiSkill模块
# 根据您的项目结构调整此路径
MANISKILL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")) # 假设脚本在 my_project/agents/g1/
if MANISKILL_DIR not in sys.path:
    sys.path.append(MANISKILL_DIR)

from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import *
from mani_skill.agents.registration import register_agent
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.structs.actor import Actor
from mani_skill.sensors.camera import CameraConfig

# G1 USD文件路径 (来自 G1_120s_fixed.json)
G1_USD_PATH = '/home/kewei/17robo/GenieSimAssets/G1/G1.usd' # 请确认此路径准确性

@register_agent()
class G1RobotRightArm(BaseAgent): # 更明确的类名
    """
    G1 机器人 (右臂配置)
    """
    uid = "g1_robot_right_arm"  # 为G1机器人右臂配置设置一个独特的ID
    usd_path = G1_USD_PATH
    
    urdf_config = dict(
        _materials=dict(
            gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)
        ),
        # !! 需要替换为G1右夹爪实际的接触链接名称 !!
        # 这些名称可以从 G1.usd 中与 right_Left_1_Joint 和 right_Right_1_Joint 相关联的link找到
        link={
            "placeholder_right_gripper_finger_link1": dict(material="gripper", patch_radius=0.05, min_patch_radius=0.05),
            "placeholder_right_gripper_finger_link2": dict(material="gripper", patch_radius=0.05, min_patch_radius=0.05),
        },
    )
    
    # 右臂有7个自由度 (来自 G1_120s_fixed.json "dof_nums": 7)
    # !! 这些是占位符，必须从 G1.usd 或相关URDF中获取实际右臂关节名称 !!
    # 示例: ['G1_r_joint1', 'G1_r_joint2', ..., 'G1_r_joint7']
    arm_joint_names = [
        'right_arm_placeholder_joint1', 'right_arm_placeholder_joint2', 'right_arm_placeholder_joint3', 
        'right_arm_placeholder_joint4', 'right_arm_placeholder_joint5', 'right_arm_placeholder_joint6', 'right_arm_placeholder_joint7'
    ]
    
    # 右夹爪驱动关节 (来自 G1_120s_fixed.json gripper.gripper_controll_joint.right, 并简化名称)
    # 假设 right_Left_1_Joint 是主要驱动关节，另一个 right_Right_1_Joint 是mimic的或不直接控制
    gripper_joint_names = ['right_Left_1_Joint'] 
    
    # 末端效应器/TCP链接名称 (来自 G1_120s_fixed.json gripper.end_effector_name.right)
    ee_link_name = "right_gripper_center" 
    tcp_link_name = "right_gripper_center"
    
    arm_stiffness = 1e3
    arm_damping = 1e2
    arm_force_limit = 100
    
    gripper_stiffness = 1e3
    gripper_damping = 1e2
    gripper_force_limit = 100
    
    # qpos 长度应为 7 (臂) + 1 (夹爪) = 8
    # !! 以下qpos是示例全零值，您需要为G1右臂填充有意义的初始关节值 !!
    # 可以参考 G1_120s_fixed.json 的 "init_joint_position"，但需要正确映射右臂和右夹爪的关节
    keyframes = dict(
        rest=Keyframe(
            qpos=np.array([
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # 7个手臂关节 (示例值)
                2.0  # 1个夹爪驱动关节 (right_Left_1_Joint)，设置为张开状态 (来自 opened_positions)
            ]),
            # 初始基座位置和姿态 (来自genie_sim任务配置 G1_120s_fixed.json -> robot -> robot_init_pose)
            pose=sapien.Pose(p=[-2.9, -0.34, 0], q=[0, 0, 0, 1]), 
        ),
    )
    
    def initialize(self, engine, scene):
        super().initialize(engine, scene)
        self._tcp_link = self.robot.links_map.get(self.tcp_link_name)
        if self._tcp_link is None:
            print(f"警告: TCP链接 '{self.tcp_link_name}' 未在机器人链接中找到。可用链接: {list(self.robot.links_map.keys())}")
        else:
            print(f"成功找到TCP链接: {self.tcp_link_name}")

    @property
    def tcp(self):
        if not hasattr(self, '_tcp_link') or self._tcp_link is None:
             self._tcp_link = self.robot.links_map.get(self.tcp_link_name)
             if self._tcp_link is None:
                 print(f"错误: 无法确定TCP链接 '{self.tcp_link_name}'.")
        return self._tcp_link
    
    @property
    def _controller_configs(self):
        if self.arm_joint_names[0].startswith("right_arm_placeholder") or \
           not self.gripper_joint_names[0] == "right_Left_1_Joint": # 检查夹爪关节是否正确设置
            print("警告: G1RobotRightArm 的关节名称可能仍是占位符或未从JSON正确解析。控制器配置可能不正确。")
            return {}

        arm_pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=None, upper=None, 
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            normalize_action=False,
        )
        
        arm_pd_joint_delta_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=-0.1, upper=0.1, 
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            use_delta=True,
        )
        
        arm_pd_ee_delta_pos = PDEEPosControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.05, pos_upper=0.05,
            stiffness=self.arm_stiffness*2, 
            damping=self.arm_damping,
            force_limit=self.arm_force_limit*3, 
            ee_link=self.ee_link_name,
            urdf_path=self.usd_path, 
        )
            
        arm_pd_ee_delta_pose = PDEEPoseControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.05, pos_upper=0.05,
            rot_lower=-0.1, rot_upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name,
            urdf_path=self.usd_path, 
        )
        
        # 右夹爪关节限制 (来自 G1_120s_fixed.json gripper.opened_positions/closed_positions.right)
        # 假设 self.gripper_joint_names = ['right_Left_1_Joint']
        gripper_pd_joint_pos = PDJointPosControllerConfig(
            self.gripper_joint_names,
            lower=0.0,  # closed_positions.right[0]
            upper=2.0,  # opened_positions.right[0]
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
            normalize_action=False, 
            use_delta=False,
        )
        
        controller_configs = dict(
            pd_joint_delta_pos=dict(arm=arm_pd_joint_delta_pos, gripper=gripper_pd_joint_pos),
            pd_joint_pos=dict(arm=arm_pd_joint_pos, gripper=gripper_pd_joint_pos),
            pd_ee_delta_pos=dict(arm=arm_pd_ee_delta_pos, gripper=gripper_pd_joint_pos),
            pd_ee_delta_pose=dict(arm=arm_pd_ee_delta_pose, gripper=gripper_pd_joint_pos),
        )
        return deepcopy(controller_configs)
    
    def is_grasping(self, obj: Actor = None, min_force=0.5, max_angle=85):
        if not self.gripper_joint_names[0] == "right_Left_1_Joint":
            return False

        q = self.robot.get_qpos()
        try:
            gripper_driver_joint_name = self.gripper_joint_names[0] # right_Left_1_Joint
            # Check if the joint name is in the map before accessing
            if gripper_driver_joint_name not in self.robot.get_qlimits().joint_map:
                # print(f"警告: is_grasping - 驱动夹爪关节 '{gripper_driver_joint_name}' 不在 qlimits.joint_map 中。")
                return False
            gripper_idx_in_qpos = self.robot.get_qlimits().joint_map[gripper_driver_joint_name]
        except (IndexError, KeyError) as e:
            # print(f"警告: is_grasping - 获取夹爪关节 '{self.gripper_joint_names[0]}' 索引时出错: {e}")
            return False
        
        gripper_pos = q[:, gripper_idx_in_qpos] if isinstance(q, np.ndarray) and q.ndim > 1 else q[gripper_idx_in_qpos]
        
        # 夹爪闭合位置是 0.0 (来自 closed_positions.right[0])
        # 阈值可以设置得略大于闭合位置，例如闭合位置的10% 或一个小数
        closed_value = 0.0 
        # Threshold could be closed_value + (opened_value - closed_value) * 0.1 for 10% closed
        # opened_value is 2.0, so 0.0 + (2.0 - 0.0) * 0.1 = 0.2
        grasp_threshold = closed_value + 0.1 # 假设小于0.1表示抓取
        return gripper_pos < grasp_threshold

    def is_static(self, threshold: float = 0.1):
        if self.arm_joint_names[0].startswith("right_arm_placeholder"):
            return True 

        qvel = self.robot.get_qvel()
        if qvel is None: return True

        arm_vel_sq_sum = 0.0
        for joint_name in self.arm_joint_names:
            try:
                if joint_name not in self.robot.get_qlimits().joint_map:
                    continue
                idx = self.robot.get_qlimits().joint_map[joint_name]
                if idx >= qvel.shape[-1]:
                    continue
                current_qvel = qvel[:, idx] if isinstance(qvel, np.ndarray) and qvel.ndim > 1 else qvel[idx]
                arm_vel_sq_sum += current_qvel ** 2
            except (KeyError, IndexError):
                continue 
        return arm_vel_sq_sum < threshold ** 2
    
    def get_state_names(self):
        return ["qpos", "qvel"]

# 如果需要，可以取消注释并配置带相机的版本
# G1_120s_fixed.json 中定义了相机: 
# "/G1/link_pitch_head/Head_Camera_01"
# "/G1/left_base_link/Left_Camera_01"
# "/G1/right_base_link/Right_Camera_01"
# 要添加腕部相机，需要确定右臂末端的相机挂载链接

# @register_agent()
# class G1RobotRightArmWristCam(G1RobotRightArm):
#     uid = "g1_robot_right_arm_wristcam"

#     @property
#     def _sensor_configs(self):
#         sensor_configs = []
#         if hasattr(super(), '_sensor_configs') and super()._sensor_configs:
#              sensor_configs.extend(super()._sensor_configs)
        
        # !! 需要确定右臂腕部相机的实际挂载链接名称 !!
#         mount_link_name = "placeholder_right_arm_wrist_camera_mount_link" 
#         mount_actor = self.robot.links_map.get(mount_link_name)

#         if mount_actor is None:
#             print(f"警告: 相机挂载链接 '{mount_link_name}' 未找到！将不添加腕部相机。")
#         else:
#             sensor_configs.append(
#                 CameraConfig(
#                     uid="hand_camera",
#                     pose=sapien.Pose(p=[0,0,0], q=[1,0,0,0]), 
#                     width=128, height=128, fov=np.pi/2, near=0.01, far=100,
#                     mount=mount_actor,
#                 )
#             )
#         return sensor_configs

if __name__ == "__main__":
    robot_uid = G1RobotRightArm.uid
    print(f"G1机器人(右臂)已定义，UID: {robot_uid}")
    print(f"USD文件路径: {G1_USD_PATH}")
    if G1RobotRightArm.arm_joint_names[0].startswith("right_arm_placeholder"):
        print("\n警告: G1RobotRightArm 的手臂关节名称是占位符，请在用于仿真前更新这些名称！")
        print("请检查 G1.usd 或相关的URDF (G1_120s/G1.urdf - 如果存在) 来确定实际的7个右臂驱动关节名称。")
    
    print("\n重要提示:")
    print("1. 请用实际名称替换脚本中所有的 'placeholder_...' 占位符。")
    print("   特别是 `arm_joint_names` 和 `urdf_config` 中的夹爪接触链接名称。")
    print("2. Keyframes 中的 `qpos` (特别是手臂部分) 需要根据G1右臂的实际关节配置进行调整。")
    print("3. 检查 `is_grasping` 中的 `grasp_threshold` 是否适合G1右夹爪的运动范围。") 