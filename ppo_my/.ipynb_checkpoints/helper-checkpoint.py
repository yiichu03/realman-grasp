# ==============================================================================
#  HELPER FUNCTIONS
# ==============================================================================
import numpy as np
import gymnasium as gym
import time
import sys
import os
import cv2 # 添加cv2库
import torch # 确保导入 torch
import sapien # 导入 sapien 用于创建标记点
from mani_skill.utils import common # 导入 common 以使用四元数工具
from transforms3d.quaternions import quat2mat # 用于四元数转旋转矩阵
import transforms3d.quaternions as tq # 新增导入
import transforms3d.euler # 新增导入 euler
import transforms3d.axangles as tax # 新增: 用于轴角转换
import ikpy.chain # 新增: 导入 ikpy
import ikpy.utils.geometry # 新增: ikpy 工具
import pybullet as p
import pybullet_data



# ------------------------------------------------------------------------------
#  Pose to Transformation Matrix
# ------------------------------------------------------------------------------
def pose_to_transformation_matrix(position, quaternion_wxyz):
    """将 (位置, 四元数 WXYZ) 转换为 4x4 变换矩阵"""
    mat = tq.quat2mat(quaternion_wxyz)
    transform = np.identity(4)
    transform[:3, :3] = mat
    transform[:3, 3] = position
    return transform

# ------------------------------------------------------------------------------
#  PyBullet Inverse Kinematics (IK)
# ------------------------------------------------------------------------------
def compute_ik_with_pybullet(
    urdf_path: str,
    ee_link_name: str,
    target_pose_base: sapien.Pose,
    current_sapien_qpos: torch.Tensor,
    all_sapien_joint_names: list[str],
    device: torch.device,
    dtype: torch.dtype
):
    """使用 PyBullet 计算逆运动学"""
    print("--- 开始执行 IK (PyBullet) --- ")
    physics_client = None
    try:
        # 1. 连接到 PyBullet
        physics_client = p.connect(p.DIRECT)
        if physics_client < 0:
             print("错误: 连接 PyBullet 失败!")
             return None, False
        
        print(f"尝试加载 URDF: {urdf_path}")
        p.setTimeStep(1./240.)
        robot_id = p.loadURDF(urdf_path, [0, 0, 0], useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
        print(f"PyBullet 加载 URDF 成功, Robot ID: {robot_id}")

        # 2. 构建 SAPIEN 名称到 PyBullet 索引和信息的映射
        num_joints_pb = p.getNumJoints(robot_id)
        print(f"PyBullet 找到的总关节数: {num_joints_pb}")
        
        sapien_name_to_pb_index = {}
        pb_joint_indices_active = []
        pb_lower_limits = []
        pb_upper_limits = []
        pb_joint_ranges = []
        pb_rest_poses = []
        ee_link_pb_index = -1
        
        normalized_sapien_active_names_set = {name.strip() for name in all_sapien_joint_names}

        print("构建关节映射 (SAPIEN -> PyBullet)...")
        for i in range(num_joints_pb):
            joint_info = p.getJointInfo(robot_id, i)
            pb_joint_index = joint_info[0]
            pb_joint_name = joint_info[1].decode('utf-8').strip()
            pb_joint_type = joint_info[2]
            pb_link_name = joint_info[12].decode('utf-8').strip()
            pb_ll = joint_info[8]
            pb_ul = joint_info[9]

            # print(f"  PB Joint Index {pb_joint_index}: Name='{pb_joint_name}', Type={pb_joint_type}, Link='{pb_link_name}', Limits=({pb_ll:.4f}, {pb_ul:.4f})", end="")

            if pb_joint_name in normalized_sapien_active_names_set and pb_joint_type != p.JOINT_FIXED:
                sapien_name_to_pb_index[pb_joint_name] = pb_joint_index
                pb_joint_indices_active.append(pb_joint_index)
                pb_lower_limits.append(pb_ll)
                pb_upper_limits.append(pb_ul)
                pb_joint_ranges.append(pb_ul - pb_ll)
                pb_rest_poses.append((pb_ll + pb_ul) / 2.0)
                # print(" -> 活动关节 (匹配 SAPIEN)")
            # else:
                 # print(" -> 非活动或固定关节")

            if pb_link_name == ee_link_name:
                ee_link_pb_index = pb_joint_index
                # print(f"    -> 找到末端执行器 Link '{ee_link_name}' 对应的 PyBullet Joint Index: {ee_link_pb_index}")

        if ee_link_pb_index == -1:
            print(f"错误: 未能在 PyBullet 中找到名为 '{ee_link_name}' 的末端执行器 Link 对应的 Joint Index。")
            return None, False

        if len(pb_joint_indices_active) != len(all_sapien_joint_names):
             print(f"警告: PyBullet 中找到的可动关节数 ({len(pb_joint_indices_active)}) 与 SAPIEN 活动关节数 ({len(all_sapien_joint_names)}) 不匹配！")
             
        # print(f"SAPIEN 名称到 PyBullet 索引的映射: {sapien_name_to_pb_index}")
        # print(f"用于 IK 的 PyBullet 活动关节索引列表: {pb_joint_indices_active}")

        # 3. 准备 IK 输入
        target_pos = target_pose_base.p
        target_orn_wxyz = target_pose_base.q
        target_orn_xyzw = [target_orn_wxyz[1], target_orn_wxyz[2], target_orn_wxyz[3], target_orn_wxyz[0]]
        
        # print(f"目标位置 (基座标系): {target_pos}")
        # print(f"目标姿态 (基座标系 quat xyzw): {target_orn_xyzw}")

        current_sapien_qpos_np = current_sapien_qpos.squeeze(0).cpu().numpy()
        sapien_idx_map = {name: idx for idx, name in enumerate(all_sapien_joint_names)}
        
        # print("映射 SAPIEN qpos 到 PyBullet 初始猜测...")
        num_active_pb_joints = len(pb_joint_indices_active)
        if len(pb_lower_limits) != num_active_pb_joints: print("错误: 限制数量与活动关节数不匹配!")
        
        initial_guess_pb = [0.0] * num_active_pb_joints
        map_success = True
        for i, pb_idx in enumerate(pb_joint_indices_active):
             joint_info = p.getJointInfo(robot_id, pb_idx)
             pb_joint_name = joint_info[1].decode('utf-8').strip()
             if pb_joint_name in sapien_idx_map:
                  sapien_idx = sapien_idx_map[pb_joint_name]
                  try:
                      initial_guess_pb[i] = current_sapien_qpos_np[sapien_idx]
                  except IndexError:
                      print(f"错误: SAPIEN 索引 {sapien_idx} 超出 qpos 范围 for joint '{pb_joint_name}'")
                      map_success = False; break
             else:
                  print(f"错误: PyBullet 活动关节 '{pb_joint_name}' 未在 SAPIEN 索引映射中找到!")
                  map_success = False; break
        if not map_success:
             print("映射 SAPIEN qpos 到 PyBullet 失败。")
             return None, False
        # print(f"PyBullet 初始关节猜测 (len {len(initial_guess_pb)}): {np.round(initial_guess_pb, 4)}")

        # 4. 调用 PyBullet IK
        # print("调用 PyBullet calculateInverseKinematics (带限制，无初始猜测)...")
        ik_solution_pb = p.calculateInverseKinematics(
            robot_id,
            ee_link_pb_index,
            target_pos,
            target_orn_xyzw,
            lowerLimits=pb_lower_limits,
            upperLimits=pb_upper_limits,
            jointRanges=pb_joint_ranges,
            restPoses=pb_rest_poses,
        )
        
        if ik_solution_pb is None or len(ik_solution_pb) != num_active_pb_joints:
             print(f"错误: PyBullet IK 计算失败或返回结果长度不匹配。")
             # print("再次调用 IK (参数与第一次相同)...")
             ik_solution_pb = p.calculateInverseKinematics(
                 robot_id, ee_link_pb_index, target_pos, target_orn_xyzw,
                 lowerLimits=pb_lower_limits,
                 upperLimits=pb_upper_limits,
                 jointRanges=pb_joint_ranges,
                 restPoses=pb_rest_poses
             )
             if ik_solution_pb is None or len(ik_solution_pb) != num_active_pb_joints:
                  print("再次尝试 IK 失败。")
                  return None, False
             # else:
                  # print("不使用 currentPosition 的 IK 成功。")
                     
        # print(f"PyBullet IK 求解完成。解 (len {len(ik_solution_pb)}): {np.round(ik_solution_pb, 4)}")

        # 5. 将结果映射回 SAPIEN 格式 (返回 7D 结果)
        ik_qpos_sapien_7d_np = np.zeros(7)
        mapped_back_count = 0
        # print("准备将 IK 解映射回 SAPIEN 7D qpos (按 SAPIEN 前 7 活动关节顺序)...")

        pb_idx_to_solution_index = {pb_idx: i for i, pb_idx in enumerate(pb_joint_indices_active)}

        for sapien_idx in range(7):
            sapien_joint_name = all_sapien_joint_names[sapien_idx]
            if sapien_joint_name in sapien_name_to_pb_index:
                pb_idx = sapien_name_to_pb_index[sapien_joint_name]
                if pb_idx in pb_idx_to_solution_index:
                    solution_idx = pb_idx_to_solution_index[pb_idx]
                    ik_angle = ik_solution_pb[solution_idx]
                    ik_qpos_sapien_7d_np[sapien_idx] = ik_angle
                    mapped_back_count += 1
                else:
                    print(f"警告: PyBullet 索引 {pb_idx} 未在 IK 解索引映射中找到!")
            else:
                print(f"警告: SAPIEN 关节 '{sapien_joint_name}' 未在 PyBullet 名称映射中找到!")

        # print(f"成功将 {mapped_back_count} 个关节角度映射到 7D 结果。")
        if mapped_back_count != 7:
            print("警告: 未能精确映射 7 个关节! IK 结果可能不准确。")

        ik_qpos_result_7d = torch.tensor(ik_qpos_sapien_7d_np, dtype=dtype, device=device).unsqueeze(0)
        print("IK 计算成功完成 (返回 7D 结果)。")
        return ik_qpos_result_7d, True

    except Exception as pybullet_err:
        print(f"使用 PyBullet 进行 IK 计算时出错: {pybullet_err}")
        import traceback; traceback.print_exc()
        return None, False
    finally:
        if physics_client is not None and p.isConnected(physics_client):
            # print("断开 PyBullet 连接...")
            p.disconnect(physics_client)

# ------------------------------------------------------------------------------
#  Gripper Control Functions
# ------------------------------------------------------------------------------
# Gripper joint values for GEN72EG2Robot ('4C2_Joint1')
# These values are based on the robot's URDF and controller configuration.
# Lower limit for '4C2_Joint1' is typically 0.0 (closed).
# Upper limit for '4C2_Joint1' is typically 0.82 (fully open).
GRIPPER_OPEN_VALUE = 0.82
GRIPPER_CLOSE_VALUE = 0.0

def control_gripper(agent_to_control, env, gripper_target_qpos_value, num_render_steps=5):
    """
    Controls the gripper of a specified agent to a target qpos value
    by directly setting the robot's qpos.

    Args:
        agent_to_control: The agent whose gripper is to be controlled.
        env: The ManiSkill environment instance.
        gripper_target_qpos_value (float): The target qpos value for the gripper's driving joint.
        num_render_steps (int): Number of times to call scene.step() and render() after setting qpos,
                                for visual smoothness or minor simulation settling.
    """
    robot_articulation = agent_to_control.robot
    active_joints = robot_articulation.get_active_joints()
    
    # Determine the name of the gripper's main driving joint.
    # For GEN72EG2Robot, the gripper_joint_names = ['4C2_Joint1']
    # We assume the first (and typically only) joint in agent.gripper_joint_names is the one to control.
    # This is more robust than assuming a fixed index like 7.
    gripper_drive_joint_name = None
    if hasattr(agent_to_control, 'gripper_joint_names') and agent_to_control.gripper_joint_names:
        gripper_drive_joint_name = agent_to_control.gripper_joint_names[0]
    else:
        # Fallback for safety, though GEN72EG2Robot should have gripper_joint_names
        print(f"Warning: agent {agent_to_control.uid} does not have 'gripper_joint_names' defined. Falling back to '4C2_Joint1'.")
        gripper_drive_joint_name = '4C2_Joint1'

    gripper_joint_idx = -1
    for idx, joint in enumerate(active_joints):
        if joint.name == gripper_drive_joint_name:
            gripper_joint_idx = idx
            break
    
    if gripper_joint_idx == -1:
        print(f"Error: Could not find gripper drive joint '{gripper_drive_joint_name}' for agent {agent_to_control.uid}. \nAvailable active joints: {[j.name for j in active_joints]}")
        return

    current_qpos_full = robot_articulation.get_qpos() # Shape [1, N_active_joints]
    if not (current_qpos_full.ndim == 2 and current_qpos_full.shape[0] == 1):
        print(f"Error: Unexpected qpos shape {current_qpos_full.shape} for agent {agent_to_control.uid}. Expected [1, N].")
        return
    if current_qpos_full.shape[1] <= gripper_joint_idx:
        print(f"Error: qpos length {current_qpos_full.shape[1]} for agent {agent_to_control.uid} \n is not sufficient for gripper_joint_idx {gripper_joint_idx} ('{gripper_drive_joint_name}').")
        return
        
    modified_qpos_full = current_qpos_full.clone()
    original_gripper_qpos = modified_qpos_full[0, gripper_joint_idx].item()
    modified_qpos_full[0, gripper_joint_idx] = gripper_target_qpos_value
    
    agent_description = "Unknown"
    all_agents = env.agent.agents
    if agent_to_control is all_agents[0]: 
        agent_description = "Left Agent (agent_0)"
    elif len(all_agents) > 1 and agent_to_control is all_agents[1]: 
        agent_description = "Right Agent (agent_1)"

    print(f"Directly setting qpos for gripper of {agent_description} (joint: '{gripper_drive_joint_name}', index: {gripper_joint_idx}).")
    print(f"  Original value: {original_gripper_qpos:.4f}, Target value: {gripper_target_qpos_value:.4f}")
    
    robot_articulation.set_qpos(modified_qpos_full)
    
    # Step the scene and render a few times
    for i in range(max(1, num_render_steps)): # Ensure at least one step
        env.scene.step() 
        if env.render_mode == "human":
            env.render()
            if num_render_steps > 1: # Only sleep if multiple render steps are intended for visuals
                 time.sleep(0.02) 
    
    final_gripper_qpos = robot_articulation.get_qpos()[0, gripper_joint_idx].item()
    print(f"Gripper control via set_qpos for {agent_description} complete. Final value: {final_gripper_qpos:.4f}")

def open_gripper(agent_to_control, env, num_render_steps=5):
    """Opens the gripper of the specified agent by directly setting qpos."""
    agent_name = "Left" if agent_to_control == env.agent.agents[0] else "Right" if (len(env.agent.agents) > 1 and agent_to_control == env.agent.agents[1]) else "Unknown"
    print(f"--- Attempting to OPEN gripper for {agent_name} agent (using set_qpos) ---")
    control_gripper(agent_to_control, env, GRIPPER_OPEN_VALUE, num_render_steps)

def close_gripper(agent_to_control, env, num_render_steps=5):
    """Closes the gripper of the specified agent by directly setting qpos."""
    agent_name = "Left" if agent_to_control == env.agent.agents[0] else "Right" if (len(env.agent.agents) > 1 and agent_to_control == env.agent.agents[1]) else "Unknown"
    print(f"--- Attempting to CLOSE gripper for {agent_name} agent (using set_qpos) ---")
    control_gripper(agent_to_control, env, GRIPPER_CLOSE_VALUE, num_render_steps)