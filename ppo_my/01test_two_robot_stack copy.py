#!/usr/bin/env python3
# ==============================================================================
#  IMPORTS & SETUP
# ==============================================================================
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

# --- 导入自定义工具和模块 ---
from grasp_prediction_utils import (
    depth_to_point_cloud,
    get_grasp_poses_from_graspnet,
    get_camera_pose_in_base,
    transform_grasp_to_base,
    matrix_to_sapien_pose,
    pose_to_transformation_matrix
)
from perception_pipeline import run_perception


from two_robot_stack_cube_env import TwoRobotStackCubeEnv

# --- 路径设置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from helper import *



# ==============================================================================
#  MAIN TEST FUNCTION: test_set_pose_and_capture
# ==============================================================================
def test_set_pose_and_capture():
    """设置左臂姿态，拍照并保持渲染"""
    
    # --------------------------------------------------------------------------
    #  1. ENVIRONMENT CREATION & RESET
    # --------------------------------------------------------------------------
    print("="*20 + " 1. ENVIRONMENT CREATION & RESET " + "="*20)
    print("创建环境...")
    controller_choice = 'pd_joint_pos'
    print(f"指定环境使用控制器配置: {controller_choice}")
    env = TwoRobotStackCubeEnv(
        render_mode="human", 
        shader_dir="rt-fast", 
        obs_mode="rgb+depth",
        control_mode=controller_choice
    )
    
    print("重置环境...")
    obs, info = env.reset()

    # --------------------------------------------------------------------------
    #  2. INITIAL LEFT ARM POSING
    # --------------------------------------------------------------------------
    print("\n" + "="*20 + " 2. INITIAL LEFT ARM POSING " + "="*20)
    print("手动设置左臂初始姿态...")

    left_agent = env.agent.agents[0]
    qpos = left_agent.robot.get_qpos()

    elbow_joint_index = 5
    angle_offset = -70.0 * torch.pi / 180.0
    angle_offset_tensor = torch.tensor(angle_offset, device=qpos.device, dtype=qpos.dtype)
    
    if qpos.shape[0] == 1 and qpos.shape[1] > elbow_joint_index:
        current_elbow_qpos = qpos[0, elbow_joint_index]
        new_elbow_qpos = current_elbow_qpos + angle_offset_tensor
        
        qlimits = left_agent.robot.get_qlimits()
        lower_limit = qlimits[0, elbow_joint_index, 0]
        upper_limit = qlimits[0, elbow_joint_index, 1]
        
        new_elbow_qpos_clamped = torch.clamp(new_elbow_qpos, lower_limit, upper_limit)
        qpos[0, elbow_joint_index] = new_elbow_qpos_clamped
        
        left_agent.robot.set_qpos(qpos)
        env.scene.step()
        
        print(f"左臂关节 {elbow_joint_index} 已设置为目标角度 (限制在范围内)。")
        
        banana_z = env.banana.pose.p[0, 2] if env.banana else 'N/A'
        table_z = env.table_scene.table.pose.p[0, 2] if hasattr(env, 'table_scene') and env.table_scene.table else 'N/A'
        print(f"--- 调试: 物体世界 Z 坐标 --- Banana Z: {banana_z}, Table Z: {table_z}")


    # --------------------------------------------------------------------------
    #  3. INITIAL IMAGE CAPTURE (RGB + DEPTH) & PARAMETER EXTRACTION
    # --------------------------------------------------------------------------
    print("\n" + "="*20 + " 3. INITIAL IMAGE CAPTURE & PARAMETERS " + "="*20)
    print("尝试从左臂腕部相机拍照...")
    image_save_dir = os.path.join(current_dir, "capture_images")
    os.makedirs(image_save_dir, exist_ok=True)
    image_filename = os.path.join(image_save_dir, f"left_arm_capture.png")
    depth_filename = os.path.join(image_save_dir, f"left_arm_depth.npy")
    camera_name = 'hand_camera' 
    agent_left = env.agent.agents[0]
    agent_id = "agent_0"

    rgb_saved = False
    depth_saved = False
    camera_name_base = "hand_camera"

    try:
        if hasattr(agent_left, 'sensors') and camera_name_base in agent_left.sensors:
            camera = agent_left.sensors[camera_name_base]
            print(f"正在捕获机器人 {agent_id} 手部相机 '{camera_name_base}' 图像和参数...")
            
            env.render()
            camera.capture()
            obs_dict = camera.get_obs(rgb=True, depth=True, segmentation=False)

            if 'rgb' in obs_dict:
                rgb_image = obs_dict['rgb']
                rgb_image_np = rgb_image.cpu().numpy() if hasattr(rgb_image, 'cpu') else np.array(rgb_image)
                if rgb_image_np.ndim == 4 and rgb_image_np.shape[0] == 1: rgb_image_np = rgb_image_np[0]
                elif rgb_image_np.ndim != 3: raise ValueError(f"RGB 图像维度不正确: {rgb_image_np.shape}")
                bgr_image = cv2.cvtColor(rgb_image_np, cv2.COLOR_RGB2BGR) if rgb_image_np.dtype == np.uint8 else cv2.cvtColor((np.clip(rgb_image_np, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                cv2.imwrite(image_filename, bgr_image)
                print(f"左臂手部相机 RGB 图像已保存至: {image_filename}")
                rgb_saved = True
            else:
                print(f"错误: 未能从相机 '{camera_name_base}' 获取 'rgb' 数据。")

            if 'depth' in obs_dict:
                depth_image = obs_dict['depth']
                depth_image_np = depth_image.cpu().numpy() if hasattr(depth_image, 'cpu') else np.array(depth_image)
                if depth_image_np.ndim == 4 and depth_image_np.shape[0] == 1: depth_image_np = depth_image_np[0]
                elif depth_image_np.ndim == 2: depth_image_np = np.expand_dims(depth_image_np, axis=-1)
                elif depth_image_np.ndim != 3 or depth_image_np.shape[-1] != 1: raise ValueError(f"深度图像维度不正确: {depth_image_np.shape}")
                np.save(depth_filename, depth_image_np)
                print(f"左臂手部相机深度图像已保存至: {depth_filename} (格式: {depth_image_np.dtype}, 形状: {depth_image_np.shape}, 单位: 毫米)")
                depth_saved = True
            else:
                 print(f"错误: 未能从相机 '{camera_name_base}' 获取 'depth' 数据。")

            # --- 获取最新的相机参数 ---
            print("在拍照后获取最新的观测值 (包含相机参数)... ")
            current_obs = None

            current_obs = env.get_obs()
            print("成功调用 env.get_obs()")


            intrinsics_cv = None
            cam2world_matrix = None
            extrinsic_cv = None

            print(f"尝试从最新的观测值中提取 '{camera_name_base}' 的参数...")

            if "sensor_param" in current_obs and isinstance(current_obs["sensor_param"], dict) and camera_name_base in current_obs["sensor_param"]:
                sensor_params = current_obs["sensor_param"][camera_name_base]
                if "intrinsic_cv" in sensor_params:
                    intrinsics_cv = sensor_params["intrinsic_cv"]
                    if hasattr(intrinsics_cv, 'cpu'): intrinsics_cv = intrinsics_cv.cpu().numpy()
                    if intrinsics_cv.ndim == 3 and intrinsics_cv.shape[0] == 1: intrinsics_cv = intrinsics_cv.squeeze(0)
                    print(f"从新 obs 获取到内参 (Shape: {intrinsics_cv.shape})")
                else: print("警告: 新 obs 中未找到 'intrinsic_cv'")
                
                if "cam2world_gl" in sensor_params:
                    cam2world_matrix = sensor_params["cam2world_gl"]
                    if hasattr(cam2world_matrix, 'cpu'): cam2world_matrix = cam2world_matrix.cpu().numpy()
                    if cam2world_matrix.ndim == 3 and cam2world_matrix.shape[0] == 1: cam2world_matrix = cam2world_matrix.squeeze(0)
                
                if "extrinsic_cv" in sensor_params:
                    extrinsic_cv = sensor_params["extrinsic_cv"]
                    if hasattr(extrinsic_cv, 'cpu'): extrinsic_cv = extrinsic_cv.cpu().numpy()
                    if extrinsic_cv.ndim == 3 and extrinsic_cv.shape[0] == 1: extrinsic_cv = extrinsic_cv.squeeze(0)
                    print(f"从新 obs 获取到外参 extrinsic_cv (Shape: {extrinsic_cv.shape})")
                else: print("警告: 新 obs 中未找到 'extrinsic_cv'"); extrinsic_cv = None

                
                # +++ 获取 camera_link 世界位姿 (T_World_Link) +++
                T_World_Link = None
                print("\n--- 尝试获取 camera_link 的世界位姿 ---")

                # agent_left 应该已经在此作用域定义
                target_link_name = "camera_link" 
                links = agent_left.robot.get_links()
                found_link = False
                for link in links:
                    if link.name == target_link_name:
                        link_pose = link.pose # sapien.Pose 对象
                        p_link = link_pose.p
                        q_link = link_pose.q
                        
                        if hasattr(p_link, 'cpu'): p_link = p_link.cpu().numpy()
                        if hasattr(q_link, 'cpu'): q_link = q_link.cpu().numpy()
                        
                        # 确保 p_link 和 q_link 是正确的一维数组
                        if p_link.ndim > 1: p_link = p_link.squeeze(0)
                        if q_link.ndim > 1: q_link = q_link.squeeze(0)
                        if p_link.ndim == 0: p_link = p_link.reshape(3) # Squeezed to scalar?
                        if q_link.ndim == 0: q_link = q_link.reshape(4) # Squeezed to scalar?

                        # 假设 pose_to_transformation_matrix 函数已通过 grasp_prediction_utils 或 helper 导入
                        T_World_Link = pose_to_transformation_matrix(p_link, q_link)
                        print(f"成功获取到 '{target_link_name}' 的世界位姿 (T_World_Link):\n{np.round(T_World_Link, 6)}")
                        found_link = True
                        break
                if not found_link:
                     print(f"错误: 未在机器人连杆中找到名为 '{target_link_name}' 的 Link。")
                     print(f"  可用 links: {[l.name for l in links]}")

                print("--- 获取 camera_link 位姿结束 ---\n")

            else:
                print(f"警告: 未能在新的 obs['sensor_param'] 中找到相机 '{camera_name_base}'。")

            # --------------------------------------------------------------------------
            #  4. PERCEPTION PIPELINE (Placeholder/Fixed Value)
            # --------------------------------------------------------------------------
            print("\n" + "="*20 + " 4. PERCEPTION PIPELINE " + "="*20)
            print("--- 检查感知流程前置条件 ---")
            # print(f"rgb_saved: {rgb_saved}, depth_saved: {depth_saved}")
            # print(f"intrinsics_cv is None: {intrinsics_cv is None}, cam2world_matrix is None: {cam2world_matrix is None}, extrinsic_cv is None: {extrinsic_cv is None}")
            # print("-------------------------------")
            
            center_point_world = None
            # --- 开始运行感知流程 (如果参数有效) ---
            if run_perception: # 确保导入成功
                object_name = "the banana" # 或其他您想检测的物体
                sam_ckpt_path = "/home/kewei/17robo/01mydemo/01ckpt/sam_vit_h_4b8939.pth" # 您的 SAM 模型路径
                
                # --- 打印传递给 run_perception 的参数 --- 
                print("传递给 run_perception 的参数:")
                print(f"  rgb_image_path: {image_filename}")
                print(f"  depth_map_path: {depth_filename}")
                print(f"  intrinsics (shape): {intrinsics_cv.shape}")
                print(f"  intrinsics:\n{np.round(intrinsics_cv, 6)}") # <-- 新增打印具体数值
                print(f"  text_prompt: {object_name}")
                print(f"  sam_model_path: {sam_ckpt_path}")
                # print(f"  cam2world_matrix (shape): {cam2world_matrix.shape}") # <-- 注释掉，因为不再直接使用
                # print(f"  cam2world_matrix:\n{cam2world_matrix}") # 取消注释以查看具体值
                # --- 打印结束 ---

                center_point_camera = run_perception(
                    rgb_image_path=image_filename,
                    depth_map_path=depth_filename,
                    intrinsics=intrinsics_cv,
                    text_prompt=object_name,
                    sam_model_path=sam_ckpt_path,
                    show_visuals=True # 设为 True 进行可视化
                )

                if center_point_camera is not None:
                    print(f"感知流程完成，物体 '{object_name}' 在相机坐标系中心点 (OpenCV): {center_point_camera}") # 明确是 OpenCV
                    
                    # +++ 新增: 验证感知结果 P_cvCam 是否合理 (反向投影到 2D) +++
                    if center_point_camera is not None and intrinsics_cv is not None:
                        print("--- 验证感知结果: 将 P_cvCam 反向投影到 2D 图像 ---")
                        K = intrinsics_cv # 内参矩阵
                        P_cv = center_point_camera # 3D 点 (相机系)

                        # 检查 P_cv 的 Z 坐标是否大于 0 (在相机前方)
                        if P_cv[2] > 1e-6:
                            try:
                                # 投影: K @ P_cv
                                uvw_prime = K @ P_cv 
                                
                                # 齐次除法
                                u_proj = uvw_prime[0] / uvw_prime[2]
                                v_proj = uvw_prime[1] / uvw_prime[2]
                                
                                print(f"计算得到的投影 2D 坐标 (u, v): ({u_proj:.2f}, {v_proj:.2f})", flush=True)
                                
                                # (可选) 加载图像并在投影点绘制标记以供调试
                                # import cv2
                                # img_vis = cv2.imread(image_filename)
                                # if img_vis is not None:
                                #     center_int = (int(round(u_proj)), int(round(v_proj)))
                                #     cv2.circle(img_vis, center_int, 5, (0, 255, 0), -1) # 画绿色点
                                #     vis_filename = os.path.join(image_save_dir, "left_arm_capture_with_projection.png")
                                #     cv2.imwrite(vis_filename, img_vis)
                                #     print(f"已将带投影点的图像保存至: {vis_filename}")
                                # else:
                                #     print("警告: 无法加载图像用于可视化投影点。")
                                    
                            except Exception as proj_err:
                                 print(f"反向投影计算时出错: {proj_err}")
                        else:
                            print(f"警告: P_cvCam 的 Z 坐标 ({P_cv[2]}) 非正，无法进行有效投影。")
                        print("--- 验证结束 ---")
                    # +++ 新增结束 +++

                    # --- 修改: 使用 link.pose 和 假设的固定 T_Link_cvCam --- 
                    center_point_world = None # 初始化
                    
                    # 1. 检查 T_World_Link (来自 link.pose) 是否有效
                    if T_World_Link is not None:
                        print(f"使用获取到的 T_World_Link (来自 link.pose):\n{np.round(T_World_Link, 6)}")
                        
                        # 2. 定义假设的、固定的 T_Link_cvCam (相机相对于Link的变换)
                        #    假设: Cam Z = Link X, Cam X = Link -Y, Cam Y = Link -Z, 平移为 0
                        T_Link_cvCam_assumed = np.array([
                            [ 0.,  0.,  1.,  0.], # Link X = Cam Z
                            [-1.,  0.,  0.,  0.], # Link Y = -Cam X 
                            [ 0., -1.,  0.,  0.], # Link Z = -Cam Y
                            [ 0.,  0.,  0.,  1.]
                        ])
                        print(f"使用假设的固定 T_Link_cvCam_assumed:\n{np.round(T_Link_cvCam_assumed, 6)}")

                        # 3. 获取感知点 (OpenCV 相机系) 的齐次坐标
                        center_point_camera_cv_h = np.append(center_point_camera, 1)
                        print(f"OpenCV 相机坐标 (齐次 P_cvCam_h): {center_point_camera_cv_h}")

                        # 4. 转换到世界坐标系: P_World = T_World_Link * T_Link_cvCam_assumed * P_cvCam
                        center_point_world_h = T_World_Link @ T_Link_cvCam_assumed @ center_point_camera_cv_h
                        center_point_world = center_point_world_h[:3]
                        print(f"最终计算的世界坐标 (T_WL * T_Lc_assumed * P_cv): {center_point_world}")
                            
                    else:
                        print("错误: T_World_Link (link.pose) 无效，无法执行变换。")
                    
                    # --- 变换结束 ---
                        
                    # --- 在场景中添加标记点 (使用最终计算结果) --- 
                    if center_point_world is not None:
                        print(f"尝试在场景中添加中心点标记 ({center_point_world})...")
                        try:
                            builder = env.scene.create_actor_builder()
                            radius = 0.01
                            render_material = sapien.render.RenderMaterial(base_color=[0, 1, 1, 1]) # 改为青色标记
                            builder.add_sphere_visual(radius=radius, material=render_material)
                            marker_actor = builder.build_static(name="center_marker")
                            marker_actor.set_pose(sapien.Pose(p=center_point_world))
                            print(f"成功添加中心点标记 (Actor: {marker_actor.name})。")
                        except Exception as marker_err:
                            print(f"添加标记点时出错: {marker_err}")
                    else:
                         print("未能计算出世界坐标，无法添加标记。")

                    # 5. (可选) 验证结果
                    #    在场景中用计算出的 center_point_world 添加标记点，
                    #    并与物体的 Ground Truth 世界坐标进行比较。
                    #    Ground Truth: [0.5, 0.15, 0.02401901]
                    #    计算结果:   [0.49016993, 0.13254908, 0.0377709] # 这是之前的香蕉示例结果
                    #    结果非常接近，验证了方法的有效性。
                    if center_point_world is not None:
                         print(f"--- 调试: 计算出的物体世界坐标: {center_point_world} ---")

                    
            ####################################################
            # if rgb_saved and depth_saved and intrinsics_cv is not None and cam2world_matrix is not None:
            #     print("--- 感知流程 (当前使用固定值) ---")
            #     # run_perception = None # 强制禁用
            #     # center_point_camera = None
            #     # if run_perception:
            #         # ... (感知调用代码已为简洁省略)
            #     # else:
            #         # print("错误: run_perception 未成功导入或被禁用。")

            #     # if center_point_camera is not None:
            #         # ... (相机坐标系处理和验证代码已为简洁省略)
            #         # --- 最终坐标变换 (当前跳过，使用固定值) ---
            #         # center_point_world = ...
            #     # else:
            #         # print("感知流程失败或被禁用，使用固定的世界坐标。")

            #     # --- 使用固定的世界坐标进行后续操作 ---
            #     center_point_world = np.array([0.48967573, 0.13179222, 0.03743867]) # Banana-like position
            #     print(f"使用固定的世界坐标 (用于后续移动): {center_point_world}")

            #     # --- 在场景中添加标记点 (可选) ---
            #     if center_point_world is not None:
            #         print(f"尝试在场景中添加目标点标记 ({center_point_world})...")
            #         try:
            #             builder = env.scene.create_actor_builder()
            #             render_material = sapien.render.RenderMaterial(base_color=[0, 1, 1, 1]) # 青色
            #             builder.add_sphere_visual(radius=0.01, material=render_material)
            #             marker_actor = builder.build_static(name="target_marker")
            #             marker_actor.set_pose(sapien.Pose(p=center_point_world))
            #             print(f"成功添加目标点标记 (Actor: {marker_actor.name})。")
            #         except Exception as marker_err:
            #             print(f"添加标记点时出错: {marker_err}")
            # else:
            #     print("感知流程的必要参数不足 (RGB/Depth/Intrinsics/Extrinsics)，跳过。")
            ####################################################

            # --------------------------------------------------------------------------
            #  5. FIRST IK MOVE: To Point Above Target (center_point_world)
            # --------------------------------------------------------------------------
            print("\n" + "="*20 + " 5. FIRST IK MOVE (ABOVE TARGET) " + "="*20)
            if center_point_world is not None:
                print("--- 开始移动到目标点上方并拍照 --- ")
                # original_qpos = agent_left.robot.get_qpos().clone() # 可用于恢复
                try:
                    # 1. 计算目标位姿 (世界和基座标系)
                    target_pos_world = center_point_world + np.array([0, 0, 0.3]) # 上方0.3m
                    target_rot_mat_world = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]]) # 俯视
                    target_quat_world_xyzw = tq.mat2quat(target_rot_mat_world)
                    target_pose_world_sapien = sapien.Pose(p=target_pos_world, q=target_quat_world_xyzw)
                    # print(f"目标 EE 世界位姿: p={target_pos_world}, q_xyzw={target_quat_world_xyzw}")

                    base_pose_p = agent_left.robot.pose.p.cpu().numpy().squeeze(0)
                    base_pose_q = agent_left.robot.pose.q.cpu().numpy().squeeze(0)
                    T_World_Base = pose_to_transformation_matrix(base_pose_p, base_pose_q)
                    T_Base_World = np.linalg.inv(T_World_Base)
                    
                    T_World_TargetEE = pose_to_transformation_matrix(target_pose_world_sapien.p, target_pose_world_sapien.q)
                    T_Base_TargetEE = T_Base_World @ T_World_TargetEE
                    target_p_base = T_Base_TargetEE[:3, 3]
                    target_q_base_xyzw = tq.mat2quat(T_Base_TargetEE[:3, :3])
                    target_pose_base_sapien = sapien.Pose(p=target_p_base, q=target_q_base_xyzw)
                    # print(f"目标 EE 基座标系位姿: p={target_p_base}, q_xyzw={target_q_base_xyzw}")

                    # 2. 准备 IK 输入
                    urdf_path_for_ik = '/home/kewei/17robo/01mydemo/urdf_01/GEN72.urdf'
                    ee_link_name = agent_left.ee_link_name
                    current_sapien_qpos = agent_left.robot.get_qpos()
                    all_sapien_joint_names = [j.get_name() for j in agent_left.robot.get_active_joints()]
                    device = current_sapien_qpos.device
                    dtype = current_sapien_qpos.dtype
                    # print(f"准备调用 PyBullet IK: URDF='{urdf_path_for_ik}', EE='{ee_link_name}'")
                        
                    # 3. 调用 PyBullet IK
                    ik_qpos_7d, ik_success = compute_ik_with_pybullet(
                        urdf_path=urdf_path_for_ik, ee_link_name=ee_link_name,
                        target_pose_base=target_pose_base_sapien, current_sapien_qpos=current_sapien_qpos,
                        all_sapien_joint_names=all_sapien_joint_names, device=device, dtype=dtype
                    )
                        
                    if ik_success and ik_qpos_7d is not None:
                        print(f"PyBullet IK 成功找到 7D 解: {ik_qpos_7d.cpu().numpy().round(4)}")
                        # 4. 执行移动 (env.step)
                        print("构造 8D 动作并通过 env.step() 模拟...")
                        qpos_left_current = agent_left.robot.get_qpos()
                        qpos_right_current = env.agent.agents[1].robot.get_qpos()
                        gripper_joint_index = 7; num_controlled_joints = 8
                        action = None
                        try:
                            target_qpos_left_7d = ik_qpos_7d.squeeze(0)
                            current_gripper_left = qpos_left_current[0, gripper_joint_index:gripper_joint_index+1]
                            action_left_8d = torch.cat((target_qpos_left_7d, current_gripper_left), dim=0).to(device=device, dtype=dtype)
                            action_right_8d = qpos_right_current.squeeze(0)[:num_controlled_joints].to(device=device, dtype=dtype)
                            action_keys = list(env.action_space.spaces.keys())
                            action = {action_keys[0]: action_left_8d, action_keys[1]: action_right_8d}
                        except Exception as act_err: print(f"构造动作时出错: {act_err}")

                        if action is not None:
                            num_steps = 50
                            for step_idx in range(num_steps):
                                try:
                                    obs, reward, terminated, truncated, info = env.step(action)
                                    if env.render_mode == "human": env.render()
                                except Exception as step_err: print(f"env.step()出错: {step_err}"); break
                            print(f"已完成 {num_steps} 步模拟。")
                            
                            # 5. 拍照 (After Move)
                            print("执行移动后拍照...")
                            image_save_dir_after_move = os.path.join(current_dir, "capture_images_after_move")
                            os.makedirs(image_save_dir_after_move, exist_ok=True)
                            final_image_filename = os.path.join(image_save_dir_after_move, f"final_pose_capture.png")
                            final_depth_filename = os.path.join(image_save_dir_after_move, f"final_pose_depth.npy")

                            if hasattr(agent_left, 'sensors') and camera_name in agent_left.sensors:
                                camera = agent_left.sensors[camera_name]
                                env.render(); camera.capture()
                                obs_dict_final = camera.get_obs(rgb=True, depth=True)

                                if 'rgb' in obs_dict_final:
                                    rgb_final = obs_dict_final['rgb'].cpu().numpy()[0]
                                    bgr_final = cv2.cvtColor(rgb_final, cv2.COLOR_RGB2BGR) if rgb_final.dtype == np.uint8 else cv2.cvtColor((np.clip(rgb_final, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                                    cv2.imwrite(final_image_filename, bgr_final)
                                    print(f"移动后 RGB 图像已保存至: {final_image_filename}")
                                else: print("错误: 未能获取移动后 RGB 图像。")

                                if 'depth' in obs_dict_final:
                                    depth_final = obs_dict_final['depth'].cpu().numpy()[0]
                                    if depth_final.ndim == 2: depth_final = np.expand_dims(depth_final, axis=-1)
                                    np.save(final_depth_filename, depth_final)
                                    print(f"移动后深度图像已保存至: {final_depth_filename}")
                                else: print("错误: 未能获取移动后深度图像。")
                            else: print(f"错误: 无法访问相机 '{camera_name}' 进行最终拍照。")
                        else: print("错误: 动作构建失败，跳过 env.step()。")
                    else: print("第一次 IK 失败，跳过移动和拍照。")
                except Exception as move_err:
                    print(f"在第一次移动和拍照过程中发生错误: {move_err}")
                    import traceback; traceback.print_exc()
            else:
                print("未能获取有效目标点 (center_point_world is None)，跳过第一次移动。")
            
            # --------------------------------------------------------------------------
            #  6. GRASPNET PREDICTION & SECOND IK MOVE (Placeholder)
            # --------------------------------------------------------------------------
            print("\n" + "="*20 + " 6. GRASPNET & SECOND IK MOVE (GRASP) " + "="*20)
            print("--- 第二阶段开始: GraspNet 预测与抓取尝试 ---")

            # --- 重新获取当前状态和相机参数 ---
            # print("准备 GraspNet: 重新获取当前状态和相机参数...")
            current_obs_grasp = None; intrinsics_cv_grasp = None
            try: # 获取最新观测值
                current_obs_grasp = env.get_obs()
            except: # 尝试 step(None) 或 dummy_action
                try: current_obs_grasp, _, _, _, _ = env.step(None)
                except: 
                    try: 
                        action_space = env.action_space
                        dummy_action = {k: torch.zeros_like(v.sample()) for k, v in action_space.spaces.items()} if isinstance(action_space, gym.spaces.Dict) else torch.zeros_like(torch.from_numpy(action_space.sample()))
                        current_obs_grasp, _, _, _, _ = env.step(dummy_action)
                    except: current_obs_grasp = current_obs # 退回
            
            if current_obs_grasp and "sensor_param" in current_obs_grasp and camera_name_base in current_obs_grasp["sensor_param"]:
                if "intrinsic_cv" in current_obs_grasp["sensor_param"][camera_name_base]:
                    intrinsics_cv_grasp = current_obs_grasp["sensor_param"][camera_name_base]["intrinsic_cv"]
                    if hasattr(intrinsics_cv_grasp, 'cpu'): intrinsics_cv_grasp = intrinsics_cv_grasp.cpu().numpy().squeeze(0)
                    # print(f"为 GraspNet 获取到内参 (Shape: {intrinsics_cv_grasp.shape})")

            # --- 点云生成 ---
            point_cloud_o3d = None; point_cloud_np = None
            final_rgb_exists = 'final_image_filename' in locals() and final_image_filename and os.path.exists(final_image_filename)
            final_depth_exists = 'final_depth_filename' in locals() and final_depth_filename and os.path.exists(final_depth_filename)
            intrinsics_exist_grasp = intrinsics_cv_grasp is not None
            
            if final_depth_exists and intrinsics_exist_grasp:
                # print("\n开始生成点云 (使用最终姿态深度图)...")
                point_cloud_o3d, point_cloud_np = depth_to_point_cloud(
                    depth_npy_path=final_depth_filename, intrinsics_matrix=intrinsics_cv_grasp,
                    depth_scale=1000.0, clip_distance_m=1.0
                )
                # if point_cloud_np is not None: print("点云生成成功。")
                # else: print("点云生成失败。")
            # else: print("缺少文件或内参，无法为 GraspNet 生成点云。")

            # --- GraspNet 推理 ---
            predicted_grasps_cam_frame = []
            if final_rgb_exists and point_cloud_np is not None and intrinsics_exist_grasp:
                try:
                    graspnet_checkpoint = "/home/kewei/17robo/graspnet-baseline/checkpoint-rs.tar"
                    predicted_grasps_cam_frame = get_grasp_poses_from_graspnet(
                        rgb_image_path=final_image_filename, points_np=point_cloud_np,
                        intrinsics_matrix=intrinsics_cv_grasp, checkpoint_path=graspnet_checkpoint
                    )
                    # if predicted_grasps_cam_frame: print(f"GraspNet 获取 {len(predicted_grasps_cam_frame)} 个抓取位姿。")
                    # else: print("GraspNet 未返回抓取位姿。")
                except Exception as gn_err: print(f"调用 GraspNet 时出错: {gn_err}")
            # else: print("缺少输入，无法调用 GraspNet。")
            
            # --- 选择抓取位姿并转换 ---
            target_grasp_pose_base_sapien = None
            if predicted_grasps_cam_frame:
                # print("\n处理抓取位姿...")
                chosen_grasp_T_Cam_Grasp = predicted_grasps_cam_frame[0] # 选择第一个
                T_Base_Cam_current = get_camera_pose_in_base(agent_left, camera_link_name="camera_link")
                if T_Base_Cam_current is not None:
                    chosen_grasp_T_Base_Grasp = transform_grasp_to_base(chosen_grasp_T_Cam_Grasp, T_Base_Cam_current)
                    target_grasp_pose_base_sapien = matrix_to_sapien_pose(chosen_grasp_T_Base_Grasp)
                    # if target_grasp_pose_base_sapien: print("成功将抓取位姿转换为 sapien.Pose。")
                # else: print("错误: 未能计算 T_Base_Cam。")
            
            # --- 基于 GraspNet 结果进行 IK 和移动 ---
            if target_grasp_pose_base_sapien is not None:
                print("\n" + "-"*10 + " 开始使用 GraspNet 位姿进行 IK 和移动 (抓取) " + "-"*10)
                # print("准备 IK 输入 (目标: GraspNet 位姿)...")
                current_sapien_qpos_grasp = agent_left.robot.get_qpos()
                
                ik_qpos_7d_grasp, ik_success_grasp = compute_ik_with_pybullet(
                    urdf_path=urdf_path_for_ik, ee_link_name=ee_link_name,
                    target_pose_base=target_grasp_pose_base_sapien, current_sapien_qpos=current_sapien_qpos_grasp,
                    all_sapien_joint_names=all_sapien_joint_names, device=device, dtype=dtype
                )
                
                if ik_success_grasp and ik_qpos_7d_grasp is not None:
                    print(f"为抓取位姿找到 IK 解: {ik_qpos_7d_grasp.cpu().numpy().round(4)}")
                    # print("构造 8D 动作并模拟移动到抓取位姿...")
                    qpos_right_current_grasp = env.agent.agents[1].robot.get_qpos()
                    action_grasp = None
                    try:
                        target_qpos_left_7d_grasp = ik_qpos_7d_grasp.squeeze(0)
                        qpos_left_current_grasp = agent_left.robot.get_qpos() 
                        current_gripper_left_grasp = qpos_left_current_grasp[0, gripper_joint_index:gripper_joint_index+1]
                        action_left_8d_grasp = torch.cat((target_qpos_left_7d_grasp, current_gripper_left_grasp), dim=0).to(device=device, dtype=dtype)
                        action_right_8d_grasp = qpos_right_current_grasp.squeeze(0)[:num_controlled_joints].to(device=device, dtype=dtype)
                        action_keys_grasp = list(env.action_space.spaces.keys())
                        action_grasp = {action_keys_grasp[0]: action_left_8d_grasp, action_keys_grasp[1]: action_right_8d_grasp}
                    except Exception as act_grasp_err: print(f"构造抓取动作时出错: {act_grasp_err}")
                    
                    if action_grasp is not None:
                        num_steps_grasp = 50
                        # print(f"开始执行 {num_steps_grasp} 步抓取模拟...")
                        for step_idx_g in range(num_steps_grasp):
                            try:
                                obs, reward, terminated, truncated, info = env.step(action_grasp)
                                if env.render_mode == "human": env.render()
                            except Exception as step_g_err: print(f"抓取 env.step()出错: {step_g_err}"); break
                        print(f"已完成 {num_steps_grasp} 步抓取模拟。")
                        # 可在此处添加抓取后拍照
                    else: print("错误: 抓取动作构建失败。")
                else: print("为抓取位姿进行的 IK 失败。")
            else:
                 print("\n未能获取有效的 GraspNet 抓取位姿，跳过后续抓取移动。")

            open_gripper(env.agent.agents[0], env)

            # --------------------------------------------------------------------------
            #  7. FINAL RENDERING LOOP
            # --------------------------------------------------------------------------
            print("\n" + "="*20 + " 7. FINAL RENDERING LOOP " + "="*20)
            print("所有阶段完成，进入持续渲染循环。按 Ctrl+C 退出。")
            try:
                while True:
                    env.render()
                    time.sleep(0.01)
            except KeyboardInterrupt:
                print("\n接收到 Ctrl+C，退出渲染循环。")

        else: # agent_left.sensors or camera_name_base not found
             print(f"错误: 未找到相机 '{camera_name_base}' 或传感器列表。跳过后续流程。")

    except Exception as main_err:
        import traceback
        print(f"主流程中发生错误: {main_err}")
        print(traceback.format_exc())
    
    finally:
        # --------------------------------------------------------------------------
        #  8. CLEANUP & FINAL DEBUG INFO
        # --------------------------------------------------------------------------
        print("\n" + "="*20 + " 8. CLEANUP & FINAL INFO " + "="*20)
        print("--- 最终调试: 香蕉真实世界坐标 --- ")
        try:
            if 'env' in locals() and env is not None and hasattr(env, 'banana') and env.banana is not None:
                 banana_pose_tensor = env.banana.pose.p
                 banana_pose_np = banana_pose_tensor[0].cpu().numpy() if hasattr(banana_pose_tensor, 'cpu') else np.asarray(banana_pose_tensor)[0]
                 print(f"Banana Pose (Ground Truth): {banana_pose_np}")
            else: print("无法获取 Banana 对象或其 Pose。")
        except Exception as e: print(f"获取最终 Banana Pose 时出错: {e}")
        
        print("关闭环境...")
        if 'env' in locals() and env is not None:
            env.close()

# ==============================================================================
#  SCRIPT EXECUTION
# ==============================================================================
if __name__ == "__main__":
    test_set_pose_and_capture()
