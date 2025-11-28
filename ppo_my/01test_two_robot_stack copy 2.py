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

# --- 路径设置 (GraspNet First) ---
current_dir = os.path.dirname(os.path.abspath(__file__)) # Should be ppo_my/
graspnet_baseline_dir = os.path.join(current_dir, 'graspnet-baseline')

# Add GraspNet related paths
if graspnet_baseline_dir not in sys.path:
    sys.path.append(graspnet_baseline_dir)
graspnet_models_dir = os.path.join(graspnet_baseline_dir, 'models')
if graspnet_models_dir not in sys.path:
    sys.path.append(graspnet_models_dir)
graspnet_utils_dir = os.path.join(graspnet_baseline_dir, 'utils')
if graspnet_utils_dir not in sys.path:
    sys.path.append(graspnet_utils_dir)
graspnet_api_dir = os.path.join(graspnet_baseline_dir, 'graspnetAPI')
if graspnet_api_dir not in sys.path:
    sys.path.append(graspnet_api_dir)
# Add pointnet2 and knn if they are structured as top-level dirs in graspnet-baseline
pointnet2_dir = os.path.join(graspnet_baseline_dir, 'pointnet2')
if pointnet2_dir not in sys.path:
    sys.path.append(pointnet2_dir)
knn_dir = os.path.join(graspnet_baseline_dir, 'knn')
if knn_dir not in sys.path:
    sys.path.append(knn_dir)

# --- 导入 GraspNet 相关模块 ---
try:
    import open3d as o3d
    from graspnet import GraspNet, pred_decode
    from graspnetAPI.grasp import GraspGroup # Assuming GraspGroup is in graspnetAPI/grasp.py
    from collision_detector import ModelFreeCollisionDetector
    from data_utils import CameraInfo, create_point_cloud_from_depth_image
    print("成功导入 GraspNet (CameraInfo, etc.) 相关模块")
except ImportError as e:
    print(f"导入 GraspNet (CameraInfo, etc.) 相关模块失败: {e}")
    print(f"Current sys.path for GraspNet debugging:")
    paths_to_check = [graspnet_baseline_dir, graspnet_models_dir, graspnet_utils_dir, graspnet_api_dir, pointnet2_dir, knn_dir]
    for pth_check in paths_to_check:
        exists = os.path.exists(pth_check)
        print(f"  - {pth_check} (Exists: {exists})")
        if exists and os.path.isdir(pth_check):
            print(f"    Contents: {os.listdir(pth_check)[:5]}") # Print some content
    for pth in sys.path:
        print(f"  - {pth}")
    import traceback
    traceback.print_exc()
    # sys.exit(1) # Uncomment if you want to halt on import error

# --- 导入自定义工具和模块 ---
from grasp_prediction_utils import (
    depth_to_point_cloud,
    get_grasp_poses_from_graspnet,
    get_camera_pose_in_base,
    transform_grasp_to_base,
    pose_to_transformation_matrix
)
from perception_pipeline import run_perception


from two_robot_stack_cube_env import TwoRobotStackCubeEnv

# --- 路径设置 (original) ---
# current_dir = os.path.dirname(os.path.abspath(__file__)) # already defined
if current_dir not in sys.path:
    sys.path.append(current_dir)

from helper import *


# ==============================================================================
#  HELPER FUNCTIONS
# ==============================================================================
def matrix_to_sapien_pose(matrix: np.ndarray) -> sapien.Pose:
    """Converts a 4x4 transformation matrix to sapien.Pose (p, q_wxyz)."""
    p = matrix[:3, 3]
    q_wxyz = tq.mat2quat(matrix[:3, :3]) # mat2quat returns w,x,y,z
    return sapien.Pose(p=p, q=q_wxyz)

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
            current_obs_grasp = None; intrinsics_cv_grasp = None
            final_rgb_image_for_graspnet = None
            final_depth_image_for_graspnet = None
            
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
                    intrinsics_cv_grasp_tensor = current_obs_grasp["sensor_param"][camera_name_base]["intrinsic_cv"]
                    if hasattr(intrinsics_cv_grasp_tensor, 'cpu'): 
                        intrinsics_cv_grasp = intrinsics_cv_grasp_tensor.cpu().numpy()
                        if intrinsics_cv_grasp.ndim == 3 and intrinsics_cv_grasp.shape[0] == 1:
                             intrinsics_cv_grasp = intrinsics_cv_grasp.squeeze(0)
                    else:
                        intrinsics_cv_grasp = np.array(intrinsics_cv_grasp_tensor)
                        if intrinsics_cv_grasp.ndim == 3 and intrinsics_cv_grasp.shape[0] == 1:
                             intrinsics_cv_grasp = intrinsics_cv_grasp.squeeze(0)
                    print(f"为 GraspNet 获取到内参 (Shape: {intrinsics_cv_grasp.shape})")

            # --- 加载 GraspNet 模型 ---
            print("加载 GraspNet 模型...")
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            graspnet_model = None
            try:
                graspnet_model = GraspNet(input_feature_dim=0, num_view=300, num_angle=12, num_depth=4, is_training=False)
                graspnet_model.to(device)
                
                # 构建到 checkpoint 的路径
                checkpoint_path = os.path.join(current_dir, 'logs', 'log_rs', 'checkpoint-rs.tar')
                
                if not os.path.exists(checkpoint_path):
                    print(f"错误: 找不到 GraspNet 权重文件 at {checkpoint_path}")
                    graspnet_model = None
                else:
                    checkpoint = torch.load(checkpoint_path, map_location=device)
                    graspnet_model.load_state_dict(checkpoint['model_state_dict'])
                    graspnet_model.eval()
                    print(f"GraspNet 模型加载完成，使用权重: {checkpoint_path}")
            except Exception as model_load_err:
                print(f"加载 GraspNet 模型时出错: {model_load_err}")
                import traceback; traceback.print_exc()
                graspnet_model = None

            # --- 点云生成 ---
            # point_cloud_o3d = None; point_cloud_np = None # 这些是旧的变量名，下面会重新生成
            target_grasp_pose_base_sapien = None # 初始化目标抓取位姿

            final_rgb_exists = 'final_image_filename' in locals() and final_image_filename and os.path.exists(final_image_filename)
            final_depth_exists = 'final_depth_filename' in locals() and final_depth_filename and os.path.exists(final_depth_filename)
            intrinsics_exist_grasp = intrinsics_cv_grasp is not None
            model_loaded = graspnet_model is not None
            
            if final_rgb_exists and final_depth_exists and intrinsics_exist_grasp and model_loaded:
                print("\n开始为 GraspNet 生成点云 (使用最终姿态的图像)...")
                try:
                    # 1. 加载图像
                    final_rgb_image_loaded = cv2.imread(final_image_filename) # BGR
                    if final_rgb_image_loaded is None:
                        print(f"错误: 无法从 {final_image_filename} 加载 RGB 图像。")
                        raise FileNotFoundError(f"无法加载 {final_image_filename}")
                    final_rgb_image_for_graspnet = cv2.cvtColor(final_rgb_image_loaded, cv2.COLOR_BGR2RGB) # RGB
                    
                    final_depth_image_loaded_mm = np.load(final_depth_filename) # 假设保存的是毫米单位
                    if final_depth_image_loaded_mm.ndim == 3 and final_depth_image_loaded_mm.shape[-1] == 1:
                        final_depth_image_loaded_mm = final_depth_image_loaded_mm.squeeze(-1)
                    
                    # 检查深度值范围来判断单位
                    depth_min, depth_max = final_depth_image_loaded_mm.min(), final_depth_image_loaded_mm.max()
                    print(f"  原始深度图: shape {final_depth_image_loaded_mm.shape}, dtype {final_depth_image_loaded_mm.dtype}, min {depth_min:.3f}, max {depth_max:.3f}")
                    
                    # 如果深度值在毫米范围 (通常 > 10)，转换为米
                    if depth_max > 10.0:
                        print(f"  检测到深度值似乎是毫米单位，转换为米...")
                        final_depth_image_for_graspnet = (final_depth_image_loaded_mm / 1000.0).astype(np.float32)
                        # 设置合适的有效深度范围 (米)
                        valid_depth_min, valid_depth_max = 0.01, 2.0
                        camera_scale = 1.0  # 因为已转换为米
                    else:
                        print(f"  深度值似乎已经是米单位...")
                        final_depth_image_for_graspnet = final_depth_image_loaded_mm.astype(np.float32)
                        # 设置合适的有效深度范围 (米)
                        valid_depth_min, valid_depth_max = 0.01, 2.0
                        camera_scale = 1.0
                    
                    print(f"  处理后深度图: min {final_depth_image_for_graspnet.min():.3f}, max {final_depth_image_for_graspnet.max():.3f}")

                    # 2. 点云生成和预处理 (类似第4节)
                    height_grasp, width_grasp = final_depth_image_for_graspnet.shape[:2]
                    fx_g, fy_g = intrinsics_cv_grasp[0, 0], intrinsics_cv_grasp[1, 1]
                    cx_g, cy_g = intrinsics_cv_grasp[0, 2], intrinsics_cv_grasp[1, 2]

                    camera_info_grasp = CameraInfo(width_grasp, height_grasp, fx_g, fy_g, cx_g, cy_g, scale=camera_scale)
                    cloud_grasp_cam = create_point_cloud_from_depth_image(final_depth_image_for_graspnet, camera_info_grasp, organized=True)
                    
                    # 颜色和深度有效性掩码
                    # final_rgb_image_for_graspnet 已经是 H,W,C (RGB, uint8 normally)
                    # 需要归一化到 float32 [0,1]
                    final_rgb_float = final_rgb_image_for_graspnet.astype(np.float32) / 255.0

                    valid_depth_mask_grasp = (final_depth_image_for_graspnet > valid_depth_min) & (final_depth_image_for_graspnet < valid_depth_max)
                    cloud_masked_grasp = cloud_grasp_cam[valid_depth_mask_grasp]
                    color_masked_grasp = final_rgb_float[valid_depth_mask_grasp]
                    
                    print(f"  有效深度范围: {valid_depth_min} ~ {valid_depth_max} 米")
                    print(f"  掩码前点云总数: {len(cloud_grasp_cam)}")
                    print(f"  掩码后点云数量: {len(cloud_masked_grasp)}")

                    if len(cloud_masked_grasp) == 0:
                        print("错误: GraspNet 的掩码后点云为空。")
                    else:
                        NUM_POINT_GRASP = 20000 
                        if len(cloud_masked_grasp) >= NUM_POINT_GRASP:
                            idxs_grasp = np.random.choice(len(cloud_masked_grasp), NUM_POINT_GRASP, replace=False)
                        else:
                            idxs1_g = np.arange(len(cloud_masked_grasp))
                            idxs2_g = np.random.choice(len(cloud_masked_grasp), NUM_POINT_GRASP - len(cloud_masked_grasp), replace=True) if len(cloud_masked_grasp) > 0 else []
                            idxs_grasp = np.concatenate([idxs1_g, idxs2_g], axis=0) if len(idxs2_g) > 0 or len(idxs1_g) > 0 else []


                        if len(idxs_grasp) > 0:
                            cloud_sampled_grasp_np = cloud_masked_grasp[idxs_grasp]
                            color_sampled_grasp_np = color_masked_grasp[idxs_grasp]

                            # 3. GraspNet 推理
                            # graspnet_model 和 device 应该从第4节继承
                            end_points_grasp = dict()
                            end_points_grasp['point_clouds'] = torch.from_numpy(cloud_sampled_grasp_np[np.newaxis].astype(np.float32)).to(device)
                            end_points_grasp['cloud_colors'] = torch.from_numpy(color_sampled_grasp_np[np.newaxis].astype(np.float32)).to(device)
                            
                            print("为抓取阶段执行 GraspNet 推理...")
                            with torch.no_grad():
                                end_points_pred_grasp = graspnet_model(end_points_grasp) # 使用已加载的 graspnet_model
                                grasp_preds_decoded_grasp = pred_decode(end_points_pred_grasp)
                            
                            if not grasp_preds_decoded_grasp or len(grasp_preds_decoded_grasp[0]) == 0:
                                print("GraspNet (抓取阶段) 未返回任何抓取预测。")
                                gg_final_to_visualize = None
                            else:
                                gg_final_raw = GraspGroup(grasp_preds_decoded_grasp[0].detach().cpu().numpy())
                                print(f"GraspNet (抓取阶段) 返回了 {len(gg_final_raw)} 个原始抓取。")

                                # 4. 碰撞检测
                                print("为抓取阶段的预测执行碰撞检测...")
                                mfcdetector_grasp = ModelFreeCollisionDetector(cloud_sampled_grasp_np, voxel_size=0.008)
                                collision_mask_grasp = mfcdetector_grasp.detect(gg_final_raw, approach_dist=0.03, collision_thresh=0.05)
                                gg_final_coll_free = gg_final_raw[~collision_mask_grasp]
                                print(f"碰撞检测后剩余 {len(gg_final_coll_free)} 个抓取。")

                                gg_final_processed = None
                                if len(gg_final_coll_free) > 0:
                                    gg_final_coll_free.nms() 
                                    gg_final_coll_free.sort_by_score()
                                    print(f"NMS 和排序后剩余 {len(gg_final_coll_free)} 个抓取。")
                                    gg_final_processed = gg_final_coll_free
                                elif len(gg_final_raw) > 0:
                                    print("碰撞检测后无抓取，尝试使用NMS和排序后的原始抓取。")
                                    gg_final_raw.nms()
                                    gg_final_raw.sort_by_score()
                                    gg_final_processed = gg_final_raw
                                
                                gg_final_to_visualize = gg_final_processed # 用于可选的可视化
                                
                                # 5. 选择抓取并转换到基座标系
                                if gg_final_processed and len(gg_final_processed) > 0:
                                    print("选择最佳抓取并转换为基座标系...")
                                    best_grasp_cam_frame = gg_final_processed[0] # Grasp 对象
                                    
                                    # 构建 T_Cam_Grasp (4x4 matrix in camera frame)
                                    T_Cam_Grasp = np.eye(4)
                                    T_Cam_Grasp[:3,:3] = best_grasp_cam_frame.rotation_matrix
                                    T_Cam_Grasp[:3, 3] = best_grasp_cam_frame.translation
                                    print(f"  选定抓取 (相机坐标系): T={best_grasp_cam_frame.translation}, R=\n{best_grasp_cam_frame.rotation_matrix}")

                                    # 获取 T_Base_CamOptical
                                    #   T_Base_CamOptical = inv(T_World_Base) @ T_World_CamOptical
                                    robot_base_pose_world = agent_left.robot.pose # sapien.Pose
                                    
                                    # 确保正确提取位置和四元数数据
                                    base_p = robot_base_pose_world.p
                                    base_q = robot_base_pose_world.q
                                    if hasattr(base_p, 'cpu'):
                                        base_p = base_p.cpu().numpy()
                                    if hasattr(base_q, 'cpu'):
                                        base_q = base_q.cpu().numpy()
                                    # 确保是正确的形状
                                    if base_p.ndim > 1:
                                        base_p = base_p.squeeze()
                                    if base_q.ndim > 1:
                                        base_q = base_q.squeeze()
                                    
                                    print(f"  机器人基座位姿: p={base_p}, q={base_q} (shapes: {base_p.shape}, {base_q.shape})")
                                    
                                    T_World_Base_matrix = pose_to_transformation_matrix(base_p, base_q)
                                    T_Base_World_matrix = np.linalg.inv(T_World_Base_matrix)
                                    
                                    # 获取相机位姿的正确方式
                                    # 方法1: 尝试通过相机实体获取位姿
                                    try:
                                        # 如果相机是挂载在某个actor上的，获取该actor的位姿
                                        camera_entity = agent_left.sensors[camera_name_base]
                                        if hasattr(camera_entity, 'get_pose'):
                                            cam_optical_pose_world = camera_entity.get_pose()
                                        elif hasattr(camera_entity, 'entity') and hasattr(camera_entity.entity, 'get_pose'):
                                            cam_optical_pose_world = camera_entity.entity.get_pose()
                                        else:
                                            # 如果无法直接获取，尝试通过机器人的link获取相机位姿
                                            # 假设相机挂载在某个特定的link上
                                            # 这里需要根据实际的机器人配置来确定相机位置
                                            print("  警告: 无法直接获取相机位姿，使用机器人末端位姿作为近似...")
                                            # 使用机器人的某个link作为相机位姿的参考
                                            # 需要根据实际情况调整这个link名称
                                            try:
                                                # 尝试获取末端执行器位姿作为相机位姿的近似
                                                ee_link = agent_left.robot.get_link_by_name(ee_link_name)
                                                cam_optical_pose_world = ee_link.get_pose()
                                                print(f"  使用末端执行器 {ee_link_name} 位姿作为相机位姿近似")
                                            except:
                                                # 最后的备选方案：使用机器人基座位姿加上一个偏移
                                                print("  使用机器人基座位姿加固定偏移作为相机位姿")
                                                base_to_cam_offset = np.array([0.0, 0.0, 0.1])  # 假设相机在基座上方10cm
                                                cam_p = base_p + base_to_cam_offset
                                                cam_q = base_q  # 使用相同朝向
                                                cam_optical_pose_world = sapien.Pose(p=cam_p, q=cam_q)
                                        
                                        # 确保正确提取相机位置和四元数数据
                                        cam_p = cam_optical_pose_world.p
                                        cam_q = cam_optical_pose_world.q
                                        if hasattr(cam_p, 'cpu'):
                                            cam_p = cam_p.cpu().numpy()
                                        if hasattr(cam_q, 'cpu'):
                                            cam_q = cam_q.cpu().numpy()
                                        # 确保是正确的形状
                                        if cam_p.ndim > 1:
                                            cam_p = cam_p.squeeze()
                                        if cam_q.ndim > 1:
                                            cam_q = cam_q.squeeze()
                                        
                                        print(f"  相机光学位姿: p={cam_p}, q={cam_q} (shapes: {cam_p.shape}, {cam_q.shape})")
                                        
                                    except Exception as cam_pose_err:
                                        print(f"  获取相机位姿时出错: {cam_pose_err}")
                                        # 使用机器人基座位姿加固定偏移作为备用方案
                                        print("  使用机器人基座位姿加固定偏移作为备用相机位姿")
                                        base_to_cam_offset = np.array([0.0, 0.0, 0.1])
                                        cam_p = base_p + base_to_cam_offset
                                        cam_q = base_q
                                    
                                    T_World_CamOptical_matrix = pose_to_transformation_matrix(cam_p, cam_q)
                                    
                                    T_Base_CamOptical_matrix = T_Base_World_matrix @ T_World_CamOptical_matrix
                                    
                                    # 计算 T_Base_Grasp
                                    T_Base_Grasp_matrix = T_Base_CamOptical_matrix @ T_Cam_Grasp
                                    
                                    target_grasp_pose_base_sapien = matrix_to_sapien_pose(T_Base_Grasp_matrix)
                                    print(f"  转换后目标抓取 (基座标系): p={target_grasp_pose_base_sapien.p}, q={target_grasp_pose_base_sapien.q}")
                                    
                                    # 可选：可视化最终选定的抓取和点云
                                    if 'o3d' in globals() and cloud_sampled_grasp_np is not None: # 检查 o3d 是否已导入
                                        print("可视化最终选定的抓取和点云 (抓取阶段)...")
                                        o3d_cloud_grasp = o3d.geometry.PointCloud()
                                        o3d_cloud_grasp.points = o3d.utility.Vector3dVector(cloud_sampled_grasp_np)
                                        o3d_cloud_grasp.colors = o3d.utility.Vector3dVector(color_sampled_grasp_np)
                                        
                                        grasp_to_show_o3d = best_grasp_cam_frame.to_open3d_geometry()
                                        
                                        # 创建坐标系以显示相机位姿和抓取位姿
                                        cam_frame_vis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0,0,0])
                                        
                                        # 可视化时，所有物体都应在同一坐标系（例如相机坐标系）
                                        # 点云和抓取本身是在相机坐标系
                                        o3d.visualization.draw_geometries([o3d_cloud_grasp, grasp_to_show_o3d, cam_frame_vis],
                                                                          window_name="GraspNet Prediction (Camera Frame)")
                                else:
                                    print("GraspNet 处理后未找到有效抓取。")
                                    target_grasp_pose_base_sapien = None # 确保清空
                        else: # idxs_grasp is empty
                            print("错误: GraspNet 的点云采样索引为空。")
                            target_grasp_pose_base_sapien = None
                
                except FileNotFoundError as fnf_err:
                    print(f"文件错误导致 GraspNet 无法执行 (抓取阶段): {fnf_err}")
                    target_grasp_pose_base_sapien = None
                except Exception as e_grasp_pipeline:
                    print(f"GraspNet 点云生成或推理过程中出错 (抓取阶段): {e_grasp_pipeline}")
                    import traceback; traceback.print_exc()
            # target_grasp_pose_base_sapien = None
            else: 
                missing_items = []
                if not final_rgb_exists:
                    missing_items.append("最终RGB图像文件")
                if not final_depth_exists:
                    missing_items.append("最终深度图像文件")
                if not intrinsics_exist_grasp:
                    missing_items.append("相机内参")
                if not model_loaded:
                    missing_items.append("GraspNet模型")
                
                print(f"缺少以下项目，无法为 GraspNet (抓取阶段) 生成点云或进行预测: {', '.join(missing_items)}")
                target_grasp_pose_base_sapien = None # 确保清空
            
            # --- 基于 GraspNet 结果进行 IK 和移动 ---
            # target_grasp_pose_base_sapien 变量现在由上面的 GraspNet 逻辑填充
            if target_grasp_pose_base_sapien is not None:
                print("\n" + "-"*10 + " 开始使用 GraspNet 位姿进行 IK 和移动 (抓取) " + "-"*10)
                
                # 首先打开夹爪，准备抓取
                print("在移动到抓取位姿前，尝试打开左臂夹爪...")
                open_gripper(agent_left, env, num_render_steps=10) # 使用 agent_left

                print("准备 IK 输入 (目标: GraspNet 位姿)...")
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

            # open_gripper(env.agent.agents[0], env) # 旧的 open_gripper 位置，已移到 IK 之前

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
