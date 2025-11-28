#!/usr/bin/env python3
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

# --- 新增: 导入感知模块 (稍后创建)
from perception_pipeline import run_perception # 取消注释当 perception_pipeline.py 创建后
# --- 新增结束 ---

# --- 新增: 辅助函数将 (p, q) 转换为 4x4 变换矩阵 ---
def pose_to_transformation_matrix(p, q):
    """将位置向量 p 和四元数 q 转换为 4x4 齐次变换矩阵。"""
    # 确保 p 是 (3,) 形状，q 是 (4,) 形状 [w, x, y, z]
    p = np.asarray(p).reshape(3)
    q = np.asarray(q).reshape(4)

    # 从四元数获取旋转矩阵
    R = tq.quat2mat(q) # 使用 transforms3d

    # 构建 4x4 变换矩阵
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T
# --- 新增结束 ---

# 添加必要的路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# 导入环境
try:
    from two_robot_stack_cube_env import TwoRobotStackCubeEnv
    print("成功导入双臂堆叠立方体环境")
except ImportError as e:
    print(f"导入环境失败: {e}")
    sys.exit(1)

def test_set_pose_and_capture():
    """设置左臂姿态，拍照并保持渲染"""
    print("创建环境...")
    # --- 修改: 使用 "rgb+depth" obs_mode ---
    # 这个模式应该提供处理后的 rgb 和 depth 图像，
    # 并且通常也会在 obs["sensor_param"] 中包含相机参数。
    # --- 修改: 尝试使用 raster 着色器看深度是否改善 ---
    # env = TwoRobotStackCubeEnv(render_mode="human", shader_dir="raster", obs_mode="rgb+depth") 
    # --- 恢复: 使用 rt-fast ---
    env = TwoRobotStackCubeEnv(render_mode="human", shader_dir="rt-fast", obs_mode="rgb+depth")
    # --- 修改结束 ---
    
    print("重置环境...")
    try:
        # 新版Gymnasium API
        obs, info = env.reset()
        print("使用新版Gymnasium API (返回obs, info)")
        # --- 删除: 不再在这里获取相机参数，因为它们会因手臂移动而失效 ---
        # left_agent_index = 0
        # camera_name_base = "hand_camera"
        # print(f"尝试获取相机 '{camera_name_base}' 的内参...")
        # try:
        #     if "sensor_param" in obs and isinstance(obs["sensor_param"], dict) and camera_name_base in obs["sensor_param"]:
        #         intrinsics_cv = obs["sensor_param"][camera_name_base]["intrinsic_cv"]
        #         # ... (其余删除的代码)
        # except Exception as e:
        #     print(f"从 obs 获取相机内参时出错: {e}")
        #     intrinsics_cv = None
        # try:
        #     if "sensor_param" in obs and isinstance(obs["sensor_param"], dict) and camera_name_base in obs["sensor_param"]:
        #         if "cam2world_gl" in obs["sensor_param"][camera_name_base]:
        #             cam2world_matrix = obs["sensor_param"][camera_name_base]["cam2world_gl"]
        #             # ... (其余删除的代码)
        # except Exception as e:
        #     print(f"从 obs 获取相机位姿时出错: {e}")
        #     cam2world_matrix = None
        # --- 删除结束 ---
        
    except ValueError:
        # 旧版API (可能不再适用，因为需要 obs)
        obs = env.reset()
        print("使用旧版API (仅返回obs)")

    # --- 添加: 手动设置左臂肘部角度 ---
    print("手动设置左臂初始姿态...")
    try:
        left_agent = env.agent.agents[0]
        # 获取当前关节位置 (qpos)
        qpos = left_agent.robot.get_qpos() # 返回的是 (1, N) 的张量，N是关节数

        # 计算目标角度 (向下旋转70度)
        elbow_joint_index = 5 # 假设肘部关节索引是3
        angle_offset = -70.0 * torch.pi / 180.0
        
        # 直接修改qpos张量中的值
        # 确保在正确的设备上操作 (与qpos一致)
        angle_offset_tensor = torch.tensor(angle_offset, device=qpos.device, dtype=qpos.dtype)
        
        # 检查 qpos 形状，通常是 [1, num_joints]
        if qpos.shape[0] == 1 and qpos.shape[1] > elbow_joint_index:
            # 获取当前肘部角度并加上偏移量
            current_elbow_qpos = qpos[0, elbow_joint_index]
            new_elbow_qpos = current_elbow_qpos + angle_offset_tensor
            
            # 检查是否超出关节限制 (可选但推荐)
            qlimits = left_agent.robot.get_qlimits() # 获取关节限制 [num_joints, 2]
            # --- 修正: 正确处理批处理维度 (假设形状是 [1, num_joints, 2]) ---
            lower_limit = qlimits[0, elbow_joint_index, 0]
            upper_limit = qlimits[0, elbow_joint_index, 1]
            # --- 修正结束 ---
            
            # 将新角度限制在范围内
            new_elbow_qpos_clamped = torch.clamp(new_elbow_qpos, lower_limit, upper_limit)
            
            # 更新 qpos 张量
            qpos[0, elbow_joint_index] = new_elbow_qpos_clamped
            
            # 设置新的关节位置
            left_agent.robot.set_qpos(qpos)
            
            # (可选) 步进一步模拟以应用更改 - 在拍照前建议步进一下
            env.scene.step() # 直接调用 scene.step() 可能更直接
            
            print(f"左臂关节 {elbow_joint_index} 已设置为目标角度 (限制在范围内)。")
            
            # --- 新增: 打印物体和桌子的世界 Z 坐标 --- 
            try:
                # --- 修改: 使用 [0, 2] 访问批处理后的 Z 坐标 ---
                banana_z = env.banana.pose.p[0, 2] if env.banana else 'N/A'
                table_z = env.table_scene.table.pose.p[0, 2] if hasattr(env, 'table_scene') and env.table_scene.table else 'N/A'
                # --- 修改结束 ---
                print(f"--- 调试: 物体世界 Z 坐标 --- Banana Z: {banana_z}, Table Z: {table_z}")
            except Exception as e:
                print(f"--- 调试: 获取物体 Z 坐标时出错: {e} ---")
            # --- 新增结束 ---
            
        else:
            print(f"错误：无法获取或设置左臂 qpos。Shape: {qpos.shape}, Index: {elbow_joint_index}")

    except Exception as e:
        import traceback
        print(f"设置左臂姿态时出错: {e}")
        print(traceback.format_exc())
    # --- 设置结束 ---

    # --- 添加: 拍照并保存左臂相机图像 ---
    print("尝试从左臂腕部相机拍照...")
    image_save_dir = os.path.join(current_dir, "capture_images") # 改个目录名
    os.makedirs(image_save_dir, exist_ok=True)
    image_filename = os.path.join(image_save_dir, f"left_arm_capture.png")
    depth_filename = os.path.join(image_save_dir, f"left_arm_depth.npy")
    camera_name = 'hand_camera' 
    agent_left = env.agent.agents[0]
    agent_id = "agent_0" # 左臂 ID

    # --- 新增: 用于存储相机参数和结果的变量 ---
    rgb_saved = False
    depth_saved = False
    # --- 新增结束 ---

    # --- 定义左臂相机基础名称 ---
    # left_agent_index = 0
    camera_name_base = "hand_camera"
    # camera_uid_left = f"{camera_name_base}_agent_{left_agent_index}" # 不再需要用这个作为 key
    # --- 定义结束 ---

    try:
        # --- 修改: 检查 agent.sensors 中是否存在 camera_name_base ---
        if hasattr(agent_left, 'sensors') and camera_name_base in agent_left.sensors:
            camera = agent_left.sensors[camera_name_base] # 使用基础名称获取相机对象
            print(f"正在捕获机器人 {agent_id} 手部相机 '{camera_name_base}' 图像和参数...") # 使用基础名称
            
            # 确保相机渲染是更新的
            env.render() # 先渲染一次确保相机视图更新
            camera.capture() # 捕获当前帧
            # --- 修改: 同时请求 RGB 和 Depth 数据 ---
            obs_dict = camera.get_obs(rgb=True, depth=True, segmentation=False)
            # --- 修改结束 ---

            # --- 获取内参和外参 (已移到 reset() 后处理 obs['sensor_param']) ---
            # --- 这里不再需要单独获取，因为已经从 obs 中获取 --- 

            if 'rgb' in obs_dict:
                rgb_image = obs_dict['rgb']
                if hasattr(rgb_image, 'cpu'):
                    rgb_image_np = rgb_image.cpu().numpy()
                else:
                    rgb_image_np = np.array(rgb_image)

                if rgb_image_np.ndim == 4 and rgb_image_np.shape[0] == 1: 
                    rgb_image_np = rgb_image_np[0]
                elif rgb_image_np.ndim != 3:
                    raise ValueError(f"机器人 {agent_id} 获取到的 RGB 图像维度不正确: {rgb_image_np.shape}")

                if rgb_image_np.dtype == np.uint8:
                    bgr_image = cv2.cvtColor(rgb_image_np, cv2.COLOR_RGB2BGR)
                else:
                    rgb_image_uint8 = (np.clip(rgb_image_np, 0, 1) * 255).astype(np.uint8)
                    bgr_image = cv2.cvtColor(rgb_image_uint8, cv2.COLOR_RGB2BGR)

                cv2.imwrite(image_filename, bgr_image)
                print(f"左臂手部相机 RGB 图像已保存至: {image_filename}")
                rgb_saved = True # 标记 RGB 已保存
            else:
                # --- 修改: 使用 camera_name_base 打印错误 ---
                print(f"错误: 未能从机器人 {agent_id} 相机 '{camera_name_base}' 的观测中获取 'rgb' 数据。")
            # --- 修改结束 ---

            if 'depth' in obs_dict:
                depth_image = obs_dict['depth']
                if hasattr(depth_image, 'cpu'):
                    depth_image_np = depth_image.cpu().numpy()
                else:
                    depth_image_np = np.array(depth_image)

                # 移除可能的批处理维度 (e.g., [1, H, W, 1] -> [H, W, 1])
                if depth_image_np.ndim == 4 and depth_image_np.shape[0] == 1:
                    depth_image_np = depth_image_np[0]
                elif depth_image_np.ndim != 3 or depth_image_np.shape[-1] != 1:
                     # 如果是 [H, W]，也调整为 [H, W, 1] 以保持一致性
                    if depth_image_np.ndim == 2:
                        depth_image_np = np.expand_dims(depth_image_np, axis=-1)
                    else:
                        raise ValueError(f"机器人 {agent_id} 获取到的深度图像维度不正确: {depth_image_np.shape}")

                # 深度数据通常是 uint16 或 int16 (毫米)
                # 保存为 .npy 文件以保留精度
                np.save(depth_filename, depth_image_np)
                print(f"左臂手部相机深度图像已保存至: {depth_filename} (格式: {depth_image_np.dtype}, 形状: {depth_image_np.shape}, 单位: 毫米)")
                depth_saved = True # 标记深度图已保存
            else:
                 print(f"错误: 未能从机器人 {agent_id} 相机 '{camera_name_base}' 的观测中获取 'depth' 数据。")
            # --- 修改结束 ---

            # --- 新增: 在拍照后、感知前获取最新的相机参数 ---
            print("在拍照后获取最新的观测值 (包含相机参数)... ")
            # 注意: env.get_obs() 通常是获取当前状态观测值的方法
            # 如果环境实现不同，可能需要调用 env.step(dummy_action) 或其他方法来刷新观测值
            try:
                current_obs = env.get_obs()
                print("成功调用 env.get_obs()")
            except AttributeError:
                print("警告: env.get_obs() 不可用，尝试调用 env.step() 获取新观测值。")
                # 如果没有 get_obs()，尝试用空动作步进一次来获取新的 obs
                # 注意: 这可能会意外地改变状态，如果环境不允许空动作
                try:
                     # 使用与环境动作空间匹配的虚拟动作
                     action_space = env.action_space
                     if isinstance(action_space, gym.spaces.Dict):
                         dummy_action = {k: torch.zeros_like(v.sample()) for k, v in action_space.spaces.items()} 
                     else: # 假设是 Box 或类似空间
                         dummy_action = torch.zeros_like(torch.from_numpy(action_space.sample()))
                     current_obs, _, _, _, info = env.step(dummy_action) 
                     print("通过 env.step(dummy_action) 获取了新的 obs。")
                except Exception as step_err:
                     print(f"尝试 env.step() 获取新 obs 失败: {step_err}")
                     current_obs = obs # 退回使用 reset 时的 obs (可能不准)
            except Exception as get_obs_err:
                print(f"调用 env.get_obs() 出错: {get_obs_err}")
                current_obs = obs # 退回

            # 从最新的观测值中提取参数
            intrinsics_cv = None
            cam2world_matrix = None # 这个是 T_Wgl_glCam (可能不再需要)
            extrinsic_cv = None # 新增：这个是 T_cvCam_Wstd
            camera_name_base = "hand_camera" # 确保与之前一致

            print(f"尝试从最新的观测值中提取 '{camera_name_base}' 的参数...")
            try:
                if "sensor_param" in current_obs and isinstance(current_obs["sensor_param"], dict) and camera_name_base in current_obs["sensor_param"]:
                    sensor_params = current_obs["sensor_param"][camera_name_base]
                    # 提取内参
                    if "intrinsic_cv" in sensor_params:
                        intrinsics_cv = sensor_params["intrinsic_cv"]
                        if hasattr(intrinsics_cv, 'cpu'): intrinsics_cv = intrinsics_cv.cpu().numpy()
                        if intrinsics_cv.ndim == 3 and intrinsics_cv.shape[0] == 1: intrinsics_cv = intrinsics_cv.squeeze(0)
                        print(f"从新 obs 获取到内参 (Shape: {intrinsics_cv.shape})")
                    else: print("警告: 新 obs 中未找到 'intrinsic_cv'")
                    
                    # 提取外参 (cam2world_gl - 不再直接用于最终变换，保留以备调试)
                    if "cam2world_gl" in sensor_params:
                        cam2world_matrix = sensor_params["cam2world_gl"]
                        if hasattr(cam2world_matrix, 'cpu'): cam2world_matrix = cam2world_matrix.cpu().numpy()
                        if cam2world_matrix.ndim == 3 and cam2world_matrix.shape[0] == 1: cam2world_matrix = cam2world_matrix.squeeze(0)
                        # print(f"从新 obs 获取到外参 cam2world_gl (Shape: {cam2world_matrix.shape})") # 可以注释掉
                    # else: print("警告: 新 obs 中未找到 'cam2world_gl'") # 注释掉，避免过多警告

                    # 新增: 提取 extrinsic_cv 
                    if "extrinsic_cv" in sensor_params:
                        extrinsic_cv = sensor_params["extrinsic_cv"]
                        if hasattr(extrinsic_cv, 'cpu'): extrinsic_cv = extrinsic_cv.cpu().numpy()
                        if extrinsic_cv.ndim == 3 and extrinsic_cv.shape[0] == 1: extrinsic_cv = extrinsic_cv.squeeze(0)
                        print(f"从新 obs 获取到外参 extrinsic_cv (Shape: {extrinsic_cv.shape})")
                    else:
                        print("警告: 新 obs 中未找到 'extrinsic_cv'")
                        extrinsic_cv = None # 确保失败时为 None

                    # +++ 新增调试：获取 camera_link 的真实世界位姿并比较 +++
                    try:
                        print(f"\n--- 调试: 验证 cam2world_matrix 是否为 camera_link/sensor 的世界位姿 ---")
                        camera_link_name = "camera_link" # 目标 Link 名称
                        camera_name_base = "hand_camera" # 相机传感器名称

                        # --- 修改: 尝试从相机传感器对象获取位姿 ---
                        ee_link_pose_truth = None
                        sensor_pose_available = False
                        if hasattr(agent_left, 'sensors') and camera_name_base in agent_left.sensors:
                            camera_sensor = agent_left.sensors[camera_name_base]
                            if hasattr(camera_sensor, 'pose'):
                                ee_link_pose_truth = camera_sensor.pose # 获取 sapien.Pose 对象
                                sensor_pose_available = True
                                print(f"成功从 camera_sensor '{camera_name_base}' 获取到 .pose 属性。")
                            else:
                                print(f"警告: camera_sensor '{camera_name_base}' 没有 .pose 属性。")
                        else:
                             print(f"警告: 未找到名为 '{camera_name_base}' 的相机传感器。")

                        if sensor_pose_available and ee_link_pose_truth is not None:
                            print(f"获取到 camera_sensor '{camera_name_base}' 的真实世界位姿 (Sapien Pose): p={ee_link_pose_truth.p}, q={ee_link_pose_truth.q}")
                                
                            # --- 修正: 确保从 tensor 转换 --- 
                            p_np = ee_link_pose_truth.p
                            q_np = ee_link_pose_truth.q
                            if hasattr(p_np, 'cpu'): p_np = p_np.cpu().numpy()
                            if hasattr(q_np, 'cpu'): q_np = q_np.cpu().numpy()
                            # 移除可能的批处理维度
                            if p_np.ndim > 1: p_np = p_np.squeeze(0) 
                            if q_np.ndim > 1: q_np = q_np.squeeze(0)
                                
                            T_World_EE_truth = pose_to_transformation_matrix(p_np, q_np) # 确保输入是 NumPy
                            print(f"转换得到的 T_World_EE_truth (来自 sensor.pose):\n{np.round(T_World_EE_truth, 6)}") # 打印真实位姿

                            if cam2world_matrix is not None:
                                print(f"\n对比 obs['sensor_param'] 中的 cam2world_matrix (假设为 T_World_EE):\n{np.round(cam2world_matrix, 6)}") # 打印 sensor_param 中的位姿

                                # 计算差值矩阵，看是否接近单位阵
                                if T_World_EE_truth.shape == (4, 4) and cam2world_matrix.shape == (4, 4):
                                    try:
                                        # 确保类型一致
                                        T_W_EE_truth_f64 = T_World_EE_truth.astype(np.float64)
                                        cam2world_f64 = cam2world_matrix.astype(np.float64)
                                             
                                        inv_T_W_EE_truth = np.linalg.inv(T_W_EE_truth_f64)
                                        diff_matrix = inv_T_W_EE_truth @ cam2world_f64
                                        print(f"\n差值矩阵 (sensor.pose)^-1 * cam2world_matrix (理想情况接近单位阵):\n{np.round(diff_matrix, 6)}")
                                        
                                        # 额外检查：反向相乘 diff_matrix_rev = cam2world^-1 * sensor.pose
                                        inv_cam2world = np.linalg.inv(cam2world_f64)
                                        diff_matrix_rev = inv_cam2world @ T_W_EE_truth_f64
                                        print(f"\n反向差值矩阵 cam2world^-1 * (sensor.pose) (理想情况接近单位阵):\n{np.round(diff_matrix_rev, 6)}")

                                    except np.linalg.LinAlgError:
                                        print("\n计算差值矩阵时求逆失败。")
                                else:
                                    print("\n矩阵形状不匹配，无法计算差值。")
                            else:
                                print("\ncam2world_matrix 未获取到，无法对比。")
                        else:
                             print(f"未能通过 sensor.pose 获取真实世界位姿。")

                    except AttributeError as attr_err:
                         print(f"--- 调试: 调用方法或访问属性时出错 (可能是 API 不匹配): {attr_err} ---") 
                    except Exception as debug_err:
                        import traceback
                        print(f"--- 调试: 获取或比较 camera 位姿时出错: {debug_err} ---")
                        print(traceback.format_exc())
                    print(f"--- 调试结束 ---\n")
                    # +++ 调试结束 +++

                    # +++ 新增: 尝试获取 camera_link 的世界位姿 +++
                    T_World_Link = None
                    try:
                        print("\n--- 调试: 尝试获取 camera_link 的世界位姿 ---")
                        target_link_name = "camera_link"
                        links = agent_left.robot.get_links()
                        camera_link_found = False
                        for link in links:
                            if link.name == target_link_name:
                                print(f"找到 Link: {link.name}")
                                if hasattr(link, 'pose'):
                                    link_pose = link.pose # 获取 sapien.Pose
                                    p_link = link_pose.p
                                    q_link = link_pose.q
                                    if hasattr(p_link, 'cpu'): p_link = p_link.cpu().numpy()
                                    if hasattr(q_link, 'cpu'): q_link = q_link.cpu().numpy()
                                    if p_link.ndim > 1: p_link = p_link.squeeze(0)
                                    if q_link.ndim > 1: q_link = q_link.squeeze(0)

                                    T_World_Link = pose_to_transformation_matrix(p_link, q_link)
                                    print(f"获取到 '{target_link_name}' 的世界位姿 (Sapien Pose): p={p_link}, q={q_link}")
                                    print(f"转换得到的 T_World_Link:\n{np.round(T_World_Link, 6)}")
                                    camera_link_found = True
                                else:
                                    print(f"警告: Link '{link.name}' 没有 .pose 属性。")
                                break # 找到后退出循环
                        if not camera_link_found:
                             print(f"错误: 未能在机器人 links 中找到名为 '{target_link_name}' 的 link。可用 links: {[l.name for l in links]}")
                             
                    except AttributeError as attr_err:
                         print(f"--- 调试: 调用 robot.get_links() 或 link.pose 时出错: {attr_err} ---")
                    except Exception as link_debug_err:
                        import traceback
                        print(f"--- 调试: 获取 link 位姿时出错: {link_debug_err} ---")
                        print(traceback.format_exc())
                    print("--- 调试结束 ---\n")
                    # +++ camera_link 位姿获取结束 +++

                else:
                    print(f"警告: 未能在新的 obs['sensor_param'] 中找到相机 '{camera_name_base}'。obs keys: {list(current_obs.keys())}")
                    if "sensor_param" in current_obs: print(f"sensor_param keys: {list(current_obs['sensor_param'].keys())}")
            except Exception as e:
                print(f"从新 obs 获取相机参数时出错: {e}")
            # --- 参数获取结束 ---

            # --- 修改: 检查参数是否成功获取，现在需要 extrinsic_cv ---
            print("--- 检查感知流程前置条件 ---")
            print(f"rgb_saved: {rgb_saved} (Type: {type(rgb_saved)})")
            print(f"depth_saved: {depth_saved} (Type: {type(depth_saved)})")
            print(f"intrinsics_cv is None: {intrinsics_cv is None} (Type: {type(intrinsics_cv)})")
            if intrinsics_cv is not None: print(f"intrinsics_cv Shape: {intrinsics_cv.shape}")
            print(f"cam2world_matrix is None: {cam2world_matrix is None} (Type: {type(cam2world_matrix)})")
            if cam2world_matrix is not None: print(f"cam2world_matrix Shape: {cam2world_matrix.shape}")
            print(f"extrinsic_cv is None: {extrinsic_cv is None} (Type: {type(extrinsic_cv)})")
            if extrinsic_cv is not None: print(f"extrinsic_cv Shape: {extrinsic_cv.shape}")
            print("-------------------------------")
            
            # --- 开始运行感知流程 (如果参数有效) ---
            if rgb_saved and depth_saved and intrinsics_cv is not None and cam2world_matrix is not None:
                print("--- 开始运行感知流程 ---")
                # --- 新增: 从 perception_pipeline 导入 run_perception --- 
                try:
                    from perception_pipeline import run_perception
                except ImportError as e:
                    print(f"无法导入 run_perception: {e}")
                    run_perception = None # 设为 None 以便后续检查
                # --- 新增结束 ---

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
                        try:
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
                        
                        except Exception as e:
                            import traceback
                            print(f"执行最终坐标变换时出错: {e}")
                            print(traceback.format_exc())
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

                    else:
                        print("感知流程失败，未返回中心点。")
                else:
                    print("错误: run_perception 未成功导入，无法运行感知流程。")
            else:
                print("错误: 感知流程的前置条件未满足 (图像未保存或相机参数缺失)，跳过感知流程。")

            # --- 修改: 将渲染循环移到感知流程之后 ---
            print("\n进入持续渲染模式，按 Ctrl+C 退出。")
            while True:
                try:
                    # 持续渲染
                    env.render()
                    time.sleep(0.02) # 稍微暂停，避免CPU占用过高
                except KeyboardInterrupt:
                    print("\n接收到 Ctrl+C，退出渲染循环。")
                    break
                except Exception as render_err:
                    print(f"渲染时出错: {render_err}")
                    break # 发生错误时也退出
            # --- 修改结束 ---

        else:
             # --- 修改: 使用 camera_name_base 打印警告 ---
             print(f"警告: 未能在机器人 {agent_id} (Agent 实例 UID: {agent_left.uid}) 上找到名为 '{camera_name_base}' 的手部相机。检查 agent.sensors 属性。Available sensors: {list(agent_left.sensors.keys()) if hasattr(agent_left, 'sensors') and agent_left.sensors else 'None or empty'}")
            # --- 修改结束 ---

    except Exception as e:
        import traceback
        print(f"处理相机数据或感知流程时出错: {e}")
        print(traceback.format_exc())
    # --- 拍照结束 -> 感知流程结束 ---

    finally:
        print("--- 最终调试: 再次打印香蕉真实世界坐标 --- ")
        try:
            # 确保 env 和 banana 属性/对象都有效
            if 'env' in locals() and env is not None and hasattr(env, 'banana') and env.banana is not None and hasattr(env.banana, 'pose'):
                 banana_pose_tensor = env.banana.pose.p
                 # 检查是否是 Tensor 并移到 CPU 转 NumPy
                 if hasattr(banana_pose_tensor, 'cpu'): 
                     banana_pose_np = banana_pose_tensor[0].cpu().numpy() 
                 else: # 假设已经是 NumPy 或类似结构
                     banana_pose_np = np.asarray(banana_pose_tensor)[0]
                 print(f"Banana Pose (Ground Truth): {banana_pose_np}")
            else:
                 print("无法获取 Banana 对象、其 Pose 或环境对象无效。")
        except Exception as e:
            print(f"--- 调试: 获取最终 Banana Pose 时出错: {e} ---")
        
        print("关闭环境...")
    env.close()

if __name__ == "__main__":
    test_set_pose_and_capture() 