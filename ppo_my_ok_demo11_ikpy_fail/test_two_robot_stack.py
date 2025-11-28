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
import transforms3d.axangles as tax # 新增: 用于轴角转换
import ikpy.chain # 新增: 导入 ikpy
import ikpy.utils.geometry # 新增: ikpy 工具

# --- 新增: 导入感知模块 (稍后创建)
from perception_pipeline import run_perception # 取消注释当 perception_pipeline.py 创建后
# --- 新增结束 ---

# --- 新增: 辅助函数将 (p, q) 转换为 4x4 变换矩阵 ---
def pose_to_transformation_matrix(position, quaternion_wxyz):
    """将 (位置, 四元数 WXYZ) 转换为 4x4 变换矩阵"""
    # ikpy 通常使用 XYZW, transforms3d 使用 WXYZ
    mat = tq.quat2mat(quaternion_wxyz)
    transform = np.identity(4)
    transform[:3, :3] = mat
    transform[:3, 3] = position
    return transform
# --- 新增结束 ---

# --- 新增: 使用 IKPy 的 IK 函数 ---
def compute_ik_with_ikpy(
    urdf_path: str,
    base_link_name: str,
    ee_link_name: str, # <<< 这个参数现在可能不再直接用于加载，但保留信息
    target_pose_base: sapien.Pose, # 目标位姿 (相对于基座)
    current_sapien_qpos: torch.Tensor, # SAPIEN 当前 qpos [1, N_active]
    all_sapien_joint_names: list[str], # SAPIEN 活动关节名称列表
    arm_joint_names: list[str], # 我们关心的手臂关节名称
    device: torch.device,
    dtype: torch.dtype
):
    """使用 IKPy 计算逆运动学"""
    print("--- 开始执行 IK (IKPy) --- ")

    try:
        # --- 修改: 步骤 1 & 3 合并 - 加载链并构建精确的 active_links_mask --- 
        print(f"准备加载 URDF 并构建 active_links_mask: {urdf_path}")
        
        # 1.1 标准化 SAPIEN 活动关节名称 (用于查找)
        normalized_sapien_active_names = {name.strip() for name in all_sapien_joint_names} # 使用集合以提高查找效率
        print(f"Normalized SAPIEN active joint names (Set): {normalized_sapien_active_names}")
        
        # 1.2 预加载一次以获取所有 links 并构建 mask 
        #     (这次不指定 base_elements 或 active_links_mask)
        #     目标是让 ikpy 读取尽可能多的结构信息
        print("预加载 URDF 以获取 links 结构...")
        # --- 修改: 在预加载时也尝试指定 base_elements --- 
        # 看看这是否会影响它查找关节的方式
        try:
            temp_chain_for_mask = ikpy.chain.Chain.from_urdf_file(
                urdf_path,
                base_elements=[base_link_name] # <<< 新增: 尝试在预加载时也指定基座
            )
        except Exception as preload_err:
             print(f"错误: 在预加载 URDF (指定 base_elements) 时失败: {preload_err}")
             import traceback; traceback.print_exc()
             return None, False # 预加载失败则无法继续
        # --- 修改结束 ---
        
        active_links_mask = [False] * len(temp_chain_for_mask.links)
        print(f"构建 active_links_mask (长度 {len(active_links_mask)}):")
        found_joints_for_mask = set()
        ikpy_found_joint_names = [] # <<< 新增: 记录 ikpy 找到的所有关节名
        for idx, link in enumerate(temp_chain_for_mask.links):
            if hasattr(link, 'joint') and link.joint is not None and hasattr(link.joint, 'name'):
                joint_name_ikpy = link.joint.name # 获取原始名称
                joint_name_stripped = joint_name_ikpy.strip()
                ikpy_found_joint_names.append(joint_name_stripped) # <<< 新增: 记录 strip 后的名称
                
                # <<< 新增: 总是打印 ikpy 找到的关节名, 方便对比 >>>
                print(f"  IKPy Found: Link Idx {idx} ('{link.name}') has Joint '{joint_name_stripped}' (Raw: '{joint_name_ikpy}')")
                
                # 检查此关节是否是 SAPIEN 认为活动的关节
                if joint_name_stripped in normalized_sapien_active_names:
                    active_links_mask[idx] = True
                    found_joints_for_mask.add(joint_name_stripped)
                    print(f"    -> Marked ACTIVE in mask (Matched SAPIEN list).")
                else:
                    print(f"    -> Marked INACTIVE (Did NOT match SAPIEN list).") # <<< 新增: 明确未匹配 >>>
            # else:
            #     print(f"  Link Idx {idx} ('{link.name}'): No valid joint found by IKPy.") # <<< 可以取消注释这个来看没有joint的link

        print(f"\n--- Mask Construction Summary ---") # <<< 新增: 分隔符
        print(f"IKPy found the following joint names (stripped): {ikpy_found_joint_names}") # <<< 新增: 打印所有找到的关节名
        print(f"SAPIEN expected active joint names (stripped): {normalized_sapien_active_names}") # <<< 新增: 再次打印 SAPIEN 列表
        print(f"Final built active_links_mask: {active_links_mask}")
        print(f"Joints marked as Active in mask (intersection): {found_joints_for_mask}")
        if len(found_joints_for_mask) != len(normalized_sapien_active_names):
             print(f"WARNING: Number of active joints found in URDF ({len(found_joints_for_mask)}) does NOT match number expected by SAPIEN ({len(normalized_sapien_active_names)})!")
             print(f"  Missing from URDF/Mask (In SAPIEN but not found/marked active): {normalized_sapien_active_names - found_joints_for_mask}")
             # <<< 新增: 打印 IKPy 有但 SAPIEN 没有的 (可能不重要, 但有助于理解差异) >>>
             print(f"  Extra in URDF/Mask (Found by IKPy but not in SAPIEN active list): {set(ikpy_found_joint_names) - normalized_sapien_active_names}") 
             print(f"--- End Mask Summary ---\n") # <<< 新增: 分隔符

        # 1.3 使用精确的 mask 重新加载 Chain
        print(f"Using the built active_links_mask to reload Chain (Base: {base_link_name}, Target Link: {ee_link_name})...")
        robot_chain = ikpy.chain.Chain.from_urdf_file(
            urdf_path,
            base_elements=[base_link_name],
            active_links_mask=active_links_mask,
            # --- 移除不支持的参数 ---
            # last_link_name=ee_link_name # <<< 移除这一行 >>>
        )
        # --- 修改结束 ---

        # 打印 IKPy 加载的 links 以便调试 (这次应该只包含活动链的部分？)
        ikpy_link_names = [link.name for link in robot_chain.links]
        print(f"IKPy 加载的 Links (使用 active_links_mask 后): {ikpy_link_names}")
        print(f"IKPy 期望的关节数 (使用 mask 后): {len(robot_chain.links) - 1}")
        
        # ... (目标位姿准备部分不变) ...
        target_p_base = target_pose_base.p
        target_q_base_wxyz = target_pose_base.q
        target_matrix_base = pose_to_transformation_matrix(target_p_base, target_q_base_wxyz)
        print(f"目标位姿 (基座标系 4x4 Matrix):\n{np.round(target_matrix_base, 6)}")

        # 3. 准备初始关节猜测 (使用新的 robot_chain.links)
        initial_position_ikpy = np.zeros(len(robot_chain.links)) # 长度可能已改变
        sapien_qpos_np = current_sapien_qpos.squeeze(0).cpu().numpy()
        mapped_count = 0
        print(f"准备映射初始猜测 (IKPy chain links: {len(robot_chain.links)}, SAPIEN qpos len: {len(sapien_qpos_np)})... ")
        
        # --- 使用新的 robot_chain.links 进行映射 --- 
        # --- 重新启用详细调试 --- 
        normalized_sapien_names = [name.strip() for name in all_sapien_joint_names] # 重新获取标准化列表
        for i, link in enumerate(robot_chain.links[1:]): # 跳过 base link (ikpy link index 0)
            if hasattr(link, 'joint') and link.joint is not None and hasattr(link.joint, 'name'):
                joint_name_ikpy_raw = link.joint.name
                joint_name_ikpy = joint_name_ikpy_raw.strip()
                
                # +++ 极限调试 +++
                print(f"\n  -- Debug IKPy Joint (Initial Guess Mapping - Post Mask) --")
                print(f"     IKPy Link Index (in chain): {i+1}") # ikpy link 列表中的索引 (从1开始)
                print(f"     IKPy Raw Name:    '{joint_name_ikpy_raw}' (Type: {type(joint_name_ikpy_raw)}, Len: {len(joint_name_ikpy_raw)}, Repr: {repr(joint_name_ikpy_raw)}) ")
                print(f"     IKPy Stripped Name: '{joint_name_ikpy}' (Type: {type(joint_name_ikpy)}, Len: {len(joint_name_ikpy)}, Repr: {repr(joint_name_ikpy)}) ")
                
                match_found_detailed = False
                sapien_idx_found = -1
                for idx_sap, sapien_name_norm in enumerate(normalized_sapien_names):
                    comparison_result = (joint_name_ikpy == sapien_name_norm)
                    if comparison_result:
                        match_found_detailed = True
                        sapien_idx_found = idx_sap # SAPIEN qpos 中的索引
                        break
                print(f"     Match Found in SAPIEN list? {match_found_detailed} (SAPIEN Index: {sapien_idx_found})")
                # +++ 极限调试结束 +++
                
                if match_found_detailed:
                    try:
                        sapien_qpos_val = sapien_qpos_np[sapien_idx_found]
                        # ikpy 的 initial_position 索引对应其 links 列表索引
                        initial_position_ikpy[i+1] = sapien_qpos_val 
                        mapped_count += 1
                        print(f"        -> Successfully mapped SAPIEN idx {sapien_idx_found} ({sapien_qpos_val:.4f}) to initial_position_ikpy[{i+1}] ")
                    except IndexError as e:
                         print(f"        -> ERROR: IndexError during mapping! SAPIEN index {sapien_idx_found} vs qpos length {len(sapien_qpos_np)}. Error: {e}")
                    except ValueError: # 理论上不应发生
                        print(f"        -> ERROR: ValueError during mapping for '{joint_name_ikpy}'? This shouldn't happen.")
                        pass
        # --- 映射循环结束 ---
            
        print(f"成功映射 {mapped_count} 个关节到 IKPy 初始猜测。")
        # 检查映射数量是否等于 mask 中 True 的数量 (或者 SAPIEN 列表长度？)
        expected_map_count = sum(active_links_mask) # 期望映射的数量应等于活动关节数
        if mapped_count != expected_map_count:
            print(f"警告: 映射的关节数 ({mapped_count}) 与期望的活动关节数 ({expected_map_count}) 不匹配！")
        # print(f"IKPy 初始猜测 (映射后): {np.round(initial_position_ikpy, 6)}") 

        # 4. 调用 IKPy 的 IK 求解器 (不变)
        print("调用 IKPy inverse_kinematics...")
        target_position_vec = target_matrix_base[:3, 3]
        target_orientation_mat = target_matrix_base[:3, :3]
        print(f"调用 IKPy inverse_kinematics with: pos={target_position_vec}, ori_mat=\n{np.round(target_orientation_mat, 6)}")
        ik_solution_ikpy = robot_chain.inverse_kinematics(
            target_position_vec, 
            target_orientation=target_orientation_mat, 
            orientation_mode="all",
            initial_position=initial_position_ikpy 
        )
        print(f"IKPy 求解完成。IK Solution length: {len(ik_solution_ikpy)}")
        # print(f"IKPy 解 (所有关节): {np.round(ik_solution_ikpy, 6)}") 

        # 5. 将 IKPy 解映射回 SAPIEN qpos 格式 (使用新的 robot_chain.links)
        ik_qpos_sapien_np = np.zeros(len(all_sapien_joint_names))
        mapped_back_count = 0
        print(f"准备将 IK 解映射回 SAPIEN qpos (SAPIEN len: {len(ik_qpos_sapien_np)}, IK Solution len: {len(ik_solution_ikpy)})... ")
        
        # --- 重新启用详细调试 (映射回) ---
        normalized_sapien_names_back = [name.strip() for name in all_sapien_joint_names]
        for i, joint_name_sapien_orig in enumerate(all_sapien_joint_names):
             joint_name_sapien = joint_name_sapien_orig.strip()
             try:
                 found_link_match = False
                 link_idx_in_ikpy = -1
                 ikpy_joint_name_found = ""
                 # 遍历 IKPy chain 的 links (注意索引)
                 for link_idx, link in enumerate(robot_chain.links): 
                     if hasattr(link, 'joint') and link.joint is not None and hasattr(link.joint, 'name'):
                         ikpy_name_raw = link.joint.name
                         ikpy_name_stripped = ikpy_name_raw.strip()
                         
                         # +++ 极限调试 (映射回) +++
                         # print(f"\n  -- Debug IKPy Link (Result Mapping Back for SAPIEN: '{joint_name_sapien}') --")
                         # print(f"     IKPy Link Index: {link_idx}")
                         # print(f"     IKPy Raw Name:    '{ikpy_name_raw}' (Type: {type(ikpy_name_raw)}, Len: {len(ikpy_name_raw)}, Repr: {repr(ikpy_name_raw)}) ")
                         # print(f"     IKPy Stripped Name: '{ikpy_name_stripped}' (Type: {type(ikpy_name_stripped)}, Len: {len(ikpy_name_stripped)}, Repr: {repr(ikpy_name_stripped)}) ")
                         # print(f"     Comparing IKPy '{ikpy_name_stripped}' == SAPIEN '{joint_name_sapien}' ? Result: {ikpy_name_stripped == joint_name_sapien}")
                         # +++ 极限调试结束 +++

                         if ikpy_name_stripped == joint_name_sapien:
                             found_link_match = True
                             link_idx_in_ikpy = link_idx # IK solution index matches link index
                             ikpy_joint_name_found = ikpy_name_stripped
                             break
                 
                 if found_link_match:
                     # 从 IK solution 中取值，索引与 link 索引一致
                     ik_angle = ik_solution_ikpy[link_idx_in_ikpy]
                     ik_qpos_sapien_np[i] = ik_angle # 赋值给对应的 SAPIEN 索引
                     mapped_back_count += 1
                     print(f"  -> Mapped SAPIEN '{joint_name_sapien}' (idx {i}) from IKPy '{ikpy_joint_name_found}' (idx {link_idx_in_ikpy}), Value: {ik_angle:.4f}")
                 else:
                     raise IndexError # 手动触发下面的 except 块
                 
             except IndexError:
                 print(f"警告: 在 IKPy chain links 中未找到匹配 SAPIEN 活动关节 '{joint_name_sapien_orig}' (Normalized: '{joint_name_sapien}')！无法映射回该关节角度。")
                 ik_qpos_sapien_np[i] = current_sapien_qpos.squeeze(0).cpu().numpy()[i]
             except Exception as map_back_err:
                 print(f"映射回 SAPIEN 时发生意外错误 for joint '{joint_name_sapien_orig}': {map_back_err}")
                 ik_qpos_sapien_np[i] = current_sapien_qpos.squeeze(0).cpu().numpy()[i] # 出错也用当前值填充
        # --- 映射回循环结束 ---

        print(f"成功将 {mapped_back_count} 个关节角度从 IKPy 映射回 SAPIEN qpos。")
        # 理想情况下，mapped_back_count 应等于 len(all_sapien_joint_names)
        if mapped_back_count != len(all_sapien_joint_names):
             print(f"警告: 映射回的关节数 ({mapped_back_count}) 与 SAPIEN 活动关节数 ({len(all_sapien_joint_names)}) 不匹配！结果可能不正确。")
             # 可以考虑在这种情况下返回失败
             # return None, False 

        # 转换为 torch tensor [1, N_active]
        ik_qpos_result = torch.tensor(ik_qpos_sapien_np, dtype=dtype, device=device).unsqueeze(0)
        return ik_qpos_result, True # 即使映射不完全，也先尝试返回 True

    except FileNotFoundError:
        print(f"错误: 无法找到 URDF 文件: {urdf_path}")
        return None, False
    except Exception as ikpy_err:
        print(f"使用 IKPy 进行 IK 计算时出错: {ikpy_err}")
        import traceback; traceback.print_exc()
        return None, False
# --- IKPy 函数结束 ---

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
    # env = TwoRobotStackCubeEnv(render_mode="human", shader_dir="rt-fast", obs_mode="rgb+depth")
    # --- 新增: 指定使用包含 IK 的控制器配置 ---
    controller_choice = 'pd_ee_delta_pose' # 这个配置在 register_gen72_robot.py 中定义，包含 PDEEPoseController
    print(f"指定环境使用控制器配置: {controller_choice}")
    env = TwoRobotStackCubeEnv(
        render_mode="human", 
        shader_dir="rt-fast", 
        obs_mode="rgb+depth",
        control_mode=controller_choice # <<< 正确参数名
    )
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

                        # 5. (可选) 验证结果
                        #    在场景中用计算出的 center_point_world 添加标记点，
                        #    并与物体的 Ground Truth 世界坐标进行比较。
                        #    Ground Truth: [0.5, 0.15, 0.02401901]
                        #    计算结果:   [0.49016993, 0.13254908, 0.0377709] # 这是之前的香蕉示例结果
                        #    结果非常接近，验证了方法的有效性。
                        if center_point_world is not None:
                             print(f"--- 调试: 计算出的物体世界坐标: {center_point_world} ---")
                             # --- (可以取消注释以添加标记点进行可视化) ---
                             # builder = env.scene.create_actor_builder()
                             # builder.add_sphere_visual(radius=0.01, color=[1, 0, 0]) # 红色小球
                             # marker = builder.build_static(name=\"perception_marker\")
                             # marker.set_pose(sapien.Pose(p=center_point_world))
                             # print("--- 调试: 在感知位置添加了红色标记点 ---")
                             pass # 如果上面注释掉了，需要 pass

                        # --- 新增: 移动到目标点上方并拍照 (移到这里) ---
                        if center_point_world is not None:
                            print("\n--- 开始移动到目标点上方并拍照 --- ")
                            original_qpos = agent_left.robot.get_qpos().clone() # 保存原始 qpos 以便恢复
                            try:
                                agent_left = env.agent.agents[0]
                                
                                # 1. 计算目标位姿 (世界和基座标系)
                                target_pos = center_point_world + np.array([0, 0, 0.3])
                                print(f"计算的目标末端执行器位置 (target_pos): {target_pos}")
                                target_rot_mat = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
                                target_quat_xyzw = tq.mat2quat(target_rot_mat)
                                target_pose_world = sapien.Pose(p=target_pos, q=target_quat_xyzw) # 世界坐标目标
                                print(f"计算的目标末端执行器姿态 (世界 quat_xyzw): {target_quat_xyzw}")

                                # 获取机器人基座标系的世界位姿
                                base_pose_p = agent_left.robot.pose.p
                                base_pose_q = agent_left.robot.pose.q
                                if hasattr(base_pose_p, 'cpu'): base_pose_p = base_pose_p.cpu().numpy()
                                if hasattr(base_pose_q, 'cpu'): base_pose_q = base_pose_q.cpu().numpy()
                                if base_pose_p.ndim > 1: base_pose_p = base_pose_p.squeeze(0)
                                if base_pose_q.ndim > 1: base_pose_q = base_pose_q.squeeze(0)
                                base_pose_mat = pose_to_transformation_matrix(base_pose_p, base_pose_q) # T_World_Base
                                T_Base_World = np.linalg.inv(base_pose_mat)
                                
                                # 转换为基座标系目标位姿
                                target_pose_world_mat = pose_to_transformation_matrix(target_pose_world.p, target_pose_world.q)
                                target_pose_base_mat = T_Base_World @ target_pose_world_mat
                                target_p_base = target_pose_base_mat[:3, 3]
                                target_q_base_xyzw = tq.mat2quat(target_pose_base_mat[:3, :3])
                                target_pose_base = sapien.Pose(p=target_p_base, q=target_q_base_xyzw) # 基座标目标
                                print(f"将目标位姿转换为基坐标系: p={target_p_base}, q={target_q_base_xyzw}")

                                # --- 修改: 调用 IKPy IK --- 
                                ik_qpos = None
                                ik_success = False
                                
                                # 获取 IKPy 需要的参数
                                try:
                                     urdf_path = agent_left.urdf_path
                                     # --- 假设基座 link 名称，请根据您的 URDF 文件确认！---
                                     base_link_name = "base_link" 
                                     # ---------------------------------------------------
                                     ee_link_name = agent_left.ee_link_name # 来自 register_gen72_robot.py
                                     current_sapien_qpos = agent_left.robot.get_qpos() # [1, N_active]
                                     robot_articulation = agent_left.robot # Articulation 对象
                                     all_sapien_joint_names = [j.get_name() for j in robot_articulation.get_active_joints()]
                                     arm_joint_names = agent_left.arm_joint_names # 手臂关节
                                     device = current_sapien_qpos.device
                                     dtype = current_sapien_qpos.dtype

                                     print(f"准备调用 IKPy: URDF='{urdf_path}', Base='{base_link_name}', EE='{ee_link_name}'")

                                     # 调用 IKPy 函数
                                     ik_qpos, ik_success = compute_ik_with_ikpy(
                                         urdf_path=urdf_path,
                                         base_link_name=base_link_name,
                                         ee_link_name=ee_link_name,
                                         target_pose_base=target_pose_base,
                                         current_sapien_qpos=current_sapien_qpos,
                                         all_sapien_joint_names=all_sapien_joint_names,
                                         arm_joint_names=arm_joint_names,
                                         device=device,
                                         dtype=dtype
                                     )
                                     
                                except AttributeError as e:
                                     print(f"错误: 获取 Agent 属性 (urdf_path, ee_link_name, arm_joint_names) 时出错: {e}")
                                     ik_success = False
                                except Exception as e:
                                     print(f"准备调用 IKPy 时发生未知错误: {e}")
                                     import traceback; traceback.print_exc()
                                     ik_success = False
                                
                                # --- IK 调用结束 ---

                                if ik_success and ik_qpos is not None:
                                    print(f"IKPy IK 成功找到解: {ik_qpos}")
                                    # 3. 修改第一个关节角度
                                    target_qpos = ik_qpos.clone()
                                    first_joint_target_angle = torch.pi / 2.0 # 90 度
                                    
                                    qlimits = agent_left.robot.get_qlimits() # [1, num_joints, 2]
                                    lower_limit_first = qlimits[0, 0, 0]
                                    upper_limit_first = qlimits[0, 0, 1]
                                    
                                    first_joint_target_angle_clamped = torch.clamp(
                                        torch.tensor(first_joint_target_angle, device=target_qpos.device, dtype=target_qpos.dtype), 
                                        lower_limit_first, 
                                        upper_limit_first
                                    )
                                    
                                    target_qpos[0, 0] = first_joint_target_angle_clamped
                                    print(f"将第一个关节的目标角度设置为(限制后): {first_joint_target_angle_clamped.item()}")
                                    
                                    # 4. 设置关节位置并模拟
                                    print("设置目标关节位置并步进模拟...")
                                    agent_left.robot.set_qpos(target_qpos)
                                    
                                    num_steps = 50
                                    for _ in range(num_steps):
                                        env.scene.step()

                                    print(f"已完成 {num_steps} 步模拟。")
                                    
                                    # 5. 拍照
                                    print("执行拍照...")
                                    camera_name = 'hand_camera'
                                    image_save_dir = os.path.join(current_dir, "capture_images_after_move")
                                    os.makedirs(image_save_dir, exist_ok=True)
                                    final_image_filename = os.path.join(image_save_dir, f"final_pose_capture.png")
                                    final_depth_filename = os.path.join(image_save_dir, f"final_pose_depth.npy")

                                    if hasattr(agent_left, 'sensors') and camera_name in agent_left.sensors:
                                        camera = agent_left.sensors[camera_name]
                                        env.render() # 更新渲染器
                                        camera.capture() # 捕获当前帧
                                        obs_dict = camera.get_obs(rgb=True, depth=True)

                                        if 'rgb' in obs_dict:
                                            rgb_image = obs_dict['rgb']
                                            if hasattr(rgb_image, 'cpu'): rgb_image_np = rgb_image.cpu().numpy()
                                            else: rgb_image_np = np.array(rgb_image)
                                            if rgb_image_np.ndim == 4: rgb_image_np = rgb_image_np[0]
                                            
                                            if rgb_image_np.dtype == np.uint8: bgr_image = cv2.cvtColor(rgb_image_np, cv2.COLOR_RGB2BGR)
                                            else: bgr_image = cv2.cvtColor((np.clip(rgb_image_np, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                                            
                                            cv2.imwrite(final_image_filename, bgr_image)
                                            print(f"最终姿态的 RGB 图像已保存至: {final_image_filename}")
                                        else:
                                            print("错误: 未能在最终姿态获取 RGB 图像。")

                                        if 'depth' in obs_dict:
                                            depth_image = obs_dict['depth']
                                            if hasattr(depth_image, 'cpu'): depth_image_np = depth_image.cpu().numpy()
                                            else: depth_image_np = np.array(depth_image)
                                            if depth_image_np.ndim == 4: depth_image_np = depth_image_np[0]
                                            if depth_image_np.ndim == 2: depth_image_np = np.expand_dims(depth_image_np, axis=-1)

                                            np.save(final_depth_filename, depth_image_np)
                                            print(f"最终姿态的深度图像已保存至: {final_depth_filename}")
                                        else:
                                            print("错误: 未能在最终姿态获取深度图像。")
                                    else:
                                        print(f"错误: 无法访问相机 '{camera_name}' 进行最终拍照。")

                            except Exception as move_err:
                                print(f"在移动和拍照过程中发生错误: {move_err}")
                                import traceback
                                traceback.print_exc()
                                # 出错时也尝试恢复姿态
                                print("尝试恢复到 IK 前的关节姿态...")
                                agent_left.robot.set_qpos(original_qpos)
                                env.scene.step()
                        # --- 移动和拍照结束 (移到这里结束) ---

                    else:
                        print("感知流程失败，未返回中心点。")
                else:
                    print("错误: run_perception 未成功导入，无法运行感知流程。")
            else:
                print("错误: 感知流程的前置条件未满足 (图像未保存或相机参数缺失)，跳过感知流程。")

            # --- 修改: 将渲染循环移到感知流程之后 --- 
            # --- 修改: 移除无限渲染循环，替换为最终渲染和暂停 ---
            # print("\n最终状态渲染...")
            # env.render()
            # print("暂停 5 秒以观察最终状态...")
            # time.sleep(5)
            # print("结束。")
            # --- 修改结束 ---

            # --- 新增: 替换为持续渲染循环 ---
            print("\n进入持续渲染循环。按 Ctrl+C 退出。")
            try:
                while True:
                    env.render()
                    time.sleep(0.01) # 短暂暂停以避免 CPU 过载
            except KeyboardInterrupt:
                print("\n接收到 Ctrl+C，退出渲染循环。")
            # --- 新增结束 ---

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

    # --- 新增结束 ---


    # 保持环境打开直到用户关闭
    # print("\n环境设置完成。按 Ctrl+C 或关闭窗口退出。") # <<< 这行也被注释掉或移除 >>>

if __name__ == "__main__":
    test_set_pose_and_capture() 