import numpy as np
import open3d as o3d
import transforms3d.quaternions as tq
import transforms3d.affines as ta
import sapien
import cv2 # 用于可能的图像加载

# --- 辅助函数：将 SAPIEN 的 pose (p, q) 转换为 4x4 矩阵 (复用自 test_two_robot_stack.py) ---
def pose_to_transformation_matrix(p, q):
    """Converts SAPIEN pose (position p, quaternion q [w,x,y,z]) to 4x4 transformation matrix."""
    p = np.asarray(p).reshape(3)
    q = np.asarray(q).reshape(4) # [w, x, y, z]
    # Ensure quaternion is normalized (safer)
    q = q / np.linalg.norm(q)
    try:
        R = tq.quat2mat(q)
    except ValueError as e:
        print(f"Error converting quaternion {q} to matrix: {e}")
        # Return identity if quaternion is invalid
        return np.eye(4)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T

# --- 点云生成 ---
def depth_to_point_cloud(depth_npy_path, intrinsics_matrix, depth_scale=1000.0, clip_distance_m=2.0):
    """
    从保存的深度图 .npy 文件和相机内参生成点云 (OpenCV 相机坐标系)。

    Args:
        depth_npy_path (str): 深度图 .npy 文件路径。
        intrinsics_matrix (np.ndarray): 3x3 相机内参矩阵 (fx, 0, cx; 0, fy, cy; 0, 0, 1)。
        depth_scale (float): 将深度图像素值转换为米所需的除数 (例如，如果深度单位是毫米，则为 1000.0)。
        clip_distance_m (float): 忽略超过此距离（米）的点。

    Returns:
        o3d.geometry.PointCloud | None: 生成的点云对象 (在相机坐标系下)，失败则为 None。
        np.ndarray | None: 点云的 NumPy 数组 (N, 3)，失败则为 None。
    """
    try:
        depth_image_raw = np.load(depth_npy_path) # 加载深度图
        
        # 处理可能的不同 dtype 和单位 (假设输入是毫米 uint16 或 float)
        if depth_image_raw.dtype == np.uint16:
             depth_image_mm = depth_image_raw
        elif depth_image_raw.dtype == np.float32 or depth_image_raw.dtype == np.float64:
             # 如果是浮点数，假设单位已经是米，需要转换回 uint16 毫米给 Open3D
             print("警告: 深度图是浮点数，假设单位是米，将转换为 uint16 毫米。")
             depth_image_mm = (depth_image_raw * 1000).astype(np.uint16)
        else:
            # 尝试强制转换为 uint16
            print(f"警告: 未知深度图 dtype ({depth_image_raw.dtype})，尝试转换为 uint16 毫米。")
            depth_image_mm = depth_image_raw.astype(np.uint16)

        # 移除可能存在的 channel 维度 (H, W, 1) -> (H, W)
        if depth_image_mm.ndim == 3 and depth_image_mm.shape[-1] == 1:
            depth_image_mm = np.squeeze(depth_image_mm, axis=-1)
        elif depth_image_mm.ndim != 2:
             raise ValueError(f"深度图维度不正确: {depth_image_mm.shape}")

        print(f"处理后的深度图 (uint16 mm): shape={depth_image_mm.shape}, dtype={depth_image_mm.dtype}, min={np.min(depth_image_mm)}, max={np.max(depth_image_mm)}")

        # 将深度图转换为 Open3D Image 对象
        o3d_depth = o3d.geometry.Image(depth_image_mm)

        # 获取图像尺寸
        height, width = depth_image_mm.shape

        # 创建 Open3D 相机内参对象
        o3d_intrinsics = o3d.camera.PinholeCameraIntrinsic(
            width=width,
            height=height,
            fx=intrinsics_matrix[0, 0],
            fy=intrinsics_matrix[1, 1],
            cx=intrinsics_matrix[0, 2],
            cy=intrinsics_matrix[1, 2]
        )
        print(f"Open3D 内参: \n{o3d_intrinsics.intrinsic_matrix}")

        # 从深度图和内参创建点云
        pcd = o3d.geometry.PointCloud.create_from_depth_image(
            o3d_depth,
            o3d_intrinsics,
            depth_scale=depth_scale, # 将毫米转为米
            depth_trunc=clip_distance_m, # 截断远距离点
            project_valid_depth_only=True
        )

        if not pcd.has_points():
            print("警告: 未能从深度图生成任何点。")
            return None, None

        points_np = np.asarray(pcd.points)
        print(f"生成的点云包含 {len(points_np)} 个点。")
        return pcd, points_np

    except FileNotFoundError:
        print(f"错误: 找不到深度文件 {depth_npy_path}")
        return None, None
    except Exception as e:
        import traceback
        print(f"从深度图生成点云时出错: {e}")
        print(traceback.format_exc())
        return None, None

# --- GraspNet 推理 (占位符) ---
def get_grasp_poses_from_graspnet(rgb_image_path, points_np, intrinsics_matrix, checkpoint_path):
    """
    [占位符] 调用 GraspNet 模型进行抓取预测。
    您需要将真实的 GraspNet baseline 推理逻辑替换掉这里的虚拟逻辑。

    Args:
        rgb_image_path (str): RGB 图像文件路径。
        points_np (np.ndarray): (N, 3) 点云 NumPy 数组 (相机坐标系)。
        intrinsics_matrix (np.ndarray): 3x3 相机内参矩阵。
        checkpoint_path (str): GraspNet 模型检查点路径。

    Returns:
        list[np.ndarray]: 预测出的抓取位姿列表，每个元素是 4x4 的 T_Cam_Grasp 矩阵。
                          失败则返回空列表。
    """
    print("--- [占位符] 开始 GraspNet 推理 ---")
    print(f"  RGB 路径: {rgb_image_path}")
    print(f"  点云点数: {len(points_np) if points_np is not None else 'None'}")
    print(f"  内参:\n{intrinsics_matrix}")
    print(f"  检查点: {checkpoint_path}")

    grasp_poses_T_Cam_Grasp = []

    # ===========================================================================
    # TODO: 在这里替换为您的真实 GraspNet 推理代码
    # 加载模型、预处理数据、推理、后处理...
    # 确保返回的 grasp_poses_T_Cam_Grasp 是一个列表，
    # 每个元素是一个 4x4 NumPy 数组，代表 T_Cam_Grasp (相机坐标系下的抓取位姿)
    # ===========================================================================

    # --- 临时返回一个/多个虚拟抓取位姿用于测试流程 ---
    print("警告: GraspNet 推理逻辑未实现，返回虚拟抓取位姿。")
    # 虚拟位姿 1: 向前 0.1 米
    T_Cam_Grasp_dummy1 = np.identity(4)
    T_Cam_Grasp_dummy1[2, 3] = 0.1 # 假设 Z 轴朝前
    grasp_poses_T_Cam_Grasp.append(T_Cam_Grasp_dummy1)

    # 虚拟位姿 2: 向前 0.1 米，绕 Y 轴转 -15 度
    # T_Cam_Grasp_dummy2 = np.identity(4)
    # from scipy.spatial.transform import Rotation as R # 可能需要 pip install scipy
    # try:
    #     rot = R.from_euler('y', -15, degrees=True).as_matrix()
    #     T_Cam_Grasp_dummy2[:3, :3] = rot
    #     T_Cam_Grasp_dummy2[2, 3] = 0.1
    #     grasp_poses_T_Cam_Grasp.append(T_Cam_Grasp_dummy2)
    # except ImportError:
    #     print("警告: Scipy 未安装，无法创建旋转的虚拟抓取。")

    # --- 临时代码结束 ---

    print(f"--- [占位符] GraspNet 推理结束 (返回 {len(grasp_poses_T_Cam_Grasp)} 个位姿) ---")
    return grasp_poses_T_Cam_Grasp

# --- 坐标变换：获取相机在基座标系下的位姿 ---
def get_camera_pose_in_base(agent, camera_link_name="camera_link"):
    """
    计算手部相机相对于机器人基座的位姿 (T_Base_Cam)。
    依赖于 agent.robot.pose 和 camera_link.pose。

    Args:
        agent: SAPIEN agent 对象 (例如 env.agent.agents[0])。
        camera_link_name (str): 相机所在的 link 名称。

    Returns:
        np.ndarray | None: 4x4 矩阵 T_Base_Cam，如果失败则为 None。
    """
    T_World_Base = None
    T_World_Link = None
    T_Base_Cam = None

    try:
        # 1. 获取基座世界位姿 T_World_Base
        base_pose = agent.robot.pose
        p_base = base_pose.p
        q_base = base_pose.q
        if hasattr(p_base, 'cpu'): p_base = p_base.cpu().numpy()
        if hasattr(q_base, 'cpu'): q_base = q_base.cpu().numpy()
        if p_base.ndim > 1: p_base = p_base.squeeze(0)
        if q_base.ndim > 1: q_base = q_base.squeeze(0)
        T_World_Base = pose_to_transformation_matrix(p_base, q_base)
        T_Base_World = np.linalg.inv(T_World_Base) # 计算逆矩阵 T_Base_World

        # 2. 获取 camera_link 的世界位姿 T_World_Link
        links = agent.robot.get_links()
        camera_link_found = False
        for link in links:
            if link.name == camera_link_name:
                link_pose = link.pose
                p_link = link_pose.p
                q_link = link_pose.q
                if hasattr(p_link, 'cpu'): p_link = p_link.cpu().numpy()
                if hasattr(q_link, 'cpu'): q_link = q_link.cpu().numpy()
                if p_link.ndim > 1: p_link = p_link.squeeze(0)
                if q_link.ndim > 1: q_link = q_link.squeeze(0)
                T_World_Link = pose_to_transformation_matrix(p_link, q_link)
                camera_link_found = True
                break
        if not camera_link_found:
             print(f"错误: 未找到 Link '{camera_link_name}'")
             return None

        # 3. 假设相机相对于 Link 的固定变换 T_Link_cvCam
        #    (与 coordinate_transformation_tutorial.md 中的假设一致)
        T_Link_cvCam_assumed = np.array([
            [ 0.,  0.,  1.,  0.], # Link X = Cam Z
            [-1.,  0.,  0.,  0.], # Link Y = -Cam X
            [ 0., -1.,  0.,  0.], # Link Z = -Cam Y
            [ 0.,  0.,  0.,  1.]
        ])

        # 4. 计算 T_World_Cam = T_World_Link @ T_Link_cvCam_assumed
        T_World_Cam = T_World_Link @ T_Link_cvCam_assumed

        # 5. 计算 T_Base_Cam = T_Base_World @ T_World_Cam
        T_Base_Cam = T_Base_World @ T_World_Cam

        print(f"计算得到 T_Base_Cam:\n{np.round(T_Base_Cam, 3)}")
        return T_Base_Cam

    except np.linalg.LinAlgError:
        print("错误: 计算相机位姿时发生矩阵错误 (如求逆失败)。")
        return None
    except Exception as e:
        import traceback
        print(f"计算相机位姿时出错: {e}")
        print(traceback.format_exc())
        return None

# --- 坐标变换：将相机系抓取位姿转换到基座标系 ---
def transform_grasp_to_base(grasp_pose_cam, T_Base_Cam):
    """
    将相机坐标系下的抓取位姿转换到基座标系。

    Args:
        grasp_pose_cam (np.ndarray): 4x4 矩阵 T_Cam_Grasp。
        T_Base_Cam (np.ndarray): 4x4 矩阵，相机相对于基座的位姿。

    Returns:
        np.ndarray: 4x4 矩阵 T_Base_Grasp。
    """
    if T_Base_Cam is None or grasp_pose_cam is None:
        print("错误: 输入 T_Base_Cam 或 grasp_pose_cam 无效，无法转换。")
        return None
    
    T_Base_Grasp = T_Base_Cam @ grasp_pose_cam
    print(f"转换后的抓取位姿 T_Base_Grasp:\n{np.round(T_Base_Grasp, 3)}")
    return T_Base_Grasp

# --- 将 4x4 矩阵转换为 sapien.Pose ---
def matrix_to_sapien_pose(matrix):
     """Converts 4x4 transformation matrix to sapien.Pose."""
     if matrix is None or matrix.shape != (4, 4):
         print("错误: 无效矩阵，无法转换为 sapien.Pose")
         return None
     try:
         p = matrix[:3, 3]
         q_wxyz = tq.mat2quat(matrix[:3, :3]) # 获取 wxyz 格式四元数
         # 确保四元数规范化
         q_wxyz = q_wxyz / np.linalg.norm(q_wxyz)
         return sapien.Pose(p=p, q=q_wxyz)
     except ValueError as e:
         print(f"错误: 矩阵转换为四元数失败: {e}")
         # 返回一个默认姿态或 None
         return None # 或者 sapien.Pose()
     except Exception as e:
         print(f"错误: 矩阵转 Pose 时发生未知错误: {e}")
         return None

# --- (可选) 添加可视化抓取位姿的函数 ---
# def visualize_grasp_pose(scene, T_World_Grasp, name="grasp_marker", length=0.05, radius=0.002):
#     """在 SAPIEN 场景中添加坐标轴来可视化抓取位姿。"""
#     if scene is None or T_World_Grasp is None:
#         return
#     try:
#         builder = scene.create_actor_builder()
#         # X轴 (红色)
#         builder.add_capsule_visual(radius=radius, half_length=length/2, color=[1, 0, 0, 1], pose=sapien.Pose(p=[length/2, 0, 0], q=tq.axangle2quat([0, 1, 0], np.pi/2)))
#         # Y轴 (绿色)
#         builder.add_capsule_visual(radius=radius, half_length=length/2, color=[0, 1, 0, 1], pose=sapien.Pose(p=[0, length/2, 0], q=tq.axangle2quat([1, 0, 0], -np.pi/2)))
#         # Z轴 (蓝色)
#         builder.add_capsule_visual(radius=radius, half_length=length/2, color=[0, 0, 1, 1], pose=sapien.Pose(p=[0, 0, length/2]))
        
#         grasp_marker = builder.build_static(name=name)
#         pose_world = matrix_to_sapien_pose(T_World_Grasp)
#         if pose_world:
#             grasp_marker.set_pose(pose_world)
#             print(f"已添加抓取位姿可视化标记: {name}")
#         else:
#             print(f"警告: 无法为 {name} 设置有效的世界姿态。")
#     except Exception as e:
#         print(f"添加抓取可视化时出错: {e}") 