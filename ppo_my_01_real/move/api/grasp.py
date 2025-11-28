import numpy as np
import open3d as o3d
import cv2

from utils.kinematics import rotation_matrix_from_euler_angles

def pcd_within_bounding_box(points, colors, bounding_box):
    xmin, xmax, ymin, ymax, zmin, zmax = bounding_box
    
    # 筛选在包围盒范围内的点
    mask = (
        (points[:, 0] >= xmin) & (points[:, 0] <= xmax) &
        (points[:, 1] >= ymin) & (points[:, 1] <= ymax) &
        (points[:, 2] >= zmin) & (points[:, 2] <= zmax)
    )
    
    # 使用掩码过滤点和颜色
    filtered_points = points[mask]
    filtered_colors = colors[mask]
    
    return filtered_points, filtered_colors

def render_pcd_to_2D(pcd_list, extrinsic_matrix=None):
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False)


    for pcd in pcd_list:
        vis.add_geometry(pcd)

    view_control = vis.get_view_control()
    if extrinsic_matrix is None:
        extrinsic_matrix = np.array([
            [0, 1, 0, 0],  
            [-1, 0, 0, 0],   
            [0, 0, -1, 0.3],
            [0, 0, 0, 1]    
        ])

    camera_params = view_control.convert_to_pinhole_camera_parameters()
    camera_params.extrinsic = extrinsic_matrix
    view_control.convert_from_pinhole_camera_parameters(camera_params)

    vis.poll_events()
    vis.update_renderer()
    image = vis.capture_screen_float_buffer(do_render=True)
    vis.destroy_window()
    image_np = (np.asarray(image) * 255).astype(np.uint8)
    image_rgb = image_np[:, :, :3][:, :, ::-1]


    cv2.imshow("Rendered Image", image_rgb)
    cv2.waitKey(0)  # 等待用户按键关闭窗口
    cv2.destroyAllWindows()


def view_grasp(envir, obs, pose):
    depth_left = obs["left"]["depth"]
    depth_right = obs["right"]["depth"]
    rgb_left = obs["left"]["rgb"]
    rgb_right = obs["right"]["rgb"]
    intrinsics_left = obs["left"]["intrinsics"]
    intrinsics_right = obs["right"]["intrinsics"]
    left_joints = obs["left"]["joints"]
    right_joints = obs["right"]["joints"]
    pose_left = envir.arm_left.gripper_kinematics.get_arm_end_pose(left_joints)
    pose_right = envir.arm_right.gripper_kinematics.get_arm_end_pose(right_joints)


    points_left, rgb_left = envir.arm_left.camera_kinematics.depth_to_point_cloud(depth_left, rgb_left, intrinsics_left)
    points_left = points_left / 1000 
    points_left = envir.arm_left.camera_kinematics.points_to_world(points_left, pose_left)
    
        
    points_right, rgb_right = envir.arm_right.camera_kinematics.depth_to_point_cloud(depth_right, rgb_right, intrinsics_right)
    points_right = points_right / 1000
    points_right = envir.arm_right.camera_kinematics.points_to_world(points_right, pose_right)
    
       
    pc = np.concatenate([points_left, points_right], axis=0)
    colors = np.concatenate([rgb_left, rgb_right], axis=0)
    colors = colors.astype(np.float32) / 255.0
    # pc, colors = pcd_within_bounding_box(pc, colors, [-0.0, 1.0, -1.0, 1.0, -0.1, 0.9])
    # pc = points_left

    center = []
    rotation = []
    for i in range(len(pose)):
        x, y, z, rx, ry, rz = pose[i]
        center.append([x, y, z])
        rotation.append(rotation_matrix_from_euler_angles(rx, ry, rz))


    coordinate_frames = []

    for i in range(len(center)):

        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=[0, 0, 0])
        current_center = center[i]
        current_rotation = rotation[i]
        frame.rotate(current_rotation, center=[0, 0, 0]) 
        frame.translate(current_center)  
        coordinate_frames.append(frame)


    # 如果只有一个点，则直接平移这个点中心
    if len(center) == 1:
        coordinate_frames = []
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=[0, 0, 0])
        current_center = center[0]
        current_rotation = rotation[0]
        frame.rotate(current_rotation, center=[0, 0, 0]) 
        coordinate_frames.append(frame)

        pc = pc - np.array(current_center)[np.newaxis, :]
        pc, colors = pcd_within_bounding_box(pc, colors, [-0.2, 0.2, -0.2, 0.2, -0.2, 0.2])


    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(pc.astype(np.float32))
    cloud.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([cloud, *coordinate_frames])
    # render_pcd_to_2D([cloud, *coordinate_frames])

    # 判断y/n是否继续
    while True:
        choice = input("Continue? (y/n): ")
        if choice.lower() == "y":
            return 
        elif choice.lower() == "n":
            assert False
        else:
            print("Invalid input. Please enter y or n.")

def view_request_obs_grasp(envir, request, obs, pose):
    pc = []
    colors = []
    if "depth_left" in request:
        depth_left = np.array(request["depth_left"], dtype=np.uint16)
        pose_left = request["pose_left"]
        intrinsics_left = request["intrinsics_left"]
        rgb_left = obs["left"]["rgb"]
        points_left, rgb_left = envir.arm_left.camera_kinematics.depth_to_point_cloud(depth_left, rgb_left, intrinsics_left)
        points_left = points_left / 1000 
        points_left = envir.arm_left.camera_kinematics.points_to_world(points_left, pose_left)
        pc.append(points_left)
        colors.append(rgb_left)
    if "depth_right" in request:
        depth_right = np.array(request["depth_right"], dtype=np.uint16)
        pose_right = request["pose_right"]
        intrinsics_right = request["intrinsics_right"]
        rgb_right = obs["right"]["rgb"]
        points_right, rgb_right = envir.arm_right.camera_kinematics.depth_to_point_cloud(depth_right, rgb_right, intrinsics_right)
        points_right = points_right / 1000
        points_right = envir.arm_right.camera_kinematics.points_to_world(points_right, pose_right)
        pc.append(points_right)
        colors.append(rgb_right)
       
    pc = np.concatenate(pc, axis=0)
    colors = np.concatenate(colors, axis=0)
    colors = colors.astype(np.float32) / 255.0

    center = []
    rotation = []
    for i in range(len(pose)):
        x, y, z, rx, ry, rz = pose[i]
        center.append([x, y, z])
        rotation.append(rotation_matrix_from_euler_angles(rx, ry, rz))


    coordinate_frames = []

    for i in range(len(center)):

        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=[0, 0, 0])
        current_center = center[i]
        current_rotation = rotation[i]
        frame.rotate(current_rotation, center=[0, 0, 0]) 
        frame.translate(current_center)  
        coordinate_frames.append(frame)


    # 如果只有一个点，则直接平移这个点中心
    if len(center) == 1:
        coordinate_frames = []
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=[0, 0, 0])
        current_center = center[0]
        current_rotation = rotation[0]
        frame.rotate(current_rotation, center=[0, 0, 0]) 
        coordinate_frames.append(frame)

        pc = pc - np.array(current_center)[np.newaxis, :]
        pc, colors = pcd_within_bounding_box(pc, colors, [-0.2, 0.2, -0.2, 0.2, -0.2, 0.2])


    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(pc.astype(np.float32))
    cloud.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([cloud, *coordinate_frames])
    # render_pcd_to_2D([cloud, *coordinate_frames])

    # 判断y/n是否继续
    while True:
        choice = input("Continue? (y/n): ")
        if choice.lower() == "y":
            return 
        elif choice.lower() == "n":
            assert False
        else:
            print("Invalid input. Please enter y or n.")

def check_grasp(pose):
    x, y, z, rx, ry, rz = pose
    # 我希望x轴大致指向桌子上，桌子是xy平面，z轴向上
    # 所以我希望pose的x轴和世界坐标z轴的夹角为150度到180度之间(因为x轴指向桌子上, 世界坐标z轴朝上)
    # 同时我希望 z 不小于10cm
    rotation_matrix = rotation_matrix_from_euler_angles(rx, ry, rz)
    
    # 获取姿态的x轴方向向量
    x_axis = rotation_matrix[:, 0]  # 旋转矩阵的第一列是x轴方向
    world_z_axis = np.array([0, 0, 1])
    
    # 计算x轴与世界坐标系z轴的夹角（用余弦相似度）
    cos_theta = np.dot(x_axis, world_z_axis) / (np.linalg.norm(x_axis) * np.linalg.norm(world_z_axis))
    angle = np.arccos(np.clip(cos_theta, -1.0, 1.0))  # 夹角（弧度）
    angle_deg = np.degrees(angle)  # 转换为角度
    print("angle_deg:", angle_deg)
    
    # 检查夹角是否在150°到180°之间
    angle_condition = 150 <= angle_deg <= 180
    
    # 检查z坐标是否不小于10cm
    z_condition = z >= 0.1
    
    # 返回最终结果
    return angle_condition and z_condition