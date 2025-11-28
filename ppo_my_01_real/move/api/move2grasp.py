import os
from utils.arm import DualArmEnvironment
from .request import RequestManager
import numpy as np
import cv2
import copy 
from PIL import Image
import time
import math
import open3d as o3d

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


def move_then_grasp(envir: DualArmEnvironment, center, arm: int, router: RequestManager):
    # 把相机凑近观察物体,

    x, y, z = center
    cur_arm = envir.arm_left if arm == 0 else envir.arm_right
    base_coordinate = cur_arm.base_coordinate 
    x_lim = [0.3 + base_coordinate[0], 0.5 + base_coordinate[0]]
    y_lim = [-0.25 + base_coordinate[1], 0.25 + base_coordinate[1]]
    x = max(x_lim[0], min(x_lim[1], x))
    y = max(y_lim[0], min(y_lim[1], y))
    z = 0.3

    arm_name = "left" if arm == 0 else "right"
    cam_pose = [x, y, z, math.pi, 0.0, -math.pi / 2]
    # cur_joints = envir.get_joints()[arm_name]
    cur_joints = envir.get_obs(use_camera=False)[arm_name]["joints"]
    new_joints = cur_arm.camera_kinematics.get_camera_inverse(cur_joints, cam_pose)
    if new_joints is None:
        print("inverse failed for", cam_pose)
        assert False 
    envir.action("movej", label=arm, joints=new_joints)


    # 抓取物体
    obs = envir.get_obs()
    # envir.save_data(obs, "/home/yanziheng/workspace3/move/record_data/look_close")
    arm_name = "left" if arm == 0 else "right"
    cur_joints = obs[arm_name]["joints"]

    arm_end_pose = cur_arm.gripper_kinematics.get_arm_end_pose(cur_joints)

    request = { 
        "task": "grasp",
        f"depth_{arm_name}": obs[arm_name]["depth"].tolist(),
        f"pose_{arm_name}": arm_end_pose,
        f"intrinsics_{arm_name}": obs[arm_name]["intrinsics"],
        "main_camera": arm,
    }

    response = router.send(request)  
    pose = response["pose"]
    # 需要把pose 按照距离center远近进行排序
    pose = sorted(pose, key=lambda x: math.sqrt((x[0] - center[0]) ** 2 + (x[1] - center[1]) ** 2 + (x[2] - center[2]) ** 2))

    # print(pose)
    # cur_joints = envir.get_joints()[arm_name]
    # cur_joints = envir.get_obs(use_camera=False)[arm_name]["joints"]
    joints_list, grip_pose = cur_arm.gripper_kinematics.plan_grasp(cur_joints, pose)
    # joints_list, grip_pose = envir.action("plan_grasp", label=arm, pose=pose)  
    if grip_pose is not None:
        view_request_obs_grasp(envir, request, obs, [grip_pose])
        print("move to grasp")
        # envir.action("movejs", label=arm, joints_list=joints_list)
        for joints in joints_list:
            envir.action("movej", label=arm, joints=joints)
        print("close gripper")
        envir.action("close_gripper", label=arm)
        # envir.action("movejs", label=arm, joints_list=joints_list[::-1]) # 倒退出来
        for joints in joints_list[::-1]:
            envir.action("movej", label=arm, joints=joints)
        
    else:
        print("no grasp")

    
    end_pose = [0.0, 0.0, 0.0, -90, 0.0, 0.0, 0.0]
    envir.action("movej", label=arm, joints=end_pose)

    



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