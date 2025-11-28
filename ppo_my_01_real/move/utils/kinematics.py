from Robotic_Arm.rm_robot_interface import *
import numpy as np
import cv2
import os


def rotation_matrix_from_euler_angles(rx, ry, rz):
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def euler_angles_from_rotation_matrix(R):
    r11, r12, r13 = R[0, 0], R[0, 1], R[0, 2]
    r21, r22, r23 = R[1, 0], R[1, 1], R[1, 2]
    r31, r32, r33 = R[2, 0], R[2, 1], R[2, 2]
    ry = np.arcsin(-r31)

    # 避免万向锁
    if np.abs(np.cos(ry)) > 1e-6: 
        rz = np.arctan2(r21 / np.cos(ry), r11 / np.cos(ry))
        rx = np.arctan2(r32 / np.cos(ry), r33 / np.cos(ry))
    else:
        rz = np.zeros(1, dtype=np.float32).squeeze(0)
        rx = np.arctan2(r12, r22)
    return rx.tolist(), ry.tolist(), rz.tolist()

def create_4x4transform_matrix(R, t):
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

class GripperKinematics:
    def __init__(self, base_coordinate, gripper_length):
        arm_model = rm_robot_arm_model_e.RM_MODEL_GEN_72_E  # Gen 72 机械臂
        force_type = rm_force_type_e.RM_MODEL_RM_B_E        # 标准版
        self.algo_handle = Algo(arm_model, force_type)      # 初始化算法的机械臂及末端型号

        self.base_coordinate = np.array(base_coordinate, dtype=np.float32)  # 机械臂的坐标

        self.gripper_length = gripper_length

        
        self.offset = np.array([0.0, 0.0, gripper_length], dtype=np.float32)

        self.build_gripper_matrix()

    def build_gripper_matrix(self):
        R = np.array([[0, 0, -1],
                      [0, 1, 0],
                      [1, 0, 0]],  dtype=np.float32)
        self.gripper_to_end_matrix = create_4x4transform_matrix(R, self.offset)
        self.end_to_gripper_matrix = create_4x4transform_matrix(R.T, -R.T @ self.offset) # 逆矩阵

    def get_gripper_to_world_matrix(self, pos6d):
        x, y, z, rx, ry, rz = pos6d  
        R_end = rotation_matrix_from_euler_angles(rx, ry, rz)
        T_end = create_4x4transform_matrix(R_end, [x, y, z])
        trans_matrix = T_end @ self.gripper_to_end_matrix
        return trans_matrix

    def get_gripper_forward(self, joints):
        # 返回夹抓的末端坐标
        pose6d = self.algo_handle.rm_algo_forward_kinematics(joints) 
        trans_matrix = self.get_gripper_to_world_matrix(pose6d)
        trans_matrix[:3, 3] += self.base_coordinate
        x, y, z = trans_matrix[:3, 3].tolist()
        rx, ry, rz = euler_angles_from_rotation_matrix(trans_matrix[:3, :3])
        return x, y, z, rx, ry, rz


    def get_gripper_inverse(self, cur_joints, gripper_pose):
        x, y, z, rx, ry, rz = gripper_pose
        x, y, z = x - self.base_coordinate[0], y - self.base_coordinate[1], z - self.base_coordinate[2]

        R = rotation_matrix_from_euler_angles(rx, ry, rz)
        T = create_4x4transform_matrix(R, [x, y, z])
        # trans_matrix = self.end_to_gripper_matrix @ T
        trans_matrix = T @ self.end_to_gripper_matrix

        rx, ry, rz =  euler_angles_from_rotation_matrix(trans_matrix[:3, :3])
        x, y, z = trans_matrix[:3, 3].tolist()
        params = rm_inverse_kinematics_params_t(cur_joints, [x, y, z, rx, ry, rz], flag=1)
        # print(cur_joints, [x, y, z, rx, ry, rz])
        ret, q_out = self.algo_handle.rm_algo_inverse_kinematics(params)
        if ret == 0:
            return q_out
        else:
            return None

    def get_arm_end_pose(self, joints):
        pos6d = self.algo_handle.rm_algo_forward_kinematics(joints)
        return pos6d
    
    def cal_pre_pose(self, pose, offset=0.05):
        x, y, z, rx, ry, rz = pose
        R = rotation_matrix_from_euler_angles(rx, ry, rz)
        x_axis = R[:, 0]  # 旋转矩阵的第一列是x轴方向
        x_axis_unit = x_axis / np.linalg.norm(x_axis) 
        ratio = min(2 * offset, offset / x_axis_unit[2])
        ratio = max(ratio, offset)
        pre = np.array([x, y, z], dtype=np.float32) - ratio * x_axis_unit
        pre = pre.tolist()
        pre_pose = [pre[0], pre[1], pre[2], rx, ry, rz]
        return pre_pose

    def plan_grasp(self, cur_joints, pose):
        attempt = min(10, len(pose))
        for i in range(attempt):
            grip_pose = pose[i]
            pre_grip_pose = self.cal_pre_pose(grip_pose, 0.05)
            
            pre_joints = self.get_gripper_inverse(cur_joints, pre_grip_pose)
            if pre_joints is None:
                continue
            joints = self.get_gripper_inverse(pre_joints, grip_pose)
            if joints is None:
                continue
            return [pre_joints, joints], grip_pose
        return [], None



class CameraKinematics:
    def __init__(self, base_coordinate, offset):

        self.base_coordinate = np.array(base_coordinate, dtype=np.float32)
        self.offset = np.array(offset, dtype=np.float32)
        self.build_camera_matrix()

        # 初始化机械臂算法， 用来将机械臂的末端和角度相互转化
        arm_model = rm_robot_arm_model_e.RM_MODEL_GEN_72_E  
        force_type = rm_force_type_e.RM_MODEL_RM_B_E        
        self.algo_handle = Algo(arm_model, force_type)      

    def build_camera_matrix(self):
        R = np.array([[0, -1, 0],
                      [1, 0, 0],
                      [0, 0, 1]],  dtype=np.float32)
        self.camera_to_end_matrix = create_4x4transform_matrix(R, self.offset)
        self.end_to_camera_matrix = create_4x4transform_matrix(R.T, -R.T @ self.offset) # 逆矩阵

    def get_camera_to_world_matrix(self, pos6d):
        x, y, z, rx, ry, rz = pos6d  
        R_end = rotation_matrix_from_euler_angles(rx, ry, rz)
        T_end = create_4x4transform_matrix(R_end, [x, y, z])
        trans_matrix = T_end @ self.camera_to_end_matrix
        return trans_matrix
    
    def get_world_to_camera_matrix(self, pos6d):
        x, y, z, rx, ry, rz = pos6d  
        R_end = rotation_matrix_from_euler_angles(rx, ry, rz)
        offset_end = np.array([x, y, z], dtype=np.float32)
        T_end = create_4x4transform_matrix(R_end.T, -R_end.T @ offset_end)
        trans_matrix = self.end_to_camera_matrix @ T_end
        return trans_matrix

    def transform_points_to_world(self, points_camera, trans_matrix):
        # Step 1: 扩展点云维度
        n = points_camera.shape[0]
        points_homogeneous = np.hstack((points_camera, np.ones((n, 1))))
        # Step 2: 应用变换矩阵
        points_world_homogeneous = np.dot(points_homogeneous, trans_matrix.T)
        # Step 3: 归一化齐次坐标
        points_world = points_world_homogeneous[:, :3] / points_world_homogeneous[:, 3, np.newaxis]
        points_world = points_world + self.base_coordinate
        return points_world

    def points_to_world(self, points, pos6d):
        trans_matrix = self.get_camera_to_world_matrix(pos6d)
        points_world = self.transform_points_to_world(points, trans_matrix)
        return points_world
    
    def depth_to_point_cloud(self, depth, rgb, intrinsics):
        height = intrinsics['height']
        width = intrinsics['width']
        ppx = intrinsics['ppx']
        ppy = intrinsics['ppy']
        fx = intrinsics['fx']
        fy = intrinsics['fy']

        u, v = np.meshgrid(np.arange(width), np.arange(height))
        z = depth
        x = (u - ppx) * z / fx
        y = (v - ppy) * z / fy

        points = np.stack([x, y, z], axis=-1)
        valid_mask = ~np.isnan(z) & (z > 0)
        points = points[valid_mask]
        colors = None
        if rgb is not None:
            colors = rgb[valid_mask]
        

        return points, colors
    
    def world_to_points(self, points_world, pos6d):
        trans_matrix = self.get_world_to_camera_matrix(pos6d)
        points_world_shifted = points_world - self.base_coordinate
        n = points_world_shifted.shape[0]
        points_homogeneous = np.hstack((points_world_shifted, np.ones((n, 1))))
        points_camera_homogeneous = np.dot(points_homogeneous, trans_matrix.T)
        points_camera = points_camera_homogeneous[:, :3] / points_camera_homogeneous[:, 3, np.newaxis]
        return points_camera
    
    def points_rotation_to_world(self, rotation_matrix, pos6d):
        trans_matrix = self.get_camera_to_world_matrix(pos6d)
        rotation_matrix = trans_matrix[:3, :3] @ rotation_matrix
        return rotation_matrix
    

    def get_camera_forward(self, joints):
        # 返回夹抓的相机坐标
        pose6d = self.algo_handle.rm_algo_forward_kinematics(joints) 
        trans_matrix = self.get_camera_to_world_matrix(pose6d)
        trans_matrix[:3, 3] += self.base_coordinate
        x, y, z = trans_matrix[:3, 3].tolist()
        rx, ry, rz = euler_angles_from_rotation_matrix(trans_matrix[:3, :3])
        return x, y, z, rx, ry, rz
    

    def get_camera_inverse(self, cur_joints, camera_pose):
        # 根据相机位姿得到机械臂的角度
        x, y, z, rx, ry, rz = camera_pose
        x, y, z = x - self.base_coordinate[0], y - self.base_coordinate[1], z - self.base_coordinate[2]

        R = rotation_matrix_from_euler_angles(rx, ry, rz)
        T = create_4x4transform_matrix(R, [x, y, z])
        trans_matrix = T @ self.end_to_camera_matrix

        rx, ry, rz =  euler_angles_from_rotation_matrix(trans_matrix[:3, :3])
        x, y, z = trans_matrix[:3, 3].tolist()
        params = rm_inverse_kinematics_params_t(cur_joints, [x, y, z, rx, ry, rz], flag=1)
        ret, q_out = self.algo_handle.rm_algo_inverse_kinematics(params)
        if ret == 0:
            return q_out
        else:
            return None




# if __name__ == '__main__':
#     base_coordinate = [0.0, 0.0, 0.0]
#     gripper_length = 0.155
#     kinematics = Kinematics(base_coordinate, gripper_length)
#     joints = [0.0, 0.0, 0.0, -90, 0.0, 0.0, 0.0]
#     gripper_pose = kinematics.get_gripper_forward(joints)
#     print(gripper_pose)

#     cur_joints = [0.0, 0.0, 0.0, -80, 0.0, 0.0, 0.0]
#     joints = kinematics.get_gripper_inverse(cur_joints, gripper_pose)
#     print(joints)