from Robotic_Arm.rm_robot_interface import *
from .camera import RealsceneCamera
from .kinematics import GripperKinematics, CameraKinematics
import time
import threading
import queue
from datetime import datetime
import json
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor 
from threading import Lock
import logging
import traceback
import multiprocessing
# from api.grasp import view_grasp

class DualArmEnvironment:
    def __init__(self, 
                leftarm_config,
                rightarm_config,
                ):
        self.arm_left = Gen72Arm(
            mode=leftarm_config["mode"],
            ip=leftarm_config["ip"],
            port=leftarm_config["port"],
            base_coordinate=leftarm_config["base_coordinate"],
            gripper_length=leftarm_config["gripper_length"],
            cam_offset=leftarm_config["cam_offset"],
            device_id=leftarm_config["device_id"],
        )
        self.arm_right = Gen72Arm(
            mode=rightarm_config["mode"],
            ip=rightarm_config["ip"],
            port=rightarm_config["port"],
            base_coordinate=rightarm_config["base_coordinate"],
            gripper_length=rightarm_config["gripper_length"],
            cam_offset=rightarm_config["cam_offset"],
            device_id=rightarm_config["device_id"],
        )

        self._record_thread = None
        self._record_flag = False
        self._save_dir = None
        self._executor = ThreadPoolExecutor(max_workers=8)  

    def action(self, act_type, label, **kwargs):
        arm  = self.arm_left if label == 0 else self.arm_right
        if act_type == "movej":
            arm.movej(kwargs["joints"])
        elif act_type == "movejs":
            arm.movejs(kwargs["joints_list"])
        elif act_type == "movel":
            arm.movel(kwargs["pose"])
        elif act_type == "open_gripper":
            arm.open_gripper()
        elif act_type == "close_gripper":
            arm.close_gripper()
        elif act_type == "continue_close_gripper":
            arm.continue_close_gripper()
        else:
            print("Unknown action type!")

    def get_obs(self, use_camera=True):

        data = {}
        for name, arm in zip(["left", "right"], [self.arm_left, self.arm_right]):
            # ret, joints_data = arm.robot.rm_get_joint_degree()
            ret, joints_data = arm.get_joint_degree()
            if ret != 0:
                print(ret , "Get joints data error!")
                exit(0)
            cur_data = {}
            cur_data["joints"] = joints_data
            if use_camera:
                cur_data.update(arm.camera.get_framedata())

            data[name] = cur_data
        return data
    
    
    def _record_loop(self):
        """后台线程，用于记录数据"""
        target_interval = 0.1
        while self._record_flag:
            start_time = time.time()

            data = self.get_obs()
            
            # 使用当前时间戳生成文件夹名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S%f")[:-3]  
            frame_dir = os.path.join(self._save_dir, timestamp)
            self._executor.submit(self.save_data, data, frame_dir)
            
            elapsed_time = time.time() - start_time
            sleep_time = max(0, target_interval - elapsed_time)
            time.sleep(sleep_time) 

    def save_data(self, data, frame_dir):
        os.makedirs(frame_dir, exist_ok=True)
        other_data = {}
        for name in ["left", "right"]:
            cur_data = data[name]
            # 保存 RGB 图片
            rgb_file = os.path.join(frame_dir, f"rgb_{name}.png")
            Image.fromarray(cur_data["rgb"]).save(rgb_file, format="PNG")
            # 保存深度图
            depth_file = os.path.join(frame_dir, f"depth_{name}.png")
            save_depth_as_rgb(cur_data["depth"], depth_file)

            other_data[name] = {key: value for key, value in cur_data.items() if key not in ["rgb", "depth", "points"]}

        other_data_file = os.path.join(frame_dir, "status.json")
        with open(other_data_file, "w") as f:
            json.dump(other_data, f, indent=4)  
            

    def start_record(self, save_dir):
        if not self._record_flag:
            # 确保保存目录存在
            os.makedirs(save_dir, exist_ok=True)
            self._save_dir = save_dir
            self._record_flag = True
            self._record_thread = threading.Thread(target=self._record_loop)
            self._record_thread.start()
            print(f"start record data, save_path: {self._save_dir}")

    def end_record(self):
        if self._record_flag:
            self._record_flag = False
            if self._record_thread is not None:
                self._record_thread.join()
            print("stop record data")

    def close(self):
        self.end_record() 
        self._executor.shutdown() 




class Gen72Arm:
    def __init__(self, 
                mode, 
                ip, 
                port, 
                base_coordinate=[0.0, 0.0, 0.0],
                gripper_length=0.155,
                cam_offset=[0.0, 0.0, 0.0],
                device_id=0, 
                ):
        self.camera = RealsceneCamera(device_id)
        self.robot = RoboticArm(mode) 
        self.handle = self.robot.rm_create_robot_arm(ip, port)
        self.base_coordinate = base_coordinate
        self.gripper_kinematics = GripperKinematics(base_coordinate, gripper_length)
        self.camera_kinematics = CameraKinematics(base_coordinate, cam_offset)

    

    def movej(self, joints):
        ret = self.robot.rm_movej(joints, v=10, r=0, connect=0, block=1)
        return ret 
    
    def movejs(self, joints_list):
        ret = True
        for joints in joints_list:
            cur = self.movej(joints)
            ret = cur and ret
        return ret

    def movel(self, pose):
        _, cur_joints = self.robot.rm_get_joint_degree()
        joints = self.gripper_kinematics.get_gripper_inverse(cur_joints, pose)
        # print(joints)
        if joints is None:
            return False
        else:
            self.movej(joints)
            return True

    def open_gripper(self):
        ret = self.robot.rm_set_gripper_release(500, block=True, timeout=5)
        return ret

    def close_gripper(self):
        ret = self.robot.rm_set_gripper_pick(500, force=1000, block=True, timeout=5)
        return ret
    
    def continue_close_gripper(self):
        ret = self.robot.rm_set_gripper_pick_on(500, force=1000, block=True, timeout=5)
        return ret
    
    def get_joint_degree(self):
        return self.robot.rm_get_joint_degree()






def save_depth_as_rgb(depth, output_path):
    # 确保输入是 uint16 类型
    # 拆分 16 位深度值为高 8 位（R）和低 8 位（G）
    r_channel = (depth >> 8).astype(np.uint8)  # 高 8 位
    g_channel = (depth & 0xFF).astype(np.uint8)  # 低 8 位
    b_channel = np.zeros_like(r_channel)  # B 通道补 0
    rgb_image = np.stack([r_channel, g_channel, b_channel], axis=-1)
    Image.fromarray(rgb_image).save(output_path, format="PNG")

def load_depth_from_rgb(input_path):
    # 打开 RGB 图像
    rgb_image = Image.open(input_path)
    rgb_array = np.array(rgb_image)
    # 提取 R 和 G 通道
    r_channel = rgb_array[:, :, 0].astype(np.uint16)  # 高 8 位
    g_channel = rgb_array[:, :, 1].astype(np.uint16)  # 低 8 位
    # 合并为 16 位深度值
    depth = (r_channel << 8) | g_channel
    return depth


def load_data_from_dir(load_dir):
    depth_left_path = os.path.join(load_dir, "depth_left.png")
    depth_right_path = os.path.join(load_dir, "depth_right.png")
    rgb_left_path = os.path.join(load_dir, "rgb_left.png")
    rgb_right_path = os.path.join(load_dir, "rgb_right.png")
    status_path = os.path.join(load_dir, "status.json")

    depth_left = load_depth_from_rgb(depth_left_path)
    depth_right = load_depth_from_rgb(depth_right_path)

    rgb_left = Image.open(rgb_left_path)
    rgb_left = np.array(rgb_left)
    rgb_right = Image.open(rgb_right_path)
    rgb_right = np.array(rgb_right)

    with open(status_path, "r") as f:
        status = json.load(f)

    return rgb_left, rgb_right, depth_left, depth_right, status