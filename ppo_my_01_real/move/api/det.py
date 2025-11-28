

from utils.arm import DualArmEnvironment
from .request import RequestManager
import numpy as np
import cv2
import copy 
from PIL import Image
import time



def det_object(envir: DualArmEnvironment, text, arm: int, router: RequestManager):
    # 实现功能
    # 给定文本,在左/右桌子上搜索指定物体,返回物体的位置。
    view_joints = [0.0, 0.0, 0.0, 0.0, 0.0, -70.0, 0.0]
    end_pose = [0.0, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0]
    another_arm = 1 if arm == 0 else 0
    envir.action("movej", label=another_arm, joints=end_pose)
    envir.action("movej", label=arm, joints=view_joints)
    
    arm_name = "left" if arm == 0 else "right"
    obs = envir.get_obs()

    # 1.复位
    envir.action("movej", label=arm, joints=end_pose)

    # 2.计算物体中心点
    rgb = obs[arm_name]["rgb"]
    depth = obs[arm_name]["depth"]
    intrinsics = obs[arm_name]["intrinsics"]
    gripper_kinematics = envir.arm_left.gripper_kinematics if arm == 0 else envir.arm_right.gripper_kinematics
    pose = gripper_kinematics.get_arm_end_pose(obs[arm_name]["joints"])

    request = {
        "image": rgb.tolist(),
        "task": "seg_open",
        "text": text,
    }
    response = router.send(request)
    masks = response["masks"]
    masks = np.array(masks)
    labels = response["labels"]
    
    camera_kinematics = envir.arm_left.camera_kinematics if arm == 0 else envir.arm_right.camera_kinematics
    

    centers = []
    for i, (mask, label) in enumerate(zip(masks, labels)):
        
        depth_mask = copy.deepcopy(depth)
        depth_mask[mask == 0] = 0

        points, _ = camera_kinematics.depth_to_point_cloud(depth_mask, None, intrinsics)
        points = points / 1000 

        points = camera_kinematics.points_to_world(points, pose)

        center = np.median(points, axis=0) # 计算对象中位点的位置
        # print(center)
        centers.append({
            "label": label,
            "center": center.tolist(),
        })

    return centers
    
    
