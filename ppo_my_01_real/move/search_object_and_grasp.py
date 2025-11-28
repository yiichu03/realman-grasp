from utils.arm import DualArmEnvironment
import cv2
import os
import numpy as np
import time
import math
# from api.skill import glance
from api.det import det_object
from api.move2grasp import move_then_grasp
from api.request import RequestManager
import logging
import traceback
from datetime import datetime




cam_offset_left = [0.08920562267303467, -0.035115666687488556, 0.0456555001437664]
cam_offset_right = [0.08334343135356903, -0.04065660759806633, 0.042476411908864975]
gripper_left_length = 0.158
gripper_right_length = 0.142
leftarm_config = {
    "mode": 2,
    "ip": "192.168.31.19",
    "port": 8080,
    "base_coordinate": [0.0, 0.25, 0.0],
    "gripper_length": gripper_left_length,
    "cam_offset": cam_offset_left,
    "device_id": 0 
}
rightarm_config = {
    "mode": None,
    "ip": "192.168.31.18",
    "port": 8080,
    "base_coordinate": [0.0, -0.25, 0.0],
    "gripper_length": gripper_right_length,
    "cam_offset": cam_offset_right,
    "device_id": 1
}

envir = DualArmEnvironment(leftarm_config, rightarm_config)
# envir = AsyncDualArmEnvironment(leftarm_config, rightarm_config)
left, right = 0, 1
router = RequestManager()

end_pose = [0.0, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0]

 
envir.action("movej", label=left, joints=end_pose)
envir.action("movej", label=right, joints=end_pose)


# text = "yellow banana"
text = "green cube"
objects = det_object(envir, text, left, router)

print(objects)
# [{'label': 'yellow banana', 'center': [0.4638967294773894, 0.15174076058766262, -0.31957879643886056]}]
center = objects[0]["center"]
label = objects[0]["label"]

move_then_grasp(envir, center, left, router)

time.sleep(1)
envir.action("open_gripper", label=left)



