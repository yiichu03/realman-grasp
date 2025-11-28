import os
import math
def glance(envir, arm, save_dir):
    # 先复位
    end_pose = [0.0, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0]
    left, right = 0, 1
    envir.action("movej", label=left, joints=end_pose)
    envir.action("movej", label=right, joints=end_pose)
    arm_name = "left" if arm == 0 else "right"

    xy_path = [(0.3, 0.25), (0.3, 0.0), (0.3, -0.25), (0.5, -0.25), (0.5, 0.0), (0.5, 0.25)]
    z = 0.3
    base_coordinate = envir.arm_left.base_coordinate if arm == 0 else envir.arm_right.base_coordinate
    camera_kinematics = envir.arm_left.camera_kinematics if arm == 0 else envir.arm_right.camera_kinematics

    save_id = 0
    for x, y in xy_path:
        cam_pose = [x + base_coordinate[0], y + base_coordinate[1], z + base_coordinate[2], math.pi, 0.0, -math.pi / 2]
        # cur_joints = envir.get_joints()[arm_name]
        cur_joints = envir.get_obs(use_camera=False)[arm_name]["joints"]
        new_joints = camera_kinematics.get_camera_inverse(cur_joints, cam_pose)
        if new_joints is None:
            print("inverse failed for", cam_pose)
            assert False 
        envir.action("movej", label=arm, joints=new_joints)
        obs = envir.get_obs()
        envir.save_data(obs, os.path.join(save_dir, f"{save_id:04}"))
        save_id += 1


    envir.action("movej", label=left, joints=end_pose)
    envir.action("movej", label=right, joints=end_pose)
