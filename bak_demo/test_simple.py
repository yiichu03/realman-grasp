#!/usr/bin/env python3
# 简单测试脚本，测试DualArmBookPickupEnv的初始化
from dual_arm_gen72_book_pickup import DualArmBookPickupEnv

def main():
    print("==== 测试 DualArmBookPickupEnv 初始化 ====")
    try:
        env = DualArmBookPickupEnv(
            num_envs=1,
            robot_uids=["gen72_eg2_robot", "gen72_eg2_robot"],
            control_mode="pd_ee_delta_pose",
            reward_mode="dense"
        )
        print("==== 环境初始化成功! ====")
        print(f"Robots: {env.robots}")
        env.close()
    except Exception as e:
        print(f"初始化失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 