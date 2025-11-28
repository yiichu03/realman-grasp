import gymnasium as gym
import numpy as np
import sapien
import torch

import mani_skill.envs
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.structs.pose import Pose
from mani_skill.agents.robots import Panda # 使用 Panda 机械臂
from mani_skill.agents.controllers import PDEEPosController, PDJointPosController, PDEEPoseController
from mani_skill.sensors.camera import CameraConfig
from transforms3d.euler import euler2quat, quat2euler

# ---------------------------------------------------------------------------- #
# 环境设置
# ---------------------------------------------------------------------------- #
class DualArmBookPickupEnv(BaseEnv):
    SUPPORTED_ROBOTS = {"panda": Panda}
    SUPPORTED_REWARD_MODES = ["dense", "sparse"]

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, reward_mode="dense", control_mode="pd_ee_delta_pose", **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        # 使用两个 Panda 机器人
        super().__init__(*args, robot_uids=["panda", "panda"], reward_mode=reward_mode, control_mode=control_mode, **kwargs)

    def _initialize_sensors(self):
        # 添加一些相机用于可视化和可能的视觉输入
        self.cameras = [
            CameraConfig(
                "base_camera",
                p=[0.5, 0, 0.6],
                q=euler2quat(0, np.pi / 6, 0), # Slightly tilted down
                width=128,
                height=128,
                fov=np.pi / 2,
                near=0.01,
                far=10,
            ),
             CameraConfig(
                "side_camera",
                p=[0.0, -0.6, 0.4], # Positioned to the side
                q=euler2quat(0, np.pi / 8, -np.pi/2), # Rotated to look towards the center
                width=128,
                height=128,
                fov=np.pi / 2,
                near=0.01,
                far=10,
            )
        ]
        self.camera_configs = {cfg.uid: cfg for cfg in self.cameras}
        self.sensor_configs.update(self.camera_configs)


    def _load_scene(self, options: dict):
        # 添加地面和桌子
        self.ground = actors.build_ground(self.scene)
        self.table = actors.build_table(self.scene, altitude=0.0)

        # 创建书本模型（使用长方体替代）
        builder = self.scene.create_actor_builder()
        # 书本尺寸 (长, 宽, 高) - 可调整
        book_half_size = [0.1, 0.07, 0.015]
        builder.add_box_collision(half_size=book_half_size)
        builder.add_box_visual(half_size=book_half_size, color=[0.3, 0.1, 0.1]) # 深棕色
        self.book = builder.build(name="book")
        self.book_half_size = torch.tensor(book_half_size, device=self.device)

    def _initialize_actors(self):
        # 将书本放在桌子中央靠前的位置
        book_pose = Pose.create_from_pq(p=[0.15, 0, self.book_half_size[2]])
        self.book.set_pose(book_pose)

    def _initialize_agents(self):
        # 对称放置两个 Panda 机械臂
        # Panda 默认基座位置 [0, 0, 0]
        # 我们需要将它们移动到桌子两侧

        # 手臂 1 (Pusher) 在左侧 (y > 0)
        qpos1 = np.array(
            [0.0, np.pi / 8, 0.0, -5 * np.pi / 8, 0.0, 3 * np.pi / 4, np.pi / 4, 0.04, 0.04] # slightly raised, open gripper
        )
        qpos1 += self._episode_rng.normal(0, self.robot_init_qpos_noise, len(qpos1))
        self.agents[0].robot.set_qpos(qpos1)
        self.agents[0].robot.set_pose(Pose.create_from_pq(p=[-0.4, 0.3, 0.0])) # Move base

        # 手臂 2 (Catcher) 在右侧 (y < 0)
        qpos2 = np.array(
            [0.0, np.pi / 8, 0.0, -5 * np.pi / 8, 0.0, 3 * np.pi / 4, np.pi / 4, 0.04, 0.04] # slightly raised, open gripper
        )
        qpos2 += self._episode_rng.normal(0, self.robot_init_qpos_noise, len(qpos2))
        self.agents[1].robot.set_qpos(qpos2)
        self.agents[1].robot.set_pose(Pose.create_from_pq(p=[-0.4, -0.3, 0.0])) # Move base


    def _get_obs_extra(self) -> torch.Tensor:
        # 可以添加额外的观测信息，例如书本的位置姿态
        obs = [self.book.pose.p, self.book.pose.q]
        return torch.cat(obs, dim=-1)

    def evaluate(self):
        # 评估任务是否成功 (例如，手臂2抓住了书并且抬起)
        # 这里只是一个简单的示例
        book_pos = self.book.pose.p
        catcher_tcp_pos = self.agents[1].tcp.pose.p # Catcher TCP
        is_grasped = self.agents[1].is_grasping(self.book) # (需要实现或使用现有 is_grasping)
        is_lifted = book_pos[2] > 0.1 # 书本被抬起的高度阈值

        # 简单的成功条件：书被抓住并抬起
        success = is_grasped and is_lifted
        return {"success": success}

    def compute_dense_reward(self, obs, action, info):
        # 可以设计密集的奖励函数引导学习，但这里我们用外部控制
        return torch.zeros(self.num_envs, device=self.device)

    def compute_sparse_reward(self, obs, action, info):
        # 稀疏奖励：任务成功时给予奖励
        success = info["success"]
        reward = success.float()
        return reward

    def _register_controllers(self):
        # 为两个 Panda 机器人注册控制器
        # 使用末端姿态增量控制器
        controllers = {}
        for i in range(2):
            controllers[f"agent{i}"] = PDEEPoseController(
                self.agents[i].robot.active_joints,
                pos_lower=-0.1, pos_upper=0.1,
                rot_lower=-0.2, rot_upper=0.2,
                stiffness=1000, damping=100, force_limit=100,
                ee_link=self.agents[i].robot.ee_link_name,
                urdf_path=self.agents[i].robot.urdf_path,
            )
        return controllers

    def _get_default_scene_config(self):
        scene_config = super()._get_default_scene_config()
        # 增加物理步长，让仿真更稳定
        scene_config.solver_iterations = 15
        scene_config.solver_velocity_iterations = 5
        return scene_config

# ---------------------------------------------------------------------------- #
# 控制逻辑 (简化版 - 替换为 LLM/Vision API 调用)
# ---------------------------------------------------------------------------- #

def get_book_pose_from_vision(env: DualArmBookPickupEnv):
    # --- Placeholder for Vision API ---
    # 1. 从 env.get_obs() 获取相机图像
    # obs = env.get_obs()
    # rgb = obs['sensor_data']['base_camera']['rgb'] # Example
    # depth = obs['sensor_data']['base_camera']['depth'] # Example
    # 2. 调用 SAM/DINO 等模型进行分割/检测，获取书本的掩码或边界框
    # 3. 结合深度信息估计书本在世界坐标系下的 3D 位置姿态
    # --- End Placeholder ---

    # 简化：直接从仿真获取真实姿态
    return env.book.pose

def plan_actions_with_llm(current_state, goal="pick up the book"):
    # --- Placeholder for LLM API ---
    # 1. 构建 Prompt: 包含当前状态 (机器人姿态, 书本姿态, 任务阶段), 目标
    # 2. 调用 LLM API (e.g., Gemini, GPT-4) 获取下一步或一系列动作指令
    #    例如返回："Move arm1 to push book", "Move arm2 to catch", "Close gripper2", "Lift arm2"
    # 3. 解析 LLM 返回的指令，映射到具体的机器人动作原语
    # --- End Placeholder ---

    # 简化：硬编码动作序列
    # 返回当前应该执行的阶段名称
    # (这是一个非常简化的状态机)
    book_pos = current_state['book_pose'].p.cpu().numpy().squeeze()
    pusher_tcp_pos = current_state['pusher_tcp_pose'].p.cpu().numpy().squeeze()
    catcher_tcp_pos = current_state['catcher_tcp_pose'].p.cpu().numpy().squeeze()
    is_catcher_grasping = current_state['is_catcher_grasping'] # Placeholder

    table_edge_x = 0.3 # 假设桌子边缘 x 坐标

    if book_pos[2] > 0.1 and is_catcher_grasping:
         return "lifted"
    elif is_catcher_grasping:
        return "lift"
    elif book_pos[0] > table_edge_x - 0.05 and abs(book_pos[1] - catcher_tcp_pos[1]) < 0.05 and book_pos[2] < catcher_tcp_pos[2] + 0.05:
        # 如果书靠近边缘并且在 Catcher 上方附近
         return "grasp"
    elif book_pos[0] > table_edge_x - 0.08: # 书已靠近边缘
        return "wait_for_catch" # Pusher 等待，Catcher 准备接
    elif abs(pusher_tcp_pos[0] - book_pos[0]) < 0.05 and pusher_tcp_pos[2] < book_pos[2] + 0.05: # Pusher 接触到书
         return "push"
    else:
        return "move_pusher_to_book"


def compute_target_pose_for_action(action_phase, current_state):
    pusher_agent = current_state['pusher_agent']
    catcher_agent = current_state['catcher_agent']
    book_pose = current_state['book_pose']

    pusher_tcp_pose = pusher_agent.tcp.pose
    catcher_tcp_pose = catcher_agent.tcp.pose

    target_pose_pusher = pusher_tcp_pose # 默认为当前姿态 (保持不动)
    target_pose_catcher = catcher_tcp_pose
    gripper_action_pusher = 0 # 0 = no change, 1 = close, -1 = open
    gripper_action_catcher = 0

    # 目标 Z 高度 (略高于书本/桌面)
    hover_height = 0.1
    push_height = book_pose.p[0, 2] + 0.01 # 推动时的高度
    catch_height = 0.01 # 接书时的高度，略低于桌面

    table_edge_x = 0.3 # 桌子边缘x坐标
    catch_y = catcher_tcp_pose.p[0, 1] # catcher Y 坐标基本不变

    if action_phase == "move_pusher_to_book":
        # 移动到书本后方准备推
        target_p = book_pose.p + torch.tensor([[-0.1, 0, hover_height - book_pose.p[0,2]]], device=book_pose.device) # 移动到书后上方
        # 保持末端方向朝下
        target_q = euler2quat(0, np.pi * 0.6, 0) # 指向下方
        target_pose_pusher = Pose.create_from_pq(p=target_p, q=target_q)
        gripper_action_pusher = -1 # 打开夹爪以防碰撞

    elif action_phase == "push":
        # 向前推 (增加 x 坐标)
        target_p = pusher_tcp_pose.p + torch.tensor([[0.03, 0, 0]], device=pusher_tcp_pose.device) # 每次推动一小步
        # 保持姿态不变
        target_pose_pusher = Pose.create_from_pq(p=target_p, q=pusher_tcp_pose.q)

    elif action_phase == "wait_for_catch":
        # Pusher 保持当前位置或稍微后退
        target_pose_pusher = pusher_tcp_pose # 保持

        # Catcher 移动到桌子边缘下方准备接住
        target_p_catcher = torch.tensor([[table_edge_x + 0.02, catch_y, catch_height]], device=catcher_tcp_pose.device)
        # 夹爪朝上
        target_q_catcher = euler2quat(0, 0, np.pi / 2) # Y 轴朝上 (需要根据具体机器人调整)
        target_pose_catcher = Pose.create_from_pq(p=target_p_catcher, q=target_q_catcher)
        gripper_action_catcher = -1 # 打开夹爪

    elif action_phase == "grasp":
        # Catcher 闭合夹爪
        target_pose_catcher = catcher_tcp_pose # 保持位置
        gripper_action_catcher = 1 # 闭合

    elif action_phase == "lift":
        # Catcher 向上抬起
        target_p_catcher = catcher_tcp_pose.p + torch.tensor([[0, 0, 0.15]], device=catcher_tcp_pose.device) # 向上移动
        target_pose_catcher = Pose.create_from_pq(p=target_p_catcher, q=catcher_tcp_pose.q)
        gripper_action_catcher = 0 # 保持夹紧

    elif action_phase == "lifted":
        # 任务完成，保持不动
        pass

    # 将目标姿态转换为控制器期望的格式 (delta_pose)
    # 注意: PDEEPoseController 期望的是 [delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw] + gripper
    # 我们需要计算当前姿态和目标姿态之间的差异

    # --- Pusher Action ---
    delta_p_pusher = target_pose_pusher.p - pusher_tcp_pose.p
    # 计算旋转差异 (简单的欧拉角差值，可能需要更鲁棒的方法如轴角)
    current_euler_pusher = quat2euler(pusher_tcp_pose.q.cpu().numpy().squeeze())
    target_euler_pusher = quat2euler(target_pose_pusher.q if isinstance(target_pose_pusher.q, np.ndarray) else target_pose_pusher.q.cpu().numpy().squeeze())
    # 确保欧拉角在 (-pi, pi] 范围，并计算最短路径差异
    delta_rot_pusher = (target_euler_pusher - current_euler_pusher + np.pi) % (2 * np.pi) - np.pi
    delta_rot_pusher_tensor = torch.tensor([delta_rot_pusher], device=pusher_tcp_pose.device)
    action_pusher = torch.cat([delta_p_pusher, delta_rot_pusher_tensor, torch.tensor([[gripper_action_pusher]], device=pusher_tcp_pose.device)], dim=1)

    # --- Catcher Action ---
    delta_p_catcher = target_pose_catcher.p - catcher_tcp_pose.p
    current_euler_catcher = quat2euler(catcher_tcp_pose.q.cpu().numpy().squeeze())
    target_euler_catcher = quat2euler(target_pose_catcher.q if isinstance(target_pose_catcher.q, np.ndarray) else target_pose_catcher.q.cpu().numpy().squeeze())
    delta_rot_catcher = (target_euler_catcher - current_euler_catcher + np.pi) % (2 * np.pi) - np.pi
    delta_rot_catcher_tensor = torch.tensor([delta_rot_catcher], device=catcher_tcp_pose.device)
    action_catcher = torch.cat([delta_p_catcher, delta_rot_catcher_tensor, torch.tensor([[gripper_action_catcher]], device=catcher_tcp_pose.device)], dim=1)

    # 合并两个手臂的动作
    # 控制器期望的动作维度通常是 7 (6D pose + 1 gripper) * num_robots
    # 这里假设每个Panda的控制器是7维：[dx,dy,dz,droll,dpitch,dyaw,gripper]
    # 确认Panda的PDEEPoseController是否真的是这个维度
    # Panda有7个关节+2个夹爪关节，但EE姿态控制通常是6D + 1个夹爪控制位

    # 调整动作维度以匹配环境期望 (可能需要检查 env.action_space)
    # 假设环境期望的动作是两个7维动作的拼接
    final_action_pusher = action_pusher.squeeze()[:7] # 取前7维
    final_action_catcher = action_catcher.squeeze()[:7] # 取前7维

    # 需要根据实际环境的 control_mode 和 agent 配置来确定最终 action 格式
    # 如果 control_mode 是 'pd_ee_delta_pose' 对应每个 agent，则拼接即可
    combined_action = torch.cat([final_action_pusher, final_action_catcher], dim=0)

    # print(f"Phase: {action_phase}, Pusher TargetP: {target_pose_pusher.p.cpu().numpy()}, Catcher TargetP: {target_pose_catcher.p.cpu().numpy()}")
    # print(f"Combined Action: {combined_action.cpu().numpy()}")

    return combined_action


# ---------------------------------------------------------------------------- #
# 主程序
# ---------------------------------------------------------------------------- #
def main():
    # 使用 'human' 渲染模式进行可视化
    env = gym.make(
        "DualArmBookPickup-v1", # 需要先注册这个环境 ID
        num_envs=1, # 只运行一个环境实例
        robot_uids=["panda", "panda"],
        control_mode="pd_ee_delta_pose", # 使用末端增量姿态控制
        render_mode="human",
        # camera_configs= # 可以覆盖默认相机
    )

    print("Environment Created")
    print("Observation Space:", env.observation_space)
    print("Action Space:", env.action_space) # 检查动作空间维度

    obs, info = env.reset()
    done = False
    step = 0
    max_steps = 1000 # 最大仿真步数
    action_phase = None # 当前任务阶段

    # 模拟 is_grasping 状态 (简化)
    simulated_is_grasping = False

    while step < max_steps:
        # 1. 获取当前状态 (包括来自 Vision API 的书本姿态)
        book_pose = get_book_pose_from_vision(env) # 使用占位符或仿真真值
        pusher_agent = env.agents[0]
        catcher_agent = env.agents[1]
        pusher_tcp_pose = pusher_agent.tcp.pose
        catcher_tcp_pose = catcher_agent.tcp.pose

        # 更新模拟抓取状态
        if action_phase == "grasp":
             # 简单模拟：如果夹爪闭合且书本在附近，则认为抓取成功
             gripper_qpos = catcher_agent.robot.get_qpos()[-2:] # 获取夹爪关节位置
             # print(f"Gripper qpos: {gripper_qpos.cpu().numpy()}")
             if torch.all(gripper_qpos < 0.01): # 夹爪闭合阈值
                 dist = torch.linalg.norm(book_pose.p - catcher_tcp_pose.p)
                 if dist < 0.08: # 距离阈值
                     simulated_is_grasping = True
                     print("** Grasped! **")


        current_state = {
            "book_pose": book_pose,
            "pusher_tcp_pose": pusher_tcp_pose,
            "catcher_tcp_pose": catcher_tcp_pose,
            "pusher_agent": pusher_agent,
            "catcher_agent": catcher_agent,
            "is_catcher_grasping": simulated_is_grasping,
        }

        # 2. 使用 LLM 进行动作规划 (获取当前阶段)
        action_phase = plan_actions_with_llm(current_state)
        print(f"Step: {step}, Phase: {action_phase}")

        if action_phase == "lifted":
            print("Task Completed Successfully!")
            break

        # 3. 计算当前阶段的目标姿态和动作
        action = compute_target_pose_for_action(action_phase, current_state)

        # 执行动作
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # 渲染 (如果使用 human 模式，会自动渲染)
        # env.render() # 如果不是 human 模式，需要手动调用

        if done:
            print("Episode finished.")
            # obs, info = env.reset() # 可以选择重置开始新的 episode
            break

        step += 1

    env.close()
    print("Environment Closed")

if __name__ == "__main__":
    # 注册自定义环境
    from mani_skill.utils.registration import register_env
    register_env("DualArmBookPickup-v1", DualArmBookPickupEnv)

    main() 