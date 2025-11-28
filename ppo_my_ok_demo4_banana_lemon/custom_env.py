#!/usr/bin/env python3
"""
自定义ManiSkill环境，针对GEN72-EG2机器人优化
"""

import numpy as np
import sapien
import torch
from mani_skill.utils import common
from mani_skill.utils.structs import Pose
from transforms3d.euler import euler2quat

from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.registration import register_env
from copy import deepcopy


@register_env("CustomPushCube-v1")
class CustomPushCubeEnv(PushCubeEnv):
    """针对GEN72-EG2机器人优化的PushCube环境"""

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        """重写初始化函数，优化机器人位置和姿势"""
        # 先调用父类的初始化
        super()._initialize_episode(env_idx, options)
        
        # 特定调整GEN72-EG2机器人
        if "gen72_eg2_robot" in self.agent.uid:
            print(f"调整GEN72-EG2机器人的初始位姿...")
            
            # 1. 调整机器人的位置，使其更接近方块
            b = len(env_idx)  # 批次大小
            
            # 创建新的机器人位置和姿势
            new_pos = torch.zeros((b, 3), device=self.device)
            new_pos[:, 0] = -0.261  # X坐标
            new_pos[:, 1] = -0.433  # Y坐标
            new_pos[:, 2] = -0.030  # Z坐标
            
            # 创建四元数 [1,0,0,0]
            new_quat = [1, 0, 0, 0]  # 不需要批量处理，Pose.create_from_pq会自动处理
            
            # 使用Pose.create_from_pq创建批量姿势
            new_pose = Pose.create_from_pq(p=new_pos, q=new_quat)
            
            # 设置新的机器人位置
            self.agent.robot.set_pose(new_pose)
            
            # 2. 手动设置关节位置
            # 获取关节数量
            joint_count = self.agent.robot.qpos.shape[-1]
            
            # 创建批量关节位置
            qpos_batch = torch.zeros((b, joint_count), device=self.device)
            
            # 如果有预定义姿势，使用它作为基础
            if "push_ready" in self.agent.keyframes:
                push_ready_pose = deepcopy(self.agent.keyframes["push_ready"])
                qpos_single = common.to_tensor(push_ready_pose.qpos, device=self.device)
                
                # 确保qpos的长度匹配
                if len(qpos_single) < joint_count:
                    padded_qpos = torch.zeros(joint_count, device=self.device)
                    padded_qpos[:len(qpos_single)] = qpos_single
                    qpos_single = padded_qpos
                elif len(qpos_single) > joint_count:
                    qpos_single = qpos_single[:joint_count]
                
                # 使用用户指定的关节角度
                qpos_single[0] = -0.703  # 第1个关节
                qpos_single[1] = -1.406  # 第2个关节
                qpos_single[2] = 1.664   # 第3个关节
                qpos_single[3] = -0.961  # 第4个关节
                qpos_single[4] = 0.562   # 第5个关节
                qpos_single[5] = -0.117  # 第6个关节
                qpos_single[6] = -0.445  # 第7个关节
                
                # 设置夹爪关节角度
                if len(qpos_single) > 7:
                    qpos_single[7] = 0.020  # 第1个夹爪关节
                    qpos_single[8] = 0.020  # 第2个夹爪关节
                    qpos_single[9] = 0.020  # 第3个夹爪关节
                    qpos_single[10] = 0.020  # 第4个夹爪关节
                
                # 复制到所有环境
                for i in range(b):
                    qpos_batch[i] = qpos_single
            else:
                # 如果没有预定义姿势，手动设置所有关节
                for i in range(b):
                    # 设置7个机械臂关节
                    qpos_batch[i, 0] = -0.703  # 第1个关节
                    qpos_batch[i, 1] = -1.406  # 第2个关节
                    qpos_batch[i, 2] = 1.664   # 第3个关节
                    qpos_batch[i, 3] = -0.961  # 第4个关节
                    qpos_batch[i, 4] = 0.562   # 第5个关节
                    qpos_batch[i, 5] = -0.117  # 第6个关节
                    qpos_batch[i, 6] = -0.445  # 第7个关节
                    
                    # 设置夹爪关节（如果有）
                    if joint_count > 7:
                        qpos_batch[i, 7] = 0.020  # 第1个夹爪关节
                        qpos_batch[i, 8] = 0.020  # 第2个夹爪关节
                        qpos_batch[i, 9] = 0.020  # 第3个夹爪关节
                        qpos_batch[i, 10] = 0.020  # 第4个夹爪关节
            
            # 设置关节位置
            self.agent.robot.set_qpos(qpos_batch)
            
            # 从agent获取正确的动作维度
            try:
                action_dim = 8  # 默认为8维控制
                
                # 确保动作维度正确
                if hasattr(self.agent, 'action_space'):
                    action_dim = self.agent.action_space.shape[0]
                
                # 固定的批处理大小
                batch_size = 128  # 与args.num_envs保持一致
                
                # 创建正确形状的动作张量
                action_zeros = torch.zeros((batch_size, action_dim), device=self.device)
                print(f"创建动作张量，形状: {action_zeros.shape}, 环境索引数量: {len(env_idx)}")
                
                # 设置动作
                self.agent.controller.set_action(action_zeros)
            except Exception as e:
                print(f"设置动作时出错: {e}")
                print(f"尝试不设置控制器动作，依赖默认行为")
            
            print(f"已设置GEN72-EG2机器人的自定义姿势")
        
        # 对于方块位置，也可以稍微调整，使任务更容易开始
        # 这里我们可以使方块离机器人更近一些
        if hasattr(self, "obj"):  # PushCube环境中方块是"obj"
            b = len(env_idx)
            new_cube_pos = torch.zeros((b, 3), device=self.device)
            new_cube_pos[:, 0] = -0.239  # X坐标
            new_cube_pos[:, 1] = 0.030   # Y坐标
            new_cube_pos[:, 2] = 0.025   # Z坐标
            
            # 创建四元数
            cube_quat = [1, 0, 0, 0]
            
            # 创建批量姿势
            new_cube_pose = Pose.create_from_pq(p=new_cube_pos, q=cube_quat)
            self.obj.set_pose(new_cube_pose)
            
            # 调整目标位置
            if hasattr(self, "goal_region"):
                new_target_pos = torch.zeros((b, 3), device=self.device)
                new_target_pos[:, 0] = -0.100  # X坐标
                new_target_pos[:, 1] = 0.000   # Y坐标
                new_target_pos[:, 2] = 0.001   # Z坐标
                
                # 创建四元数，与官方代码一致，绕Y轴旋转90度
                target_quat = euler2quat(0, np.pi / 2, 0)
                
                # 创建批量姿势
                new_target_pose = Pose.create_from_pq(p=new_target_pos, q=target_quat)
                self.goal_region.set_pose(new_target_pose)
        
        # 重新执行步骤以确保所有更改生效
        self.scene.step()


@register_env("CustomPickCube-v1")
class CustomPickCubeEnv(PickCubeEnv):
    """针对GEN72-EG2机器人优化的PickCube环境"""

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        """重写初始化函数，优化机器人位置和姿势"""
        # 先调用父类的初始化
        super()._initialize_episode(env_idx, options)
        
        # 特定调整GEN72-EG2机器人
        if "gen72_eg2_robot" in self.agent.uid:
            print(f"调整GEN72-EG2机器人的初始位姿...")
            
            # 1. 调整机器人的位置，使其更接近方块
            b = len(env_idx)  # 批次大小
            new_pos = torch.zeros((b, 3), device=self.device)
            new_pos[:, 0] = -0.261  # X坐标
            new_pos[:, 1] = -0.433  # Y坐标
            new_pos[:, 2] = -0.030  # Z坐标
            
            # 创建四元数 [1,0,0,0]
            new_quat = [1, 0, 0, 0]  # 不需要批量处理，Pose.create_from_pq会自动处理
            
            # 使用Pose.create_from_pq创建批量姿势
            new_pose = Pose.create_from_pq(p=new_pos, q=new_quat)
            
            # 设置新的机器人位置
            self.agent.robot.set_pose(new_pose)
            
            # 2. 设置更适合抓取任务的初始关节位置
            # 获取关节数量
            joint_count = self.agent.robot.qpos.shape[-1]
            
            # 创建批量关节位置
            qpos_batch = torch.zeros((b, joint_count), device=self.device)
            
            # 如果有预定义姿势，使用它作为基础
            if "grasp_ready" in self.agent.keyframes:
                grasp_ready_pose = deepcopy(self.agent.keyframes["grasp_ready"])
                qpos_single = common.to_tensor(grasp_ready_pose.qpos, device=self.device)
                
                # 确保qpos的长度匹配
                if len(qpos_single) < joint_count:
                    padded_qpos = torch.zeros(joint_count, device=self.device)
                    padded_qpos[:len(qpos_single)] = qpos_single
                    qpos_single = padded_qpos
                elif len(qpos_single) > joint_count:
                    qpos_single = qpos_single[:joint_count]
                
                # 使用用户指定的关节角度
                qpos_single[0] = -0.703  # 第1个关节
                qpos_single[1] = -1.406  # 第2个关节
                qpos_single[2] = 1.664   # 第3个关节
                qpos_single[3] = -0.961  # 第4个关节
                qpos_single[4] = 0.562   # 第5个关节
                qpos_single[5] = -0.117  # 第6个关节
                qpos_single[6] = -0.445  # 第7个关节
                
                # 设置夹爪关节角度
                if len(qpos_single) > 7:
                    qpos_single[7] = 0.020  # 第1个夹爪关节
                    qpos_single[8] = 0.020  # 第2个夹爪关节
                    qpos_single[9] = 0.020  # 第3个夹爪关节
                    qpos_single[10] = 0.020  # 第4个夹爪关节
                
                # 复制到所有环境
                for i in range(b):
                    qpos_batch[i] = qpos_single
            else:
                # 如果没有预定义姿势，手动设置所有关节
                for i in range(b):
                    # 设置7个机械臂关节
                    qpos_batch[i, 0] = -0.703  # 第1个关节
                    qpos_batch[i, 1] = -1.406  # 第2个关节
                    qpos_batch[i, 2] = 1.664   # 第3个关节
                    qpos_batch[i, 3] = -0.961  # 第4个关节
                    qpos_batch[i, 4] = 0.562   # 第5个关节
                    qpos_batch[i, 5] = -0.117  # 第6个关节
                    qpos_batch[i, 6] = -0.445  # 第7个关节
                    
                    # 设置夹爪关节（如果有）
                    if joint_count > 7:
                        qpos_batch[i, 7] = 0.020  # 第1个夹爪关节
                        qpos_batch[i, 8] = 0.020  # 第2个夹爪关节
                        qpos_batch[i, 9] = 0.020  # 第3个夹爪关节
                        qpos_batch[i, 10] = 0.020  # 第4个夹爪关节
            
            # 设置关节位置
            self.agent.robot.set_qpos(qpos_batch)
            
            # 从agent获取正确的动作维度
            try:
                action_dim = 8  # 默认为8维控制
                
                # 确保动作维度正确
                if hasattr(self.agent, 'action_space'):
                    action_dim = self.agent.action_space.shape[0]
                
                # 固定的批处理大小
                batch_size = 128  # 与args.num_envs保持一致
                
                # 创建正确形状的动作张量
                action_zeros = torch.zeros((batch_size, action_dim), device=self.device)
                print(f"创建动作张量，形状: {action_zeros.shape}, 环境索引数量: {len(env_idx)}")
                
                # 设置动作
                self.agent.controller.set_action(action_zeros)
            except Exception as e:
                print(f"设置动作时出错: {e}")
                print(f"尝试不设置控制器动作，依赖默认行为")
            
            print(f"已设置GEN72-EG2机器人的自定义姿势")
        
        # 对于方块位置，也可以稍微调整，使任务更容易开始
        if hasattr(self, "cube"):
            b = len(env_idx)
            new_cube_pos = torch.zeros((b, 3), device=self.device)
            new_cube_pos[:, 0] = -0.239  # X坐标
            new_cube_pos[:, 1] = 0.030   # Y坐标
            new_cube_pos[:, 2] = 0.025   # Z坐标
            
            # 创建四元数
            cube_quat = [1, 0, 0, 0]
            
            # 创建批量姿势
            new_cube_pose = Pose.create_from_pq(p=new_cube_pos, q=cube_quat)
            self.cube.set_pose(new_cube_pose)
            
            # 调整目标位置
            if hasattr(self, "target_site"):
                new_target_pos = torch.zeros((b, 3), device=self.device)
                new_target_pos[:, 0] = -0.100  # X坐标
                new_target_pos[:, 1] = 0.000   # Y坐标
                new_target_pos[:, 2] = 0.001   # Z坐标
                
                # 创建四元数，与官方代码一致，绕Y轴旋转90度
                target_quat = euler2quat(0, np.pi / 2, 0)
                
                # 创建批量姿势
                new_target_pose = Pose.create_from_pq(p=new_target_pos, q=target_quat)
                self.target_site.set_pose(new_target_pose)
        
        # 重新执行步骤以确保所有更改生效
        self.scene.step() 