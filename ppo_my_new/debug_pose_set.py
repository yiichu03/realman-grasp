#!/usr/bin/env python3
"""
自定义环境的姿态调试工具，可视化GEN72-EG2机器人初始位姿和动作
"""

import os
import sys
import time
import threading
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
import yaml
import json

try:
    import gymnasium as gym
    from gymnasium.wrappers import TimeLimit
except ImportError:
    import gym
    from gym.wrappers import TimeLimit

# 添加上级目录到系统路径
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

# 更新环境ID默认值 - 专用双臂环境
ENV_ID = 'TwoRobotPushCube-v1'  # 使用专用双机械臂环境
RENDER_MODE = 'human'  # 'human' or 'rgb_array'

# 环境初始化和机器人加载函数
def init_env(env_id=ENV_ID, robot_uids=None, render_mode=RENDER_MODE):
    """初始化ManiSkill环境"""
    print(f"创建环境 (使用 {robot_uids})...")
    try:
        if isinstance(robot_uids, list):
            # 将列表转换为元组以避免不可哈希错误
            robot_uids = tuple(robot_uids) if len(robot_uids) > 1 else robot_uids[0]
            
        # 创建环境
        env = gym.make(
            env_id,
            robot_uids=robot_uids,
            render_mode=render_mode,
            obs_mode='state',
            control_mode='pd_joint_delta_pos',
        )
        
        # 为了稳定性，使用TimeLimit装饰器
        env = TimeLimit(env, max_episode_steps=200)
        
        print("环境创建成功。")
        return env
    except Exception as e:
        print(f"环境初始化失败: {e}")
        return None

# UI界面类
class RobotControlGUI:
    def __init__(self, master, robot_uids=None):
        self.master = master
        self.master.title("机器人姿态调试工具")
        self.master.geometry("1200x800")
        self.master.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # 初始化环境变量
        self.env = None
        # 默认使用双机械臂配置
        self.robot_uids = robot_uids or ("gen72_eg2_robot", "gen72_eg2_robot")
        self.env_id = ENV_ID
        
        # 多线程控制
        self.running = True
        self.env_thread = None
        
        # 初始化控件状态存储
        self.control_values = {}
        
        # 初始化关节状态和目标
        self.all_joint_positions = []  # 存储所有机器人的关节位置
        self.all_joint_targets = []    # 存储所有机器人的目标位置
        
        # 初始化标记
        self.env_initialized = False
        
        # 创建UI框架
        self.create_widgets()
        
        # 初始化环境并启动线程
        self.init_env_and_thread()
        
    def create_widgets(self):
        """创建UI控件"""
        # 顶部区域 - 环境控制
        top_frame = ttk.Frame(self.master, padding="10")
        top_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # 环境选择下拉框
        env_label = ttk.Label(top_frame, text="环境:")
        env_label.pack(side=tk.LEFT, padx=5)
        
        self.env_var = tk.StringVar(value=self.env_id)
        env_options = [
            # 专用双机械臂环境
            'TwoRobotPushCube-v1',
            'TwoRobotPickCube-v1',
            # 兼容单/双机械臂环境
            'CustomPushCube-v1', 
            'CustomPickCube-v1',
        ]
        env_dropdown = ttk.Combobox(top_frame, textvariable=self.env_var, values=env_options, width=20)
        env_dropdown.pack(side=tk.LEFT, padx=5)
        env_dropdown.bind("<<ComboboxSelected>>", self.on_env_changed)
        
        # 机器人选择区域
        robot_label = ttk.Label(top_frame, text="机器人:")
        robot_label.pack(side=tk.LEFT, padx=5)
        
        # 默认选择双GEN72
        self.robot_var = tk.StringVar(value="双GEN72机器人")
        robot_options = ["单GEN72机器人", "双GEN72机器人"]
        robot_dropdown = ttk.Combobox(top_frame, textvariable=self.robot_var, values=robot_options, width=15)
        robot_dropdown.pack(side=tk.LEFT, padx=5)
        robot_dropdown.bind("<<ComboboxSelected>>", self.on_robot_changed)
        
        # 控制按钮
        reset_btn = ttk.Button(top_frame, text="重置环境", command=self.reset_env)
        reset_btn.pack(side=tk.LEFT, padx=5)
        
        apply_btn = ttk.Button(top_frame, text="应用初始位姿", command=self.apply_changes)
        apply_btn.pack(side=tk.LEFT, padx=5)
        
        # 机器人控制区域 (Notebook标签页)
        self.control_notebook = ttk.Notebook(self.master)
        self.control_notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # 默认添加两个机器人控制页
        self.add_robot_control_tab("左机械臂")
        self.add_robot_control_tab("右机械臂")
        
        # 状态栏
        self.status_var = tk.StringVar(value="准备就绪")
        status_label = ttk.Label(self.master, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_label.pack(fill=tk.X, side=tk.BOTTOM, padx=10, pady=5)
        
        # 底部区域 - 配置保存/加载
        bottom_frame = ttk.Frame(self.master, padding="10")
        bottom_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=10, pady=5)
        
        save_btn = ttk.Button(bottom_frame, text="保存配置", command=self.save_config)
        save_btn.pack(side=tk.LEFT, padx=5)
        
        load_btn = ttk.Button(bottom_frame, text="加载配置", command=self.load_config)
        load_btn.pack(side=tk.LEFT, padx=5)
        
        config_label = ttk.Label(bottom_frame, text="配置名称:")
        config_label.pack(side=tk.LEFT, padx=5)
        
        self.config_var = tk.StringVar(value="default_config")
        config_entry = ttk.Entry(bottom_frame, textvariable=self.config_var, width=20)
        config_entry.pack(side=tk.LEFT, padx=5)
        
    def add_robot_control_tab(self, name):
        """添加机器人控制标签页"""
        control_frame = ttk.Frame(self.control_notebook, padding="10")
        self.control_notebook.add(control_frame, text=name)
        
        # 控制区域分为左右两列
        left_frame = ttk.Frame(control_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        right_frame = ttk.Frame(control_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # 创建控件名称列表
        joint_labels = [f"关节 {i}" for i in range(12)]  # GEN72机器人有12个关节
        slider_ranges = [(-3.14, 3.14) for _ in range(12)]  # 弧度制
        
        # 为每个关节创建滑块控件
        for i, (label, range_val) in enumerate(zip(joint_labels, slider_ranges)):
            # 选择左右框架 (前6个在左，后6个在右)
            frame = left_frame if i < 6 else right_frame
            
            # 创建单个关节的控制框架
            joint_frame = ttk.Frame(frame)
            joint_frame.pack(fill=tk.X, pady=2)
            
            # 标签
            ttk.Label(joint_frame, text=label, width=10).pack(side=tk.LEFT)
            
            # 当前值标签
            value_var = tk.StringVar(value="0.00")
            ttk.Label(joint_frame, textvariable=value_var, width=8).pack(side=tk.RIGHT)
            
            # 滑块
            slider = ttk.Scale(
                joint_frame,
                from_=range_val[0],
                to=range_val[1],
                orient=tk.HORIZONTAL,
                length=200
            )
            slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
            
            # 绑定回调函数
            slider.bind("<Motion>", lambda e, v=value_var, s=slider: self.update_slider_value(v, s))
            
            # 存储控件引用以便后续访问
            widget_id = f"{name}_joint_{i}"
            self.control_values[widget_id] = {
                'slider': slider,
                'value_var': value_var
            }
            
    def update_slider_value(self, value_var, slider):
        """更新滑块值显示"""
        if not self.master.focus_get() == slider:
            return
        value_var.set(f"{slider.get():.2f}")
        
    def on_env_changed(self, event):
        """环境选择变更回调"""
        new_env_id = self.env_var.get()
        if new_env_id.startswith("TwoRobot"):
            # 如果选择了双臂环境，强制设置为双机械臂
            self.robot_var.set("双GEN72机器人")
            
            # 确保有两个控制标签页
            if len(self.control_notebook.tabs()) < 2:
                self.add_robot_control_tab("右机械臂")
                
            # 使用双机械臂配置
            self.robot_uids = ("gen72_eg2_robot", "gen72_eg2_robot")
        
        self.env_id = new_env_id
        self.status_var.set(f"环境已切换至 {new_env_id}")
        
        # 重新初始化环境
        self.init_env_and_thread()
        
    def on_robot_changed(self, event):
        """机器人选择变更回调"""
        robot_option = self.robot_var.get()
        
        if robot_option == "单GEN72机器人":
            self.robot_uids = "gen72_eg2_robot"
            
            # 如果选了单臂，但环境是专门的双臂环境，则切换回兼容环境
            if self.env_id.startswith("TwoRobot"):
                if "Push" in self.env_id:
                    self.env_id = "CustomPushCube-v1"
                else:
                    self.env_id = "CustomPickCube-v1"
                self.env_var.set(self.env_id)
                messagebox.showinfo("环境变更", f"已切换到兼容单臂的环境: {self.env_id}")
                
            # 清理控制标签页，只保留一个
            for tab in self.control_notebook.tabs()[1:]:
                self.control_notebook.forget(tab)
                
        elif robot_option == "双GEN72机器人":
            self.robot_uids = ("gen72_eg2_robot", "gen72_eg2_robot")
            
            # 确保有两个控制标签页
            if len(self.control_notebook.tabs()) < 2:
                self.add_robot_control_tab("右机械臂")
        
        self.status_var.set(f"已切换至 {robot_option}")
        
        # 重新初始化环境
        self.init_env_and_thread()
        
    def init_env_and_thread(self):
        """初始化环境并启动渲染线程"""
        # 停止当前线程
        if self.env_thread and self.env_thread.is_alive():
            self.running = False
            self.env_thread.join()
            
        # 重置标志
        self.running = True
        self.env_initialized = False
        
        # 清理现有环境
        if self.env:
            try:
                self.env.close()
            except:
                pass
            self.env = None
            
        # 初始化新环境
        self.env = init_env(self.env_id, self.robot_uids)
        if not self.env:
            self.status_var.set("环境初始化失败！")
            return
            
        # 重置环境
        self.reset_env()
        
        # 启动渲染线程
        self.env_thread = threading.Thread(target=self.render_loop)
        self.env_thread.daemon = True
        self.env_thread.start()
        
    def render_loop(self):
        """渲染循环，在独立线程中运行"""
        if not self.env:
            return
            
        while self.running:
            try:
                # 渲染环境
                self.env.render()
                time.sleep(0.016)  # ~60fps
                
                # 读取当前关节位置
                if not self.env_initialized:
                    self.read_current_joint_positions()
                    self.env_initialized = True
            except Exception as e:
                print(f"渲染线程出错: {e}")
                break
                
    def read_current_joint_positions(self):
        """读取当前环境中的机器人关节位置"""
        if not self.env or not hasattr(self.env, 'unwrapped'):
            return
            
        try:
            # 检查环境类型，使用正确的属性路径
            env_unwrapped = self.env.unwrapped
            
            # 清空当前列表
            self.all_joint_positions = []
            self.all_joint_targets = []
            
            # 确认环境使用双臂机器人
            if self.robot_var.get() == "双GEN72机器人":
                # 专用双臂环境 - 优先使用 left_agent/right_agent 属性
                if hasattr(env_unwrapped, 'left_agent') and hasattr(env_unwrapped, 'right_agent'):
                    # 使用 left_agent 和 right_agent 属性
                    left_qpos = env_unwrapped.left_agent.robot.qpos.cpu().numpy().flatten()
                    right_qpos = env_unwrapped.right_agent.robot.qpos.cpu().numpy().flatten()
                    
                    self.all_joint_positions = [left_qpos, right_qpos]
                    self.all_joint_targets = [left_qpos.copy(), right_qpos.copy()]
                    
                    # 更新UI
                    self.update_control_widgets(0, left_qpos)
                    self.update_control_widgets(1, right_qpos)
                    
                    print("已成功读取左右机械臂关节位置")
                # 尝试访问 agents 列表
                elif hasattr(env_unwrapped, 'agents') and len(env_unwrapped.agents) > 1:
                    # 使用 agents 列表
                    for i, agent in enumerate(env_unwrapped.agents):
                        agent_qpos = agent.robot.qpos.cpu().numpy().flatten()
                        self.all_joint_positions.append(agent_qpos)
                        self.all_joint_targets.append(agent_qpos.copy())
                        
                        # 更新UI
                        self.update_control_widgets(i, agent_qpos)
                        
                    print(f"已成功读取 {len(env_unwrapped.agents)} 个机械臂关节位置")
                else:
                    print("警告: 双臂环境无法访问机器人列表或left_agent/right_agent属性")
            else:
                # 单机器人模式
                agent_qpos = env_unwrapped.agent.robot.qpos.cpu().numpy().flatten()
                self.all_joint_positions = [agent_qpos]
                self.all_joint_targets = [agent_qpos.copy()]
                
                # 更新UI
                self.update_control_widgets(0, agent_qpos)
                print("已成功读取单机械臂关节位置")
                
            print(f"读取了 {len(self.all_joint_positions)} 个机器人的关节位置")
        except Exception as e:
            print(f"读取关节位置时出错: {e}")
            import traceback
            traceback.print_exc()
            
    def update_control_widgets(self, robot_idx, joint_positions):
        """根据机器人关节位置更新UI控件"""
        tab_count = len(self.control_notebook.tabs())
        if robot_idx >= tab_count:
            print(f"警告: 没有足够的控制标签页表示机器人 {robot_idx}")
            return
            
        # 确保关节位置长度与控件数量匹配
        n_joints = min(len(joint_positions), 12)  # GEN72有12个关节
        
        # 获取标签页名称
        tab_id = self.control_notebook.tabs()[robot_idx]
        robot_name = self.control_notebook.tab(tab_id, "text")
        
        # 更新滑块位置
        for joint_idx in range(n_joints):
            widget_id = f"{robot_name}_joint_{joint_idx}"
            if widget_id in self.control_values:
                value = float(joint_positions[joint_idx])
                
                # 更新滑块和显示值
                self.control_values[widget_id]['slider'].set(value)
                self.control_values[widget_id]['value_var'].set(f"{value:.2f}")
                
    def get_control_values(self, robot_idx=0):
        """获取特定机器人的当前控制值"""
        tab_count = len(self.control_notebook.tabs())
        if robot_idx >= tab_count:
            print(f"警告: 没有控制标签页表示机器人 {robot_idx}")
            return []
        
        # 获取标签页名称
        tab_id = self.control_notebook.tabs()[robot_idx]
        robot_name = self.control_notebook.tab(tab_id, "text")
            
        joint_values = []
        
        # 收集12个关节的值
        for joint_idx in range(12):
            widget_id = f"{robot_name}_joint_{joint_idx}"
            if widget_id in self.control_values:
                value = float(self.control_values[widget_id]['slider'].get())
                joint_values.append(value)
                
        return joint_values
        
    def reset_env(self):
        """重置环境到初始状态"""
        if not self.env:
            self.status_var.set("环境未初始化，无法重置")
            return
            
        try:
            print("重置环境...")
            self.env.reset()
            self.status_var.set("环境重置完成。")
            
            # 重新读取关节位置
            self.read_current_joint_positions()
        except Exception as e:
            self.status_var.set(f"环境重置出错: {e}")
            
    def apply_changes(self):
        """将UI中的设置应用到环境中"""
        if not self.env or not hasattr(self.env, 'unwrapped'):
            self.status_var.set("环境未初始化，无法应用设置")
            return
            
        try:
            print("应用初始位姿...")
            env_unwrapped = self.env.unwrapped
            
            # 获取设备
            device = getattr(env_unwrapped, 'device', 'cpu')
            print(f"应用更改到设备: {device}")
            
            # 判断环境类型和机器人数量
            is_dual_robot = self.robot_var.get() == "双GEN72机器人"
            
            # 优先使用专用的双臂环境
            if is_dual_robot and self.env_id.startswith("TwoRobot"):
                # 专用双臂环境
                try:
                    # 获取两个机器人的控制值
                    target_qpos1 = np.array(self.get_control_values(0))
                    target_qpos2 = np.array(self.get_control_values(1))
                    
                    # 获取机器人实例 - 优先使用 left_agent/right_agent
                    if hasattr(env_unwrapped, 'left_agent') and hasattr(env_unwrapped, 'right_agent'):
                        env_unwrapped.left_agent.reset_joint_positions(target_qpos1)
                        env_unwrapped.right_agent.reset_joint_positions(target_qpos2)
                        print("成功应用左右机械臂的初始位姿")
                    elif hasattr(env_unwrapped, 'agents') and len(env_unwrapped.agents) >= 2:
                        env_unwrapped.agents[0].reset_joint_positions(target_qpos1)
                        env_unwrapped.agents[1].reset_joint_positions(target_qpos2)
                        print("成功应用双机械臂的初始位姿 (使用agents列表)")
                    else:
                        raise AttributeError("找不到机械臂对象")
                    
                except Exception as e:
                    print(f"应用双机械臂位姿时出错: {e}")
            elif is_dual_robot:
                # 兼容双臂环境 (CustomPushCube/CustomPickCube)
                try:
                    # 尝试从 agents 列表获取
                    if hasattr(env_unwrapped, 'agents') and len(env_unwrapped.agents) > 1:
                        # 获取两个机器人的控制值
                        target_qpos1 = np.array(self.get_control_values(0))
                        target_qpos2 = np.array(self.get_control_values(1))
                        
                        # 设置关节位置
                        env_unwrapped.agents[0].reset_joint_positions(target_qpos1)
                        env_unwrapped.agents[1].reset_joint_positions(target_qpos2)
                        
                        print("成功应用双机械臂的初始位姿")
                    else:
                        raise AttributeError("无法找到环境的 'agents' 属性或列表为空")
                except Exception as e:
                    print(f"应用双机械臂位姿时出错: {e}")
                    print("可能原因：")
                    print("- 环境未正确初始化或未包含预期的对象/机器人。")
                    print("- ManiSkill 版本或环境结构与预期不符 (例如 'agents' 列表)。")
            else:
                # 单臂环境
                agent = env_unwrapped.agent
                target_qpos = np.array(self.get_control_values(0))
                agent.reset_joint_positions(target_qpos)
                print("成功应用单机械臂的初始位姿")
                
            self.status_var.set("初始位姿应用完成。")
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status_var.set(f"应用更改时出错: {e}")
            
    def save_config(self):
        """保存当前配置到文件"""
        config_name = self.config_var.get()
        if not config_name:
            messagebox.showerror("错误", "请输入配置名称")
            return
            
        # 创建配置目录
        config_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
        os.makedirs(config_dir, exist_ok=True)
        
        # 收集配置数据
        config_data = {
            "env_id": self.env_id,
            "robot_type": self.robot_var.get(),
            "robots": []
        }
        
        # 收集每个机器人的关节位置
        n_robots = 2 if self.robot_var.get() == "双GEN72机器人" else 1
        for i in range(n_robots):
            joint_values = self.get_control_values(i)
            config_data["robots"].append({
                "joint_positions": joint_values
            })
            
        # 保存到文件
        file_path = os.path.join(config_dir, f"{config_name}.json")
        with open(file_path, 'w') as f:
            json.dump(config_data, f, indent=2)
            
        self.status_var.set(f"配置已保存到 {file_path}")
        
    def load_config(self):
        """从文件加载配置"""
        config_name = self.config_var.get()
        if not config_name:
            messagebox.showerror("错误", "请输入配置名称")
            return
            
        # 查找配置文件
        config_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
        file_path = os.path.join(config_dir, f"{config_name}.json")
        
        if not os.path.exists(file_path):
            messagebox.showerror("错误", f"配置文件不存在: {file_path}")
            return
            
        # 加载配置
        try:
            with open(file_path, 'r') as f:
                config_data = json.load(f)
                
            # 更新环境和机器人类型
            self.env_id = config_data.get("env_id", self.env_id)
            self.env_var.set(self.env_id)
            
            robot_type = config_data.get("robot_type", "单GEN72机器人")
            self.robot_var.set(robot_type)
            
            if robot_type == "双GEN72机器人":
                self.robot_uids = ("gen72_eg2_robot", "gen72_eg2_robot")
                # 确保有两个标签页
                if len(self.control_notebook.tabs()) < 2:
                    self.add_robot_control_tab("右机械臂")
            else:
                self.robot_uids = "gen72_eg2_robot"
                # 移除多余的标签页
                for tab in self.control_notebook.tabs()[1:]:
                    self.control_notebook.forget(tab)
                    
            # 重新初始化环境
            self.init_env_and_thread()
            
            # 应用关节位置
            robots_data = config_data.get("robots", [])
            for i, robot_data in enumerate(robots_data):
                if i >= len(self.control_notebook.tabs()):
                    break
                    
                joint_positions = robot_data.get("joint_positions", [])
                self.update_control_widgets(i, joint_positions)
                
            self.status_var.set(f"配置已从 {file_path} 加载")
        except Exception as e:
            self.status_var.set(f"加载配置出错: {e}")
            
    def on_closing(self):
        """窗口关闭时的处理"""
        self.running = False
        if self.env:
            try:
                self.env.close()
            except:
                pass
        self.master.destroy()
        
# 主入口
def main():
    # 尝试导入自定义GEN72机器人
    try:
        print("导入GEN72-EG2机器人注册模块...")
        from robots.gen72_eg2_robot import register_gen72_eg2
        robot_uid = register_gen72_eg2()
        print(f"成功导入GEN72-EG2机器人，UID: {robot_uid}")
        
        # 在SUMO环境中注册机器人
        try:
            from mani_skill.envs.sapien_env import BaseEnv
            from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv
            from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
            
            if robot_uid not in PushCubeEnv.SUPPORTED_ROBOTS:
                PushCubeEnv.SUPPORTED_ROBOTS.append(robot_uid)
                print(f"已将 {robot_uid} 添加到 PushCubeEnv 的支持机器人列表中")
                
            if robot_uid not in PickCubeEnv.SUPPORTED_ROBOTS:
                PickCubeEnv.SUPPORTED_ROBOTS.append(robot_uid)
                print(f"已将 {robot_uid} 添加到 PickCubeEnv 的支持机器人列表中")
                
            # 添加双臂支持
            if (robot_uid, robot_uid) not in PushCubeEnv.SUPPORTED_ROBOTS:
                PushCubeEnv.SUPPORTED_ROBOTS.append((robot_uid, robot_uid))
                
            if (robot_uid, robot_uid) not in PickCubeEnv.SUPPORTED_ROBOTS:
                PickCubeEnv.SUPPORTED_ROBOTS.append((robot_uid, robot_uid))
                
            print(f"\n现在可以在环境中使用 '{robot_uid}' 作为robot_uids参数")
            print(f"示例命令: python ppo_my.py --env_id='PushCube-v1' --robot_uids='{robot_uid}' ...")
            print(f"双臂示例: python ppo_my.py --env_id='TwoRobotPushCube-v1' --robot_uids=('{robot_uid}', '{robot_uid}')")
        except ImportError:
            print("警告: 无法导入ManiSkill环境，可能影响机器人注册")
    except ImportError:
        print("警告: 无法导入GEN72-EG2机器人模块")
    
    # 导入自定义环境
    try:
        print("导入自定义环境...")
        import custom_env
        print("自定义环境注册完成")
    except ImportError:
        print("警告: 无法导入自定义环境模块")
    
    print("环境和机器人注册完成，初始化GUI...")
    
    # 启动GUI - 默认使用双机械臂配置
    root = tk.Tk()
    app = RobotControlGUI(root, robot_uids=("gen72_eg2_robot", "gen72_eg2_robot"))
    print("GUI初始化完成，等待用户操作...")
    root.mainloop()
    
if __name__ == "__main__":
    main() 