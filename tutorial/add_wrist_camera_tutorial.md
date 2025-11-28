# 在 ManiSkill 中为机器人 Agent 添加腕部相机教程

本教程将详细介绍如何在 ManiSkill 框架中为您的自定义机器人 Agent 添加一个腕部（或其他部位）相机。我们将以 `GEN72EG2Robot` 为例，创建一个带有腕部相机的 `GEN72EG2RobotWristCam`。

## 步骤 1: (可选但推荐) 修改 URDF 文件

虽然 ManiSkill 允许将相机挂载到任何现有的 `link` 上，但为了更清晰和方便地调整相机位姿，**强烈建议**在您的机器人 URDF 文件中专门为相机添加一个 `link` 和 `joint`。

1.  **添加 Camera Link:**
    在 URDF 文件中，找到您希望安装相机的那个链接（例如，末端执行器的最后一个连杆，如 `Link7`）。在其内部或之后，添加一个新的 `link`，专门用于相机。

    ```xml
    <!-- Link7 (末端执行器) 的定义... -->

    <!-- 新增: 相机挂载点 Link -->
    <link name="camera_link">
      <visual>
        <geometry>
          <box size="0.01 0.01 0.01"/> <!-- 可选: 给相机一个小的可见标记 -->
        </geometry>
        <material name="grey">
             <color rgba="0.5 0.5 0.5 1"/>
        </material>
      </visual>
      <collision>
        <geometry>
          <box size="0.01 0.01 0.01"/>
        </geometry>
      </collision>
      <inertial>
        <mass value="0.001"/>
        <inertia ixx="1e-7" ixy="0" ixz="0" iyy="1e-7" iyz="0" izz="1e-7"/>
      </inertial>
    </link>
    ```

2.  **添加 Camera Joint:**
    添加一个 `joint` 将新的 `camera_link` 连接到父链接（例如 `Link7`）。通常使用 `fixed` 类型的关节。`origin` 标签定义了 `camera_link` 相对于父链接原点的位置和姿态。**仔细调整这里的 `xyz` 和 `rpy` (roll, pitch, yaw)**，使其符合您期望的相机安装位置和初始朝向。

    ```xml
    <!-- 新增: 将 Camera Link 固定到 Link7 的 Joint -->
    <joint name="camera_joint" type="fixed">
      <parent link="Link7"/>
      <child link="camera_link"/>
      <!-- xyz: 相机相对于Link7原点的位置偏移 -->
      <!-- rpy: 相机相对于Link7的旋转 (弧度) -->
      <!-- 示例：稍微向前、向下，并旋转使其朝前 -->
      <origin xyz="0.05 0 -0.02" rpy="0 0.785 0"/>  
    </joint>
    ```

    **重要:**
    *   `camera_link` 的名称（这里是 `camera_link`）将在后续 Agent 代码中使用。
    *   仔细调整 `origin` 中的 `xyz` 和 `rpy` 参数，以确定相机在物理世界中的精确位置和朝向。您可能需要多次尝试和可视化来获得理想的效果。

## 步骤 2: 创建或修改 Agent Python 类

现在，我们需要在 Python 代码中定义这个相机传感器。通常的做法是创建一个继承自基础机器人 Agent 类的新类。

1.  **继承基础 Agent:** 创建一个新类，继承自您原来的机器人 Agent 类（例如 `GEN72EG2Robot`）。

2.  **定义新 UID:** 为这个带相机的 Agent 分配一个新的、唯一的 `uid`。

3.  **重写 `_sensor_configs` 属性:** 这是最关键的一步。您需要重写 `_sensor_configs` 这个 `@property` 方法。此方法应返回一个包含所有传感器配置（`CameraConfig`, `LidarConfig` 等）的列表。

```python
# register_gen72_robot.py

import sapien
import numpy as np
from mani_skill.agents.base_agent import BaseAgent
from mani_skill.agents.registration import register_agent
from mani_skill.sensors.camera import CameraConfig
# 假设 GEN72EG2Robot 已经定义并注册

@register_agent() # 注册这个新的带相机的 Agent
class GEN72EG2RobotWristCam(GEN72EG2Robot): # 继承基础机器人
    # 新的唯一 ID
    uid = "gen72_eg2_robot_wristcam"
    # URDF 路径通常保持不变，因为它包含了 camera_link
    # urdf_path = URDF_PATH 

    @property
    def _sensor_configs(self):
        # (可选) 获取父类的传感器配置，如果父类有的话
        sensor_configs = []
        # if hasattr(super(), '_sensor_configs'):
        #      parent_configs = super()._sensor_configs
        #      if parent_configs:
        #          sensor_configs.extend(parent_configs)

        # --- 定义腕部相机 ---
        # 1. 指定挂载链接名称 (必须与 URDF 中的名称完全一致!)
        mount_link_name = "camera_link" 

        # 2. (健壮性检查) 确认挂载链接存在于加载后的机器人中
        if not self.robot or mount_link_name not in self.robot.links_map:
             # 在 Agent 初始化早期，self.robot 可能尚未完全准备好
             # 在环境的 _load_agent 中处理这种情况更可靠 (见下文)
             print(f"警告：在 Agent._sensor_configs 访问时，self.robot 或 mount_link '{mount_link_name}' 未就绪。将在环境加载时重试。")
             # 返回空列表或之前的配置，避免在 Agent 初始化时出错
             return sensor_configs 
        else:
             mount_link = self.robot.links_map[mount_link_name]
             print(f"找到相机挂载链接: {mount_link_name}")

        # 3. 创建 CameraConfig 实例
        sensor_configs.append(
            CameraConfig(
                uid="hand_camera", # 相机传感器的唯一 ID，用于后续访问
                
                # 相机相对于 mount_link 的位姿 (Pose)
                # p: 相机光学中心相对于 mount_link 原点的偏移
                # q: 相机坐标系相对于 mount_link 坐标系的旋转 (四元数)
                # 示例：光学中心与 link 原点重合，绕 Y 轴旋转90度使 Z 轴向前
                # 注意：这里的 q=[0.707, 0, 0.707, 0] (w,x,y,z) 对应绕 Y 轴旋转 +90 度
                # 您需要根据 URDF 中 camera_link 的朝向和期望的相机视野来调整！
                pose=sapien.Pose(p=[0, 0, 0], q=[0.70710678, 0, 0.70710678, 0]), 
                
                width=128,      # 图像宽度 (像素)
                height=128,     # 图像高度 (像素)
                fov=np.pi / 2,  # 水平视场角 (弧度)
                near=0.01,      # 近裁剪面距离
                far=100,        # 远裁剪面距离
                
                # 关键：将相机挂载到指定的 Link 上
                mount=mount_link, 
            )
        )
        print(f"为 {self.uid} 配置了 {len(sensor_configs)} 个传感器")
        return sensor_configs

```

**重要配置项解释:**

*   `uid="hand_camera"`: 这是您为这个相机传感器指定的唯一名称。后续在观测数据或 `agent.sensors` 字典中会使用这个名称。
*   `pose=sapien.Pose(...)`: 定义了相机光学中心相对于 `mount_link` 原点的相对位置和姿态。这里的 `p` 是平移，`q` 是旋转（四元数 `[w, x, y, z]`）。你需要仔细调整这个 `pose`，结合 URDF 中 `camera_joint` 的 `origin`，来最终确定相机在世界中的精确姿态。默认情况下，相机坐标系是 X 向右，Y 向下，Z 向前。
*   `mount=mount_link`: 这是将相机“固定”到机器人特定链接的关键参数。值必须是 SAPIEN `Link` 对象。

## 步骤 3: 环境配置和传感器初始化

仅仅在 Agent 类中定义 `_sensor_configs` 可能不足以保证传感器被正确创建，尤其是在多 Agent 环境或复杂的初始化流程中。**最可靠的方法是在环境 (Environment) 的 `_load_agent` 方法中显式地创建传感器实例。**

1.  **在环境中使用新的 Agent UID:**
    确保您的环境类 (`MyEnv(BaseEnv)`) 在 `SUPPORTED_ROBOTS` 或初始化时，使用的是您刚刚创建的带相机的 Agent UID（例如 `"gen72_eg2_robot_wristcam"`）。

2.  **在 `_load_agent` 中手动初始化传感器:**
    修改环境类的 `_load_agent` 方法，在调用 `super()._load_agent(...)` **之后**，添加逻辑来遍历所有加载的 Agent，获取它们的 `_sensor_configs`，并手动创建 `Camera` 实例，然后将其添加到对应 Agent 的 `sensors` 字典中。

```python
# two_robot_stack_cube_env.py (示例环境)

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import Camera, CameraConfig # 确保导入 Camera
from mani_skill.utils.registration import register_env
# 假设 GEN72EG2RobotWristCam 已被导入或注册

@register_env("TwoRobotStackCube-v1", max_episode_steps=100)
class TwoRobotStackCubeEnv(BaseEnv):
    # 使用带相机的 Agent UID
    SUPPORTED_ROBOTS = [("gen72_eg2_robot_wristcam", "gen72_eg2_robot_wristcam")]

    # ... 其他环境设置 ...

    def _load_agent(self, options: dict):
        """加载机器人智能体，并手动初始化 Agent 传感器"""
        print(f"正在加载机器人，使用的UID: {self.robot_uids}")
        # 先调用父类方法加载 Agent 的物理实体
        super()._load_agent(
            options, [sapien.Pose(p=[0, -0.5, 0]), sapien.Pose(p=[0, 0.5, 0])] # 示例位姿
        )
        print("机器人物理实体加载完成。")

        # --- 在环境层面手动初始化 Agent 的传感器 ---
        print("在环境 _load_agent 中手动初始化 Agent 传感器...")
        
        if not hasattr(self.agent, 'agents') or not self.agent.agents:
            print("错误: self.agent 或 self.agent.agents 未初始化或为空。")
            return
            
        # 遍历所有 Agent (在 MultiAgent 场景下)
        for agent_idx, agent in enumerate(self.agent.agents):
            agent_uid = agent.uid
            print(f"处理 Agent {agent_idx} (UID: {agent_uid})...")
            
            # 1. 确保 agent 有 sensors 字典
            if not hasattr(agent, 'sensors'):
                agent.sensors = {}
            elif agent.sensors is None: # 也处理 None 的情况
                agent.sensors = {}
                
            # 2. 检查 agent 是否有 _sensor_configs 属性
            if not hasattr(agent, '_sensor_configs'):
                print(f"警告: Agent {agent_uid} 没有 _sensor_configs 属性，跳过传感器初始化。")
                continue
                
            try:
                # 3. 获取该 agent 的传感器配置列表
                # 注意：此时 agent.robot 应该已经加载完毕，可以安全访问
                sensor_configs = agent._sensor_configs 
                if not sensor_configs:
                    print(f"信息: Agent {agent_uid} 没有定义传感器配置。")
                    continue
                    
                print(f"Agent {agent_uid} 定义了 {len(sensor_configs)} 个传感器配置。")

                # 4. 遍历配置并创建传感器实例
                for config in sensor_configs:
                    if isinstance(config, CameraConfig):
                        # 检查是否已被意外创建 (理论上不会，因为我们刚初始化了 agent.sensors)
                        if config.uid in agent.sensors:
                            print(f"信息: 传感器 '{config.uid}' 已存在于 Agent {agent_uid} 的 sensors 字典中。")
                            continue

                        try:
                            print(f"尝试为 Agent {agent_uid} 创建传感器: {config.uid}")
                            # 创建 Camera 实例
                            # 需要传入: 配置对象, 环境的 scene, 和当前 agent 的 articulation (agent.robot)
                            camera_sensor = Camera(config, self.scene, articulation=agent.robot) 
                            
                            # 5. 将创建的传感器实例添加到 agent 的 sensors 字典中
                            agent.sensors[config.uid] = camera_sensor
                            print(f"成功为 Agent {agent_uid} 创建并添加传感器: {config.uid}")
                        
                        except Exception as e:
                            import traceback
                            print(f"错误: 为 Agent {agent_uid} 创建传感器 '{config.uid}' 失败: {e}")
                            print(traceback.format_exc())
                    else:
                        print(f"警告: 在 Agent {agent_uid} 的 _sensor_configs 中找到非 CameraConfig 类型: {type(config)}")
            
            except Exception as e:
                # 捕获获取 _sensor_configs 或访问 agent.robot 时可能发生的错误
                import traceback
                print(f"错误: 处理 Agent {agent_uid} 的传感器配置时出错: {e}")
                print(traceback.format_exc())
        # --- 传感器初始化结束 ---

    # ... 其他环境方法 ...

```

这种在环境中初始化的方法更加健壮，因为它确保了在尝试读取 `agent.robot.links_map` 或创建 `Camera` 实例时，相关的物理对象 (`agent.robot`) 已经被 SAPIEN 完全加载和初始化。

## 步骤 4: 访问相机数据

一旦相机被正确设置和初始化，您可以通过以下两种主要方式访问其数据：

1.  **通过 Agent 的 `sensors` 字典:**
    您可以直接访问特定 Agent 的 `sensors` 字典来获取相机对象本身。这对于调用相机特有的方法（虽然不常用）或调试很有用。

    ```python
    # 在环境内部或其他可以访问 agent 对象的地方
    left_agent = env.agent.agents[0] # 假设是第一个 agent
    if 'hand_camera' in left_agent.sensors:
        hand_camera_sensor = left_agent.sensors['hand_camera']
        # hand_camera_sensor 是一个 Camera 对象实例
        print(f"找到左 Agent 的手部相机对象: {hand_camera_sensor}")
        # 可以访问其属性，如 hand_camera_sensor.width, hand_camera_sensor.pose 等
        # 调用 hand_camera_sensor.take_picture() 可以手动触发一次拍照（通常由环境自动管理）
    else:
        print("警告: 在左 Agent 的 sensors 中未找到 'hand_camera'")
    ```

2.  **通过环境返回的观测 (Observation):**
    这是最常用的方式。当您调用 `env.step()` 或 `env.get_obs()` 时，ManiSkill 环境会自动调用所有已注册传感器的 `take_picture()` 方法，并将返回的数据整理到观测字典中。

    相机数据在观测字典中的键通常遵循以下模式：
    *   **单 Agent:** `{sensor_uid}:{texture_name}` (例如 `hand_camera:rgb`, `hand_camera:depth`)
    *   **多 Agent:** `{agent_id}:{sensor_uid}:{texture_name}` (例如 `agent_0:hand_camera:rgb`, `agent_1:hand_camera:depth`)

    ```python
    # 在您的训练或测试脚本中
    obs, reward, terminated, truncated, info = env.step(action) 

    # 访问第一个 agent (agent_0) 的手部相机 RGB 图像
    if 'agent_0:hand_camera:rgb' in obs:
        left_hand_rgb_image = obs['agent_0:hand_camera:rgb'] 
        # left_hand_rgb_image 是一个 torch.Tensor 或 numpy.ndarray (取决于环境设置)
        # 形状通常是 (B, H, W, C)，其中 B 是环境批次大小
        print("获取到左 Agent 手部相机 RGB 图像，形状:", left_hand_rgb_image.shape)
        
        # 如果您需要保存图像，可以使用相应的库 (如 imageio, opencv)
        # 注意：ManiSkill 通常返回 GPU Tensor，保存前可能需要 .cpu().numpy()
        # import imageio
        # image_to_save = left_hand_rgb_image[0].cpu().numpy() # 取第一个环境的图像并转为 numpy
        # imageio.imwrite("left_hand_camera_view.png", image_to_save)

    else:
        print("警告: 在观测数据中未找到 'agent_0:hand_camera:rgb'")

    # 访问深度图 (如果相机配置了输出深度)
    if 'agent_0:hand_camera:depth' in obs:
        left_hand_depth = obs['agent_0:hand_camera:depth']
        print("获取到左 Agent 手部相机深度图，形状:", left_hand_depth.shape) 
    ```

    **注意:**
    *   相机默认输出的纹理（`:rgb`, `:depth`, `:segmentation` 等）取决于 `CameraConfig` 中的 `shader_pack` 和 `shader_config`。默认配置通常包含 `rgb` 和 `depth`。
    *   确保您的 `obs_mode` (在创建环境时设置) 包含了 `"image"` 或相应的传感器模式，环境才会收集图像数据。

## 调试技巧

*   **可视化:** 在 `human` 渲染模式下运行环境 (`render_mode="human"`)，检查相机的实际位置和朝向是否符合预期。
*   **检查链接名称:** 仔细核对 URDF 中的 `link` 名称和 Python 代码中 `mount_link_name` 是否完全一致，包括大小写。
*   **打印信息:** 在 `_sensor_configs` 和 `_load_agent` 中添加详细的 `print` 语句，追踪配置加载和传感器创建过程，检查 `mount_link` 是否成功找到，`Camera` 实例是否成功创建并添加到 `agent.sensors`。
*   **检查 `agent.sensors`:** 在环境初始化后，手动检查 `env.agent.agents[i].sensors` 字典的内容，确认相机传感器是否按预期存在。
*   **检查观测字典:** 打印 `env.step()` 返回的 `obs` 字典的 `keys()`，确认相机数据是否以正确的键名出现。

通过遵循这些步骤，您应该能够成功地为您的 ManiSkill 机器人 Agent 添加和使用腕部相机。
