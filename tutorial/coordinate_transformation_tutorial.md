# 教程：在 ManiSkill/SAPIEN 中将相机坐标变换到世界坐标

本教程详细说明了如何将在机器人手部相机（遵循 OpenCV 坐标系约定）中感知的 3D 点坐标，转换到 ManiSkill/SAPIEN 仿真环境的世界坐标系中。特别地，我们解决了环境提供的相机外参 (`extrinsic_cv`) 不可靠时的问题，并采用了一种基于连杆（Link）位姿和假设相机安装方式的替代方案。

## 目标

将通过感知流程得到的、位于 OpenCV 相机坐标系下的物体中心点 $P_{cvCam} = [x_{cv}, y_{cv}, z_{cv}]^T$，准确地转换到世界坐标系下的点 $P_{World} = [x_W, y_W, z_W]^T$。

## 输入数据

1.  **感知结果 ($P_{cvCam}$)**:
    *   这是由感知流程（例如，结合了目标检测和深度图处理）输出的 3D 点。
    *   它表示物体在相机坐标系（遵循 OpenCV 约定：X轴向右，Y轴向下，Z轴向前）下的位置。
    *   在我们的例子中，感知到的香蕉中心点为: `[-0.3607969, 0.00839063, 0.721]` (单位：米)。

2.  **相机连杆的世界位姿 ($T_{World \leftarrow Link}$)**:
    *   这是相机物理安装所在的机器人连杆（Link，在我们的例子中是 `camera_link`）相对于世界坐标系的 4x4 齐次变换矩阵。
    *   在 SAPIEN 中，可以通过 `link.pose` 获取该连杆的位姿（包含位置 `p` 和四元数 `q`），然后使用辅助函数将其转换为 4x4 矩阵。
    *   这是我们**信任**的数据源，因为它直接反映了仿真环境中连杆的物理状态。
    *   在我们的例子中，获取到的 `camera_link` 的世界位姿矩阵为:
        ```
        [[ 4.43830e-01 -3.89100e-03  8.96103e-01  1.79091e-01]
         [ 1.59700e-03  9.99992e-01  3.55100e-03 -2.29367e-01]
         [-8.96110e-01 -1.45000e-04  4.43833e-01  6.87642e-01]
         [ 0.00000e+00  0.00000e+00  0.00000e+00  1.00000e+00]]
        ```

## 挑战

ManiSkill 环境通常会在观测（`obs['sensor_param']`）中提供相机参数，包括内参 (`intrinsic_cv`) 和外参 (`extrinsic_cv` 或 `cam2world_gl`)。理论上，`extrinsic_cv` ($T_{cvCam \leftarrow World}$) 的逆矩阵可以用来将相机坐标转换到世界坐标。然而，在调试过程中，我们发现使用 `extrinsic_cv` 计算得到的世界坐标是错误的。

## 解决方案：绕过不可靠的外参，假设标准安装

由于 `extrinsic_cv` 不可靠，我们选择绕过它，并采取以下策略：

1.  **信任** `link.pose` 提供的 $T_{World \leftarrow Link}$。
2.  **假设**一个固定的、标准的相机相对于其附着连杆 (`camera_link`) 的安装方式，并定义相应的变换矩阵 $T_{Link \leftarrow cvCam\_assumed}$。

### 假设的相机安装方式

我们假设了一个常见的相机安装配置：
*   相机的 **Z 轴 (向前)** 与 Link 的 **X 轴 (向前)** 对齐。
*   相机的 **X 轴 (向右)** 与 Link 的 **-Y 轴 (向右)** 对齐。
*   相机的 **Y 轴 (向下)** 与 Link 的 **-Z 轴 (向下)** 对齐。
*   **零平移**: 假设相机的光心与 `camera_link` 的原点重合。

这个对应关系定义了从 OpenCV 相机坐标系 ($cvCam$) 到 `camera_link` 坐标系 ($Link$) 的旋转。相应的 4x4 齐次变换矩阵 $T_{Link \leftarrow cvCam\_assumed}$ 为：

\[
T_{Link \leftarrow cvCam\_assumed} =
\begin{pmatrix}
0 & 0 & 1 & 0 \\
-1 & 0 & 0 & 0 \\
0 & -1 & 0 & 0 \\
0 & 0 & 0 & 1
\end{pmatrix}
\]

*   第一行 `[0, 0, 1, 0]` 表示 Link 的 X 轴由 cvCam 的 Z 轴定义。
*   第二行 `[-1, 0, 0, 0]` 表示 Link 的 Y 轴由 cvCam 的 -X 轴定义。
*   第三行 `[0, -1, 0, 0]` 表示 Link 的 Z 轴由 cvCam 的 -Y 轴定义。
*   第四行 `[0, 0, 0, 1]` 表示齐次坐标。

**注意:** 这个假设是基于对机器人模型和相机安装方式的合理猜测。如果实际安装方式不同（例如，有旋转偏移或相机光心不在连杆原点），则需要相应地修改 `T_Link_cvCam_assumed` 矩阵。

## 坐标变换公式

有了可靠的 $T_{World \leftarrow Link}$ 和假设的 $T_{Link \leftarrow cvCam\_assumed}$，我们可以通过链式变换将 $P_{cvCam}$ 转换到世界坐标 $P_{World}$：

\[ P_{World\_h} = T_{World \leftarrow Link} \cdot T_{Link \leftarrow cvCam\_assumed} \cdot P_{cvCam\_h} \]

其中：
*   $P_{cvCam\_h}$ 是 $P_{cvCam}$ 的齐次坐标表示，即 $P_{cvCam\_h} = [x_{cv}, y_{cv}, z_{cv}, 1]^T$。
*   $P_{World\_h}$ 是计算得到的齐次世界坐标。
*   最终的 3D 世界坐标 $P_{World}$ 是 $P_{World\_h}$ 的前三个元素。

## Python 实现

以下是 `test_two_robot_stack.py` 中实现此变换的关键代码片段：

```python
import numpy as np
import transforms3d.quaternions as tq

# 辅助函数：将 SAPIEN 的 pose (p, q) 转换为 4x4 矩阵
def pose_to_transformation_matrix(p, q):
    p = np.asarray(p).reshape(3)
    q = np.asarray(q).reshape(4) # [w, x, y, z]
    R = tq.quat2mat(q)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T

# --- 在代码中 ---

# 1. 获取 camera_link 的世界位姿 T_World_Link
T_World_Link = None
try:
    agent_left = env.agent.agents[0] # 获取左臂 agent
    target_link_name = "camera_link"
    links = agent_left.robot.get_links()
    for link in links:
        if link.name == target_link_name:
            link_pose = link.pose # sapien.Pose 对象
            # --- 确保从 tensor 转换并处理批处理维度 ---
            p_link = link_pose.p
            q_link = link_pose.q
            if hasattr(p_link, 'cpu'): p_link = p_link.cpu().numpy()
            if hasattr(q_link, 'cpu'): q_link = q_link.cpu().numpy()
            if p_link.ndim > 1: p_link = p_link.squeeze(0)
            if q_link.ndim > 1: q_link = q_link.squeeze(0)
            # --- 转换结束 ---
            T_World_Link = pose_to_transformation_matrix(p_link, q_link)
            print(f"获取到 '{target_link_name}' 的世界位姿 (T_World_Link):\n{np.round(T_World_Link, 6)}")
            break
    if T_World_Link is None:
         print(f"错误: 未找到 Link '{target_link_name}'")
except Exception as e:
    print(f"获取 link 位姿时出错: {e}")

# 2. 获取感知结果 P_cvCam (来自 perception_pipeline)
center_point_camera = perception_result # 例如: [-0.3607969, 0.00839063, 0.721]

# 3. 定义假设的 T_Link_cvCam
T_Link_cvCam_assumed = np.array([
    [ 0.,  0.,  1.,  0.], # Link X = Cam Z
    [-1.,  0.,  0.,  0.], # Link Y = -Cam X
    [ 0., -1.,  0.,  0.], # Link Z = -Cam Y
    [ 0.,  0.,  0.,  1.]
])
print(f"使用假设的固定 T_Link_cvCam_assumed:\n{np.round(T_Link_cvCam_assumed, 6)}")

# 4. 执行坐标变换
center_point_world = None
if T_World_Link is not None and center_point_camera is not None:
    try:
        # 将 P_cvCam 转换为齐次坐标
        center_point_camera_cv_h = np.append(center_point_camera, 1)
        print(f"OpenCV 相机坐标 (齐次 P_cvCam_h): {center_point_camera_cv_h}")

        # 矩阵乘法: T_WL @ T_Lc_assumed @ P_cv_h
        center_point_world_h = T_World_Link @ T_Link_cvCam_assumed @ center_point_camera_cv_h
        
        # 提取 3D 坐标
        center_point_world = center_point_world_h[:3]
        print(f"最终计算的世界坐标 (T_WL * T_Lc_assumed * P_cv): {center_point_world}")

    except Exception as e:
        import traceback
        print(f"执行最终坐标变换时出错: {e}")
        print(traceback.format_exc())
else:
    print("错误: T_World_Link 或 center_point_camera 无效，无法执行变换。")

# 5. (可选) 验证结果
#    在场景中用计算出的 center_point_world 添加标记点，
#    并与物体的 Ground Truth 世界坐标进行比较。
#    Ground Truth: [0.5, 0.15, 0.02401901]
#    计算结果:   [0.49016993, 0.13254908, 0.0377709]
#    结果非常接近，验证了方法的有效性。

```

## 结论

当仿真环境提供的相机外参 (`extrinsic_cv`) 不可靠或难以解释时，可以通过结合**可靠的连杆世界位姿 (`link.pose`)** 和一个**基于标准安装方式假设的固定变换矩阵 ($T_{Link \leftarrow cvCam\_assumed}$)**，来稳健地将相机坐标系下的点转换到世界坐标系。这种方法的核心在于信任物理连杆的位姿，并对相机与连杆之间的相对关系做出合理的假设。 