# 使用 PyBullet 进行逆运动学 (IK) 解算教程 (基于 test_two_robot_stack.py)

本教程详细解释了在 `test_two_robot_stack.py` 脚本中，如何利用 PyBullet 物理引擎来为一个 SAPIEN 环境中的机器人手臂计算逆运动学 (IK)，以便将其末端执行器 (End-Effector, EE) 移动到期望的位姿。

## 1. 什么是逆运动学 (IK)？

*   **正向运动学 (Forward Kinematics, FK):** 已知机器人所有关节的角度，计算其末端执行器的位置和姿态。这通常比较直接，有明确的公式。
*   **逆运动学 (Inverse Kinematics, IK):** 已知机器人末端执行器期望的位置和姿态，反过来计算需要设置的各个关节的角度。IK 问题通常更复杂，可能没有解析解，或者有多个解，甚至无解（如果目标位姿超出机器人工作范围或处于奇异位形）。

在我们的脚本中，我们需要 IK 来计算当给定一个世界坐标系下的目标点（例如，物体上方的一个点）时，机器人手臂的关节应该处于什么角度才能让其末端执行器（带相机的那个 Link）到达该目标点并具有特定姿态。

## 2. 为什么使用 PyBullet？

虽然 SAPIEN 本身是强大的物理仿真环境，但截至编写此脚本时，它可能没有内建或易于使用的通用 IK 解算器。而 PyBullet 是一个成熟的物理引擎，它提供了一个方便的 `calculateInverseKinematics` 函数，可以加载 URDF 模型并进行 IK 计算。

因此，这里的策略是：

1.  在 SAPIEN 中确定目标 EE 位姿（相对于机器人基座）。
2.  **临时**启动一个 PyBullet 实例（非图形化）。
3.  在 PyBullet 中加载机器人的 URDF 模型。
4.  调用 PyBullet 的 IK 解算器。
5.  将 PyBullet 返回的关节角度解映射回 SAPIEN 的关节。
6.  关闭 PyBullet 实例。
7.  在 SAPIEN 中使用这个解算出的关节角度作为目标，驱动机器人运动。

## 3. 核心函数：`compute_ik_with_pybullet` 详解

这是执行 IK 计算的核心函数。我们来逐步分析它的实现：

```python
def compute_ik_with_pybullet(
    urdf_path: str,         # URDF 文件路径 (建议先用简化版 GEN72.urdf)
    ee_link_name: str,      # 末端执行器 Link 名称 (来自 SAPIEN)
    target_pose_base: sapien.Pose, # 目标位姿 (相对于基座)
    current_sapien_qpos: torch.Tensor, # SAPIEN 当前 qpos [1, N_active]
    all_sapien_joint_names: list[str], # SAPIEN 活动关节名称列表
    device: torch.device,
    dtype: torch.dtype
):
    # ... 函数实现 ...
```

### 3.1 输入参数

*   `urdf_path`: 用于 PyBullet 加载的机器人模型 URDF 文件路径。**重要提示：** 这里使用的是 `/home/kewei/17robo/01mydemo/urdf_01/GEN72.urdf`，这是一个**简化**的 URDF，只包含手臂的 7 个关节。这对于 IK 计算通常足够且更高效。直接使用 SAPIEN 加载的完整 URDF（可能包含额外未模拟的关节或复杂的模仿手）可能会导致 PyBullet IK 出错或效率低下。
*   `ee_link_name`: 在 SAPIEN 模型中定义的末端执行器 Link 的名称（例如 `'Link7'`）。PyBullet 需要知道 IK 的目标是哪个 Link。
*   `target_pose_base`: 期望的末端执行器位姿，**必须是相对于机器人基座 (Base) 坐标系的 `sapien.Pose` 对象**。如何从世界坐标计算得到基坐标系位姿将在后面讨论。
*   `current_sapien_qpos`: SAPIEN 环境中机器人**当前**的活动关节位置 (`qpos`)，形状为 `[1, N_active]` (N_active 是 SAPIEN 中活动关节总数，这里是 13)。这主要用于后续将 IK 解映射回正确的 SAPIEN 关节顺序。PyBullet IK 本身不强制需要精确的当前 `qpos` 作为初始猜测，但映射回 SAPIEN 时需要关节名称和顺序信息。
*   `all_sapien_joint_names`: SAPIEN 环境中机器人所有活动关节的名称列表。这对于在 PyBullet 加载的关节和 SAPIEN 关节之间建立映射至关重要。
*   `device`, `dtype`: PyTorch 张量所需的设备和数据类型，用于最终返回结果。

### 3.2 连接 PyBullet

```python
physics_client = p.connect(p.DIRECT)
if physics_client < 0:
     print("错误: 连接 PyBullet 失败!")
     return None, False
# ...
finally:
    if physics_client is not None and p.isConnected(physics_client):
        print("断开 PyBullet 连接...")
        p.disconnect(physics_client)
```

*   使用 `p.connect(p.DIRECT)` 启动一个没有图形界面的 PyBullet 实例。我们只需要它的计算能力。
*   使用 `try...finally` 结构确保无论函数是否成功执行，最后都会调用 `p.disconnect()` 关闭 PyBullet 连接，释放资源。

### 3.3 加载 URDF

```python
print(f"尝试加载 URDF: {urdf_path}")
p.setTimeStep(1./240.) # 设置一个时间步长，虽然 DIRECT 模式下可能不严格需要
robot_id = p.loadURDF(urdf_path, [0, 0, 0], useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
print(f"PyBullet 加载 URDF 成功, Robot ID: {robot_id}")
```

*   调用 `p.loadURDF` 加载指定的 URDF 文件。
*   `useFixedBase=True` 表示机器人的基座固定在世界原点，这对于手臂 IK 计算是标准做法。
*   `flags=p.URDF_USE_INERTIA_FROM_FILE` 建议 PyBullet 使用 URDF 文件中定义的惯性参数。

### 3.4 关节映射 (SAPIEN <-> PyBullet) - 关键步骤

这是整个过程中最复杂也最容易出错的部分，因为 SAPIEN 加载的模型和 PyBullet 加载的（简化版）URDF 在关节定义上可能存在差异。

```python
num_joints_pb = p.getNumJoints(robot_id)
print(f"PyBullet 找到的总关节数: {num_joints_pb}") # 这里是 7

sapien_name_to_pb_index = {} # SAPIEN 关节名 -> PyBullet 关节索引
pb_joint_indices_active = [] # 存储匹配 SAPIEN 活动关节的 PB 索引
pb_lower_limits = []
pb_upper_limits = []
pb_joint_ranges = []
pb_rest_poses = []
ee_link_pb_index = -1 # 目标 EE Link 对应的 PyBullet 关节索引

normalized_sapien_active_names_set = {name.strip() for name in all_sapien_joint_names} # SAPIEN 活动关节名集合 (13个)

print("构建关节映射 (SAPIEN -> PyBullet)...")
for i in range(num_joints_pb): # 遍历 PyBullet 中的 7 个关节
    joint_info = p.getJointInfo(robot_id, i)
    pb_joint_index = joint_info[0]
    pb_joint_name = joint_info[1].decode('utf-8').strip()
    pb_joint_type = joint_info[2]
    pb_link_name = joint_info[12].decode('utf-8').strip() # 该关节驱动的 Link
    pb_ll = joint_info[8] # 下限
    pb_ul = joint_info[9] # 上限

    # 检查关节是否是 SAPIEN 活动关节之一，并且是可动的
    if pb_joint_name in normalized_sapien_active_names_set and pb_joint_type != p.JOINT_FIXED:
        sapien_name_to_pb_index[pb_joint_name] = pb_joint_index
        pb_joint_indices_active.append(pb_joint_index) # 加入 PyBullet 活动关节列表
        pb_lower_limits.append(pb_ll)
        pb_upper_limits.append(pb_ul)
        pb_joint_ranges.append(pb_ul - pb_ll)
        pb_rest_poses.append((pb_ll + pb_ul) / 2.0) # 使用中间位置作为 rest pose
        print(" -> 活动关节 (匹配 SAPIEN)")
    else:
         print(" -> 非活动或固定关节")

    # 检查这个关节驱动的 Link 是否是我们的目标 EE Link
    if pb_link_name == ee_link_name:
        ee_link_pb_index = pb_joint_index # PyBullet IK 需要的是驱动 EE Link 的那个 *关节* 的索引
        print(f"    -> 找到末端执行器 Link '{ee_link_name}' 对应的 PyBullet Joint Index: {ee_link_pb_index}")

# 验证和警告
if ee_link_pb_index == -1:
    print(f"错误: 未能在 PyBullet 中找到名为 '{ee_link_name}' 的末端执行器 Link...")
    # ... (错误处理)

if len(pb_joint_indices_active) != len(all_sapien_joint_names): # 这里会是 7 != 13
     print(f"警告: PyBullet 中找到的可动关节数 ({len(pb_joint_indices_active)}) 与 SAPIEN 活动关节数 ({len(all_sapien_joint_names)}) 不匹配！")
     pb_found_names = set(sapien_name_to_pb_index.keys())
     missing_in_pb = normalized_sapien_active_names_set - pb_found_names
     if missing_in_pb: print(f"  SAPIEN 关节未在 PyBullet 中找到或非可动: {missing_in_pb}") # 打印出那 6 个多余的 SAPIEN 关节名

print(f"SAPIEN 名称到 PyBullet 索引的映射: {sapien_name_to_pb_index}") # {'joint1': 0, ..., 'joint7': 6}
print(f"用于 IK 的 PyBullet 活动关节索引列表: {pb_joint_indices_active}") # [0, 1, 2, 3, 4, 5, 6]
```

*   **核心思想:** 遍历 PyBullet 加载的（7个）关节，检查每个关节的名称是否存在于 SAPIEN 提供的活动关节名称列表（13个）中。
*   **匹配:** 如果 PyBullet 关节名在 SAPIEN 活动关节列表中，并且该关节不是固定关节 (`p.JOINT_FIXED`)，则认为它是一个我们需要用于 IK 计算的**匹配活动关节**。
*   **存储信息:** 对于匹配的活动关节，记录：
    *   `sapien_name_to_pb_index`: SAPIEN 名称到 PyBullet 索引的映射。
    *   `pb_joint_indices_active`: PyBullet 中匹配活动关节的索引列表（会是 `[0, 1, 2, 3, 4, 5, 6]`）。
    *   `pb_lower_limits`, `pb_upper_limits`, `pb_joint_ranges`, `pb_rest_poses`: 这些是 PyBullet IK 函数需要的关节约束信息，**顺序必须与 `pb_joint_indices_active` 对应**。
*   **寻找 EE 关节索引:** 同时，检查当前 PyBullet 关节驱动的 **Link** 名称是否等于我们输入的目标 `ee_link_name`。如果是，就记录下这个**关节**的索引 `ee_link_pb_index`。这是 IK 函数的目标。
*   **不匹配警告:** 代码会打印一个警告，因为 PyBullet 中的活动关节数 (7) 和 SAPIEN 中的 (13) 不匹配。这是**预期行为**，因为我们用了简化的 URDF 并且 SAPIEN 可能定义了额外的（如模仿手）活动关节。只要用于 IK 的 7 个手臂关节被正确识别并映射，这个警告通常可以接受。

### 3.5 准备 IK 目标位姿

```python
target_pos = target_pose_base.p # 期望位置 [x, y, z] (基坐标系)
target_orn_wxyz = target_pose_base.q # 期望姿态 [w, x, y, z] (基坐标系)
# PyBullet 需要 xyzw 格式的四元数
target_orn_xyzw = [target_orn_wxyz[1], target_orn_wxyz[2], target_orn_wxyz[3], target_orn_wxyz[0]]

print(f"目标位置 (基座标系): {target_pos}")
print(f"目标姿态 (基座标系 quat xyzw): {target_orn_xyzw}")
```

*   从输入的 `target_pose_base` (已经是基坐标系) 中提取位置向量 `p`。
*   提取 SAPIEN 使用的 WXYZ 格式四元数 `q`。
*   **关键转换:** 将 WXYZ 四元数转换为 PyBullet `calculateInverseKinematics` 函数期望的 XYZW 格式。

### 3.6 调用 PyBullet IK

```python
print("调用 PyBullet calculateInverseKinematics (带限制，无初始猜测)...")
ik_solution_pb = p.calculateInverseKinematics(
    robot_id,
    ee_link_pb_index,         # 目标 Link 对应的关节索引
    target_pos,             # 目标位置 (基坐标系)
    target_orn_xyzw,        # 目标姿态 (基坐标系, XYZW)
    lowerLimits=pb_lower_limits,    # 关节下限 (顺序对应 pb_joint_indices_active)
    upperLimits=pb_upper_limits,    # 关节上限 (顺序对应 pb_joint_indices_active)
    jointRanges=pb_joint_ranges,    # 关节范围 (顺序对应 pb_joint_indices_active)
    restPoses=pb_rest_poses,        # 关节静息位姿 (顺序对应 pb_joint_indices_active)
    # --- 以下参数在最终版本中被移除或使用默认值 ---
    # currentPosition=initial_guess_pb, # 可以提供当前关节位置作为初始猜测，但非必需
    # solver=0,                     # 使用默认求解器 (Damped Least Squares)
    # maxNumIterations=200,         # 最大迭代次数
    # residualThreshold=.001          # 残差阈值
)

# 检查和重试逻辑 (如果第一次失败)
if ik_solution_pb is None or len(ik_solution_pb) != num_active_pb_joints: # num_active_pb_joints 是 7
     print(f"错误: PyBullet IK 计算失败或返回结果长度不匹配...")
     # ... (尝试再次调用，参数相同)
     if ik_solution_pb is None or len(ik_solution_pb) != num_active_pb_joints:
          print("再次尝试 IK 失败。")
          return None, False
     else:
          print("不使用 currentPosition 的 IK 成功。") # 实际上两次调用参数一样

print(f"PyBullet IK 求解完成。解 (len {len(ik_solution_pb)}): {np.round(ik_solution_pb, 4)}")
```

*   调用 `p.calculateInverseKinematics`。
*   传入必要的参数：机器人 ID，目标 EE 关节索引，目标位置和姿态 (基坐标系，XYZW)。
*   传入之前收集的关节约束信息 (`lowerLimits`, `upperLimits`, `jointRanges`, `restPoses`)。这些约束有助于找到在关节限制内的有效解。**它们的顺序必须与 `pb_joint_indices_active` 严格对应。**
*   注释掉的部分 (`currentPosition`, `solver` 等) 表示可以使用这些参数来提供初始猜测、选择不同求解器或调整求解精度，但在当前代码中，仅依赖关节约束也能找到解。
*   函数返回一个包含计算出的关节角度的元组 `ik_solution_pb`。其长度应等于 PyBullet 中的活动关节数 (7)。**这个返回值的顺序对应于 PyBullet 内部定义的活动关节顺序，不一定是我们期望的 SAPIEN 关节顺序。**
*   代码包含一个简单的检查和重试逻辑，虽然在这个特定实现中，两次调用的参数是相同的。

### 3.7 映射回 SAPIEN 7D 结果

这是另一个关键步骤，因为我们需要将 PyBullet 返回的 7 个角度（顺序是 PyBullet 内部的）整理成符合 SAPIEN 前 7 个活动关节（我们假设是手臂关节）顺序的 7D 向量。

```python
# --- 6. 将结果映射回 SAPIEN 格式 (返回 7D 结果) ---
ik_qpos_sapien_7d_np = np.zeros(7) # 创建一个 7-dim NumPy 数组
mapped_back_count = 0
print("准备将 IK 解映射回 SAPIEN 7D qpos (按 SAPIEN 前 7 活动关节顺序)...")

# 创建 PyBullet 索引到其在 IK 解中位置的映射
pb_idx_to_solution_index = {pb_idx: i for i, pb_idx in enumerate(pb_joint_indices_active)}
# 例如: {0: 0, 1: 1, ..., 6: 6} 因为 pb_joint_indices_active 是 [0, ..., 6]

# 遍历 SAPIEN 的前 7 个活动关节名称 (来自 all_sapien_joint_names)
for sapien_idx in range(7):
    sapien_joint_name = all_sapien_joint_names[sapien_idx] # 获取 SAPIEN 关节名 (如 'joint1', 'joint2', ...)

    # 查找此 SAPIEN 关节对应的 PyBullet 索引 (来自 sapien_name_to_pb_index)
    if sapien_joint_name in sapien_name_to_pb_index:
        pb_idx = sapien_name_to_pb_index[sapien_joint_name] # 获取对应的 PB 索引 (如 0, 1, ...)

        # 查找此 PyBullet 索引在 IK 解 (`ik_solution_pb`) 中的位置 (来自 pb_idx_to_solution_index)
        if pb_idx in pb_idx_to_solution_index:
            solution_idx = pb_idx_to_solution_index[pb_idx] # 获取该 PB 索引在解中的索引 (也是 0, 1, ...)

            # 从 IK 解中取出对应角度
            ik_angle = ik_solution_pb[solution_idx]

            # 将角度放入 NumPy 数组的正确位置 (按 SAPIEN 顺序)
            ik_qpos_sapien_7d_np[sapien_idx] = ik_angle
            mapped_back_count += 1
        else:
            # 理论上不应发生，因为 pb_joint_indices_active 包含了所有 pb_idx
            print(f"警告: PyBullet 索引 {pb_idx} ... 未在 IK 解索引映射中找到!")
    else:
        # 如果 SAPIEN 前 7 个关节名在 PyBullet URDF 中找不到，说明 URDF 不匹配
        print(f"警告: SAPIEN 关节 '{sapien_joint_name}' ... 未在 PyBullet 名称映射中找到!")

print(f"成功将 {mapped_back_count} 个关节角度映射到 7D 结果。")
if mapped_back_count != 7:
    print("警告: 未能精确映射 7 个关节! IK 结果可能不准确。")

# 转换为 torch tensor [1, 7]
ik_qpos_result_7d = torch.tensor(ik_qpos_sapien_7d_np, dtype=dtype, device=device).unsqueeze(0)
print("IK 计算成功完成 (返回 7D 结果)。")
return ik_qpos_result_7d, True # 返回 7D 结果
```

*   **目标:** 创建一个 7 维的 NumPy 数组 `ik_qpos_sapien_7d_np`，其顺序严格按照 SAPIEN 活动关节列表 `all_sapien_joint_names` 的前 7 个关节来排列。
*   **逻辑:**
    1.  遍历 SAPIEN 的前 7 个关节索引 (`sapien_idx` from 0 to 6)。
    2.  获取对应的 SAPIEN 关节名称 (`sapien_joint_name`)。
    3.  使用 `sapien_name_to_pb_index` 查找这个 SAPIEN 关节对应的 PyBullet 关节索引 (`pb_idx`)。
    4.  使用 `pb_idx_to_solution_index` 查找这个 PyBullet 关节索引在 PyBullet IK 解 `ik_solution_pb` 中的位置 (`solution_idx`)。
    5.  从 `ik_solution_pb[solution_idx]` 取出计算得到的角度。
    6.  将这个角度存入 `ik_qpos_sapien_7d_np[sapien_idx]`。
*   **结果:** `ik_qpos_sapien_7d_np` 现在包含了与 SAPIEN 前 7 个活动关节顺序一致的 IK 解。
*   **转换:** 最后将 NumPy 数组转换为 `[1, 7]` 的 PyTorch 张量并返回。选择返回 7D 而不是填充后的 13D 是因为后续的控制器只需要受控关节的信息。

## 4. 在主脚本中调用 IK 并使用结果

在 `test_set_pose_and_capture` 函数中，IK 的调用和使用流程如下：

### 4.1 计算目标位姿 (世界坐标系 -> 基座标系)

```python
# 1. 计算世界坐标系下的目标位姿
target_pos = center_point_world + np.array([0, 0, 0.3]) # 物体中心点上方 0.3m
target_rot_mat = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]]) # 特定旋转姿态
target_quat_xyzw = tq.mat2quat(target_rot_mat) # 转换为四元数 (WXYZ)
target_pose_world = sapien.Pose(p=target_pos, q=target_quat_xyzw) # 世界坐标目标

# 2. 获取机器人基座的世界位姿
base_pose_p = agent_left.robot.pose.p # 基座位置
base_pose_q = agent_left.robot.pose.q # 基座姿态 (WXYZ)
# ... (处理 Tensor 到 NumPy 的转换) ...
base_pose_mat = pose_to_transformation_matrix(base_pose_p, base_pose_q) # T_World_Base

# 3. 计算基座相对于世界的逆变换
T_Base_World = np.linalg.inv(base_pose_mat) # (T_World_Base)^-1

# 4. 将世界目标位姿转换为基座标系目标位姿
target_pose_world_mat = pose_to_transformation_matrix(target_pose_world.p, target_pose_world.q) # T_World_EE
target_pose_base_mat = T_Base_World @ target_pose_world_mat # T_Base_EE = T_Base_World * T_World_EE

# 5. 从变换矩阵提取基座标系下的位置和姿态
target_p_base = target_pose_base_mat[:3, 3]
target_q_base_xyzw = tq.mat2quat(target_pose_base_mat[:3, :3]) # WXYZ

# 6. 创建基座标系的 sapien.Pose 对象 (IK 函数的输入)
target_pose_base = sapien.Pose(p=target_p_base, q=target_q_base_xyzw)
print(f"将目标位姿转换为基坐标系: p={target_p_base}, q={target_q_base_xyzw}")
```

*   首先确定一个世界坐标系下的目标位置 `target_pos` 和姿态 `target_quat_xyzw`。
*   然后获取机器人基座在世界坐标系下的位姿 `agent_left.robot.pose`。
*   使用辅助函数 `pose_to_transformation_matrix` 将位姿转换为 4x4 齐次变换矩阵。
*   计算基座坐标系到世界坐标系的变换矩阵 `T_World_Base`。
*   计算其逆矩阵 `T_Base_World = (T_World_Base)^-1`。
*   通过矩阵乘法 `T_Base_EE = T_Base_World @ T_World_EE`，将世界坐标系下的目标位姿 `T_World_EE` 转换为基座标系下的目标位姿 `T_Base_EE`。
*   从 `T_Base_EE` 中提取出位置 `target_p_base` 和姿态四元数 `target_q_base_xyzw`。
*   最后创建 `sapien.Pose` 对象 `target_pose_base`，这就是传递给 `compute_ik_with_pybullet` 的目标。

### 4.2 准备 IK 输入并调用

```python
# --- 重新添加: 定义 PyBullet IK 所需的变量 ---
agent_left = env.agent.agents[0] # 获取左臂 agent
urdf_path_for_ik = '/home/kewei/17robo/01mydemo/urdf_01/GEN72.urdf' # 使用简化版 URDF
ee_link_name = agent_left.ee_link_name # 末端 Link 名称
current_sapien_qpos = agent_left.robot.get_qpos() # 当前 SAPIEN qpos [1, 13]
robot_articulation = agent_left.robot # Articulation 对象
all_sapien_joint_names = [j.get_name() for j in robot_articulation.get_active_joints()] # 13 个活动关节名
device = current_sapien_qpos.device
dtype = current_sapien_qpos.dtype
print(f"准备调用 PyBullet IK: URDF='{urdf_path_for_ik}', EE='{ee_link_name}'")
# --- 重新添加结束 ---

# --- 调用 PyBullet IK (返回 7D 结果) ---
ik_qpos_7d, ik_success = compute_ik_with_pybullet(
    urdf_path=urdf_path_for_ik,
    ee_link_name=ee_link_name,
    target_pose_base=target_pose_base, # <--- 使用上面计算的基坐标系目标
    current_sapien_qpos=current_sapien_qpos,
    all_sapien_joint_names=all_sapien_joint_names,
    device=device,
    dtype=dtype
)
```

*   这里准备好 `compute_ik_with_pybullet` 函数所需的全部参数。
*   调用函数，接收返回的 7D IK 解 `ik_qpos_7d` (形状 `[1, 7]`) 和成功标志 `ik_success`。

### 4.3 处理 7D 结果，构造 8D 动作

这是将 IK 结果用于 SAPIEN 环境控制器的关键一步。控制器 (`pd_joint_pos`) 期望接收一个 8D 的动作向量。

```python
if ik_success and ik_qpos_7d is not None:
    print(f"PyBullet IK 成功找到 7D 解: {ik_qpos_7d}")

    print("设置目标关节位置并通过 env.step() 模拟 (使用 8D 动作)...")

    agent_left = env.agent.agents[0]
    agent_right = env.agent.agents[1]
    qpos_left_current = agent_left.robot.get_qpos()  # Shape [1, 13]
    qpos_right_current = agent_right.robot.get_qpos() # Shape [1, 13]

    # 假设: 控制器期望的 8D = 7 个手臂关节 + 第 8 个活动关节 (index 7) 作为夹爪
    gripper_joint_index = 7
    num_controlled_joints = 8 # 控制器期望的维度

    try:
        # --- 构造左臂 (目标臂) 8D 动作 ---
        target_qpos_left_7d = ik_qpos_7d.squeeze(0) # Shape [7], IK 解算出的手臂目标
        # 获取当前夹爪关节值 (假设是第8个活动关节, index=7)
        if qpos_left_current.shape[1] <= gripper_joint_index:
             raise IndexError(...)
        current_gripper_left = qpos_left_current[0, gripper_joint_index:gripper_joint_index+1] # Shape [1], 保持张量
        # 拼接 7D 手臂目标 + 1D 当前夹爪值 -> 8D 动作
        action_left_8d = torch.cat((target_qpos_left_7d, current_gripper_left), dim=0).to(device=device, dtype=dtype) # Shape [8]

        # --- 构造右臂 (保持臂) 8D 动作 (保持当前姿态) ---
        # 取右臂当前 qpos 的前 8 个值作为目标，使其保持不动
        if qpos_right_current.shape[1] < num_controlled_joints:
             raise IndexError(...)
        action_right_8d = qpos_right_current.squeeze(0)[:num_controlled_joints].to(device=device, dtype=dtype) # Shape [8]

        # --- 获取 Action Keys (例如 'gen72_eg2_robot_wristcam-0') ---
        action_space_keys = list(env.action_space.spaces.keys())
        # ... (检查 keys 数量) ...
        left_agent_key = action_space_keys[0]
        right_agent_key = action_space_keys[1]
        print(f"使用 Action Keys: Left='{left_agent_key}', Right='{right_agent_key}'")

        # --- 构建最终 Action 字典 ---
        action = {
            left_agent_key: action_left_8d,    # 左臂使用计算出的 8D 目标
            right_agent_key: action_right_8d   # 右臂使用当前的 8D qpos
        }
        print(f"构建的字典动作为: {left_agent_key} shape={action[left_agent_key].shape}, {right_agent_key} shape={action[right_agent_key].shape}")

    except IndexError as idx_err:
        print(f"错误: 构造 8D 动作时发生索引错误: {idx_err}")
        action = None
    # ... (其他错误处理) ...

    # --- 使用 action 调用 env.step() ---
    if action is not None:
        for step_idx in range(num_steps): # num_steps = 50
            try:
                obs, reward, terminated, truncated, info = env.step(action)
                if env.render_mode == "human":
                     env.render()
            except Exception as step_err:
                 print(f"env.step() 在第 {step_idx+1} 步出错: {step_err}")
                 # ... (错误处理)
                 break
```

*   **假设:** 这里基于一个关键假设：`pd_joint_pos` 控制器控制的是 SAPIEN 模型的前 8 个活动关节，其中前 7 个是手臂关节，第 8 个（索引为 7）是夹爪关节。**这个假设需要根据具体的机器人模型和控制器配置来验证。**
*   **左臂动作 (8D):**
    1.  获取 7D 的 IK 解 (`target_qpos_left_7d`)。
    2.  从左臂当前的 13 维 `qpos` 中，提取出假设的夹爪关节（索引 7）的当前值 (`current_gripper_left`)。我们不希望 IK 改变夹爪状态，所以保持当前值。
    3.  使用 `torch.cat` 将 7D 手臂目标和 1D 夹爪当前值拼接成 8D 动作向量 `action_left_8d`。
*   **右臂动作 (8D):**
    1.  为了让右臂保持当前姿态不动，直接取其当前 13 维 `qpos` 的前 8 个值 `action_right_8d` 作为目标。控制器会试图维持这个状态。
*   **构建字典:**
    1.  获取环境实际的动作空间键 (`left_agent_key`, `right_agent_key`)，例如 `'gen72_eg2_robot_wristcam-0'`。
    2.  创建最终的 `action` 字典，将计算出的 8D 动作向量分配给对应的键。
*   **执行:** 将这个 `action` 字典传递给 `env.step()` 循环执行 `num_steps` (50) 次，让控制器驱动机器人运动。

## 5. 关键概念与公式回顾

*   **位姿 (Pose):** 通常由位置向量 \( \mathbf{p} \in \mathbb{R}^3 \) 和姿态（常用单位四元数 \( \mathbf{q} \in S^3 \) 或旋转矩阵 \( \mathbf{R} \in SO(3) \)）表示。
*   **坐标系 (Frame):**
    *   世界坐标系 (World Frame, W)
    *   机器人基座坐标系 (Base Frame, B)
    *   末端执行器坐标系 (End-Effector Frame, EE)
*   **齐次变换矩阵 (Homogeneous Transformation Matrix):** \( \mathbf{T} \in SE(3) \) 表示一个坐标系相对于另一个坐标系的位姿。
    \[ \mathbf{T} = \begin{bmatrix} \mathbf{R} & \mathbf{p} \\ \mathbf{0}^T & 1 \end{bmatrix} \]
    其中 \( \mathbf{R} \) 是 3x3 旋转矩阵，\( \mathbf{p} \) 是 3x1 位置向量。
*   **坐标变换:** 将一个在 EE 坐标系下定义的点 \( \mathbf{P}_{EE} \) 转换到 B 坐标系下 \( \mathbf{P}_{B} \)，需要知道 EE 相对于 B 的变换矩阵 \( \mathbf{T}_{B}^{EE} \)。
    \[ \begin{bmatrix} \mathbf{P}_{B} \\ 1 \end{bmatrix} = \mathbf{T}_{B}^{EE} \begin{bmatrix} \mathbf{P}_{EE} \\ 1 \end{bmatrix} \]
    同样，将在 W 坐标系下定义的目标位姿 \( \mathbf{T}_{W}^{EE} \) 转换到 B 坐标系下：
    \[ \mathbf{T}_{B}^{EE} = \mathbf{T}_{B}^{W} \mathbf{T}_{W}^{EE} = (\mathbf{T}_{W}^{B})^{-1} \mathbf{T}_{W}^{EE} \]
    这就是脚本中使用 `np.linalg.inv(base_pose_mat) @ target_pose_world_mat` 进行的操作。
*   **四元数格式:** 注意不同库可能使用不同约定：
    *   `transforms3d` 和 `sapien.Pose` 通常使用 `[w, x, y, z]`。
    *   `pybullet.calculateInverseKinematics` 期望 `[x, y, z, w]`。

## 6. 注意事项与潜在问题

*   **URDF 不匹配:** PyBullet 使用的 URDF (`GEN72.urdf`) 和 SAPIEN 内部模型必须在关节名称和结构上保持一致（至少对于参与 IK 的手臂关节）。否则关节映射会失败。
*   **IK 求解失败:** PyBullet IK 并非总能找到解。如果目标位姿超出机器人可达范围，或者处于奇异位形（例如手臂完全伸直），IK 可能会失败 (`ik_solution_pb` 为 `None`)。脚本需要处理这种情况（当前是打印错误并跳过移动）。
*   **关节限制:** 虽然 PyBullet IK 考虑了关节限制，但找到的解可能正好在限制边界上。
*   **假设的有效性:** 构造 8D 动作依赖于"控制器控制前 8 个活动关节，且第 8 个是夹爪"的假设。如果模型或控制器配置不同，需要修改这部分逻辑。
*   **性能:** 每次 IK 都需要启动和关闭 PyBullet 实例，加载 URDF，这会带来一定的开销。如果需要非常频繁地进行 IK 计算，可能需要考虑更集成或优化的方法。

## 7. 总结

通过结合 SAPIEN 的环境和 PyBullet 的 IK 解算能力，我们可以实现让机器人手臂移动到指定目标位姿的功能。关键步骤包括：

1.  在 SAPIEN 中确定**基座标系**下的目标 EE 位姿。
2.  准备好用于 PyBullet 的（简化版）URDF 和正确的关节/Link 名称。
3.  调用 `compute_ik_with_pybullet` 函数，该函数内部处理与 PyBullet 的交互、关节映射和 IK 计算。
4.  获取返回的 **7D** 手臂关节解。
5.  根据控制器要求（这里是 8D），将 7D 解与**当前**的夹爪关节值（或其他非 IK 控制的关节值）组合，构造出最终传递给 `env.step()` 的动作字典。

理解坐标变换、关节映射和控制器期望的动作格式是成功实现此流程的核心。 