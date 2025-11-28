# ManiSkill 环境中移动由 SceneBuilder 创建的桌子教程

本教程将指导您如何在基于 ManiSkill 的自定义环境中移动由 `SceneBuilder` (例如 `TableSceneBuilder`) 创建的物体，例如桌子。我们将以 `TwoRobotStackCubeEnv` 环境为例，回顾我们遇到的问题和最终的解决方案。

## 1. 需求：调整场景布局

在进行机器人仿真时，我们常常需要调整场景元素的布局以更好地匹配真实世界或特定的任务需求。在这个例子中，我们的目标是：

*   将两个机器人放置在桌子的一侧边缘，而不是中心。
*   为桌子上的物体提供更大的可操作空间。

为了实现这一点，我们决定保持机器人的基座位置不变 (`[0, -0.25, 0]` 和 `[0, 0.25, 0]`)，并将整个桌子向 X 轴正方向移动。

## 2. 初步尝试与问题排查

我们在 `_load_scene` 方法中进行了初步尝试，即在 `self.table_scene.build()` 之后添加移动桌子的逻辑。然而，这个过程遇到了几个问题：

*   **问题 1: 如何访问桌子 Actor？**
    *   尝试 `self.table_scene.table_actor`：失败，属性不存在。
    *   尝试 `self.scene.find_actor_by_name("table")`：失败，`ManiSkillScene` 没有 `find_actor_by_name` 方法。
    *   **解决方案**: 通过阅读 `TableSceneBuilder` 源码 (`mani_skill/utils/scene_builder/table/scene_builder.py`)，发现桌子 Actor 被命名为 `"table-workspace"` 并存储在 `self.table_scene.table` 属性中。因此，正确的访问方式是 `table_actor = self.table_scene.table`。

*   **问题 2: 如何获取和设置 Actor 位姿？**
    *   尝试 `table_actor.get_pose()`：失败，SAPIEN 的 `Actor` 对象没有 `get_pose()` 方法。
    *   **解决方案**: SAPIEN Actor 的位姿通过其 `.pose` 属性访问和设置。获取位姿：`current_pose = table_actor.pose`，设置位姿：`table_actor.set_pose(new_pose)`。

*   **问题 3: 如何组合位姿或计算新位姿？**
    *   尝试 `new_pose = relative_move * current_pose` (其中 `relative_move` 是一个 `sapien.Pose`)：失败，`sapien.Pose` 不支持直接乘法操作进行这种组合。
    *   **解决方案**: 手动计算新的位姿。获取当前位姿的平移向量 `p` 和旋转四元数 `q`。计算新的平移向量 `new_p = current_p + translation_p` (其中 `translation_p` 是世界坐标系下的期望平移)。保持旋转不变 `new_q = current_q`。然后创建新的 Pose 对象 `new_pose = sapien.Pose(p=new_p, q=new_q)`。

*   **问题 4: 位姿计算中的类型错误**
    *   尝试 `new_pose = sapien.Pose(p=new_p, q=current_q)`：失败，`sapien.Pose` 构造函数期望 `p` 和 `q` 是 `float32` 类型的 NumPy 数组，但从 `table_actor.pose` 获取到的可能是 PyTorch 张量。
    *   **解决方案**: 在创建 `sapien.Pose` 之前，显式地将从 Actor 获取的 `p` 和 `q` 转换为 `float32` 类型的 NumPy 数组。同时，注意处理可能存在的批处理维度（batch dimension）。
      ```python
      import numpy as np
      current_p_tensor = current_pose.p
      current_q_tensor = current_pose.q
      current_p_np = current_p_tensor.cpu().numpy().astype(np.float32).squeeze()
      current_q_np = current_q_tensor.cpu().numpy().astype(np.float32).squeeze()
      # 确保形状正确 (移除批处理维度后)
      if current_p_np.ndim > 1: current_p_np = current_p_np[0]
      if current_q_np.ndim > 1: current_q_np = current_q_np[0]
      translation_p = np.array([0.7, 0, 0], dtype=np.float32)
      new_p_np = current_p_np + translation_p
      new_pose = sapien.Pose(p=new_p_np, q=current_q_np)
      ```

## 3. 关键发现：初始化顺序

解决了上述所有问题后，我们发现桌子在视觉上仍然没有移动，尽管代码打印了成功移动的消息。

*   **问题 5: 设置的位姿被覆盖**
    *   **原因**: ManiSkill 的环境初始化流程通常分为 `_load_scene` (加载场景元素) 和 `_initialize_episode` (每一轮开始时重置状态)。`TableSceneBuilder` 的 `initialize` 方法 (`self.table_scene.initialize(env_idx)`) 会重置桌子的位置到其默认初始状态。我们在 `_load_scene` 中设置的位姿，在 `_initialize_episode` 中被覆盖了。
    *   **解决方案**: 将移动桌子的逻辑从 `_load_scene` 移动到 `_initialize_episode` 方法中，并且放在 `self.table_scene.initialize(env_idx)` 调用 *之后* 执行。

## 4. 最终代码实现

最终，在 `_initialize_episode` 方法中，我们在 `self.table_scene.initialize(env_idx)` 之后添加了以下代码块来移动桌子：

```python
# _initialize_episode 方法内...
try:
    # 初始化桌面场景 (这会重置桌子位置)
    self.table_scene.initialize(env_idx)

    # --- 添加: 在初始化后移动桌子 ---
    # 将桌子沿 X 轴正方向移动 0.7 米
    if hasattr(self.table_scene, 'table') and self.table_scene.table is not None:
        table_actor = self.table_scene.table # 直接访问属性
        # 获取 initialize 后的当前位姿 (此时是 [-0.12, 0, -0.91...])
        current_pose = table_actor.pose

        import numpy as np # 确保导入 numpy
        current_p_tensor = current_pose.p
        current_q_tensor = current_pose.q

        # 转换为 NumPy float32 数组
        current_p_np = current_p_tensor.cpu().numpy().astype(np.float32).squeeze()
        current_q_np = current_q_tensor.cpu().numpy().astype(np.float32).squeeze()

        # --- 修改: 增加 X 方向位移量 ---
        translation_p = np.array([0.7, 0, 0], dtype=np.float32) # 从 0.4 增加到 0.7
        # --- 修改结束 ---

        # 确保形状正确
        if current_p_np.ndim > 1: current_p_np = current_p_np[0]
        if current_q_np.ndim > 1: current_q_np = current_q_np[0]

        new_p_np = current_p_np + translation_p

        new_pose = sapien.Pose(p=new_p_np, q=current_q_np)

        table_actor.set_pose(new_pose)
        # 可以在这里再次打印确认，但为了简洁暂时省略
        # print(f"在 initialize 后移动桌子到新位置: {new_pose.p}")
    else:
        print("警告: _initialize_episode 中无法访问 self.table_scene.table。")
    # --- 添加结束 ---

    # --- 修改: 为新物体添加初始化逻辑 ---
    # ... (其他初始化代码)

except Exception as e:
    # ... (错误处理)
```

## 5. 调整移动距离

如果您想进一步调整桌子的位置，只需修改 `_initialize_episode` 中 `translation_p` 数组的值即可。例如，要将桌子移动得更远，可以增加 X 的值；要左右移动，可以修改 Y 的值。

```python
# 例如，移动更远，并稍微向 Y 负方向移动
translation_p = np.array([0.9, -0.1, 0], dtype=np.float32)
```

希望这个教程对您有所帮助！ 