# 如何在 ManiSkill 环境中添加 YCB 物体教程

本教程将指导您如何在自定义的 ManiSkill 环境中添加来自 YCB 数据集的物体，例如柠檬和香蕉。我们将以 `two_robot_stack_cube_env.py` 环境为例进行说明。

## 步骤 1: 定位环境定义文件和场景加载方法

首先，找到您想要修改的环境定义 Python 文件。在本例中，它是 `/home/kewei/17robo/01mydemo/ppo_my/two_robot_stack_cube_env.py`。

打开该文件，找到负责加载场景 Actors 的方法。在 ManiSkill 环境中，这通常是 `_load_scene` 方法。

```python
# kewei/17robo/01mydemo/ppo_my/two_robot_stack_cube_env.py

class TwoRobotStackCubeEnv(BaseEnv):
    # ... (其他代码) ...

    def _load_scene(self, options: dict):
        \"\"\"加载场景\"\"\"
        # ... (现有代码，例如加载桌面、立方体等) ...

        # 我们将在这里添加加载 YCB 物体的代码

        # ... (现有代码，例如加载目标区域) ...
```

## 步骤 2: 确认 YCB 物体模型 ID

您需要知道想要添加的 YCB 物体的官方模型 ID。ManiSkill 通常遵循 YCB 数据集的标准命名。您可以参考 YCB 官方网站或检查 ManiSkill 的资源目录结构来找到这些 ID。

一些常见的 YCB 模型 ID 示例：
*   香蕉: `011_banana`
*   柠檬: `014_lemon`
*   糖盒: `004_sugar_box`
*   芥末瓶: `006_mustard_bottle`

## 步骤 3: 导入 `actors` 模块

确保在文件的顶部导入了 `mani_skill.utils.building.actors` 模块：

```python
# kewei/17robo/01mydemo/ppo_my/two_robot_stack_cube_env.py
import sapien
from mani_skill.utils.building import actors # 确保导入
# ... 其他导入 ...
```

## 步骤 4: 使用 `get_actor_builder` 加载物体

在 `_load_scene` 方法中，使用 `actors.get_actor_builder` 函数来加载 YCB 物体。关键在于提供正确的 `id` 参数，格式为 `f"ycb:{model_id}"`。

```python
# 在 _load_scene 方法内

# --- 添加: 创建柠檬和香蕉 ---
# 使用正确的加载方法和模型ID
try:
    # 获取柠檬的 builder
    lemon_builder = actors.get_actor_builder(
        self.scene,          # 传入当前的场景对象
        id=\"ycb:014_lemon\" # 正确的 YCB 模型 ID (格式: ycb:模型ID)
    )
    # 设置物体的初始位姿 (p=位置, q=四元数旋转, 如果省略q则为默认旋转)
    lemon_builder.initial_pose = sapien.Pose(p=[0.1, 0.1, 0.05]) # 示例位置，Z值需要确保在桌面上
    # 构建 Actor 并将其存储在实例变量中 (例如 self.lemon)
    self.lemon = lemon_builder.build(name=\"lemon\") # name 参数是可选的，用于调试
    print(\"成功加载柠檬 (014_lemon)。\")
except Exception as e:
    print(f\"加载柠檬 (014_lemon) 失败: {e}. 请确认模型是否存在于 ManiSkill YCB 资源中。\")
    self.lemon = None # 标记为未加载，方便后续检查

try:
    # 获取香蕉的 builder
    banana_builder = actors.get_actor_builder(
        self.scene,
        id=\"ycb:011_banana\" # 正确的 YCB 模型 ID
    )
    # 设置初始位置
    banana_builder.initial_pose = sapien.Pose(p=[0.1, -0.1, 0.05])
    # 构建 actor
    self.banana = banana_builder.build(name=\"banana\")
    print(\"成功加载香蕉 (011_banana)。\")
except Exception as e:
    print(f\"加载香蕉 (011_banana) 失败: {e}. 请确认模型是否存在于 ManiSkill YCB 资源中。\")
    self.banana = None # 标记为未加载
# --- 添加结束 ---
```

**注意:**
*   `self.scene` 是 `BaseEnv` 类提供的场景对象。
*   `initial_pose` 使用 `sapien.Pose` 来定义物体加载时的初始位置和旋转。`p` 是 xyz 坐标，`q` 是四元数 (w, x, y, z)。如果只提供 `p`，则使用默认旋转。您需要调整 `p` 中的 z 值，使其略高于桌面高度，以避免初始穿透。
*   将加载的 Actor 存储在 `self` 的属性中（例如 `self.lemon`），以便在环境的其他方法（如 `_initialize_episode`, `evaluate`, `_get_obs_extra`）中访问它。
*   添加 `try...except` 块是一个好习惯，可以捕获加载错误（例如模型 ID 错误或资源未下载）。

## 步骤 5: （可选）在 `_initialize_episode` 中处理物体

`_load_scene` 通常只在环境第一次设置或重新配置时运行一次。如果您希望每次重置环境时物体的状态（例如位置）都不同，您需要在 `_initialize_episode` 方法中添加代码来设置它们的姿态。

```python
# kewei/17robo/01mydemo/ppo_my/two_robot_stack_cube_env.py

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        \"\"\"初始化每个回合\"\"\"
        with torch.device(self.device):
            b = len(env_idx)
            # ... (初始化桌面等代码) ...

            # --- 为新物体添加初始化逻辑 ---
            if self.lemon is not None:
                # 示例：每次重置时设置一个固定的或随机的位置/姿态
                # 固定姿态:
                initial_lemon_pose = sapien.Pose(p=[0.1, 0.1, 0.05])
                # ManiSkill 通常使用批处理，所以需要扩展到批次大小 b
                # 但对于单个环境或所有环境相同初始化的简单情况，可以直接设置
                # self.lemon.set_pose(initial_lemon_pose) # 简单设置

                # 如果需要为批次中的每个环境设置不同姿态 (更复杂)
                # p = torch.tensor([[0.1, 0.1, 0.05]] * b, device=self.device)
                # q = ... # (通常是 (1, 0, 0, 0) 或随机化)
                # batched_pose = Pose.create_from_pq(p=p, q=q)
                # self.lemon.set_pose(batched_pose)
                pass # 在我们的例子中，我们保持 _load_scene 的初始位置

            if self.banana is not None:
                # 同上，为香蕉设置姿态
                pass # 保持初始位置
            # --- 修改结束 ---

            # ... (初始化立方体等代码) ...
```
在我们的示例修改中，我们在 `_initialize_episode` 中添加了 `if self.lemon is not None:` 和 `if self.banana is not None:` 的检查，但没有实际改变它们的姿态，这意味着它们将保持在 `_load_scene` 中定义的初始位置。如果您需要每回合随机化它们的位置，就需要在这里添加类似设置立方体姿态的代码。

## 步骤 6: 确保 YCB 资源已下载

ManiSkill 不会自动下载所有资源。您需要确保已经下载了 YCB 数据集。通常，这可以通过 ManiSkill 提供的命令行工具完成：

```bash
python -m mani_skill2.utils.download_asset ycb
```

或者根据您使用的 ManiSkill 版本（例如 ManiSkill3）可能有不同的命令，请查阅对应版本的文档。

---

完成以上步骤后，重新运行您的测试脚本（例如 `test_two_robot_stack.py`），您应该就能在仿真环境中看到新添加的 YCB 物体了。 