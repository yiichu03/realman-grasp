# GraspNet + 感知集成指南

本指南将帮助您配置系统，使其能够：
1. 使用 **Florence-2** 和 **SAM** 自动识别并提取“香蕉”的点云。
2. 使用真实的 **GraspNet** 模型仅针对香蕉生成抓取位姿。
3. 在 **Open3D** 弹窗中显示红色夹爪和香蕉点云。

## 🚀 关键步骤：必须执行

您目前的日志显示 `graspnetAPI` 未安装，且程序找不到 `graspnet-baseline`。请按以下步骤操作：

### 1. 安装 graspnetAPI

这是核心库，必须安装。在您的 conda 环境中运行：

```bash
pip install graspnetAPI
```

### 2. 确认路径

代码已更新，会自动在以下位置寻找 `graspnet-baseline`：
- `/home/vipuser/realman-grasp/graspnet-baseline`
- `/home/vipuser/manipulator_grasp/graspnet-baseline` (您上传的文件夹)

请确保您之前上传的 `manipulator_grasp` 文件夹位置正确。

### 3. 运行程序

```bash
cd /home/vipuser/realman-grasp/ppo_my_ok_demo15_all_pipe_ok_only_grasp_to_do
python main_grasp_workflow.py
```

## 📦 工作流程说明

代码现在执行以下操作：

1.  **拍摄图像**：机器人移动到上方拍照。
2.  **感知 (Perception)**：
    - 调用 **Florence-2** 识别 "the banana" 的边界框。
    - 调用 **SAM** 生成香蕉的精细掩码 (mask)。
    - **关键点**：利用掩码从深度图中提取**仅包含香蕉的点云**。
3.  **抓取预测 (GraspNet)**：
    - 将**过滤后的香蕉点云**输入 GraspNet。
    - GraspNet 生成针对香蕉的抓取位姿。
4.  **可视化**：
    - 弹出的 Open3D 窗口将只显示**香蕉的点云**和**红色的夹爪**。
    - 如果您看到全场景点云，说明感知失败或未找到香蕉。

## ❓ 故障排除

**问题 1: 仍然看到“一坨蓝色”和虚拟坐标轴，没有红色夹爪。**
- **原因**: `graspnetAPI` 未安装，或者 `graspnet-baseline` 路径不对。
- **解决**: 运行 `pip install graspnetAPI`。检查控制台输出的 "导入 GraspNet baseline 模型" 信息。

**问题 2: Open3D 窗口显示了桌子和其他物体，不仅仅是香蕉。**
- **原因**: 感知管道未能检测到香蕉，或者点云过滤失败，程序回退到了使用全场景点云。
- **解决**: 检查控制台输出中的 "感知成功! 找到物体中心..."。如果看到 "感知管道未能检测到物体"，请检查图像质量或提示词。

**问题 3: 报错 `ImportError: No module named 'graspnetAPI'`**
- **解决**: 再次运行 `pip install graspnetAPI`。

**问题 4: 报错 `FileNotFoundError: checkpoint-rs.tar`**
- **解决**: 确保您已下载 GraspNet 权重并放在 `checkpoints/graspnet/` 或 `manipulator_grasp/checkpoints/graspnet/` 下。
