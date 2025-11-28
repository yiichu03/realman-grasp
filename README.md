# 睿尔曼机械臂抓取项目 (RealMan Grasping Project)

这个仓库包含了在 `ManiSkill3` 和 `SAPIEN` 模拟环境中，使用睿尔曼（RealMan）机械臂进行物体抓取任务的代码。

项目利用先进的视觉模型（**Florence-2** 和 **Segment Anything Model (SAM)**）进行场景感知，并结合运动学规划（IK）和抓取位姿估计（**GraspNet**）来实现从视觉输入到动作执行的完整流程。

当前的主要工作目录是 `ppo_my_ok_demo15_all_pipe_ok_only_grasp_to_do`。

## ✨ 最新功能 (2025-11-28 更新)

-   **全自动感知管道**: 集成 Florence-2 识别物体（如 "the banana"）并使用 SAM 生成精细掩码。
-   **真实 GraspNet 集成**: 不再使用占位符，而是运行真实的 GraspNet 模型进行抓取位姿预测。
-   **智能去噪**: 引入 DBSCAN 聚类和统计滤波，自动去除点云噪声，确保抓取点精准落在物体上。
-   **可视化**: 在 Open3D 弹窗中实时显示过滤后的点云和预测的抓取位姿（红色夹爪）。
-   **位姿修正**: 自动修正 GraspNet 与机器人末端的坐标系差异，确保抓取姿态正确。

## 🛠️ 环境安装与配置

建议使用 Mamba 或 Conda 来创建和管理Python环境。

### 1. 基础环境

```bash
git clone <your-repo-url>
cd realman-grasp
mamba env create -f environment.yml
mamba activate realman-grasp
```

### 2. 关键依赖项安装 (必须执行！)

本项目依赖 `GraspNet` 的 CUDA 扩展模块 (`pointnet2` 和 `knn`)，这部分无法通过 pip 直接安装，必须手动编译。

**🚀 推荐：一键修复脚本**

我们提供了一个脚本来自动克隆仓库、编译扩展并安装所有依赖：

```bash
chmod +x fix_dependencies_and_run.sh
./fix_dependencies_and_run.sh
```

**📦 手动安装步骤 (如果脚本失败)**

如果您更喜欢手动控制，请按以下顺序执行：

1.  **安装 GraspNet API 和感知依赖**:
    ```bash
    pip install graspnetAPI transformers timm segment-anything
    ```

2.  **克隆 graspnet-baseline**:
    ```bash
    git clone https://github.com/graspnet/graspnet-baseline.git
    ```

3.  **编译 PointNet2**:
    ```bash
    cd graspnet-baseline/pointnet2
    rm -rf build dist *.egg-info  # 清理旧构建
    python setup.py install
    ```

4.  **编译 KNN**:
    ```bash
    cd ../knn
    rm -rf build dist *.egg-info
    python setup.py install
    ```

5.  **创建软链接 (解决导入路径问题)**:
    ```bash
    cd ..
    ln -sf pointnet2/pointnet2_modules.py pointnet2_modules.py
    ln -sf knn/knn_modules.py knn_modules.py
    ```

### 3. 大文件下载

为了保持仓库的轻量化，一些大型文件需要您手动下载。

-   **机器人模型文件 (必需):**
    ```bash
    git clone https://gitee.com/RealManRobot/rm_models.git my_urdf/rm_models
    ```

-   **ManiSkill YCB 物体资源 (必需):**
    ```bash
    python -m mani_skill.utils.download_asset ycb
    ```

-   **SAM 模型权重:**
    -   下载 [sam_vit_h_4b8939.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)
    -   存放位置: `checkpoints/sam_vit_h_4b8939.pth`

-   **GraspNet 权重:**
    -   请确保下载了 GraspNet 的预训练权重 `checkpoint-rs.tar`。
    -   存放位置: `checkpoints/graspnet/checkpoint-rs.tar`

## ▶️ 如何运行

在桌面环境中运行（需要图形界面支持）：

```bash
cd ppo_my_ok_demo15_all_pipe_ok_only_grasp_to_do
python main_grasp_workflow.py
```

### 程序流程

1.  **启动仿真**: 加载 SAPIEN 双臂环境。
2.  **移动观测**: 机器人移动到上方拍照。
3.  **感知**: 
    -   调用 Florence-2 识别 "the banana"。
    -   调用 SAM 生成 Mask。
    -   执行 Mask 腐蚀和 DBSCAN 去噪，提取纯净的物体点云。
4.  **预测**: 
    -   将处理后的点云输入 GraspNet。
    -   生成抓取位姿并在 Open3D 窗口中可视化（**红色夹爪**）。
5.  **执行抓取**: 
    -   将抓取位姿转换为机器人基座坐标系。
    -   执行 Pre-grasp -> Approach -> Close -> Lift 序列。

## 常见问题

-   **报错 `No module named 'pointnet2_modules'`**: 说明 `pointnet2` 编译失败或路径不对。请运行 `fix_dependencies_and_run.sh` 修复。
-   **Open3D 窗口黑屏或无内容**: 请按 `H` 键查看帮助，或使用鼠标左键/右键拖动视角。
-   **抓取偏离**: 可能是相机外参标定误差，目前的位姿是通过理论值计算的。
