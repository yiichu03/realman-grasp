# AI + 硬件具身智能开源挑战赛 - 睿尔曼机械臂抓取 Baseline

[![Open in Visual Studio Code](https://open.vscode.dev/badges/open-in-vscode.svg)](https://open.vscode.dev/organization/repository)
[![魔搭社区](https://img.shields.io/badge/ModelScope-Open_Source-blue)](https://www.modelscope.cn/)
[![开放原子开源基金会](https://img.shields.io/badge/OpenAtom-Foundation-lightgrey)](https://www.openatom.org/)

**欢迎来到具身智能的世界！**

本项目是为 **“AI + 硬件具身智能开源挑战赛”** 打造的一个高质量、可复现的 Baseline 项目。我们使用业界领先的 `ManiSkill3` 仿真环境，结合睿尔曼（RealMan）机械臂，为您展示一个从**视觉感知**到**决策规划**，再到**控制执行**的完整具身智能抓取流程。

无论您是具身智能领域的新手还是资深开发者，这个项目都将为您提供一个坚实的起点，助您在比赛中取得优异成绩！

---

## 🌟 项目亮点

-   **前沿技术栈**：集成 `Florence-2` (开放词汇目标检测) 和 `Segment Anything Model (SAM)` (精确分割)，构建强大的感知系统。
-   **物理级仿真**：基于 `SAPIEN` 物理引擎和 `ManiSkill3` 框架，提供逼真的机器人与环境交互。
-   **端到端流程**：打通了从2D图像输入、3D点云重建、抓取位姿估计，到逆运动学求解和关节控制的全链路。
-   **高度可扩展**：代码结构清晰，模块化设计，方便您替换或优化其中的任何一个环节（如集成自己的抓取算法、任务规划模型等）。

## 🎯 快速上手 (Quick Start)

我们强烈建议您花5-10分钟跑通我们的 Baseline，这将为您开启具身智能的大门！

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd realman-grasp
```

### 2. 创建并激活Mamba环境

我们为您准备好了一键式的环境配置文件。

```bash
# 使用 Mamba (推荐) 或 Conda 创建环境
mamba env create -f environment.yml

# 激活环境
mamba activate realman-grasp
```

### 3. 下载必要资源

具身智能项目通常需要机器人模型、物体模型等资源文件。

```bash
# 在项目根目录 (realman-grasp) 下执行以下命令

# (必需) 下载睿尔曼官方机器人模型
git clone https://gitee.com/RealManRobot/rm_models.git my_urdf/rm_models

# (必需) 下载 ManiSkill 使用的 YCB 物体模型 (如香蕉、柠檬)
python -m mani_skill.utils.download_asset ycb

# (必需) 下载 SAM 模型权重
mkdir -p checkpoints
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -P checkpoints/
```

### 4. 运行！

一切就绪！现在，让我们启动仿真环境。

```bash
cd ppo_my_ok_demo15_all_pipe_ok_only_grasp_to_do
python main_grasp_workflow.py
```

您将看到一个仿真窗口弹出，机械臂会自动执行一系列动作：观察、定位、移动、并尝试抓取。恭喜您，已经成功运行了第一个具身智能应用！

## 🗺️ 教程：从这里开始你的创新之旅

为了帮助您更好地理解并基于本项目进行创新，我们为您准备了详细的教程大纲。我们鼓励您：
1.  **深入理解代码**：跟随我们的教程，理解每个模块的工作原理。
2.  **找到创新点**：思考您可以从哪个角度切入，对项目进行优化和创新。

**[➡️ 点击这里，开始我们的Baseline教程](./TUTORIAL_OUTLINE.md)** (这是一个建议的链接，您可以将大纲写入这个文件)

## 🏆 如何参与比赛并赢得大奖

**赛题要求**：开发具身智能相关的开源模型、应用或框架。

本项目为您提供了一个“端到端应用”的绝佳起点。您可以从以下几个方向进行创新，以满足比赛的评审要求：

| 评审纬度   | 您的创新方向 (建议)                                                                                             |
| :----------- | :---------------------------------------------------------------------------------------------------------------- |
| **技术创新性** | - 替换`GraspNet`占位符为最先进的抓取算法。<br>- 引入多模态大模型，实现更复杂的指令理解。<br>- 优化SLAM建图，让机器人适应更复杂的环境。 |
| **实用性**   | - 针对特定场景（如桌面整理、零件分拣）进行算法调优。<br>- 提高抓取成功率和效率。                                        |
| **完整性**   | - 增加任务规划模块，让机器人能自主完成“先抓A，再放B”等复杂任务。<br>- 实现Sim2Real，将算法部署到真实的睿尔曼机械臂上。  |
| **开源质量** | - 完善您的代码文档和注释。<br>- 提供清晰的复现指南和演示视频。                                                     |
| **社区影响** | - 将您的创新点总结成有价值的技术博客或教程。<br>- 积极参与社区交流，分享您的项目。                                |

## 🤝 加入我们，一起探索AI的无限可能

遇到问题？有了新想法？快来加入我们的开发者交流群！

*(这里可以放置您提供的二维码图片)*

---
**主办方：开放原子开源基金会、魔搭社区**


