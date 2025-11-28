import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import re # 导入 regular expressions
import numpy as np # 导入 numpy 用于数值计算

# 1. 加载模型和处理器
model_id = "microsoft/Florence-2-large"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"正在使用的设备: {device}")

torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch_dtype,
    trust_remote_code=True
).to(device)

processor = AutoProcessor.from_pretrained(
    model_id,
    trust_remote_code=True
)

# --------------------------------------------------------------------------
# 新增：相机内参和深度图处理函数 (借鉴自 move/utils/kinematics.py)
# --------------------------------------------------------------------------

# 示例相机内参 (你需要替换为你的真实相机内参)
# 例如，从 RealSense D435 获取的典型值
intrinsics = {
    'width': 640,  # 图像宽度
    'height': 480, # 图像高度
    'ppx': 319.5,  # 主点 x 坐标
    'ppy': 239.5,  # 主点 y 坐标
    'fx': 618.0,   # x 方向焦距
    'fy': 618.0    # y 方向焦距
}
# 注意：确保加载的图像尺寸与内参中的 width/height 匹配，否则需要调整内参或图像

def depth_to_point_cloud(depth, intrinsics, rgb=None):
    """
    将深度图转换为点云。

    Args:
        depth (np.ndarray): 深度图 (height, width)。
        intrinsics (dict): 相机内参字典。
        rgb (np.ndarray, optional): RGB 图像 (height, width, 3)。如果提供，则返回带颜色的点云。

    Returns:
        tuple: (points, colors)
            points (np.ndarray): 点云坐标 (N, 3)。
            colors (np.ndarray or None): 点云颜色 (N, 3)，如果提供了 rgb。
    """
    height, width = depth.shape
    ppx = intrinsics['ppx']
    ppy = intrinsics['ppy']
    fx = intrinsics['fx']
    fy = intrinsics['fy']

    v, u = np.indices((height, width))

    z = depth
    # 避免除以零
    x = (u - ppx) * z / fx
    y = (v - ppy) * z / fy

    points = np.stack([x, y, z], axis=-1)

    # 过滤无效点 (深度为0或NaN)
    valid_mask = (z > 0) & ~np.isnan(z)
    points = points[valid_mask]

    colors = None
    if rgb is not None:
        colors = rgb[valid_mask]

    return points, colors

# --------------------------------------------------------------------------
# 2. 加载图片 和 模拟/加载深度图
# --------------------------------------------------------------------------
image_path = '/home/kewei/17robo/01mydemo/ppo_my/capture_images/left_arm_capture.png'
image = Image.open(image_path).convert("RGB")
image_np = np.array(image) # 将图像转换为 numpy 数组以备后用
image_height, image_width, _ = image_np.shape # 获取图片尺寸

# --- 模拟/加载深度图 ---
# 你需要替换这里来加载你的真实深度图数据
# 例如: depth_data = np.load('path/to/your/depth.npy')
# 或者: depth_image = Image.open('path/to/your/depth.png'); depth_data = np.array(depth_image) / 1000.0 # 假设是以毫米为单位存储的

# 作为示例，我们创建一个简单的模拟深度图 (例如，所有有效像素深度为 0.5 米)
# 注意：这个模拟深度对于计算真实中心点意义不大，仅用于演示流程
print("警告：正在使用模拟深度图！请替换为真实深度数据。")
depth_data = np.ones((image_height, image_width), dtype=np.float32) * 0.5 # 假设深度单位是米
# 你可能需要根据你的深度图格式进行调整 (例如，单位转换)

# --- 检查图像尺寸和内参是否匹配 ---
if image_width != intrinsics['width'] or image_height != intrinsics['height']:
    print(f"警告：图像尺寸 ({image_width}x{image_height}) 与相机内参尺寸 ({intrinsics['width']}x{intrinsics['height']}) 不匹配！")
    print("点云结果可能不准确。请确保使用匹配的图像和内参。")
    # 这里可以添加错误处理或退出逻辑


# 3. 定义文本提示
task_prompt = "<CAPTION_TO_PHRASE_GROUNDING>"
text_input = "the banana" # 或者你可以尝试 "a banana" 或 "bananas"

# 4. 准备输入
inputs = processor(text=task_prompt + text_input, images=image, return_tensors="pt").to(device, torch_dtype)

# 5. 生成输出
generated_ids = model.generate(
    input_ids=inputs["input_ids"],
    pixel_values=inputs["pixel_values"],
    max_new_tokens=1024,
    do_sample=False,
    num_beams=3,
)
generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]

# 打印原始生成的文本以进行调试
print("生成的文本:", generated_text)

# 6. 解析输出以提取 bounding box 并选择面积最大的
loc_tokens = re.findall(r'<loc_(\d+)>', generated_text)

detected_bboxes = [] # 存储所有检测到的 bounding box 坐标
labels = [] # 存储对应的标签

if len(loc_tokens) % 4 == 0 and len(loc_tokens) > 0:
    try:
        for i in range(0, len(loc_tokens), 4):
            x1_q, y1_q, x2_q, y2_q = map(int, loc_tokens[i:i+4])

            # 将量化坐标转换为像素坐标
            x1 = int((x1_q / 1000.0) * image_width)
            y1 = int((y1_q / 1000.0) * image_height)
            x2 = int((x2_q / 1000.0) * image_width)
            y2 = int((y2_q / 1000.0) * image_height)

            # 确保坐标在图像范围内
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(image_width, x2)
            y2 = min(image_height, y2)

            detected_bboxes.append([x1, y1, x2, y2])
            labels.append(text_input) # 为每个检测到的框使用原始文本作为标签

    except ValueError as e:
        print(f"转换位置 token 为整数时出错: {e}")
        detected_bboxes = [] # 转换失败则清空列表
        labels = []
else:
    print(f"位置 token 数量 ({len(loc_tokens)}) 不是 4 的倍数或为零，无法解析为 bounding box。")
    labels = []


# 选择面积最大的 bounding box 作为 top 1
top_1_bbox = None
top_1_label = None
max_area = -1

if detected_bboxes:
    for i, bbox in enumerate(detected_bboxes):
        x1, y1, x2, y2 = bbox
        # 计算面积
        area = (x2 - x1) * (y2 - y1)
        if area > max_area:
            max_area = area
            top_1_bbox = bbox
            top_1_label = labels[i] # 获取对应面积最大框的标签

    if top_1_bbox:
        print(f"检测到 '{top_1_label}' (面积最大): {top_1_bbox}")
        bboxes_to_draw = [top_1_bbox] # 只绘制面积最大的框
        labels_to_draw = [top_1_label]
    else:
        bboxes_to_draw = []
        labels_to_draw = []
        print(f"未能从解析出的 boxes 中选出面积最大的 '{text_input}'。")
else:
    print(f"未能检测到 '{text_input}'。")
    bboxes_to_draw = []
    labels_to_draw = []

# --------------------------------------------------------------------------
# 7. 新增：根据 Bbox 生成 Mask，并结合深度图计算点云和中心点
# --------------------------------------------------------------------------
object_center_point = None
object_point_cloud = None

if top_1_bbox:
    # 7.1 从 Bbox 生成 Mask
    x1, y1, x2, y2 = top_1_bbox
    mask = np.zeros((image_height, image_width), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 1 # 将 bbox 区域设为 1

    # 7.2 创建带有 Mask 的深度图 (只保留 Mask 内的深度)
    depth_mask = depth_data.copy()
    depth_mask[mask == 0] = 0 # 将 Mask 外的深度值设为 0 (无效)

    # 7.3 计算点云
    # 注意：我们传入 depth_mask，这样只计算物体区域的点云
    # 传入 image_np 可以获得带颜色的点云 (可选)
    object_point_cloud, _ = depth_to_point_cloud(depth_mask, intrinsics, rgb=image_np)

    if object_point_cloud is not None and len(object_point_cloud) > 0:
        # 7.4 计算点云中位数作为中心点 (相机坐标系)
        object_center_point = np.median(object_point_cloud, axis=0)
        print(f"计算得到物体 '{top_1_label}' 的中心点 (相机坐标系): {object_center_point}")

        # 可选：可视化点云（需要安装 open3d: pip install open3d）
        # try:
        #     import open3d as o3d
        #     pcd = o3d.geometry.PointCloud()
        #     pcd.points = o3d.utility.Vector3dVector(object_point_cloud)
        #     # 如果需要颜色: pcd.colors = o3d.utility.Vector3dVector(point_colors / 255.0)
        #     o3d.visualization.draw_geometries([pcd])
        # except ImportError:
        #     print("需要安装 open3d 来可视化点云 (pip install open3d)")

    else:
        print(f"未能从深度图中为 '{top_1_label}' 生成有效的点云。")


# 8. 可视化结果 (Bounding Box)
plt.figure(figsize=(10, 10))
ax = plt.gca()
ax.imshow(image)

if bboxes_to_draw:
    for bbox, label in zip(bboxes_to_draw, labels_to_draw):
        x1, y1, x2, y2 = bbox
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor='red', facecolor='none')
        ax.add_patch(rect)
        plt.text(x1, y1, label, color='red', fontsize=12, bbox=dict(facecolor='white', alpha=0.5))

        # 在图像上标记计算出的中心点 (如果存在)
        if object_center_point is not None:
             # 需要将3D中心点投影回2D像素坐标才能绘制
             # (cx, cy, cz) = object_center_point
             # u = (cx * intrinsics['fx'] / cz) + intrinsics['ppx']
             # v = (cy * intrinsics['fy'] / cz) + intrinsics['ppy']
             # plt.plot(u, v, 'bo', markersize=5) # 用蓝色圆点标记
             # plt.text(u, v - 10, f'Center:\n{object_center_point}', color='blue')

             # 简化：直接在bbox中心绘制标记，因为我们只有模拟深度
             bbox_center_x = (x1 + x2) / 2
             bbox_center_y = (y1 + y2) / 2
             plt.plot(bbox_center_x, bbox_center_y, 'bo', markersize=5)
             plt.text(bbox_center_x + 5, bbox_center_y + 5, f'Center (approx):\n{object_center_point}', color='blue', fontsize=9)


plt.axis('off')
plt.show()