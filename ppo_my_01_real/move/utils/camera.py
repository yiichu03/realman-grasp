from Robotic_Arm.rm_robot_interface import *
import pyrealsense2 as rs
import numpy as np
import time
import cv2
import os


class RealsceneCamera:
    def __init__(self, device_id=0):

        # 配置相机管道
        ctx = rs.context()
        devices = ctx.query_devices()

        if len(devices) <= device_id:
            print("未检测到足够的RealSense设备！")
            exit(1)

        # 选择第二个相机（索引为1）
        selected_device = devices[device_id]  # 第二个相机
        serial_number = selected_device.get_info(rs.camera_info.serial_number)


        self.pipeline = rs.pipeline(ctx)
        self.config = rs.config()

        # 指定使用该设备的序列号
        self.config.enable_device(serial_number)

        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

        self.profile = self.pipeline.start(self.config)
        align_to = rs.stream.color
        self.align = rs.align(align_to)

        self.frame_counter = 0


        # 获取彩色流的内参
        color_profile = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        color_intrinsics = color_profile.get_intrinsics()

        # 保存彩色相机的内参
        self.intrinsics = {
            "width": color_intrinsics.width,
            "height": color_intrinsics.height,
            "ppx": color_intrinsics.ppx,
            "ppy": color_intrinsics.ppy,
            "fx": color_intrinsics.fx,
            "fy": color_intrinsics.fy
        }

        # self.list_supported_options()
        time.sleep(1)

    # def list_supported_options(self):
    #     print("彩色传感器支持的选项：")
    #     self.color_sensor = self.profile.get_device().first_color_sensor()
    #     for option in rs.option.__members__.values():
    #         if self.color_sensor.supports(option):
    #             try:
    #                 value = self.color_sensor.get_option(option)
    #                 description = self.color_sensor.get_option_description(option)
    #                 print(f"Option: {option.name} ({option.value})")
    #                 print(f"  当前值: {value}")
    #                 print(f"  描述: {description}")
    #             except Exception as e:
    #                 print(f"Option: {option.name} ({option.value}) - 无法获取值或描述: {e}")

    def get_framedata(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        aligned_depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not aligned_depth_frame or not color_frame:
            return False

        depth_image = np.asanyarray(aligned_depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        color_image = color_image[:, :, ::-1]

        # pc = rs.pointcloud()
        # points = pc.calculate(aligned_frames)
        # point_cloud_data = np.asanyarray(points.get_vertices())
        # point_cloud_data = point_cloud_data.view(np.float32).reshape(-1, 3)


        data = {
            "rgb": color_image,
            "depth": depth_image,
            # "points": point_cloud_data,
            "intrinsics": self.intrinsics
        }
        return data
    

