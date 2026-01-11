#!/usr/bin/env python3
import numpy as np
import cv2
from numpy.linalg import inv, svd

class HandEyeCalibrator:
    def __init__(self):
        # 1. 相机内参 (由仿真参数计算，固定)
        self.fx = 554.0
        self.fy = 554.0
        self.cx = 320.0
        self.cy = 240.0
        self.K = np.array([[self.fx, 0, self.cx], 
                           [0, self.fy, self.cy], 
                           [0, 0, 1]], dtype=np.float32)

    def calibrate(self, world_points, image_points):
        """
        修正版手眼标定：支持4个非共面点，适配OpenCV约束
        :param world_points: Nx3 世界坐标 (N≥4，非共面)
        :param image_points: Nx2 像素坐标
        :return: R (旋转矩阵), T (平移向量)
        """
        # 转换数据格式（OpenCV要求float32）
        object_points = np.array(world_points, dtype=np.float32).reshape(-1, 3)
        image_points = np.array(image_points, dtype=np.float32).reshape(-1, 2)

        # 关键修正1：使用4个非共面点，满足算法要求
        if len(object_points) < 4:
            raise ValueError("标定需要至少4个非共面点！")
        
        # 关键修正2：仿真相机无畸变，畸变系数设为0
        dist_coeffs = np.zeros((4,1), dtype=np.float32) 
        
        # 关键修正3：使用SOLVEPNP_EPNP算法（支持4+非共面点，精度高）
        retval, rvec, tvec = cv2.solvePnP(
            object_points, 
            image_points, 
            self.K, 
            dist_coeffs,
            flags=cv2.SOLVEPNP_EPNP  # 适配4个点的最优算法
        )
        
        # 旋转向量转旋转矩阵（3x3）
        R, _ = cv2.Rodrigues(rvec)
        
        return R, tvec

# ================= 实验标定数据（符合要求的4个非共面点）=================
# TODO: 替换为你在仿真中实际采集的数据！
# 格式：[[X1,Y1,Z1], [X2,Y2,Z2], [X3,Y3,Z3], [X4,Y4,Z4]]
# 要求：Z轴不全相同（非共面），建议Z值取0.30/0.35/0.40/0.45
world_coords = [
    [0.35, 0.15, 0.35],   # 点1：香蕉中心（目标点）
    [0.5, 0.15, 0.35],   # 点2：左下方（Z=0.30，非共面）
    [0.5, 0.0, 0.35],   # 点3：右上方（Z=0.40，非共面）
    [0.35, 0.0, 0.35]    # 点4：右方（Z=0.45，非共面）
]

# 对应像素坐标（示例值，需替换为仿真中实际看到的像素）
pixel_coords = [
    [157, 248],          # 点1像素
    [190, 157],          # 点2像素
    [313, 157],          # 点3像素
    [313, 248]           # 点4像素
]

# ================= 执行标定 =================
if __name__ == "__main__":
    try:
        calibrator = HandEyeCalibrator()
        R_cam_to_world, T_cam_to_world = calibrator.calibrate(world_coords, pixel_coords)

        print("=== 手眼标定结果===")
        print("1. 相机旋转矩阵 R (3x3):")
        print(np.round(R_cam_to_world, 3))  # 保留3位小数，便于报告书写
        print("\n2. 相机平移向量 T (m，3x1):")
        print(np.round(T_cam_to_world, 3))
        print("\n3. 标定验证：将目标点(0.35,0.0,0.35)反投影回像素，应接近(314,245)")
        
        # 验证标定结果（实验报告必备）
        target_world = np.array([[0.35, 0.0, 0.35]], dtype=np.float32)
        reproject_pixel, _ = cv2.projectPoints(target_world, cv2.Rodrigues(R_cam_to_world)[0], T_cam_to_world, calibrator.K, np.zeros((4,1)))
        print("反投影像素坐标：", np.round(reproject_pixel[0][0], 0))
        
    except Exception as e:
        print(f"标定失败：{e}")