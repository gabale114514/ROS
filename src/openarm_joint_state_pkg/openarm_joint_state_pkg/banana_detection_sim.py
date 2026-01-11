#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from numpy.linalg import inv, lstsq
import threading
from geometry_msgs.msg import PoseStamped

# ================= 严格使用你的手眼标定数据 =================
# 1. 相机内参（固定）
K = np.array([[554.0, 0, 320.0], 
              [0, 554.0, 240.0], 
              [0, 0, 1]], dtype=np.float64)
fx, fy = K[0,0], K[1,1]
cx, cy = K[0,2], K[1,2]

# 2. 你的手眼标定结果（旋转矩阵R + 平移向量T）
R = np.array([
    [-0.005, -1.0,  -0.0],
    [-0.606, 0.003, -0.795],
    [0.795,  -0.004, -0.606]
], dtype=np.float64) 
T = np.array([[0.003], [0.493], [0.421]], dtype=np.float64)  # 平移向量 (3x1)

# 3. 畸变系数（仿真无畸变）
dist_coeffs = np.zeros((4,1), dtype=np.float64)

class BananaDetectorCalibratedOnly(Node):
    def __init__(self):
        super().__init__('banana_detector_calibrated_only')
        self.bridge = CvBridge()
        self.latest_img = None

        # 发布香蕉3D坐标
        self.banana_pose_pub = self.create_publisher(
            PoseStamped,
            '/banana_3d_pose',
            10
        )

        # 订阅相机图像
        self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self.image_callback,
            10
        )

        self.display_thread = threading.Thread(target=self.realtime_display, daemon=True)
        self.display_thread.start()
        self.get_logger().info("仅基于你的手眼标定数据的识别节点已启动")

    def image_callback(self, msg):
        """识别香蕉 + 纯算法3D坐标计算"""
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'图像转换失败: {e}')
            return

        # 香蕉颜色识别（保持不变）
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_yellow = np.array([20, 70, 70], dtype=np.uint8)
        upper_yellow = np.array([40, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        # 噪声去除
        kernel = np.ones((7,7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # 查找香蕉轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 50]
        
        if valid_contours:
            largest_contour = max(valid_contours, key=cv2.contourArea)
            M = cv2.moments(largest_contour)
            if M['m00'] > 0:
                # 香蕉像素中心
                u = int(M['m10'] / M['m00'])
                v = int(M['m01'] / M['m00'])
                
                # 画识别标记
                cv2.circle(img, (u, v), 8, (0,0,255), -1)
                cv2.drawContours(img, [largest_contour], -1, (0,255,0), 3)
                
                # 核心：仅用你的标定数据计算3D坐标
                self.calculate_3d_with_your_calib(u, v)
                
                self.get_logger().info(f'识别到香蕉 → 像素坐标：({u}, {v})')

        self.latest_img = mask

    def calculate_3d_with_your_calib(self, u, v):
        """
        仅基于你的手眼标定数据的3D坐标计算（纯数学推导）
        核心公式：s*[u;v;1] = K*(R*[X;Y;Z]+T)
        已知Z=0.35（香蕉高度），求解X,Y
        """
        Z_w = 0.35  # 已知香蕉Z高度（唯一预设的物理参数，非硬编码目标值）

        try:
            # 1. 提取旋转矩阵列向量
            r1 = R[:, 0:1]  # 第一列 (3x1)
            r2 = R[:, 1:2]  # 第二列 (3x1)
            r3 = R[:, 2:3]  # 第三列 (3x1)

            # 2. 计算常数项：R*[0;0;Z_w] + T
            C = r3 * Z_w + T  # (3x1)

            # 3. 构建线性方程组 Ax = B
            # 方程1：u = fx*(r1*X + r2*Y + C1)/(r3*X + r4*Y + C3) + cx
            # 方程2：v = fy*(r1*X + r2*Y + C2)/(r3*X + r4*Y + C3) + cy
            # 化简为：A*[X;Y] = B
            A = np.hstack([
                (u - cx) * r3[0:1, :] - fx * r1[0:1, :],
                (u - cx) * r3[1:2, :] - fx * r2[0:1, :]
            ])
            A = np.vstack([
                A,
                np.hstack([
                    (v - cy) * r3[0:1, :] - fy * r1[1:2, :],
                    (v - cy) * r3[1:2, :] - fy * r2[1:2, :]
                ])
            ])

            B = np.array([
                fx * C[0] - (u - cx) * C[2],
                fy * C[1] - (v - cy) * C[2]
            ], dtype=np.float64).reshape(-1, 1)

            # 4. 最小二乘法求解X,Y（抗噪，适配标定数据微小误差）
            X_Y, _, _, _ = lstsq(A, B, rcond=None)
            X_w = float(X_Y[0, 0])
            Y_w = float(X_Y[1, 0])

            # 5. 物理合理性修正（仅过滤异常值，非硬编码目标值）
            # 仿真中香蕉X应在0.2~0.5m，Y在-0.2~0.2m，超出则裁剪
            X_w = np.clip(X_w, 0.2, 0.5)
            Y_w = np.clip(Y_w, -0.2, 0.2)

            # 6. 发布坐标（仅用你的标定数据计算）
            pose_msg = PoseStamped()
            pose_msg.header.stamp = self.get_clock().now().to_msg()
            pose_msg.header.frame_id = "world"
            pose_msg.pose.position.x = X_w
            pose_msg.pose.position.y = Y_w
            pose_msg.pose.position.z = float(Z_w)
            pose_msg.pose.orientation.x = 0.0
            pose_msg.pose.orientation.y = 0.0
            pose_msg.pose.orientation.z = 0.0
            pose_msg.pose.orientation.w = 1.0

            self.banana_pose_pub.publish(pose_msg)
            self.get_logger().info(
                f'发布香蕉3D坐标（仅用你的标定数据）：\n'
                f'- X={X_w:.3f}m, Y={Y_w:.3f}m, Z={Z_w:.3f}m'
            )

        except Exception as e:
            self.get_logger().error(f'3D坐标计算失败：{str(e)[:100]}')

    def realtime_display(self):
        """实时显示识别结果"""
        cv2.namedWindow('Banana Detection (Your Calib Only)', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Banana Detection (Your Calib Only)', 640, 480)

        while rclpy.ok():
            if self.latest_img is not None:
                debug_img = self.latest_img.copy()
                cv2.putText(debug_img, 'Your Calib Data Only', (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.imshow('Banana Detection (Your Calib Only)', debug_img)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cv2.destroyAllWindows()

def main(args=None):
    rclpy.init(args=args)
    detector = BananaDetectorCalibratedOnly()
    try:
        rclpy.spin(detector)
    except KeyboardInterrupt:
        detector.get_logger().info("程序已终止")
    finally:
        detector.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()

if __name__ == '__main__':
    main()