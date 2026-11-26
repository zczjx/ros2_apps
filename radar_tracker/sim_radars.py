#!/usr/bin/env python3
"""不依赖 CARLA 的端到端测试: 发布 3 个雷达的合成点云 + /tf + ground_truth, 用来验证 radar_tracker_node。

场景: 自车 8 m/s 直行; 右前方有一辆车以 3 m/s 向左横穿 (只会被 radar_fr 看到, 然后可能进入 radar 视场),
同时有一排静止护栏。期望: 节点输出 1 条运动航迹, 速度约 (vx 对地 ≈ 0, vy ≈ +3), 且静止物体不被跟踪。
"""
import math
import struct
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from tf2_msgs.msg import TFMessage

from multi_radar import Extrinsic, los_vehicle

RADARS = {"radar": (2.3, 0.0, 1.0, 0.0, 30, 100), "radar_fl": (2.0, 0.8, 0.7, 45.0, 90, 50),
          "radar_fr": (2.0, -0.8, 0.7, -45.0, 90, 50)}
V_EGO = 8.0
rng = np.random.default_rng(1)


def make_cloud(stamp, name, world_pts, world_vel):
    """world_pts: 车体系 (N,3); world_vel: 对地速度 (N,3)。生成传感器系点云 + 径向速度。"""
    x, y, z, yaw, hfov, rng_max = RADARS[name]
    e = Extrinsic.from_yaw(x, y, z, yaw)
    ps = (world_pts - e.t) @ e.R
    r = np.linalg.norm(ps, axis=1)
    az = np.arctan2(ps[:, 1], ps[:, 0])
    keep = (r < rng_max) & (np.abs(np.degrees(az)) < hfov / 2) & (r > 1)
    ps, az, r, wp, wv = ps[keep], az[keep], r[keep], world_pts[keep], world_vel[keep]
    alt = np.arcsin(ps[:, 2] / r)
    pts = np.c_[ps, np.zeros(len(ps)), az, alt]
    los = los_vehicle(pts, e)
    rel = wv - np.array([V_EGO, 0, 0])
    pts[:, 3] = np.sum(rel * los, axis=1) + rng.normal(0, 0.05, len(ps))
    pts = np.c_[pts, r].astype(np.float32)
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = name
    msg.height, msg.width = 1, len(pts)
    names = ["x", "y", "z", "velocity", "azimuth", "altitude", "depth"]
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(names)]
    msg.point_step, msg.row_step, msg.is_dense = 28, 28 * len(pts), True
    msg.data = pts.tobytes()
    return msg


class Sim(Node):
    def __init__(self):
        super().__init__("sim_radars")
        self.pubs = {n: self.create_publisher(PointCloud2, "/carla/hero/%s/point_cloud" % n, 10) for n in RADARS}
        self.tf = self.create_publisher(TFMessage, "/tf", 100)
        self.od = self.create_publisher(Odometry, "/carla/hero/ground_truth", 10)
        self.t = 0.0
        self.create_timer(0.05, self.tick)

    def tick(self):
        stamp = self.get_clock().now().to_msg()
        msgs = []
        for n, (x, y, z, yaw, *_) in RADARS.items():
            m = TransformStamped()
            m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, "hero", n
            m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = x, y, z
            m.transform.rotation.z, m.transform.rotation.w = math.sin(math.radians(yaw) / 2), math.cos(math.radians(yaw) / 2)
            msgs.append(m)
        self.tf.publish(TFMessage(transforms=msgs))
        o = Odometry(); o.twist.twist.linear.x = V_EGO
        self.od.publish(o)

        # 目标车 (车体系): 起点 (25, -14), 对地速度 (V_EGO 的参考系下, 地面上) 横向 +3 m/s、纵向 +8 (与自车同速, 相对静止在 x)
        car_c = np.array([25.0, -14.0 + 3.0 * self.t, 0.5])
        car = car_c + rng.normal(0, 0.4, (6, 3)) * [1, 0.5, 0.2]
        car_v = np.tile([V_EGO, 3.0, 0.0], (6, 1))     # 与自车同向同速, 横向 +3
        # 静止护栏: 左右两侧各一排, 车体系里随自车后退
        gx = (np.arange(0, 90, 2.0) - V_EGO * self.t) % 90 + 3.0
        rail = np.r_[np.c_[gx, np.full(len(gx), 6.0), np.full(len(gx), 0.6)],
                     np.c_[gx, np.full(len(gx), -8.0), np.full(len(gx), 0.6)]]
        rail_v = np.zeros_like(rail)
        wp, wv = np.r_[car, rail], np.r_[car_v, rail_v]
        for n in RADARS:
            self.pubs[n].publish(make_cloud(stamp, n, wp, wv))
        self.t += 0.05


def main():
    rclpy.init()
    n = Sim()
    t0 = time.time()
    while time.time() - t0 < 14:
        rclpy.spin_once(n, timeout_sec=0.05)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
