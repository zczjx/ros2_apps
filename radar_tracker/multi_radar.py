"""多雷达支持: 外参 (来自 /tf) 和 点云 -> 车体系 的转换, 以及按视线方向的多普勒补偿。

约定 (与 CARLA 原生 ROS2 的 /tf 一致, 已实测):
  * 变换 hero -> <radar frame> : 把传感器系下的点变到车体系  p_hero = R @ p_sensor + t
  * 车体系 hero: x 前, y 左, z 上 (ROS 右手系)
  * 每个雷达点: x,y,z 为传感器系直角坐标, velocity 为沿传感器->点 视线方向的径向速度 (负 = 靠近)
"""
import math
from dataclasses import dataclass

import numpy as np


def quat_to_rot(qx, qy, qz, qw):
    """四元数 -> 3x3 旋转矩阵 (已归一化)。"""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


@dataclass
class Extrinsic:
    R: np.ndarray      # 3x3, 传感器系 -> 车体系
    t: np.ndarray      # (3,)  传感器原点在车体系的位置

    @staticmethod
    def from_yaw(x, y, z, yaw_deg):
        """按 stack.json 的 spawn_point 构造 (只含 yaw, 方便单元测试和没有 TF 时的兜底)。"""
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        return Extrinsic(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float), np.array([x, y, z], float))

    @staticmethod
    def from_tf(tr, q):
        return Extrinsic(quat_to_rot(q[0], q[1], q[2], q[3]), np.array(tr, float))

    def yaw_deg(self):
        return math.degrees(math.atan2(self.R[1, 0], self.R[0, 0]))


def to_vehicle(pts, ext):
    """pts: (N, 6) 列 x,y,z,velocity,azimuth,altitude (传感器系)。

    返回 (N, 7): 车体系 x,y,z + velocity + 各点相对车体系的方位/俯仰(不再使用传感器的 azimuth/altitude)
    + 最后一列是该点视线方向在车体系下的单位向量需要的 3 个分量, 见 los_vehicle()。
    这里只返回 xyz 与 velocity, 视线向量另用 los_vehicle() 计算, 保持职责单一。
    """
    if len(pts) == 0:
        return np.zeros((0, 4))
    xyz = pts[:, :3] @ ext.R.T + ext.t
    return np.c_[xyz, pts[:, 3]]


def los_vehicle(pts, ext):
    """每个点 "传感器 -> 点" 的单位视线向量, 表示在车体系下 (N, 3)。

    径向速度是沿这条视线的分量, 所以多普勒补偿必须用车体系下的视线向量, 而不是传感器自己的方位角。
    """
    d = pts[:, :3]
    r = np.linalg.norm(d, axis=1, keepdims=True)
    r[r < 1e-6] = 1e-6
    return (d / r) @ ext.R.T


def static_radial_velocity(los_veh, v_ego):
    """静止点的理论径向速度。自车沿车体 x 轴以 v_ego 前进, 静止物体相对传感器的速度是 -v_ego * x_hat,
    沿视线方向的分量 = -v_ego * los_x。 (忽略横摆角速度和传感器相对车体的杠杆臂速度。)"""
    return -v_ego * los_veh[:, 0]


def estimate_v_ego(los_veh, vel, min_los_x=0.5):
    """从多普勒估计自车速度: 对 los_x 足够大的点取 -vel / los_x 的中位数 (大多数点是静止的, 中位数稳健)。"""
    ok = los_veh[:, 0] > min_los_x
    if ok.sum() < 10:
        return None
    return float(np.median(-vel[ok] / los_veh[ok, 0]))
