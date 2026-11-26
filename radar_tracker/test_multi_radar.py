"""多雷达坐标变换和多普勒补偿的自检 (不依赖 ROS/CARLA)。运行: python3 test_multi_radar.py"""
import math

import numpy as np

from multi_radar import (Extrinsic, estimate_v_ego, los_vehicle, quat_to_rot,
                         static_radial_velocity, to_vehicle)


def make_static_world(ext, v_ego, n=400, seed=0):
    """在车体系下随机放静止点, 反推传感器系下的点和理论径向速度 (模拟 CARLA 的输出格式)。"""
    rng = np.random.default_rng(seed)
    pv = np.c_[rng.uniform(3, 60, n), rng.uniform(-30, 30, n), rng.uniform(-0.3, 2.0, n)]
    ps = (pv - ext.t) @ ext.R              # 车体系 -> 传感器系
    d = ps / np.linalg.norm(ps, axis=1, keepdims=True)
    az = np.arctan2(ps[:, 1], ps[:, 0])
    alt = np.arcsin(d[:, 2])
    # 静止物体相对传感器速度 = -v_ego * x_hat (车体系), 取沿视线的分量
    los_veh = d @ ext.R.T
    vel = -v_ego * los_veh[:, 0]
    return pv, np.c_[ps, vel, az, alt]


def check_rotation():
    q = (0.0, 0.0, math.sin(math.radians(45) / 2), math.cos(math.radians(45) / 2))   # yaw=+45deg
    R = quat_to_rot(*q)
    e = Extrinsic.from_yaw(0, 0, 0, 45)
    assert np.allclose(R, e.R, atol=1e-9), (R, e.R)
    assert abs(e.yaw_deg() - 45) < 1e-9
    # 传感器系下的正前方 (1,0,0) 在 yaw=+45 的雷达上应指向车体左前方 (cos45, sin45)
    v = e.R @ np.array([1.0, 0, 0])
    assert np.allclose(v, [math.cos(math.pi / 4), math.sin(math.pi / 4), 0]), v
    print("OK  四元数 / yaw 约定: yaw=+45 指向左前")


def check_transform_and_doppler():
    exts = {
        "radar": Extrinsic.from_yaw(2.3, 0.0, 1.0, 0.0),
        "radar_fl": Extrinsic.from_yaw(2.0, 0.8, 0.7, 45.0),
        "radar_fr": Extrinsic.from_yaw(2.0, -0.8, 0.7, -45.0),
    }
    v_ego = 8.0
    for name, e in exts.items():
        pv, pts = make_static_world(e, v_ego)
        out = to_vehicle(pts, e)
        assert np.allclose(out[:, :3], pv, atol=1e-6), name + " 坐标转换错误"
        los = los_vehicle(pts, e)
        resid = pts[:, 3] - static_radial_velocity(los, v_ego)
        assert np.abs(resid).max() < 1e-6, name + " 静止点残差不为 0"
        est = estimate_v_ego(los, pts[:, 3])
        assert abs(est - v_ego) < 1e-6, (name, est)

        # 反例: 直接套用前向公式 (用传感器自己的方位角) 在角雷达上会出错
        naive = -v_ego * np.cos(pts[:, 4]) * np.cos(pts[:, 5])
        naive_err = np.abs(pts[:, 3] - naive).max()
        print("OK  %-9s 转换误差 %.1e  静止点残差 %.1e  v_ego 估计 %.3f | 若沿用前向公式, 最大残差 %.2f m/s"
              % (name, np.abs(out[:, :3] - pv).max(), np.abs(resid).max(), est, naive_err))
    # 角雷达上沿用前向公式应该有明显误差 (说明按雷达分别处理是必要的)
    e = exts["radar_fl"]
    _, pts = make_static_world(e, v_ego)
    naive = -v_ego * np.cos(pts[:, 4]) * np.cos(pts[:, 5])
    assert np.abs(pts[:, 3] - naive).max() > 1.0


def check_moving_target():
    e = Extrinsic.from_yaw(2.0, 0.8, 0.7, 45.0)
    v_ego = 8.0
    target_v = np.array([-3.0, 2.0, 0.0])              # 车体系下目标对地速度
    pv = np.array([[20.0, 12.0, 0.5]])
    ps = (pv - e.t) @ e.R
    pts = np.c_[ps, 0.0, 0.0, 0.0]
    los = los_vehicle(pts, e)
    rel = target_v - np.array([v_ego, 0, 0])           # 目标相对传感器的速度
    pts[:, 3] = rel @ los[0]
    resid = pts[0, 3] - static_radial_velocity(los, v_ego)[0]
    assert abs(resid - target_v @ los[0]) < 1e-9
    print("OK  运动目标: 补偿后残差 = 目标对地速度沿视线分量 = %.3f m/s" % resid)


if __name__ == "__main__":
    check_rotation()
    check_transform_and_doppler()
    check_moving_target()
    print("ALL PASSED")
