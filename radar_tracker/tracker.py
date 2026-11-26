"""Radar 点云 -> 目标航迹 的最小 tracker (不依赖 ROS, 可单独测试)。

流程: 预处理(去地面) -> 聚类 -> GNN 数据关联(匈牙利 + 马氏门限) -> CV 卡尔曼滤波 -> M/N 航迹管理。
所有量都在 radar 传感器坐标系下: x 前, y 左, z 上 (ROS 右手系)。
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def preprocess(pts, ground_z=-0.6, min_range=2.0, max_range=100.0):
    """pts: (N, >=3) 至少含 x,y,z。去掉地面附近的点和过近/过远的点。"""
    if len(pts) == 0:
        return pts
    r = np.hypot(pts[:, 0], pts[:, 1])
    keep = (pts[:, 2] > ground_z) & (r > min_range) & (r < max_range)
    return pts[keep]


def ego_compensate(pts, thr=1.0):
    """用多普勒做自车补偿。pts 列: x, y, z, velocity, azimuth, altitude。

    CARLA radar 的 velocity 对静止物体为 -v_ego*cos(az)*cos(alt) (负号 = 靠近)。
    返回 (v_ego 估计, 运动点掩码)。v_ego 取各点估计值的中位数 (绝大多数点是静止的, 所以稳健)。
    """
    if len(pts) < 10:
        return 0.0, np.ones(len(pts), bool)
    c = np.cos(pts[:, 4]) * np.cos(pts[:, 5])
    ok = c > 0.5
    v_ego = float(np.median(-pts[ok, 3] / c[ok])) if ok.any() else 0.0
    resid = pts[:, 3] + v_ego * c
    return v_ego, np.abs(resid) > thr


def cluster(pts, eps=2.5, min_pts=2):
    """按 xy 距离做连通域聚类, 返回 [(质心xy, 平均径向速度, 点数), ...]。pts 需含 velocity 列(第 4 列)。"""
    n = len(pts)
    if n == 0:
        return []
    tree = cKDTree(pts[:, :2])
    pairs = tree.query_pairs(eps, output_type="ndarray")
    if len(pairs):
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    else:
        g = coo_matrix((n, n))
    _, labels = connected_components(g, directed=False)
    out = []
    for lb in np.unique(labels):
        m = labels == lb
        if m.sum() < min_pts:
            continue
        p = pts[m]
        out.append((p[:, :2].mean(axis=0), float(p[:, 3].mean()), int(m.sum())))
    return out


def static_boxes(pts, eps=3.0, min_pts=4):
    """对静止点做同样的连通域聚类, 返回 [(xmin, xmax, ymin, ymax, 点数), ...]。

    不做跟踪, 框是点的实际外接矩形 (墙/护栏会是长条, 孤立的杆子是小框)。
    """
    n = len(pts)
    if n < min_pts:
        return []
    tree = cKDTree(pts[:, :2])
    pairs = tree.query_pairs(eps, output_type="ndarray")
    if len(pairs) == 0:
        return []
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    out = []
    for lb in np.unique(labels):
        p = pts[labels == lb]
        if len(p) < min_pts:
            continue
        out.append((p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max(), len(p)))
    return out


@dataclass
class Track:
    id: int
    x: np.ndarray          # [px, py, vx, vy]
    P: np.ndarray
    hits: int = 1
    misses: int = 0
    age: int = 1
    confirmed: bool = False
    range_rate: float = 0.0
    n_pts: int = 0
    history: list = field(default_factory=list)


class RadarTracker:
    def __init__(self, meas_std=1.0, accel_std=3.0, gate=9.21, confirm_hits=3,
                 delete_misses=5, v_init_var=25.0):
        self.meas_std, self.accel_std, self.gate = meas_std, accel_std, gate
        self.confirm_hits, self.delete_misses, self.v_init_var = confirm_hits, delete_misses, v_init_var
        self.tracks = []
        self._next_id = 1
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        self.R = np.eye(2) * meas_std ** 2

    def _predict(self, t, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.accel_std ** 2
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        t.x = F @ t.x
        t.P = F @ t.P @ F.T + G @ G.T * q

    def _update(self, t, z):
        S = self.H @ t.P @ self.H.T + self.R
        K = t.P @ self.H.T @ np.linalg.inv(S)
        t.x = t.x + K @ (z - self.H @ t.x)
        t.P = (np.eye(4) - K @ self.H) @ t.P

    def step(self, dets, dt):
        """dets: cluster() 的输出; dt: 距上一帧的时间(s)。返回当前航迹列表。"""
        for t in self.tracks:
            self._predict(t, dt)
        nt, nd = len(self.tracks), len(dets)
        matched_t, matched_d = set(), set()
        if nt and nd:
            cost = np.full((nt, nd), 1e6)
            for i, t in enumerate(self.tracks):
                S = self.H @ t.P @ self.H.T + self.R
                Si = np.linalg.inv(S)
                for j, d in enumerate(dets):
                    r = d[0] - self.H @ t.x
                    m2 = float(r @ Si @ r)
                    if m2 < self.gate:
                        cost[i, j] = m2
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e5:
                    t, d = self.tracks[i], dets[j]
                    self._update(t, d[0])
                    t.hits += 1
                    t.misses = 0
                    t.range_rate, t.n_pts = d[1], d[2]
                    matched_t.add(i)
                    matched_d.add(j)
        for i, t in enumerate(self.tracks):
            t.age += 1
            if i not in matched_t:
                t.misses += 1
            if t.hits >= self.confirm_hits:
                t.confirmed = True
            t.history.append(t.x[:2].copy())
            del t.history[:-40]
        for j, d in enumerate(dets):
            if j in matched_d:
                continue
            x0 = np.array([d[0][0], d[0][1], 0.0, 0.0])
            P0 = np.diag([self.meas_std ** 2, self.meas_std ** 2, self.v_init_var, self.v_init_var])
            self.tracks.append(Track(self._next_id, x0, P0, range_rate=d[1], n_pts=d[2]))
            self._next_id += 1
        self.tracks = [t for t in self.tracks
                       if t.misses <= (self.delete_misses if t.confirmed else 1)]
        return self.tracks
