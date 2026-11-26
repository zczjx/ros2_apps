#!/usr/bin/env python3
"""ROS2 节点: 多雷达 radar tracker (点级融合), 实时显示车体系 BEV 航迹图。

流程: 各雷达点云 --(/tf 外参)--> 车体系 hero --> 按雷达做多普勒动静分离 --> 合并 --> 聚类 --> 关联+KF --> 航迹
输入 : --radars 指定的各雷达话题, 例如 /carla/hero/<name>/point_cloud (frame_id = <name>)
外参 : 订阅 /tf (hero -> <name>), 收到后缓存; 也可用 -p extrinsics_from_tf:=false 改读 stack.json
坐标 : 车体系 hero, x 前, y 左; 画图横轴取 -y (左在画面左)。
"""
import argparse
import json
import os
import threading
import time
from collections import deque

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from tf2_msgs.msg import TFMessage

from multi_radar import (Extrinsic, estimate_v_ego, los_vehicle, static_radial_velocity, to_vehicle)
from tracker import RadarTracker, cluster, preprocess, static_boxes

COLORS = ["tab:red", "tab:purple", "tab:cyan", "tab:brown", "tab:pink", "tab:olive"]


class MultiRadarTrackerNode(Node):
    def __init__(self, radars):
        super().__init__("radar_tracker")
        d = self.declare_parameter
        d("topic_fmt", "/carla/hero/%s/point_cloud")
        d("body_frame", "hero")
        d("extrinsics_from_tf", True)
        d("stack_json", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "carla_ros2_demo", "stack.json"))
        d("decay", 0.3)
        d("cluster_eps", 2.5)
        d("min_pts", 2)
        d("ground_z", 0.4)              # 车体系下的地面阈值 (z 低于此值的点去掉); 对应原来前向雷达 z=1.0 时传感器系的 -0.6
        d("min_range", 2.0)
        d("max_range", 100.0)
        d("move_thr", 1.0)
        d("show_static", True)
        d("static_eps", 3.0)
        d("static_min_pts", 4)
        d("static_decay", 0.5)
        d("ego_topic", "/carla/hero/ground_truth")
        d("sync_tol", 0.02)             # 同一 tick 内各雷达时间戳允许的差 (s)
        d("max_wait", 0.15)             # 最多等多久 (s) 就放弃凑齐, 用已有的雷达先处理
        p = lambda n: self.get_parameter(n).value
        self.p = p
        self.radars = radars
        self.body = p("body_frame")
        self.ext = {}                   # name -> Extrinsic
        if not p("extrinsics_from_tf"):
            self.ext = self.load_stack_json(p("stack_json"), radars)
            self.get_logger().info("外参来自 stack.json: %s" % {k: round(v.yaw_deg(), 1) for k, v in self.ext.items()})

        self.tracker = RadarTracker()
        self.lock = threading.Lock()
        self.pending = {}               # stamp(ms) -> {name: pts}
        self.pending_wall = {}          # stamp -> 首次到达的 wall 时间
        self.last_t = None
        self.t0 = None
        self.raw = deque()
        self.static = deque()
        self.snap = None
        self.stats = deque(maxlen=600)
        self.ego_v = None

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        for r in radars:
            self.create_subscription(PointCloud2, p("topic_fmt") % r, lambda m, r=r: self.on_cloud(r, m), qos)
        self.create_subscription(TFMessage, "/tf", self.on_tf, QoSProfile(
            depth=100, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE))
        if p("ego_topic"):
            self.create_subscription(Odometry, p("ego_topic"), self.on_ego, qos_profile_sensor_data)
        self.get_logger().info("radars=%s, 等待点云和外参..." % radars)

    @staticmethod
    def load_stack_json(path, radars):
        out = {}
        with open(path) as f:
            for s in json.load(f)["sensors"]:
                if s["id"] in radars:
                    sp = s["spawn_point"]
                    out[s["id"]] = Extrinsic.from_yaw(sp["x"], sp["y"], sp["z"], sp["yaw"])
        return out

    def on_tf(self, msg):
        if not self.p("extrinsics_from_tf"):
            return
        for t in msg.transforms:
            if t.header.frame_id == self.body and t.child_frame_id in self.radars and t.child_frame_id not in self.ext:
                tr, q = t.transform.translation, t.transform.rotation
                self.ext[t.child_frame_id] = Extrinsic.from_tf((tr.x, tr.y, tr.z), (q.x, q.y, q.z, q.w))
                self.get_logger().info("外参 %s->%s: t=(%.2f,%.2f,%.2f) yaw=%.1f" % (
                    self.body, t.child_frame_id, tr.x, tr.y, tr.z, self.ext[t.child_frame_id].yaw_deg()))

    def on_ego(self, msg):
        self.ego_v = (time.monotonic(), msg.twist.twist.linear.x)

    @staticmethod
    def parse(msg):
        dt = np.dtype({"names": [f.name for f in msg.fields], "formats": [np.float32] * len(msg.fields),
                       "offsets": [f.offset for f in msg.fields], "itemsize": msg.point_step})
        a = np.frombuffer(bytes(msg.data), dtype=dt, count=msg.width * msg.height)
        return np.stack([a[c] for c in ("x", "y", "z", "velocity", "azimuth", "altitude")], axis=1).astype(float)

    def on_cloud(self, name, msg):
        if name not in self.ext:
            return                       # 外参还没到, 这帧丢掉
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        key = round(stamp / self.p("sync_tol"))
        with self.lock:
            self.pending.setdefault(key, {})[name] = (stamp, self.parse(msg))
            self.pending_wall.setdefault(key, time.monotonic())
            ready = []
            for k in sorted(self.pending):
                full = all(r in self.pending[k] or r not in self.ext for r in self.radars)
                timeout = time.monotonic() - self.pending_wall[k] > self.p("max_wait")
                if full or timeout:
                    ready.append(k)
            batches = [(k, self.pending.pop(k)) for k in ready]
            for k, _ in batches:
                self.pending_wall.pop(k, None)
        for _, frames in batches:
            self.process(frames)

    def process(self, frames):
        t = max(v[0] for v in frames.values())
        if self.t0 is None:
            self.t0 = t
        dt = 0.05 if self.last_t is None else t - self.last_t
        if dt <= 0.0 or dt > 1.0:
            dt = 0.05
        self.last_t = t

        # 1) 每个雷达: 车体系坐标 + 车体系视线向量
        per = {}
        for name, (_, pts) in frames.items():
            e = self.ext[name]
            xyz = to_vehicle(pts, e)                       # (N, 4): x,y,z,vel
            per[name] = (xyz, los_vehicle(pts, e), pts)

        # 2) 自车速度: 优先用 ground_truth (实车上相当于轮速), 否则用前向雷达的多普勒估计
        ev = self.ego_v
        v_ego = ev[1] if ev is not None and time.monotonic() - ev[0] < 0.5 else None
        if v_ego is None:
            ests = [estimate_v_ego(l, x[:, 3]) for x, l, _ in per.values()]
            ests = [e for e in ests if e is not None]
            v_ego = float(np.median(ests)) if ests else 0.0

        # 3) 每个雷达分别做动静分离, 再合并
        mov, sta, allp = [], [], []
        thr = self.p("move_thr")
        for name, (xyz, los, _) in per.items():
            resid = xyz[:, 3] - static_radial_velocity(los, v_ego)
            m = np.abs(resid) > thr
            rr = np.c_[xyz, resid]                          # x,y,z,vel,残差
            mov.append(rr[m])
            sta.append(rr[~m])
            allp.append(np.c_[xyz[:, :3], np.full(len(xyz), self.radars.index(name))])
        mov = np.concatenate(mov) if mov else np.zeros((0, 5))
        sta = np.concatenate(sta) if sta else np.zeros((0, 5))
        allp = np.concatenate(allp) if allp else np.zeros((0, 4))

        kw = dict(ground_z=self.p("ground_z"), min_range=self.p("min_range"), max_range=self.p("max_range"))
        good = preprocess(mov, **kw)
        dets = cluster(good, eps=self.p("cluster_eps"), min_pts=self.p("min_pts"))
        tracks = self.tracker.step(dets, dt)

        boxes = []
        if self.p("show_static"):
            self.static.append((t, preprocess(sta, **kw), v_ego))
            while self.static and self.static[0][0] < t - self.p("static_decay"):
                self.static.popleft()
            acc = []
            for ti, pi, vi in self.static:
                q = pi.copy()
                q[:, 0] -= vi * (t - ti)                    # 自车前进: 旧点往后平移 (只考虑直行)
                acc.append(q)
            if acc:
                boxes = static_boxes(np.concatenate(acc), eps=self.p("static_eps"), min_pts=self.p("static_min_pts"))

        with self.lock:
            self.raw.append((t, allp))
            while self.raw and self.raw[0][0] < t - self.p("decay"):
                self.raw.popleft()
            conf = [tr for tr in tracks if tr.confirmed]
            self.snap = {
                "t": t - self.t0, "v_ego": v_ego, "raw": np.concatenate([r[1] for r in self.raw]),
                "kept": good, "static": boxes,
                "per_radar": {n: len(f[1]) for n, f in frames.items()},
                "tracks": [(tr.id, tr.x.copy(), tr.range_rate, list(tr.history), tr.misses) for tr in conf],
            }
            self.stats.append((t - self.t0, len(allp), len(conf)))

    def snapshot(self):
        with self.lock:
            return self.snap, np.array(self.stats) if self.stats else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radars", default="radar,radar_fl,radar_fr", help="逗号分隔的雷达 id (与 stack.json 一致)")
    ap.add_argument("--rate", type=float, default=10.0, help="图像刷新频率 (Hz)")
    ap.add_argument("--range", type=float, default=100.0, help="显示的最大纵向距离 (m)")
    ap.add_argument("--no-gui", action="store_true", help="不开窗口, 只打印 (用于调试)")
    args, ros_args = ap.parse_known_args()
    radars = [r for r in args.radars.split(",") if r]

    rclpy.init(args=ros_args)
    node = MultiRadarTrackerNode(radars)
    if args.no_gui:
        threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
        try:
            while True:
                time.sleep(2.0)
                s, _ = node.snapshot()
                if s:
                    print("t=%.1f v_ego=%.1f raw=%d moving=%d static_boxes=%d tracks=%d per_radar=%s" % (
                        s["t"], s["v_ego"], len(s["raw"]), len(s["kept"]), len(s["static"]), len(s["tracks"]), s["per_radar"]))
        except KeyboardInterrupt:
            pass
        return
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1])
    ax, ax_n, ax_c = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    half = args.range * 0.6
    ax.set_xlim(-half, half); ax.set_ylim(-15, args.range); ax.set_aspect("equal")
    ax.set_xlabel("lateral (m, left = left)"); ax.set_ylabel("forward x (m)  [hero frame]")
    ax.grid(alpha=0.3)
    sc_raw = [ax.scatter([], [], s=6, c=COLORS[i % len(COLORS)], alpha=0.35, label="raw: " + r) for i, r in enumerate(radars)]
    sc_kept = ax.scatter([], [], s=12, c="tab:orange", label="moving points (all radars)")
    ax.plot([0], [0], "bs", ms=8, label="hero")
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, fc="tab:blue", alpha=0.25, ec="tab:blue", ls="--", label="static obstacle"))
    ax.plot([], [], c="tab:green", lw=2, label="moving track")
    ax.legend(loc="upper right", fontsize=7)
    l_n, = ax_n.plot([], []); ax_n.set_title("raw points per frame (all radars)"); ax_n.set_xlabel("t (s)")
    l_c, = ax_c.plot([], [], "g"); ax_c.set_title("confirmed tracks"); ax_c.set_xlabel("t (s)")
    dyn, fov_drawn = [], []
    fig.tight_layout()

    def draw_fov():
        """用外参画出每个雷达的位置和水平视场扇形 (视场角和量程来自 stack.json)。"""
        try:
            with open(node.p("stack_json")) as f:
                cfg = {s["id"]: s for s in json.load(f)["sensors"]}
        except Exception:
            cfg = {}
        for i, r in enumerate(radars):
            e = node.ext.get(r)
            if e is None:
                return False
            a = cfg.get(r, {}).get("attributes", {})
            hf, rg = float(a.get("horizontal_fov", 30)), float(a.get("range", 60))
            th = np.radians(np.linspace(-hf / 2, hf / 2, 20)) + np.radians(e.yaw_deg())
            xs = np.r_[e.t[0], e.t[0] + rg * np.cos(th), e.t[0]]
            ys = np.r_[e.t[1], e.t[1] + rg * np.sin(th), e.t[1]]
            fov_drawn.append(ax.plot(-ys, xs, c=COLORS[i % len(COLORS)], lw=0.8, ls=":")[0])
            ax.plot([-e.t[1]], [e.t[0]], "^", c=COLORS[i % len(COLORS)], ms=6)
        return True

    state = {"fov": False}

    def update(_):
        if not state["fov"]:
            state["fov"] = draw_fov()
        snap, st = node.snapshot()
        if snap is None:
            return
        for a in dyn:
            a.remove()
        dyn.clear()
        raw, kept = snap["raw"], snap["kept"]
        for i, sc in enumerate(sc_raw):
            m = raw[:, 3] == i
            sc.set_offsets(np.c_[-raw[m, 1], raw[m, 0]] if m.any() else np.empty((0, 2)))
        sc_kept.set_offsets(np.c_[-kept[:, 1], kept[:, 0]] if len(kept) else np.empty((0, 2)))
        for x0, x1, y0, y1, n in snap["static"]:
            w, h = max(y1 - y0, 0.8), max(x1 - x0, 0.8)
            dyn.append(ax.add_patch(plt.Rectangle((-(y1 + y0) / 2 - w / 2, (x0 + x1) / 2 - h / 2), w, h,
                                                  fc="tab:blue", alpha=0.25, ec="tab:blue", lw=1.2, ls="--")))
        for tid, x, rr, hist, miss in snap["tracks"]:
            col = "tab:green" if miss == 0 else "tab:olive"
            px, py = -x[1], x[0]
            if hist:
                h = np.array(hist)
                dyn.extend(ax.plot(-h[:, 1], h[:, 0], c=col, lw=1))
            dyn.append(ax.add_patch(plt.Rectangle((px - 0.9, py - 2.2), 1.8, 4.4, fill=False, ec=col, lw=2)))
            dyn.append(ax.annotate("", xy=(-(x[1] + x[3]), x[0] + x[2]), xytext=(px, py),
                                   arrowprops=dict(arrowstyle="-|>", color="red", lw=1.8)))
            dyn.append(ax.text(px + 1.2, py + 2.5, "ID %d  (%.0f,%.0f)\nvx=%+.1f vy=%+.1f" % (tid, x[0], x[1], x[2], x[3]),
                               color=col, fontsize=8))
        ax.set_title("multi-radar tracks  t=%.1fs v_ego=%.1f  moving=%d static=%d  pts %s" % (
            snap["t"], snap["v_ego"], len(snap["tracks"]), len(snap["static"]), snap["per_radar"]), fontsize=9)
        if st is not None and len(st) > 1:
            l_n.set_data(st[:, 0], st[:, 1]); ax_n.relim(); ax_n.autoscale_view()
            l_c.set_data(st[:, 0], st[:, 2]); ax_c.relim(); ax_c.autoscale_view()

    anim = FuncAnimation(fig, update, interval=int(1000 / args.rate), cache_frame_data=False)
    try:
        plt.show()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
