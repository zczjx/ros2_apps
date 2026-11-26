# Radar tracker (多雷达)

订阅 CARLA 原生 ROS2 的多个 radar 点云,用 `/tf` 外参统一到车体系 `hero`,做 tracking,并实时显示 BEV 航迹图。
默认三个雷达:`radar`(前)、`radar_fl`(左前 +45°)、`radar_fr`(右前 -45°)。

## 运行(先 `source /opt/ros/jazzy/setup.bash`)

```bash
# 1. CARLA 服务器(必须带 --ros2)
./CarlaUE4.sh -RenderOffScreen --ros2

# 2. 起车并发布传感器(stack.json 里已包含 3 个 radar)
cd examples/ros2_apps/carla_ros2_demo
python3 ros2_native.py --file stack.json --spawn-point 10

# 3. tracker + 实时图
cd examples/ros2_apps/radar_tracker
python3 radar_tracker_node.py                                  # 默认 radar,radar_fl,radar_fr
python3 radar_tracker_node.py --radars radar,radar_fl,radar_fr,radar_rl   # 加更多雷达只需改这里
python3 radar_tracker_node.py --no-gui                         # 只打印, 不开窗口
python3 radar_tracker_node.py --ros-args -p cluster_eps:=3.0 -p extrinsics_from_tf:=false  # 外参改读 stack.json
```

话题 `/carla/hero/<id>/point_cloud`(frame `<id>`),外参取 `/tf` 中的 `hero -> <id>`。**新增雷达不用改代码**:
在 `stack.json` 加一个 `sensor.other.radar`,并把它的 id 写进 `--radars` 即可。

不依赖 CARLA 的测试:
```bash
python3 test_multi_radar.py                 # 外参 / 多普勒公式单元自检
python3 radar_tracker_node.py --no-gui &    # 然后另开终端
python3 sim_radars.py                       # 合成 3 雷达 + /tf + ground_truth, 跑 14 s
```

## 多雷达流程

1. `on_tf`: 缓存 `hero -> <radar>` 外参(静态, 收到一次即可);外参没到的雷达点云先丢弃
2. 时间对齐: 按时间戳(容差 `sync_tol`)把各雷达同一 tick 的点云攒成一批, 凑齐或超过 `max_wait` 就处理
3. `multi_radar.to_vehicle`: 点云变换到车体系 `p_hero = R·p_sensor + t`
4. **每个雷达分别做多普勒动静分离**: 径向速度是沿"传感器->点"视线方向的, 静止点理论值是 `-v_ego * los_x`,
   `los` 必须表示在车体系下(`los_vehicle`)。直接套用前向公式在 ±45° 雷达上会有 ~6 m/s 的误差(`test_multi_radar.py` 已验证)
5. 合并所有雷达的运动点 -> `preprocess` -> `cluster` -> 一套 tracker(同一个目标被多个雷达看到会自然聚成一个检测)
6. 静止点同样合并后做 `static_boxes`

自车速度优先取 `/carla/hero/ground_truth`(实车上相当于轮速), 否则用各雷达多普勒估计的中位数。

## tracker 算法(`tracker.py`, 不依赖 ROS)

1. `preprocess`: 去掉车体系 z 低于 `ground_z`(默认 0.4 m, 相当于传感器离地约 1 m 时的 -0.6 m)的点和过近/过远的点
2. `cluster`: xy 距离 `cluster_eps` 内的点连通成一个检测
3. 数据关联: 匈牙利算法 + 马氏距离门限
4. 滤波: 匀速模型(状态 `[x, y, vx, vy]`)的卡尔曼滤波
5. 航迹管理: 命中 3 次确认, 确认后连续丢失 5 帧删除

## 图的含义

- 彩色小点: 各雷达原始点(颜色区分雷达), 橙点: 去地面后的运动点; 彩色三角 + 点线扇形: 各雷达位置和视场
- 绿框: 已确认运动航迹(橄榄色表示本帧没有关联到检测, 在外推); 红箭头: 速度; 蓝色虚线框: 静止障碍物
- 右侧: 每帧原始点数(三个雷达合计)、已确认航迹数

## 注意

- 速度由位置差分估计, 单点云没有横向速度的直接观测, 所以 `vy` 收敛较慢。
- 当前是**点级融合**: 对齐后合并点云再跟踪。简单, 视场重叠区会得到更多点; 缺点是不同雷达的噪声/特性被当作一样。
  若以后雷达差异大(如 4D 成像雷达 + 角雷达), 可改为各雷达各自出检测、统一用同一个 tracker 做关联(检测级/航迹级融合)。
- 横摆角速度和传感器杠杆臂产生的速度被忽略(直行假设), 急转弯时动静分离会变差。
- 同时只能有一个 `ros2_native.py` 在运行。
