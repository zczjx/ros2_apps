#!/usr/bin/env python3
"""在 hero 附近生成 NPC 车流 (autopilot), 用来验证 radar tracker。Ctrl+C 退出时会销毁这些车。

与 ros2_native.py 同时运行即可 (CARLA 已处于同步模式, 由 ros2_native.py 负责 tick, 本脚本不 tick)。
"""
import argparse
import random
import time

import carla


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("-n", "--number", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()
    tm = client.get_trafficmanager(args.tm_port)

    heroes = [v for v in world.get_actors().filter("vehicle.*") if v.attributes.get("role_name") == "hero"]
    center = heroes[0].get_location() if heroes else carla.Location()
    pts = sorted(world.get_map().get_spawn_points(), key=lambda t: t.location.distance(center))
    pts = [p for p in pts if p.location.distance(center) > 8.0][:args.number]

    bps = [b for b in world.get_blueprint_library().filter("vehicle.*")
           if int(b.get_attribute("number_of_wheels")) == 4]
    batch = []
    for sp in pts:
        bp = random.choice(bps)
        bp.set_attribute("role_name", "npc")
        batch.append(carla.command.SpawnActor(bp, sp).then(
            carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))
    ids = [r.actor_id for r in client.apply_batch_sync(batch, False) if not r.error]
    print("spawned %d / %d NPC vehicles, Ctrl+C to remove" % (len(ids), len(pts)))
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        client.apply_batch([carla.command.DestroyActor(i) for i in ids])
        print("removed NPC vehicles")


if __name__ == "__main__":
    main()
