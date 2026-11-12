"""Habitat side of the planner: a line-oriented JSON bridge (runs in a habitat-sim Python env).

Adapted from the teammate's planning/mp3d_more_bridge.py, with:
  * the camera matched to NavDP (480x270, HFOV ~68 deg, 0.727 m high, pitched ~11 deg down; overridable),
  * any scene (paths given on the command line, no hard-coded scene list),
  * waypoint execution (dx, dy, dtheta) as turn / straight / turn (nav/sim/sim_geometry.waypoint_plan), with
    the realized motion and collisions reported,
  * pose setting, start/goal sampling by geodesic distance, and geodesic queries for evaluation.

Protocol: one JSON command per stdin line; each reply is one stdout line "LEWM_BRIDGE:{json}".
Ops: observe | set_pose | sample_pair | geodesic | save | restore | step_waypoint | close.
Positions are Habitat world coordinates [X, Y, Z] (Y up); headings h follow sim_geometry (forward = (-sin h, 0, -cos h)).

Usage (normally spawned by nav/sim/client.py):
    <habitat-python> nav/sim/habitat_bridge.py --glb <scene.glb> [--navmesh <scene.navmesh>] [--pitch-deg -10.9]
"""

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import habitat_sim
import magnum as mn
import numpy as np
from habitat_sim.utils.common import quat_from_angle_axis, quat_rotate_vector
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_geometry import NAVDP_CAMERA, forward_to_heading, relative_motion, waypoint_plan, wrap  # noqa: E402

PREFIX = "LEWM_BRIDGE:"


def emit(value):
    print(PREFIX + json.dumps(value, allow_nan=False), flush=True)


def heading_of(state):
    return forward_to_heading(np.asarray(quat_rotate_vector(state.rotation, np.array([0.0, 0.0, -1.0]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--navmesh", default=None, help="default: <glb stem>.navmesh next to the glb; recomputed if missing")
    ap.add_argument("--width", type=int, default=NAVDP_CAMERA["width"])
    ap.add_argument("--height", type=int, default=NAVDP_CAMERA["height"])
    ap.add_argument("--hfov-deg", type=float, default=NAVDP_CAMERA["hfov_deg"])
    ap.add_argument("--cam-height-m", type=float, default=NAVDP_CAMERA["height_m"])
    ap.add_argument("--pitch-deg", type=float, default=NAVDP_CAMERA["pitch_deg"])
    ap.add_argument("--light", choices=["none", "default"], default="none",
                    help="scene lighting: 'none' (habitat default for scenes) or habitat's default light setup")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = args.glb
    backend.enable_physics = False
    if args.light == "default":
        backend.scene_light_setup = habitat_sim.gfx.DEFAULT_LIGHTING_KEY
        backend.override_scene_light_defaults = True
    sensor = habitat_sim.CameraSensorSpec()
    sensor.uuid = "rgb"
    sensor.sensor_type = habitat_sim.SensorType.COLOR
    sensor.resolution = [args.height, args.width]
    sensor.position = mn.Vector3(0.0, args.cam_height_m, 0.0)
    sensor.orientation = mn.Vector3(np.radians(args.pitch_deg), 0.0, 0.0)
    sensor.hfov = mn.Deg(args.hfov_deg)
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [sensor]
    agent_cfg.action_space = {
        "forward": habitat_sim.agent.ActionSpec("move_forward", habitat_sim.agent.ActuationSpec(amount=0.25)),
    }

    with habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent_cfg])) as sim:
        navmesh = Path(args.navmesh) if args.navmesh else Path(args.glb).with_suffix(".navmesh")
        if navmesh.exists():
            if not sim.pathfinder.load_nav_mesh(str(navmesh)):
                raise RuntimeError(f"could not load navmesh {navmesh}")
            nav_src = str(navmesh)
        else:
            settings = habitat_sim.NavMeshSettings()
            settings.set_defaults()
            if not sim.recompute_navmesh(sim.pathfinder, settings):
                raise RuntimeError("navmesh recompute failed")
            nav_src = "recomputed"
        sim.pathfinder.seed(args.seed)
        agent = sim.get_agent(0)
        snapshots = {}

        def set_state(pos, h):
            s = habitat_sim.agent.AgentState()
            s.position = np.asarray(pos, dtype=np.float32)
            s.rotation = quat_from_angle_axis(float(h), np.array([0.0, 1.0, 0.0]))
            agent.set_state(s, reset_sensors=True)

        def pose():
            s = agent.get_state()
            return np.asarray(s.position, dtype=float), heading_of(s)

        def geodesic(a, b):
            path = habitat_sim.ShortestPath()
            path.requested_start, path.requested_end = np.asarray(a, np.float32), np.asarray(b, np.float32)
            ok = sim.pathfinder.find_path(path)
            return (float(path.geodesic_distance) if ok and np.isfinite(path.geodesic_distance) else None,
                    [np.asarray(p).tolist() for p in path.points] if ok else [])

        def observation(with_image=True):
            p, h = pose()
            out = {"position": p.tolist(), "heading": h}
            if with_image:
                rgb = sim.get_sensor_observations()["rgb"][..., :3]
                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf, format="PNG")
                out["rgb_png_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
            return out

        emit({"ready": True, "glb": args.glb, "navmesh": nav_src,
              "camera": {k: getattr(args, k) for k in ("width", "height", "hfov_deg", "cam_height_m", "pitch_deg", "light")},
              "navigable_area_m2": float(sim.pathfinder.navigable_area)})
        for line in sys.stdin:
            try:
                cmd = json.loads(line)
                op = cmd["op"]
                img = cmd.get("image", True)
                if op == "observe":
                    result = observation(img)
                elif op == "set_pose":  # {position: [X, Y, Z] or ground [X, Z]}, heading, snap
                    p = np.asarray(cmd["position"], float)
                    if len(p) == 2:  # ground-plane input: use the navmesh height
                        p = np.array([p[0], 0.0, p[1]])
                        cmd["snap"] = True
                    req = p.copy()
                    snapped = np.asarray(sim.pathfinder.snap_point(p.astype(np.float32)), float)
                    found = bool(np.isfinite(snapped).all())
                    if cmd.get("snap", True):
                        if not found:
                            raise ValueError("no navigable point near the requested position")
                        p = snapped
                    set_state(p, cmd["heading"])
                    result = observation(img)
                    # ground distance from the requested point to the navmesh (None: no navigable point nearby)
                    result["snap_dist_ground_m"] = float(np.hypot(*(snapped - req)[[0, 2]])) if found else None
                elif op == "sample_pair":  # start and goal on the same island with geodesic in [lo, hi]
                    lo, hi = float(cmd.get("min_geo", 1.5)), float(cmd.get("max_geo", 4.0))
                    for _ in range(int(cmd.get("tries", 500))):
                        a, b = sim.pathfinder.get_random_navigable_point(), sim.pathfinder.get_random_navigable_point()
                        if abs(a[1] - b[1]) > 0.3:  # same floor
                            continue
                        d, pts = geodesic(a, b)
                        if d is not None and lo <= d <= hi:
                            result = {"start": np.asarray(a).tolist(), "goal": np.asarray(b).tolist(),
                                      "geodesic_m": d, "path": pts}
                            break
                    else:
                        raise ValueError("could not sample a start/goal pair")
                elif op == "geodesic":  # from the agent (or `from`) to `to`
                    a = np.asarray(cmd.get("from", pose()[0]), float)
                    d, pts = geodesic(a, cmd["to"])
                    result = {"geodesic_m": d, "path": pts if cmd.get("path") else None}
                elif op == "save":
                    snapshots[cmd["name"]] = agent.get_state()
                    result = {"saved": cmd["name"]}
                elif op == "restore":
                    agent.set_state(snapshots[cmd["name"]], reset_sensors=True)
                    result = observation(img)
                elif op == "step_waypoint":  # local [dx, dy, dtheta] -> turn, straight, turn
                    dx, dy, dth = (float(v) for v in cmd["waypoint"])
                    if not (0.0 <= np.hypot(dx, dy) <= 0.6 and abs(dth) <= 1.6):
                        raise ValueError("waypoint outside the allowed range")
                    p0, h0 = pose()
                    turn1, dist, turn2 = waypoint_plan(dx, dy, dth)
                    set_state(p0, h0 + turn1)
                    collided = False
                    if dist > 1e-6:
                        agent.agent_config.action_space["forward"].actuation.amount = dist
                        obs = sim.step("forward")
                        collided = bool(obs.get("collided", False))
                    p1, h1 = pose()
                    set_state(p1, wrap(h1 + turn2))
                    p2, h2 = pose()
                    result = observation(img)
                    result["realized"] = relative_motion(p0, h0, p2, h2).tolist()
                    result["commanded"] = [dx, dy, dth]
                    result["collided"] = collided
                elif op == "topdown":  # navigable mask at a floor height, for trajectory plots
                    mpp = float(cmd.get("mpp", 0.05))
                    height = float(cmd.get("height", pose()[0][1]))
                    mask = np.asarray(sim.pathfinder.get_topdown_view(mpp, height), dtype=np.uint8) * 255
                    lower, _ = sim.pathfinder.get_bounds()
                    buf = io.BytesIO()
                    Image.fromarray(mask).save(buf, format="PNG")
                    result = {"mask_png_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
                              "origin_xz": [float(lower[0]), float(lower[2])], "mpp": mpp}
                elif op == "close":
                    emit({"ok": True, "closed": True})
                    break
                else:
                    raise ValueError(f"unknown op {op!r}")
                emit({"ok": True, **result})
            except (KeyError, TypeError, ValueError) as exc:
                emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
