"""Step 5: closed-loop goal-image navigation with LeWM + CEM model-predictive control in Habitat.

Per episode (one scene, start/goal on the navmesh, geodesic distance in a bin, e.g. 1-2 / 2-4 / 4-8 m):
  * goal image rendered at the goal, facing along the last segment of the shortest path
  * start heading = first path segment + uniform(+-heading_noise); two straight warm-up steps give the H = 3 history
  * every policy starts from the same saved state and runs until the step budget, or until it has both reached the
    goal (geodesic < --success-m) and -- for model policies -- triggered its own stop rule
Policies:
  * LeWM-CEM (one per run): each step, CEM over K-step action sequences in the training action range
    (arc length s, turn dtheta per step; the arc model fits the training actions to 3 mm), cost = latent distance of
    the K-th predicted latent to the goal latent; the first action is executed (receding horizon), the CEM mean is
    shifted as a warm start. History = the last H observed latents + the realized (not commanded) actions.
    Self-stop: stop when the latent distance of the *current* observation to the goal <= tau (calibrated per run on a
    train scene with --calibrate, never on val).
  * random (training action distribution), straight, euclid_greedy (privileged: knows positions, 3-step lookahead
    over arc primitives with commanded poses), geo_greedy (oracle: 1-step lookahead executed in the simulator,
    minimises the geodesic).
Metrics (per policy): success (reached within --success-m at any time = oracle stop) and SPL; for model policies also
self-stop success / SPL (at the first step the stop rule fires) and false-stop rate; final / min geodesic; collisions.

Usage (GPU node, LeWM venv):
    python nav/sim/mpc.py --runs <run> ... --glb <scene.glb> --bins 1 2 2 4 4 8 --episodes-per-bin 20 \
        --tau <tau.json> --out <file.json>
    python nav/sim/mpc.py --runs ... --glb <train_scene.glb> --calibrate --out <tau.json>   (tau calibration)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent), str(HERE)]

from lewm_sim import DEFAULT_HABITAT_PYTHON, ColorMap, HabitatClient, LeWM, decode_rgb  # noqa: E402
from sim_geometry import arc_waypoint, forward_to_heading, heading_to_forward  # noqa: E402
from video import topdown_from_bridge, write_episode_gif  # noqa: E402

STEP_M = 0.294
S_RANGE = (0.183, 0.383)  # 0.5 / 99.5 % train quantiles of the fs8 step length
DTH_RANGE = (-0.459, 0.456)  # same for dtheta
S_STD, DTH_STD = 0.042, 0.163  # train std
PRIMS = np.array([0.0, 0.15, -0.15, 0.35, -0.35])


def arc_t(x):
    """(..., 2) [s, dtheta] -> (..., 3) [dx, dy, dtheta]."""
    s, d = x[..., 0], x[..., 1]
    return torch.stack([s * torch.cos(d / 2), s * torch.sin(d / 2), d], -1)


def path_heading(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    return forward_to_heading(np.array([d[0], 0.0, d[2]]))


def sample_episode(sim, rng, lo, hi, heading_noise_deg, color):
    pair = sim("sample_pair", min_geo=lo + 2 * STEP_M, max_geo=hi + 2 * STEP_M, tries=3000)
    pts = pair["path"]
    if len(pts) < 2:
        return None
    g = sim("set_pose", position=pair["goal"], heading=path_heading(pts[-2], pts[-1]), snap=True)
    goal_img, goal_pos = decode_rgb(g, color), g["position"]
    h0 = path_heading(pts[0], pts[1]) + np.radians(rng.uniform(-heading_noise_deg, heading_noise_deg))
    frames, acts = [decode_rgb(sim("set_pose", position=pair["start"], heading=float(h0), snap=True), color)], []
    for _ in range(2):
        r = sim("step_waypoint", waypoint=arc_waypoint(STEP_M, 0.0).tolist())
        if r["collided"] or r["realized"][0] < 0.8 * STEP_M:
            return None
        frames.append(decode_rgb(r, color))
        acts.append(r["realized"])
    d0 = sim("geodesic", to=goal_pos)["geodesic_m"]
    if d0 is None or not (lo <= d0 <= hi):
        return None
    sim("save", name="start")
    o = sim("observe", image=False)
    return {"frames": frames, "acts": np.array(acts), "goal_img": goal_img, "goal_pos": goal_pos, "geo_start": d0,
            "start_pos": o["position"], "start_heading": o["heading"]}


class CEMPolicy:
    def __init__(self, m, goal_img, args, gen):
        self.m, self.args, self.gen = m, args, gen
        self.goal = m.encode([goal_img])[0]
        self.mu = None
        self.lo = torch.tensor([S_RANGE[0], DTH_RANGE[0]], device="cuda")
        self.hi = torch.tensor([S_RANGE[1], DTH_RANGE[1]], device="cuda")

    def stop_dist(self, z_now):
        return float(self.m.distance(z_now, self.goal, self.args.metric))

    @torch.no_grad()
    def plan(self, hist_z, hist_acts):
        a, K = self.args, self.args.horizon
        init = torch.tensor([STEP_M, 0.0], device="cuda").expand(K, 2)
        mu = init.clone() if self.mu is None else torch.cat([self.mu[1:], init[:1]], 0)
        sd = torch.tensor([S_STD, a.cem_init_dth_std], device="cuda").expand(K, 2).clone()
        best_x, best_c = None, np.inf
        for _ in range(a.cem_iters):
            x = mu + sd * torch.randn(a.cem_samples, K, 2, device="cuda", generator=self.gen)
            x[0] = mu  # keep the current mean as a candidate
            x = torch.maximum(torch.minimum(x, self.hi), self.lo)
            pred = self.m.rollout(hist_z, hist_acts, arc_t(x).float().cpu())
            cost = self.m.distance(pred[:, -1], self.goal, a.metric)
            order = torch.argsort(cost)
            if float(cost[order[0]]) < best_c:
                best_c, best_x = float(cost[order[0]]), x[order[0]].clone()
            elite = x[order[: a.cem_elites]]
            mu, sd = elite.mean(0), elite.std(0).clamp_min(1e-3)
        self.mu = mu
        return arc_t(best_x[0]).cpu().numpy(), best_c


def euclid_greedy(pos, heading, goal_pos, horizon=3):
    """Privileged: best primitive sequence by commanded-pose Euclidean distance to the goal; first step."""
    best, best_d = None, np.inf
    for seq in np.array(np.meshgrid(*[PRIMS] * horizon)).T.reshape(-1, horizon):
        p, h = np.array(pos, float), heading
        for d in seq:
            dx, dy, dth = arc_waypoint(STEP_M, d)
            p = p + dx * heading_to_forward(h) + dy * heading_to_forward(h + np.pi / 2)
            h = h + dth
        dist = np.hypot(p[0] - goal_pos[0], p[2] - goal_pos[2])
        if dist < best_d:
            best, best_d = seq[0], dist
    return arc_waypoint(STEP_M, best)


def geo_greedy(sim, goal_pos):
    """Oracle: execute every primitive from the current state, keep the one with the lowest geodesic."""
    sim("save", name="cur")
    best, best_d = PRIMS[0], np.inf
    for d in PRIMS:
        sim("restore", name="cur", image=False)
        r = sim("step_waypoint", waypoint=arc_waypoint(STEP_M, d).tolist(), image=False)
        g = sim("geodesic", to=goal_pos)["geodesic_m"]
        g = np.inf if g is None else g
        if r["collided"]:
            g += 0.05  # prefer non-colliding moves on ties
        if g < best_d:
            best, best_d = d, g
    sim("restore", name="cur", image=False)
    return arc_waypoint(STEP_M, best)


def run_policy(sim, ep, name, args, rng, color, model=None, tau=None, gen=None, record=False):
    """One closed-loop rollout from the saved start. Returns the per-step trace and the episode metrics."""
    r0 = sim("restore", name="start", image=record)
    frames = [decode_rgb(r0, color)] if record else None
    budget = int(np.ceil(args.budget_factor * ep["geo_start"] / STEP_M)) + args.budget_extra
    pos, heading = np.array(ep["start_pos"]), ep["start_heading"]
    hist_acts = list(ep["acts"])
    cem = None
    if model is not None:
        cem = CEMPolicy(model, ep["goal_img"], args, gen)
        hist_z = list(model.encode(ep["frames"]))
    trace = {"geo": [], "path": [0.0], "collided": [], "stop_dist": [], "plan_cost": [], "plan_ms": [], "pos": [list(pos)]}
    geo = sim("geodesic", to=ep["goal_pos"])["geodesic_m"]
    trace["geo"].append(geo)
    reached_at = 0 if geo is not None and geo < args.success_m else None
    stop_at = None
    for t in range(budget):
        if model is not None:
            sd = cem.stop_dist(hist_z[-1])
            trace["stop_dist"].append(sd)
            if stop_at is None and tau is not None and sd <= tau:
                stop_at = t
        done_model = model is None or stop_at is not None  # calibration: tau is None -> run after_reach_steps
        if reached_at is not None and (done_model or t - reached_at >= args.after_reach_steps):
            break
        if model is not None:
            tp = time.perf_counter()
            wp, c = cem.plan(torch.stack(hist_z[-model.H:]), np.array(hist_acts[-(model.H - 1):]))
            torch.cuda.synchronize()
            trace["plan_ms"].append(1000 * (time.perf_counter() - tp))
            trace["plan_cost"].append(c)
        elif name == "random":
            wp = arc_waypoint(float(np.clip(rng.normal(STEP_M, S_STD), *S_RANGE)),
                              float(np.clip(rng.normal(0, DTH_STD), *DTH_RANGE)))
        elif name == "straight":
            wp = arc_waypoint(STEP_M, 0.0)
        elif name == "euclid_greedy":
            wp = euclid_greedy(pos, heading, ep["goal_pos"])
        elif name == "geo_greedy":
            wp = geo_greedy(sim, ep["goal_pos"])
        else:
            raise ValueError(name)
        r = sim("step_waypoint", waypoint=[float(v) for v in wp], image=model is not None or record)
        pos, heading = np.array(r["position"]), r["heading"]
        trace["pos"].append(list(pos))
        if record:
            frames.append(decode_rgb(r, color))
        hist_acts.append(np.array(r["realized"]))
        if model is not None:
            hist_z.append(model.encode([decode_rgb(r, color)])[0])
        geo = sim("geodesic", to=ep["goal_pos"])["geodesic_m"]
        trace["geo"].append(geo)
        trace["path"].append(trace["path"][-1] + float(np.hypot(*r["realized"][:2])))
        trace["collided"].append(bool(r["collided"]))
        if reached_at is None and geo is not None and geo < args.success_m:
            reached_at = t + 1
    if model is not None and stop_at is None and tau is not None:  # final observation after the last step
        sd = cem.stop_dist(hist_z[-1])
        trace["stop_dist"].append(sd)
        if sd <= tau:
            stop_at = len(trace["geo"]) - 1
    trace["frames"] = frames
    return trace, metrics(trace, ep["geo_start"], reached_at, stop_at, model is not None, args, budget)


def metrics(trace, d0, reached_at, stop_at, is_model, args, budget):
    geo = np.array([np.nan if g is None else g for g in trace["geo"]], float)
    path = np.array(trace["path"])
    spl = lambda i: d0 / max(path[i], d0)  # noqa: E731
    out = {"steps": len(geo) - 1, "budget": budget, "success": reached_at is not None,
           "spl": spl(reached_at) if reached_at is not None else 0.0,
           "final_geo": float(geo[-1]), "min_geo": float(np.nanmin(geo)),
           "progress": float(d0 - np.nanmin(geo)), "collisions": int(np.sum(trace["collided"])),
           "steps_to_reach": reached_at,
           "plan_ms": float(np.mean(trace["plan_ms"])) if trace["plan_ms"] else None}
    if is_model:
        stopped = stop_at is not None
        ok = stopped and geo[stop_at] < args.success_m
        out.update({"self_stopped": stopped, "self_success": bool(ok), "self_spl": spl(stop_at) if ok else 0.0,
                    "false_stop": bool(stopped and not ok),
                    "stop_geo": float(geo[stop_at]) if stopped else None})
    return out


def calibrate_tau(records, success_m):
    """Per run: the tau maximising self-stop success on the calibration trajectories (first step with dist <= tau)."""
    taus = {}
    for name, trs in records.items():
        cands = np.quantile(np.concatenate([t["stop_dist"] for t in trs]), np.linspace(0.001, 0.3, 300))
        best = (-1, None)
        for tau in cands:
            ok = 0
            for t in trs:
                hit = np.flatnonzero(np.array(t["stop_dist"]) <= tau)
                if len(hit) and t["geo"][hit[0]] is not None and t["geo"][hit[0]] < success_m:
                    ok += 1
            if ok > best[0]:
                best = (ok, float(tau))
        taus[name] = {"tau": best[1], "self_success_calib": best[0] / len(trs), "n": len(trs)}
    return taus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--navmesh", default=None)
    ap.add_argument("--color", default=None)
    ap.add_argument("--bins", type=float, nargs="+", default=[1, 2, 2, 4, 4, 8], help="lo hi pairs (geodesic, m)")
    ap.add_argument("--episodes-per-bin", type=int, default=20)
    ap.add_argument("--baselines", nargs="*", default=["random", "straight", "euclid_greedy", "geo_greedy"])
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--metric", choices=["cos", "mse"], default="cos")
    ap.add_argument("--cem-samples", type=int, default=300)
    ap.add_argument("--cem-elites", type=int, default=30)
    ap.add_argument("--cem-iters", type=int, default=3)
    ap.add_argument("--cem-init-dth-std", type=float, default=0.25)
    ap.add_argument("--success-m", type=float, default=0.5)
    ap.add_argument("--budget-factor", type=float, default=2.0)
    ap.add_argument("--budget-extra", type=int, default=10)
    ap.add_argument("--after-reach-steps", type=int, default=15,
                    help="after reaching, keep running a model this long for its stop rule (calibration: always)")
    ap.add_argument("--heading-noise-deg", type=float, default=60.0)
    ap.add_argument("--tau", default=None, help="json from --calibrate (per-run stop threshold)")
    ap.add_argument("--calibrate", action="store_true", help="train scene only: fit the per-run stop threshold")
    ap.add_argument("--video-per-bin", type=int, default=0, help="record GIFs of the first N episodes per bin")
    ap.add_argument("--video-policies", nargs="*", default=None,
                    help="policies shown in the videos (default: the first no-B1 and B1 run, random, geo_greedy)")
    ap.add_argument("--habitat-python", default=DEFAULT_HABITAT_PYTHON)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    color = ColorMap.load(args.color) if args.color else None
    models = {Path(r).name: LeWM(r) for r in args.runs}
    taus = {k: v["tau"] for k, v in json.load(open(args.tau)).items()} if args.tau else {}
    bins = list(zip(args.bins[0::2], args.bins[1::2]))
    policies = list(models) + ([] if args.calibrate else args.baselines)
    if args.video_policies is None:
        first = lambda pre: [k for k in models if k.startswith(pre)][:1]  # noqa: E731
        video_policies = first("s4_") + first("s5inv_") + ["random", "geo_greedy"]
    else:
        video_policies = args.video_policies

    episodes, records = [], {n: [] for n in models}
    t0 = time.time()
    with HabitatClient(args.glb, args.navmesh, args.habitat_python) as sim:
        for lo, hi in bins:
            n, tries = 0, 0
            while n < args.episodes_per_bin and tries < 30 * args.episodes_per_bin:
                tries += 1
                try:
                    ep = sample_episode(sim, rng, lo, hi, args.heading_noise_deg, color)
                except RuntimeError:  # no pair in this distance range
                    ep = None
                if ep is None:
                    continue
                n += 1
                rec = {"bin": [lo, hi], "geo_start": ep["geo_start"], "policies": {}}
                record = n <= args.video_per_bin
                vids = {}
                for name in policies:
                    m = models.get(name)
                    rec_this = record and name in video_policies
                    trace, met = run_policy(sim, ep, name, args, rng, color, m, taus.get(name), gen, rec_this)
                    if rec_this:
                        vids[name] = {"frames": trace["frames"], "pos": trace["pos"], "geo": trace["geo"],
                                      "stop_dist": trace["stop_dist"], "success": met["success"]}
                    rec["policies"][name] = met
                    if m is not None:
                        records[name].append({"geo": trace["geo"], "stop_dist": trace["stop_dist"]})
                        rec["policies"][name]["trace"] = {k: trace[k] for k in ("geo", "stop_dist")}
                if vids:
                    sim("restore", name="start", image=False)
                    td = topdown_from_bridge(sim("topdown", height=float(ep["start_pos"][1])))
                    vdir = Path(args.out).with_name(Path(args.out).stem + "_videos")
                    vdir.mkdir(parents=True, exist_ok=True)
                    write_episode_gif(vdir / f"bin{lo:g}-{hi:g}_ep{n}.gif", ep["goal_img"], vids, td, ep["start_pos"],
                                      ep["goal_pos"], f"{Path(args.glb).stem}  start {ep['geo_start']:.2f} m")
                episodes.append(rec)
                print(f"[{time.time() - t0:6.0f}s] bin {lo}-{hi} ep {n}: start {ep['geo_start']:.2f} m | " + " ".join(
                    f"{k}: {'S' if v['success'] else '-'}{v['min_geo']:.2f}" for k, v in rec["policies"].items()),
                    flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.calibrate:
        result = calibrate_tau(records, args.success_m)
        json.dump(result, open(args.out, "w"), indent=2)
        print(json.dumps(result, indent=2))
        return
    json.dump({"args": vars(args), "taus": taus, "episodes": episodes}, open(args.out, "w"))
    print("saved", args.out)


if __name__ == "__main__":
    main()
