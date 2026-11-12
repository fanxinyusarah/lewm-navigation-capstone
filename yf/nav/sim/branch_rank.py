"""Step 4b: simulator branch ranking -- from the same start, does the model's ranking of candidate action
sequences agree with where they really end up?

Per episode (one Habitat scene, start/goal sampled on the navmesh with geodesic distance in [--min-geo, --max-geo]):
  1. goal image: rendered at the goal, facing along the last segment of the shortest path
  2. start: facing the first path segment rotated by a random offset in +-(--heading-noise-deg); two straight
     warm-up waypoints give the H = 3 history frames and 2 realized actions the model needs (no collisions allowed)
  3. candidates: all sequences of K steps over constant-arc primitives dtheta in --primitives (step = mean train
     step), i.e. len(primitives)^K sequences, inside the training action distribution
  4. every candidate is executed from the saved state (no rendering needed): final geodesic distance to the goal,
     collisions
  5. every model scores every candidate: latent distance of the K-step prediction to the goal latent
Metrics (per model, mean over episodes): Spearman rho(score, final geodesic), geodesic of the model's pick vs. a
random pick / the best / straight-ahead / a privileged Euclidean-to-goal heuristic, and the fraction of episodes
where the pick is in the best 10 %.

Usage (GPU node, LeWM venv; NAVDP_H5_DIR must point to the h5 dir for the action normaliser):
    python nav/sim/branch_rank.py --runs <run_a> <run_b> ... --glb <scene.glb> --episodes 100 --horizon 3 \
        --out /scratch/yf2685/lewm-nav/reports/sim/branch_<scene>.json
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent), str(HERE)]

from eval_goal import spearman  # noqa: E402
from lewm_sim import DEFAULT_HABITAT_PYTHON, ColorMap, HabitatClient, LeWM, decode_rgb  # noqa: E402
from sim_geometry import arc_waypoint, forward_to_heading  # noqa: E402

STEP_M = 0.294  # mean fs8 step on train (yf/data/action_norm.json)


def path_heading(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    return forward_to_heading(np.array([d[0], 0.0, d[2]]))


def sample_episode(sim, rng, args, color=None):
    """Returns the saved start state name, history frames/actions, goal frame and goal position (or None)."""
    pair = sim("sample_pair", min_geo=args.min_geo + 2 * STEP_M, max_geo=args.max_geo + 2 * STEP_M)
    pts = pair["path"]
    if len(pts) < 2:
        return None
    goal_h = path_heading(pts[-2], pts[-1])
    g = sim("set_pose", position=pair["goal"], heading=goal_h, snap=True)
    goal_img, goal_pos = decode_rgb(g, color), g["position"]
    h0 = path_heading(pts[0], pts[1]) + np.radians(rng.uniform(-args.heading_noise_deg, args.heading_noise_deg))
    frames, acts = [decode_rgb(sim("set_pose", position=pair["start"], heading=float(h0), snap=True), color)], []
    for _ in range(2):
        r = sim("step_waypoint", waypoint=arc_waypoint(STEP_M, 0.0).tolist())
        if r["collided"] or r["realized"][0] < 0.8 * STEP_M:
            return None
        frames.append(decode_rgb(r, color))
        acts.append(r["realized"])
    d0 = sim("geodesic", to=goal_pos)["geodesic_m"]
    if d0 is None or not (args.min_geo <= d0 <= args.max_geo):
        return None
    sim("save", name="start")
    return {"frames": frames, "acts": np.array(acts), "goal_img": goal_img, "goal_pos": goal_pos,
            "geo_start": d0, "start_pos": sim("observe", image=False)["position"]}


def execute_candidates(sim, goal_pos, cands, render_final=False, color=None):
    """Execute each candidate from the saved start; returns final geodesic, Euclidean distance, collisions and
    (render_final) the true final observation of every candidate."""
    geo, euc, col, finals = [], [], [], []
    for seq in cands:
        sim("restore", name="start", image=False)
        collided = False
        for i, wp in enumerate(seq):
            r = sim("step_waypoint", waypoint=wp.tolist(), image=render_final and i == len(seq) - 1)
            collided |= r["collided"]
        if render_final:
            finals.append(decode_rgb(r, color))
        d = sim("geodesic", to=goal_pos)["geodesic_m"]
        geo.append(np.nan if d is None else d)
        euc.append(float(np.hypot(*(np.asarray(r["position"]) - np.asarray(goal_pos))[[0, 2]])))
        col.append(collided)
    return np.array(geo), np.array(euc), np.array(col), finals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--navmesh", default=None)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--primitives", type=float, nargs="+", default=[0.0, 0.15, -0.15, 0.35, -0.35])
    ap.add_argument("--min-geo", type=float, default=1.0)
    ap.add_argument("--max-geo", type=float, default=3.0)
    ap.add_argument("--heading-noise-deg", type=float, default=60.0)
    ap.add_argument("--metric", choices=["cos", "mse"], default="cos")
    ap.add_argument("--habitat-python", default=DEFAULT_HABITAT_PYTHON)
    ap.add_argument("--bridge-args", nargs="*", default=[], help="extra habitat_bridge args (camera defaults are calibrated)")
    ap.add_argument("--color", default=None, help="ColorMap json (check_render --fit-color, fitted on a train scene)")
    ap.add_argument("--true-latent", action="store_true",
                    help="also render every candidate's final view and score it (perfect-predictor reference)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    models = {Path(r).name: LeWM(r) for r in args.runs}
    seqs = list(itertools.product(args.primitives, repeat=args.horizon))
    cands = np.array([[arc_waypoint(STEP_M, d) for d in s] for s in seqs])  # (C, K, 3)
    straight = seqs.index(tuple([0.0] * args.horizon))
    color = ColorMap.load(args.color) if args.color else None
    episodes = []
    with HabitatClient(args.glb, args.navmesh, args.habitat_python, args.bridge_args) as sim:
        tries = 0
        while len(episodes) < args.episodes and tries < 20 * args.episodes:
            tries += 1
            ep = sample_episode(sim, rng, args, color)
            if ep is None:
                continue
            geo, euc, col, finals = execute_candidates(sim, ep["goal_pos"], cands, args.true_latent, color)
            ok = np.isfinite(geo)
            if ok.sum() < len(seqs) // 2:
                continue
            rec = {"geo_start": ep["geo_start"], "geo_best": float(np.nanmin(geo)), "geo_random": float(np.nanmean(geo)),
                   "geo_straight": float(geo[straight]), "geo_euclid_heuristic": float(geo[np.argmin(euc)]),
                   "frac_collided": float(col.mean()), "models": {}}
            q10 = np.nanquantile(geo, 0.1)
            for name, m in models.items():
                z = m.encode(ep["frames"] + [ep["goal_img"]])
                hist, goal = z[:3], z[3]
                pred = m.rollout(hist, ep["acts"], torch.from_numpy(cands).float())  # (C, K, D)
                score = m.distance(pred[:, -1], goal, args.metric).cpu().double()
                s = score.numpy()
                pick = int(np.argmin(np.where(ok, s, np.inf)))
                rec["models"][name] = {
                    "rho": float(spearman(score[torch.from_numpy(ok)], torch.from_numpy(geo[ok]))),
                    "geo_pick": float(geo[pick]), "pick_in_best10pct": bool(geo[pick] <= q10),
                    "pick_collided": bool(col[pick]),
                    "goal_latent_dist_start": float(m.distance(z[2], goal, args.metric)),
                }
                if args.true_latent:  # "perfect predictor": score the true final observation of every candidate
                    zt = torch.cat([m.encode(finals[i: i + 64]) for i in range(0, len(finals), 64)])
                    st = m.distance(zt, goal, args.metric).cpu().double()
                    okt = torch.from_numpy(ok)
                    pick_t = int(np.argmin(np.where(ok, st.numpy(), np.inf)))
                    rec["models"][name].update({
                        "rho_true_latent": float(spearman(st[okt], torch.from_numpy(geo[ok]))),
                        "geo_pick_true_latent": float(geo[pick_t]),
                        "rho_pred_vs_true_latent": float(spearman(score[okt], st[okt])),
                        "pred_true_cos_median": float((1 - torch.nn.functional.cosine_similarity(
                            pred[:, -1], zt, dim=-1)).median()),
                    })
            episodes.append(rec)
            print(f"ep {len(episodes)}: start {rec['geo_start']:.2f} m | best {rec['geo_best']:.2f} "
                  f"random {rec['geo_random']:.2f} | " + " ".join(f"{n}: {v['geo_pick']:.2f} (rho {v['rho']:.2f})"
                                                              for n, v in rec["models"].items()), flush=True)

    def mean(key, name=None):
        v = [e["models"][name][key] if name else e[key] for e in episodes]
        return float(np.nanmean(np.asarray(v, dtype=float)))

    summary = {
        "glb": args.glb, "n_episodes": len(episodes), "tries": tries, "horizon": args.horizon,
        "n_candidates": len(seqs), "primitives": args.primitives, "metric": args.metric, "step_m": STEP_M,
        "geo_range": [args.min_geo, args.max_geo], "bridge_args": args.bridge_args, "color": args.color,
        "geo_start": mean("geo_start"), "geo_best": mean("geo_best"), "geo_random": mean("geo_random"),
        "geo_straight": mean("geo_straight"), "geo_euclid_heuristic_privileged": mean("geo_euclid_heuristic"),
        "frac_collided": mean("frac_collided"),
        "models": {n: {"rho": mean("rho", n), "geo_pick": mean("geo_pick", n),
                       "pick_in_best10pct": mean("pick_in_best10pct", n), "pick_collided": mean("pick_collided", n),
                       "weights": m.weights} for n, m in models.items()},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "episodes": episodes, "args": vars(args)}, open(args.out, "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
