"""Summarise step 4b (branch_rank.py) over scenes: per model group (seeds pooled), episode-level means.

Per episode and model: geodesic-to-goal after the model's pick, vs. random (mean over candidates), best, straight
ahead and the privileged Euclidean heuristic; "gap closed" = (random - pick) / (random - best).
Mean over all episodes of all scenes per seed, then mean +- std over seeds.

Usage:
    python nav/sim/summarize_branch.py --dir /scratch/yf2685/lewm-nav/reports/sim/branch --tag k3_cos \
        --out /scratch/yf2685/lewm-nav/reports/sim/branch_k3_cos.md
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def group_of(run):
    return re.sub(r"_seed\d+$", "", run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", required=True, help="file suffix, e.g. k3_cos -> <scene>_k3_cos.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = sorted(Path(args.dir).glob(f"*_{args.tag}.json"))
    per_run = defaultdict(lambda: defaultdict(list))  # run -> metric -> episode values
    base = defaultdict(list)
    scenes = []
    for f in files:
        d = json.load(open(f))
        scenes.append((f.name.replace(f"_{args.tag}.json", ""), d["summary"]["n_episodes"]))
        for e in d["episodes"]:
            for k in ("geo_start", "geo_best", "geo_random", "geo_straight", "geo_euclid_heuristic", "frac_collided"):
                base[k].append(e[k])
            gap = e["geo_random"] - e["geo_best"]
            for run, m in e["models"].items():
                per_run[run]["geo_pick"].append(m["geo_pick"])
                per_run[run]["progress_vs_random"].append(e["geo_random"] - m["geo_pick"])
                per_run[run]["gap_closed"].append((e["geo_random"] - m["geo_pick"]) / gap if gap > 1e-3 else np.nan)
                per_run[run]["rho"].append(m["rho"])
                per_run[run]["pick_in_best10pct"].append(float(m["pick_in_best10pct"]))
                per_run[run]["pick_collided"].append(float(m["pick_collided"]))
                per_run[run]["beats_random"].append(float(m["geo_pick"] < e["geo_random"]))
                per_run[run]["beats_straight"].append(float(m["geo_pick"] < e["geo_straight"] - 1e-6))
                for extra in ("rho_true_latent", "geo_pick_true_latent", "rho_pred_vs_true_latent",
                              "pred_true_cos_median"):
                    if extra in m:
                        per_run[run][extra].append(m[extra])

    n_ep = len(base["geo_start"])
    groups = defaultdict(list)
    for run in per_run:
        groups[group_of(run)].append(run)
    keys = ["geo_pick", "progress_vs_random", "gap_closed", "rho", "pick_in_best10pct", "beats_random",
            "beats_straight", "pick_collided"]
    keys += [k for k in ("rho_true_latent", "geo_pick_true_latent", "rho_pred_vs_true_latent", "pred_true_cos_median")
             if any(k in per_run[r] for r in per_run)]
    lines = [f"# Step 4b: simulator branch ranking ({args.tag})", "",
             f"{len(files)} scenes, {n_ep} episodes: " + ", ".join(f"{s} ({n})" for s, n in scenes), "",
             "Reference (geodesic to goal after the candidate, metres, mean over episodes):", "",
             "| start | best | random | straight | Euclid heuristic (privileged) | frac. candidates colliding |",
             "|---|---|---|---|---|---|",
             "| " + " | ".join(f"{np.mean(base[k]):.3f}" for k in
                              ("geo_start", "geo_best", "geo_random", "geo_straight", "geo_euclid_heuristic",
                               "frac_collided")) + " |", "",
             "Models (mean over episodes per seed, then mean ± std over seeds):", "",
             "| group | seeds | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    summary = {"tag": args.tag, "scenes": scenes, "n_episodes": n_ep,
               "reference": {k: float(np.mean(v)) for k, v in base.items()}, "groups": {}}
    for g, runs in sorted(groups.items()):
        row, sg = [], {}
        for k in keys:
            per_seed = [np.nanmean(per_run[r][k]) for r in runs]
            row.append(f"{np.mean(per_seed):.3f} ± {np.std(per_seed):.3f}")
            sg[k] = {"mean": float(np.mean(per_seed)), "std": float(np.std(per_seed)), "per_seed": per_seed}
        # paired episode-level comparison of the pooled group against random (all seeds' episodes)
        prog = np.concatenate([per_run[r]["progress_vs_random"] for r in runs])
        sg["progress_vs_random_se"] = float(prog.std() / np.sqrt(len(prog)))
        summary["groups"][g] = sg
        lines.append(f"| {g} | {len(runs)} | " + " | ".join(row) + " |")
    lines += ["", "- progress_vs_random: random-pick geodesic minus the model-pick geodesic (m; > 0 = better than random)",
              "- gap_closed: (random - pick) / (random - best); 0 = random, 1 = oracle",
              "- rho: Spearman between the model score and the final geodesic over the candidates of an episode"]
    Path(args.out).write_text("\n".join(lines) + "\n")
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
