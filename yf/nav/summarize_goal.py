"""Stage 7 summary: nav/eval_goal.py outputs, mean +- std over seeds per run group.

Reads <runs>/<name>/eval_goal/val_ep<k>.json (last epoch) for every name in --names, groups by stripping
`_seed<k>`, and writes stage7_goal.md (tables) and stage7_goal.png (top-1 / geometric rho / endpoint error vs k,
latent distance vs planar distance).

Usage:
    python nav/summarize_goal.py --runs /scratch/yf2685/lewm-nav/runs --out /scratch/yf2685/lewm-nav/reports/stage7
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KS = (1, 2, 4, 8)
RANK_KEYS = [("top1", "top-1 (truth)"), ("chance_top1", "chance top-1"), ("top1_vs_structured", "top-1 vs structured"), ("mean_rank", "mean rank"),
             ("geo_spearman", "ρ(score, endpoint err)"), ("endpoint_err_pick_m", "err pick [m]"),
             ("endpoint_err_random_m", "err random [m]"), ("endpoint_err_best_m", "err best [m]")]


def load(run_dir, prefix="val_ep"):
    files = sorted((run_dir / "eval_goal").glob(f"{prefix}*.json"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    return json.load(open(files[-1])) if files else None


def ms(vals):
    v = np.array(vals, dtype=float)
    return f"{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}" if len(v) else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="nav/slurm/stage7_runs.txt")
    ap.add_argument("--prefix", default="val_ep", help="json name prefix, e.g. smoke_val_ep")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)
    for n in (l.strip() for l in open(args.names)):
        if not n or n.startswith("#"):
            continue
        r = load(Path(args.runs) / n, args.prefix)
        if r is None:
            print("missing:", n)
            continue
        groups[re.sub(r"_seed\d+$", "", n)].append(r)

    lines = ["# Stage 7: is latent distance to the goal a usable planning cost? (val, last epoch)", "",
             f"mean ± std over seeds; {', '.join(f'{g} (n={len(r)})' for g, r in groups.items())}", ""]

    # Overview: one row per group, score = mse
    lines += ["## Overview (score = latent MSE; top-1 is tie-aware, chance in brackets; "
              "err = endpoint error of the model's pick vs. random pick, metres)", "",
              "| group | n | ρ latent~dist | " + " | ".join(f"top-1 k={k}" for k in (1, 4)) + " | "
              + " | ".join(f"err pick / random k={k}" for k in (2, 4, 8)) + " |", "|---" * 9 + "|"]
    for g, rs in groups.items():
        rs = [r for r in rs if "goal_ranking" in r and "latent_vs_geometry" in r]
        if not rs:
            continue
        bm = [r["goal_ranking"]["by_metric"]["mse"] for r in rs]
        mean = lambda key, k: np.mean([b[key][k - 1] for b in bm if key in b])
        rho = np.mean([r["latent_vs_geometry"]["within_goal_spearman"]["mse"]["dist"] for r in rs])
        top = [f"{mean('top1', k):.3f} ({mean('chance_top1', k) if 'chance_top1' in bm[0] else rs[0]['goal_ranking']['chance_top1']:.3f})"
               for k in (1, 4)]
        err = [f"{mean('endpoint_err_pick_m', k):.3f} / {mean('endpoint_err_random_m', k):.3f}" for k in (2, 4, 8)]
        lines.append(f"| {g} | {len(rs)} | {rho:.3f} | " + " | ".join(top) + " | " + " | ".join(err) + " |")
    lines.append("")

    # Part A
    lines += ["## A. Latent distance vs. geometry (within an episode)", "",
              "| group | metric | ρ within goal: planar dist | ρ within goal: heading | ρ pooled: planar dist | "
              "cross-episode mean |", "|---|---|---|---|---|---|"]
    for g, rs in groups.items():
        rs = [r for r in rs if "latent_vs_geometry" in r]
        for m in ("mse", "cos"):
            if not rs:
                continue
            a = [r["latent_vs_geometry"] for r in rs]
            lines.append(f"| {g} | {m} | {ms([x['within_goal_spearman'][m]['dist'] for x in a])} | "
                         f"{ms([x['within_goal_spearman'][m]['yaw'] for x in a])} | "
                         f"{ms([x['pooled_spearman'][m]['dist'] for x in a])} | "
                         f"{ms([x['cross_episode_mean'][m] for x in a])} |")
    lines += ["", "Latent MSE by planar-distance bin (normalise by the cross-episode mean to compare groups):", "",
              "| group | " + " | ".join(f"{b['bin_m'][0]}–{b['bin_m'][1]} m" for b in
                                       next(iter(groups.values()))[0]["latent_vs_geometry"]["latent_by_distance_bin"])
              + " |", "|---" * 8 + "|"] if groups and "latent_vs_geometry" in next(iter(groups.values()))[0] else []
    for g, rs in groups.items():
        rs = [r for r in rs if "latent_vs_geometry" in r]
        if not rs:
            continue
        rel = np.array([[(b["mse_mean"] or np.nan) / r["latent_vs_geometry"]["cross_episode_mean"]["mse"]
                         for b in r["latent_vs_geometry"]["latent_by_distance_bin"]] for r in rs])
        lines.append(f"| {g} (÷ cross-ep) | " + " | ".join(f"{m:.2f}" for m in np.nanmean(rel, 0)) + " |")

    # Part B
    for m in ("mse", "cos"):
        lines += ["", f"## B. Candidate ranking against the goal image, score = {m}", ""]
        for g, rs in groups.items():
            rs = [r for r in rs if "goal_ranking" in r]
            if not rs:
                continue
            gr = rs[0]["goal_ranking"]
            lines += [f"**{g}** — {gr['n_candidates']} candidates (chance top-1 {gr['chance_top1']:.3f}), "
                      f"{gr['n_clips']} clips/seed", "", "| k | " + " | ".join(lbl for _, lbl in RANK_KEYS) + " |",
                      "|---" * (len(RANK_KEYS) + 1) + "|"]
            for k in KS:
                row = [ms([r["goal_ranking"]["by_metric"][m][key][k - 1] for r in rs
                           if key in r["goal_ranking"]["by_metric"][m]]) for key, _ in RANK_KEYS]
                lines.append(f"| {k} | " + " | ".join(row) + " |")
            lines.append("")

    (out / "stage7_goal.md").write_text("\n".join(lines))
    print("\n".join(lines))

    # figure
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    colors = {g: plt.get_cmap("tab20")(i % 20) for i, g in enumerate(groups)}
    for g, rs in groups.items():
        rs_b = [r for r in rs if "goal_ranking" in r]
        for ax, (key, title) in zip(axes[:3], [("top1", "top-1 of the true sequence"),
                                               ("geo_spearman", "ρ(model score, endpoint error)"),
                                               ("endpoint_err_pick_m", "endpoint error of pick [m]")]):
            if not rs_b:
                continue
            v = np.array([r["goal_ranking"]["by_metric"]["mse"][key] for r in rs_b])
            k = np.arange(1, v.shape[1] + 1)
            ax.plot(k, v.mean(0), "-o", color=colors[g], label=g, ms=3)
            ax.fill_between(k, v.mean(0) - v.std(0), v.mean(0) + v.std(0), color=colors[g], alpha=0.15, lw=0)
            if key == "endpoint_err_pick_m":
                rnd = np.array([r["goal_ranking"]["by_metric"]["mse"]["endpoint_err_random_m"] for r in rs_b])
                ax.plot(k, rnd.mean(0), ":", color=colors[g], label=f"{g} random")
            if key == "top1":
                ax.axhline(rs_b[0]["goal_ranking"]["chance_top1"], color="grey", ls=":", lw=1)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("horizon k (model steps)")
            ax.grid(alpha=0.3)
        rs_a = [r for r in rs if "latent_vs_geometry" in r]
        if rs_a:
            bins = rs_a[0]["latent_vs_geometry"]["latent_by_distance_bin"]
            x = [(b["bin_m"][0] + b["bin_m"][1]) / 2 for b in bins]
            rel = np.array([[(b["mse_mean"] or np.nan) / r["latent_vs_geometry"]["cross_episode_mean"]["mse"]
                             for b in r["latent_vs_geometry"]["latent_by_distance_bin"]] for r in rs_a])
            axes[3].plot(x, np.nanmean(rel, 0), "-o", color=colors[g], label=g, ms=3)
    axes[3].axhline(1.0, color="grey", ls=":", lw=1)
    axes[3].set_title("latent MSE / cross-episode mean vs. planar distance", fontsize=10)
    axes[3].set_xlabel("planar distance [m]")
    axes[3].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "stage7_goal.png", dpi=130)
    print("saved", out / "stage7_goal.md", out / "stage7_goal.png")


if __name__ == "__main__":
    main()
