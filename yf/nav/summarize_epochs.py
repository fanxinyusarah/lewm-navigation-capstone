"""Stage 6 summary: is training converged, and does the MSE drop come with a healthy representation?

Per epoch, for every run listed (grouped over seeds by stripping `_seed<k>`, mean +- std):
  * from <run>/csv/metrics.csv (training-time logs): train/val prediction MSE, val copy-last MSE, their ratio,
    train/val inverse-dynamics loss, SIGReg loss
  * from <run>/eval_epochs/{val,train}_ep<k>.json (nav/slurm/stage6_epochs.sbatch, eval mode, fixed clips):
    rollout model/copy-last at k = 1, 4, 8; shuffled-action gain; action discrimination top-1;
    effective rank, per-dim std (min / p10 / median), top-1 variance share, SIGReg with fixed projections;
    probe R^2; inverse-dynamics loss on val vs train (generalisation gap)

Outputs in --out: stage6_epochs.png (one panel per metric, val solid / train dashed), stage6_epochs.md
(table per group and epoch) and a convergence check: relative change of each val metric over the last
`--tail` epochs (|change| < 2 % ~ flat).

Usage:
    python nav/summarize_epochs.py --runs /scratch/yf2685/lewm-nav/runs --out /scratch/yf2685/lewm-nav/reports/stage6 \
        [--names nav/slurm/stage6_runs.txt]
"""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KS = (1, 4, 8)


def read_csv_metrics(path):
    """Lightning CSVLogger file -> {epoch: {metric: value}} using epoch-level values only."""
    out = defaultdict(dict)
    if not path.exists():
        return out
    for row in csv.DictReader(open(path)):
        if not row.get("epoch"):
            continue
        ep = int(float(row["epoch"])) + 1  # Lightning epochs are 0-based; weights files are 1-based
        for k, v in row.items():
            if v in ("", None) or k in ("epoch", "step") or k.endswith("_step"):
                continue
            out[ep][k.removesuffix("_epoch")] = float(v)
    return out


def from_eval(d):
    """Flatten one eval_latent json into scalar metrics."""
    r, c = d["rollout"], d["collapse"]
    m = {}
    for k in KS:
        if k <= len(r["model"]["mse"]):
            m[f"ratio_k{k}"] = r["model"]["mse"][k - 1] / r["copylast"]["mse"][k - 1]
    if "nmse" in r["model"]:  # MSE / target variance: scale-free, comparable across models (1 = predict the mean)
        for k in KS:
            if k <= len(r["model"]["nmse"]):
                m[f"nmse_k{k}"] = r["model"]["nmse"][k - 1]
        m["nmse_copylast_k1"] = r["copylast"]["nmse"][0]
    m["mse_k1"] = r["model"]["mse"][0]
    m["copylast_k1"] = r["copylast"]["mse"][0]
    m["shuffle_gain_k1"] = r["shuffled_action"]["mse"][0] / r["model"]["mse"][0] - 1
    m["top1"] = d["action_discrimination"]["top1_acc"]
    for key in ("effective_rank", "emb_std_min", "emb_std_p10", "emb_std_median", "var_share_top1", "sigreg_mean"):
        if key in c:
            m[key] = c[key]
    for name, v in zip(("probe_dx", "probe_dy", "probe_dth"), d["probe_r2_dx_dy_dtheta"]):
        m[name] = v
    if d.get("inv_loss") is not None:
        m["inv_loss_eval"] = d["inv_loss"]
    return m


def collect(run_dir):
    """{split: {epoch: {metric: value}}} with split in {log_train, log_val, val, train}."""
    logs = read_csv_metrics(run_dir / "csv" / "metrics.csv")
    res = {"log_train": {}, "log_val": {}, "val": {}, "train": {}}
    for ep, m in logs.items():
        for split, prefixes in (("train", ("train/", "fit/")), ("val", ("val/", "validate/"))):
            # stable_pretraining renames Lightning stages: train -> fit/, val -> validate/
            sub = {k.split("/", 1)[1]: v for k, v in m.items() if k.startswith(prefixes)}
            if sub:
                res["log_" + split][ep] = sub
    for f in sorted((run_dir / "eval_epochs").glob("*_ep*.json")):
        split, ep = re.match(r"(\w+)_ep(\d+)\.json", f.name).groups()
        res[split][int(ep)] = from_eval(json.load(open(f)))
    return res


def group_stats(runs, split, metric):
    """Mean / std over seeds per epoch for epochs present in every run."""
    per_run = [r[split] for r in runs]
    eps = sorted(set.intersection(*[set(e for e, m in pr.items() if metric in m) for pr in per_run])) if per_run else []
    vals = np.array([[pr[e][metric] for e in eps] for pr in per_run]) if eps else np.zeros((0, 0))
    return eps, vals.mean(0) if eps else [], vals.std(0) if eps else []


PANELS = [  # (title, [(split, metric, label)])
    ("pred MSE (training logs)", [("log_val", "pred_loss", "val"), ("log_train", "pred_loss", "train")]),
    ("copy-last MSE (training logs)", [("log_val", "copylast_mse_metric", "val"),
                                       ("log_train", "copylast_mse_metric", "train")]),
    ("model / copy-last, k=1", [("val", "ratio_k1", "val"), ("train", "ratio_k1", "train")]),
    ("model / copy-last, k=4", [("val", "ratio_k4", "val"), ("train", "ratio_k4", "train")]),
    ("model / copy-last, k=8", [("val", "ratio_k8", "val"), ("train", "ratio_k8", "train")]),
    ("normalised MSE (MSE / Var z), val", [("val", "nmse_k1", "k=1"), ("val", "nmse_k4", "k=4"),
                                           ("val", "nmse_k8", "k=8")]),
    ("normalised MSE k=1: model vs copy-last", [("val", "nmse_k1", "model"), ("val", "nmse_copylast_k1", "copy-last")]),
    ("inverse-dynamics loss", [("val", "inv_loss_eval", "val"), ("train", "inv_loss_eval", "train")]),
    ("shuffled-action gain, k=1", [("val", "shuffle_gain_k1", "val")]),
    ("action discrimination top-1", [("val", "top1", "val")]),
    ("SIGReg (fixed projections)", [("val", "sigreg_mean", "val"), ("train", "sigreg_mean", "train")]),
    ("effective rank", [("val", "effective_rank", "val"), ("train", "effective_rank", "train")]),
    ("per-dim std: min / p10 / median", [("val", "emb_std_min", "min"), ("val", "emb_std_p10", "p10"),
                                         ("val", "emb_std_median", "median")]),
    ("top-1 PC variance share", [("val", "var_share_top1", "val")]),
    ("probe R² (val)", [("val", "probe_dx", "dx"), ("val", "probe_dy", "dy"), ("val", "probe_dth", "dθ")]),
]
STYLES = ["-", "--", ":"]
TABLE = [("val", "ratio_k1"), ("val", "ratio_k4"), ("val", "ratio_k8"), ("val", "nmse_k1"), ("val", "nmse_k8"),
         ("val", "nmse_copylast_k1"), ("log_val", "pred_loss"),
         ("log_val", "copylast_mse_metric"), ("val", "inv_loss_eval"), ("train", "inv_loss_eval"),
         ("val", "shuffle_gain_k1"), ("val", "top1"), ("val", "effective_rank"), ("val", "emb_std_p10"),
         ("val", "var_share_top1"), ("val", "sigreg_mean"), ("val", "probe_dx"), ("val", "probe_dth")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="nav/slurm/stage6_runs.txt")
    ap.add_argument("--tail", type=int, default=3, help="epochs used for the convergence check")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    names = [n.strip() for n in open(args.names) if n.strip() and not n.startswith("#")]
    groups = defaultdict(list)
    for n in names:
        d = Path(args.runs) / n
        if d.exists():
            groups[re.sub(r"_seed\d+$", "", n)].append(collect(d))
        else:
            print("missing run:", d)
    colors = dict(zip(groups, plt.rcParams["axes.prop_cycle"].by_key()["color"]))

    cols = 4
    fig, axes = plt.subplots(math.ceil(len(PANELS) / cols), cols, figsize=(4.2 * cols, 3.2 * math.ceil(len(PANELS) / cols)))
    for ax, (title, series) in zip(axes.flat, PANELS):
        for g, runs in groups.items():
            for (split, metric, label), ls in zip(series, STYLES):
                eps, mu, sd = group_stats(runs, split, metric)
                if not eps:
                    continue
                ax.plot(eps, mu, ls, color=colors[g], label=f"{g} {label}")
                ax.fill_between(eps, mu - sd, mu + sd, color=colors[g], alpha=0.15, lw=0)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(PANELS):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "stage6_epochs.png", dpi=130)

    lines = ["# Stage 6: per-epoch convergence and representation check", "",
             f"mean ± std over seeds; runs: {', '.join(f'{g} (n={len(r)})' for g, r in groups.items())}", ""]
    for g, runs in groups.items():
        lines += [f"## {g}", "", "| epoch | " + " | ".join(f"{s}:{m}" for s, m in TABLE) + " |",
                  "|---" * (len(TABLE) + 1) + "|"]
        stats = {sm: group_stats(runs, *sm) for sm in TABLE}
        all_eps = sorted(set(e for eps, _, _ in stats.values() for e in eps))
        for e in all_eps:
            row = []
            for sm in TABLE:
                eps, mu, sd = stats[sm]
                row.append(f"{mu[eps.index(e)]:.3f} ± {sd[eps.index(e)]:.3f}" if e in eps else "")
            lines.append(f"| {e} | " + " | ".join(row) + " |")
        lines += ["", f"Convergence check (relative change of the seed mean over the last {args.tail} epochs):", ""]
        for sm in TABLE:
            eps, mu, _ = stats[sm]
            if len(eps) > args.tail:
                a, b = mu[-args.tail - 1], mu[-1]
                rel = (b - a) / abs(a) if a else float("nan")
                flag = "flat" if abs(rel) < 0.02 else ("still decreasing" if rel < 0 else "still increasing")
                lines.append(f"- {sm[0]}:{sm[1]}: epoch {eps[-args.tail - 1]} → {eps[-1]}: "
                             f"{a:.4f} → {b:.4f} ({rel:+.1%}, {flag})")
        lines.append("")
    (out / "stage6_epochs.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("saved", out / "stage6_epochs.png", out / "stage6_epochs.md")


if __name__ == "__main__":
    main()
