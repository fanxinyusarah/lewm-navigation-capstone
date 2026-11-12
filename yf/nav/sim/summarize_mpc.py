"""Summarise step 5 (mpc.py) over scenes: per distance bin and policy group (model seeds pooled: mean +- std over
seeds of the per-seed episode means; baselines: episode mean).

Usage:
    python nav/sim/summarize_mpc.py --dir /scratch/yf2685/lewm-nav/reports/sim/mpc --out .../mpc_summary.md
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

KEYS = ["success", "spl", "self_success", "self_spl", "false_stop", "progress", "final_geo", "collisions", "steps",
        "plan_ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--glob", default="*.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = [f for f in sorted(Path(args.dir).glob(args.glob)) if "smoke" not in f.name and not f.name.startswith("tau")]
    # bin -> policy -> metric -> values
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    scenes, taus = [], None
    for f in files:
        d = json.load(open(f))
        scenes.append(f.stem)
        taus = d.get("taus", taus)
        for e in d["episodes"]:
            b = f"{e['bin'][0]:g}-{e['bin'][1]:g} m"
            for pol, m in e["policies"].items():
                for k in KEYS:
                    if k in m and m[k] is not None:
                        data[b][pol][k].append(float(m[k]))
    lines = [f"# Step 5: closed-loop LeWM-CEM navigation ({len(scenes)} val scenes: {', '.join(scenes)})", "",
             "success: geodesic < 0.5 m reached at any time (oracle stop); spl: success weighted by path length; "
             "self_*: the model's own latent stop rule (tau calibrated on a train scene); false_stop: stopped > 0.5 m "
             "away; progress: start geodesic - min geodesic (m); collisions per episode; plan_ms per step.", ""]
    summary = {"scenes": scenes, "taus": taus, "bins": {}}
    for b in sorted(data, key=lambda s: float(s.split("-")[0])):
        pols = data[b]
        groups = defaultdict(list)
        for p in pols:
            groups[re.sub(r"_seed\d+$", "", p)].append(p)
        n_ep = len(next(iter(pols.values()))["success"])
        lines += [f"## {b} ({n_ep} episodes per policy)", "", "| policy | n | " + " | ".join(KEYS) + " |",
                  "|---|---|" + "---|" * len(KEYS)]
        summary["bins"][b] = {}
        order = sorted(groups, key=lambda g: (not g.startswith("s"), g))
        for g in order:
            runs = groups[g]
            row, sg = [], {}
            for k in KEYS:
                per = [np.mean(pols[r][k]) for r in runs if pols[r][k]]
                if not per:
                    row.append("")
                    continue
                row.append(f"{np.mean(per):.3f}" + (f" ± {np.std(per):.3f}" if len(per) > 1 else ""))
                sg[k] = {"mean": float(np.mean(per)), "std": float(np.std(per))}
            summary["bins"][b][g] = sg
            lines.append(f"| {g} | {len(runs)} | " + " | ".join(row) + " |")
        lines.append("")
    Path(args.out).write_text("\n".join(lines) + "\n")
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
