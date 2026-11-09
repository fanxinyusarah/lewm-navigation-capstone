"""Compile verified pilot results for the meeting, without ranking latent spaces."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path


SEEDS = (3072, 3073, 3074)
STUDIES = (
    ("A0: five continuous increments", "continuous", "f5_full", (20173102, 20173103, 20173104), 1281),
    ("A1: five discrete tokens", "discrete", "f5_discrete_full", (20526585, 20526586, 20526587), 1281),
    ("A3: composed waypoint", "continuous", "waypoint5_full", (20632338, 20632339, 20632340), 1477),
)
TRAINING = {
    "A0": ("lewm-nav-f5", (20069314, 20069317, 20069321)),
    "A0 control": ("lewm-nav-f5", (20069315, 20069320, 20069322)),
    "A1": ("lewm-nav-f5", (20490974, 20490975, 20490976)),
    "A3": ("lewm-waypoint5", (20541648, 20541650, 20541652)),
    "A3 control": ("lewm-waypoint5", (20541649, 20541651, 20541653)),
}


def load_result(path, seed, condition, expected_samples):
    value = json.loads(path.read_text())
    if value["seed"] != seed or value["smoke"]:
        raise ValueError(f"Incorrect seed or smoke result: {path}")
    model = value["models"][condition]
    if value["total_validation_clips"] != expected_samples or model["samples"] != expected_samples:
        raise ValueError(f"Incomplete validation: {path}")
    mse = model["mse"]
    if not all(math.isfinite(mse[k]) and mse[k] >= 0 for k in ("matched", "shuffled", "zero")):
        raise ValueError(f"Invalid MSE: {path}")
    return {"seed": seed, "source": str(path), "samples": expected_samples,
            **mse, "shuffled_minus_matched": mse["shuffled"] - mse["matched"],
            "zero_minus_matched": mse["zero"] - mse["matched"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-pending", action="store_true")
    args = parser.parse_args()
    results = {}
    lines = ["# Navigation LeWM action study — pilot results", "",
             "Budget: 500 optimizer updates per trained model; seeds 3072/3073/3074.", "",
             "Positive intervention differences mean matched actions reduced MSE. "
             "Differences are computed within each fixed model and latent space.", ""]
    for name, condition, prefix, jobs, count in STUDIES:
        rows = []
        for seed, job in zip(SEEDS, jobs):
            path = args.evaluations / f"{prefix}_s{seed}_{job}.json"
            if not path.exists() and args.allow_pending:
                continue
            rows.append(load_result(path, seed, condition, count))
        results[name] = rows
        lines += [f"## {name}", ""]
        if len(rows) != 3:
            lines += [f"Pending: {len(rows)}/3 full evaluation results available.", ""]
            continue
        lines += [f"Held-out clips per model: {count}.", "",
                  "| Seed | Matched MSE | Shuffled MSE | Zero MSE | Shuffled − matched | Zero − matched |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: |"]
        fields = ("matched", "shuffled", "zero", "shuffled_minus_matched", "zero_minus_matched")
        for row in rows:
            lines.append("| " + str(row["seed"]) + " | " + " | ".join(f"{row[k]:.6f}" for k in fields) + " |")
        lines += ["| Mean | " + " | ".join(f"{statistics.mean(r[k] for r in rows):.6f}" for k in fields) + " |", ""]
        lines += ["Matched MSE across seeds, mean ± sample SD: "
                  f"{statistics.mean(r['matched'] for r in rows):.6f} ± "
                  f"{statistics.stdev(r['matched'] for r in rows):.6f}.", ""]
    curves = {}
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    for name, (prefix, jobs) in TRAINING.items():
        curves[name] = {}
        for seed, job in zip(SEEDS, jobs):
            path = args.logs / f"{prefix}-{job}.out"
            text = ansi.sub("", path.read_text())
            metrics = {}
            for metric in ("pred_loss_epoch", "sigreg_loss_epoch", "loss_epoch"):
                values = [float(v) for v in re.findall(
                    rf"\|\s*validate/{metric}\s*\|\s*([0-9.eE+\-]+)\s*\|", text)]
                if len(values) < 10:
                    raise ValueError(f"Missing ten validation epochs for {metric}: {path}")
                # Discard any sanity-validation entry preceding ten trained epochs.
                metrics[metric] = values[-10:]
            curves[name][str(seed)] = {"source": str(path), "metrics": metrics}
    lines += ["## Interpretation limits", "",
              "- The encoder and target latents are learned separately in each run. Raw cross-model MSE does not establish which action representation is better.",
              "- A3 has 1,477 validation windows; A0/A1 have 1,281. They are not a strict matched-window comparison.",
              "- Zeroing action embeddings is an out-of-distribution intervention for an action-trained model; use it together with the shuffled control and separately trained no-action model.",
              "- The pose-derived action is realized motion, not a verified commanded NavDP waypoint.",
              "- Validation windows overlap within trajectories. Three training seeds and two validation scenes do not establish broad navigation generalization.",
              "- This is a small-data, short-budget prediction experiment; no navigation success or policy result is implied.",
              "- Curves saved in training_validation_curves.json use ten validation batches per epoch. Growing raw MSE during joint representation training alone does not prove divergence.", ""]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "meeting_results.md").write_text("\n".join(lines))
    (args.output_dir / "intervention_results.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.output_dir / "training_validation_curves.json").write_text(json.dumps(curves, indent=2) + "\n")
    print(f"Report saved to {args.output_dir}")


if __name__ == "__main__":
    main()
