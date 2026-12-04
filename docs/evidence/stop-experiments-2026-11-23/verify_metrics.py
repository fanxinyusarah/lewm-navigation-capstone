"""Check the compact stopping evidence and reproduce the report's arithmetic."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent
FLAGS = ("success", "false_stop", "timeout", "reach_success")


def read_json(path):
    return json.loads((ROOT / path).read_text())


def read_rows(study):
    with (ROOT / study / "episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in FLAGS:
            assert row[field] in ("True", "False"), (study, field, row[field])
            row[field] = row[field] == "True"
        row["spl"] = float(row["spl"])
        assert sum(row[k] for k in FLAGS[:3]) == 1, row
        assert not row["success"] or row["reach_success"], row
        assert 0 <= row["spl"] <= 1, row
        assert row["success"] or row["spl"] == 0, row
    return rows


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), (actual, expected)


def outcome(row):
    return next(k for k in FLAGS[:3] if row[k])


def show(label, rows):
    counts = [sum(r[k] for r in rows) for k in FLAGS]
    rates = [f"{n}/{len(rows)} ({100*n/len(rows):.2f}%)" for n in counts]
    print(label, " | ".join(rates), f"| SPL {mean(r['spl'] for r in rows):.4f}")


def main():
    for name, item in read_json("manifest.json").items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == item["bundled_sha256"], name
    audit = read_rows("autonomous-stop")
    summary = read_json("autonomous-stop/summary.json")
    assert len(audit) == summary["model_episodes_per_mode"] == 1260
    assert len({(r["scene"], r["bin"], r["episode"]) for r in audit}) == summary["matched_starts"] == 420
    assert len({(r["scene"], r["run"], r["bin"], r["episode"]) for r in audit}) == len(audit)
    assert len({r["scene"] for r in audit}) == 7
    assert len({r["run"] for r in audit}) == 3
    print("Group | Correct | False | Timeout | Ever reached | SPL")
    for bin_name, archived in summary["by_bin"].items():
        rows = [r for r in audit if r["bin"] == bin_name]
        assert len(rows) == archived["model_episodes"] == 420
        assert Counter(r["outcome"] for r in rows) == archived["outcomes"]
        for field in FLAGS + ("spl",):
            close(mean(r[field] for r in rows), archived[field]["mean"])
        seed_means = [mean(r["success"] for r in rows if r["run"] == run) for run in sorted({r["run"] for r in rows})]
        close(pstdev(seed_means), archived["success"]["seed_std_population"])
        for field in ("diagnostic_reach", "diagnostic_self_success", "reach_lost_after_false_stop"):
            close(mean(r[field] == "True" for r in rows), archived[field]["mean"])
        show(f"Audit {bin_name} m", rows)
    pilot = read_rows("threshold-pilot")
    summary = read_json("threshold-pilot/summary.json")
    assert len(pilot) == summary["model_evaluations"] == 540
    assert len({(r["scene"], r["bin"], r["episode_in_bin"]) for r in pilot}) == summary["shared_starts"] == 60
    assert len({r["scene"] for r in pilot}) == 2
    assert len({r["seed"] for r in pilot}) == 3
    paired = {}
    for condition in ("original", "strict075", "strict050"):
        rows = [r for r in pilot if r["condition"] == condition]
        archived = next(r for r in summary["overall"] if r["condition"] == condition)
        assert len(rows) == archived["n"] == 180
        for field in FLAGS + ("spl",):
            close(mean(r[field] for r in rows), archived[field])
        for field in FLAGS:
            assert sum(r[field] for r in rows) == archived[field + "_count"]
        for field in ("timeout", "false_stop"):
            assert sum(r[field] and r["reach_success"] for r in rows) == archived[field + "_after_reach_count"]
        paired[condition] = {(r["scene"], r["seed"], r["bin"], r["episode_in_bin"]): r for r in rows}
        assert len(paired[condition]) == len(rows)
        show(f"Pilot {condition}", rows)
    for condition in ("strict075", "strict050"):
        assert paired[condition].keys() == paired["original"].keys()
        transitions = Counter(f"{outcome(base)} -> {outcome(paired[condition][key])}" for key, base in paired["original"].items())
        archived = summary["paired_vs_original"][condition]
        assert len(paired[condition]) == archived["n_pairs"]
        assert transitions == archived["transitions"]
        assert sum(n for key, n in transitions.items() if key.endswith(" -> success") and key != "success -> success") == archived["new_successes"]
        assert sum(n for key, n in transitions.items() if key.startswith("success -> ") and key != "success -> success") == archived["lost_successes"]
        assert archived["new_successes"] - archived["lost_successes"] == archived["net_successes"]
        print(condition, dict(sorted(transitions.items())))
    print("All bundled hashes, counts, aggregate metrics, and paired transitions match.")


if __name__ == "__main__":
    main()
