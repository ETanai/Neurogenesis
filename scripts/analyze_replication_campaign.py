"""Compute seed-paired MNIST estimates from a sealed replication archive."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import yaml

PAIRS = (
    ("ndl_dataset_oracle", "cl_dataset_oracle"),
    ("ndl_intrinsic", "cl_intrinsic"),
    ("ndl_no_replay", "cl_no_replay"),
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _class_history(run: Path, manifest: dict) -> dict[str, float]:
    learned: dict[int, dict[int, float]] = {}
    before: dict[tuple[int, int], float] = {}
    depth = len(manifest["final_widths"]) - 1
    last_step = len(manifest["class_order"])
    for row in _read_csv(run / "evaluation_trajectory.csv"):
        if row["split"] != "val" or int(row["depth"]) != depth or row["evaluated_class"] == "aggregate":
            continue
        digit, step, mse = int(row["evaluated_class"]), int(row["step"]), float(row["mean_mse"])
        if row["learned_status"] == "learned":
            learned.setdefault(digit, {})[step] = mse
        elif row["learned_status"] == "unlearned":
            before[digit, step] = mse

    forgetting = []
    backward_transfer = []
    acquisition = []
    base_count = len(manifest["base_classes"])
    for index, digit in enumerate(manifest["class_order"], start=1):
        acquired = max(index, base_count)
        history = learned[digit]
        if set(history) != set(range(acquired, last_step + 1)):
            raise ValueError(f"Incomplete learned trajectory for {run.name}, class {digit}")
        forgetting.append(history[last_step] - min(history.values()))
        backward_transfer.append(history[acquired] - history[last_step])
        if index > base_count:
            acquisition.append(before[digit, acquired] - history[acquired])
    result = {
        "mean_positive_forgetting": mean(forgetting),
        "mean_backward_transfer": mean(backward_transfer),
    }
    if acquisition:
        result["mean_acquisition_gain"] = mean(acquisition)
    return result


def _paired_estimate(rows: list[dict], claim: dict) -> dict:
    ndl = [row["ndl"] for row in rows]
    control = [row["cl"] for row in rows]
    deltas = [row["delta"] for row in rows]
    lo = hi = None
    if len(deltas) > 1:
        from scipy.stats import t

        half_width = float(t.ppf(0.975, len(deltas) - 1)) * stdev(deltas) / math.sqrt(len(deltas))
        lo, hi = mean(deltas) - half_width, mean(deltas) + half_width
    return {
        "pairs": len(rows),
        "ndl_mean": mean(ndl),
        "cl_mean": mean(control),
        "mean_delta": mean(deltas),
        "ci95_lower": lo,
        "ci95_upper": hi,
        "ndl_wins": sum(delta < 0 for delta in deltas),
        "cl_wins": sum(delta > 0 for delta in deltas),
        "materiality_delta": mean(control) * claim["materiality_relative_threshold"],
    }


def analyze(campaign: Path) -> dict:
    manifest = json.loads((campaign / "campaign_manifest.json").read_text(encoding="utf-8"))
    registry = yaml.safe_load((campaign / "claims.yaml").read_text(encoding="utf-8"))
    claim = registry["primary_mnist_claim"]
    rows = _read_csv(campaign / "final_test_metrics.csv")
    test_rows = {row["run_id"]: row for row in rows if row["evaluated_class"] == "aggregate"}
    if len(test_rows) != len(manifest["runs"]) or manifest["counts"]["failed"]:
        raise ValueError("Campaign and sealed test run counts do not agree")
    runs = {}
    for entry in manifest["runs"]:
        run_dir = campaign / entry["run_id"]
        record = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        row = test_rows[entry["run_id"]]
        per_class = [
            float(item["macro_mse"]) for item in rows
            if item["run_id"] == entry["run_id"] and item["evaluated_class"] != "aggregate"
        ]
        if int(row["seed"]) != record["seed"] or row["condition"] != record["condition"]:
            raise ValueError(f"Sealed test identity mismatch for {run_dir.name}")
        metrics = {
            "final_test_macro_mse": float(row["macro_mse"]),
            "final_test_foreground_mse": float(row["foreground_mse"]),
            "worst_class_test_mse": max(per_class),
            **_class_history(run_dir, record),
        }
        if any(not math.isfinite(value) for value in metrics.values()):
            raise ValueError(f"Non-finite endpoint in {run_dir.name}")
        runs[record["condition"], record["seed"]] = (record, metrics)

    seeds = sorted({seed for _, seed in runs})
    effects = []
    summaries = []
    for treatment, control in PAIRS:
        by_metric = {}
        for seed in seeds:
            ndl_record, ndl_metrics = runs[treatment, seed]
            cl_record, cl_metrics = runs[control, seed]
            if (
                cl_record["source_ndl_run_id"] != ndl_record["run_id"]
                or cl_record["parameter_count"] != ndl_record["parameter_count"]
                or cl_record["dataset_manifest"]["split_sha256"]
                != ndl_record["dataset_manifest"]["split_sha256"]
            ):
                raise ValueError(f"Invalid pair {treatment}/{control} for seed {seed}")
            for metric, ndl in ndl_metrics.items():
                cl = cl_metrics[metric]
                row = {"treatment": treatment, "control": control, "seed": seed, "metric": metric,
                       "ndl": ndl, "cl": cl, "delta": ndl - cl}
                by_metric.setdefault(metric, []).append(row)
                effects.append(row)
        for metric, pairs in by_metric.items():
            summaries.append({"treatment": treatment, "control": control, "metric": metric,
                              **_paired_estimate(pairs, claim)})

    primary = next(
        row for row in summaries
        if row["treatment"] == claim["treatment_condition"] and row["metric"] == claim["primary_endpoint"]
    )
    verdict = "not_tested"
    confirmatory = all(record["evidence_tier"] == "confirmatory" for record, _ in runs.values())
    if confirmatory and len(seeds) == claim["paired_seeds_required"]:
        decisions = claim["decision_rules"]
        verdict = "unresolved"
        if (
            primary["ndl_wins"] >= decisions["replicated"]["min_treatment_wins"]
            and primary["ci95_upper"] < decisions["replicated"]["ci95_upper_bound_below"]
        ):
            verdict = "replicated"
        elif (
            primary["cl_wins"] >= decisions["contradicted"]["min_control_wins"]
            and primary["ci95_lower"] > primary["materiality_delta"]
        ):
            verdict = "contradicted"
    result = {"claim": claim["id"], "verdict": verdict, "estimate": primary, "seeds": seeds}
    _write_csv(campaign / "paired_effects.csv", effects)
    _write_csv(campaign / "paired_summary.csv", summaries)
    (campaign / "primary_claim_verdict.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.campaign), indent=2))


if __name__ == "__main__":
    main()
