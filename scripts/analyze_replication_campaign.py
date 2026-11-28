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
TREATMENT_CONDITIONS = {treatment for treatment, _ in PAIRS}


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


def _parse_csv_bool(value: str | None, *, field: str, run_id: str) -> bool:
    text = str("" if value is None else value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    raise ValueError(
        f"Invalid or missing boolean for {field!r} in growth_trajectory.csv for {run_id}: {value!r}"
    )


def _organic_growth_summary(
    campaign: Path,
    manifest: dict,
    registry: dict,
    run_records: dict[str, dict] | None = None,
) -> tuple[list[dict], dict]:
    """Classify each unique (run_id, class_id, depth) loop separately from no-demand skips."""
    secondary_claims = registry.get("secondary_mnist_claims") or []
    organic_claim = next(
        (c for c in secondary_claims if c.get("id") == "organic_capacity_discovery"),
        {},
    )
    min_required = float(organic_claim.get("min_active_quota_stop_fraction", 0.80))
    primary_cond = str(
        (registry.get("primary_mnist_claim") or {}).get("treatment_condition", "ndl_intrinsic")
    )

    grouped_by_cond: dict[str, dict[tuple[str, int, int], list[dict[str, str]]]] = {}
    for entry in manifest.get("runs", []):
        if entry.get("status") != "completed":
            continue
        run_id = str(entry["run_id"])
        condition = str(entry["condition"])
        if condition not in TREATMENT_CONDITIONS and not condition.startswith("ndl_"):
            continue
        if run_records is not None and run_id in run_records:
            record = run_records[run_id]
        else:
            record = json.loads((campaign / run_id / "run_manifest.json").read_text(encoding="utf-8"))
        base_set = {int(c) for c in record.get("base_classes", [])}
        if record.get("incremental_classes"):
            inc_classes = [int(c) for c in record["incremental_classes"]]
        else:
            inc_classes = [
                int(c) for c in record.get("class_order", []) if int(c) not in base_set
            ]
        n_depths = len(record.get("final_widths", []))
        if inc_classes and n_depths <= 0:
            raise ValueError(
                f"Missing final_widths in run_manifest.json for completed treatment run {run_id}"
            )
        expected_keys = {(run_id, cls, depth) for cls in inc_classes for depth in range(n_depths)}
        if not expected_keys:
            continue

        growth_file = campaign / run_id / "growth_trajectory.csv"
        if not growth_file.is_file():
            raise ValueError(f"Missing growth_trajectory.csv for completed treatment run {run_id}")
        rows = _read_csv(growth_file)
        if not rows:
            raise ValueError(f"Empty growth_trajectory.csv for completed treatment run {run_id}")

        run_groups: dict[tuple[str, int, int], list[dict[str, str]]] = {}
        for row in rows:
            row_run_id = str(row.get("run_id") or "").strip()
            if row_run_id != run_id:
                raise ValueError(
                    f"Mismatched or blank run_id {row_run_id!r} inside {growth_file} (expected {run_id!r})"
                )
            key = (run_id, int(row["class_id"]), int(row["depth"]))
            run_groups.setdefault(key, []).append(row)

        missing_keys = expected_keys - set(run_groups)
        if missing_keys:
            raise ValueError(
                f"Incomplete growth_trajectory.csv for {run_id}: missing {len(missing_keys)} "
                f"(class_id, depth) loops, e.g. {sorted(missing_keys)[:5]}"
            )
        extra_keys = set(run_groups) - expected_keys
        if extra_keys:
            raise ValueError(
                f"Unexpected growth_trajectory.csv entries for {run_id}: {sorted(extra_keys)[:5]}"
            )

        cond_groups = grouped_by_cond.setdefault(condition, {})
        for key, loop_rows in run_groups.items():
            cond_groups[key] = loop_rows

    if not grouped_by_cond:
        return [], {
            "min_active_quota_stop_fraction": min_required,
            "primary_condition": primary_cond,
            "verdict": "not_evaluated",
            "by_condition": {},
        }

    summary_rows: list[dict] = []
    by_condition: dict[str, dict] = {}
    for condition, loops_map in grouped_by_cond.items():
        loop_records = []
        class_demand: dict[tuple[str, int], bool] = {}
        run_ids: set[str] = set()
        for (run_id, class_id, _depth), loop_rows in loops_map.items():
            run_ids.add(run_id)
            validated_rows: list[tuple[int, int, int, int, int, bool, bool]] = []
            seen_rounds: set[int] = set()
            for row in loop_rows:
                try:
                    r_idx = int(str(row.get("round", "")).strip())
                    r_init = int(str(row.get("initial_outliers", "")).strip())
                    r_final = int(str(row.get("final_outliers", "")).strip())
                    r_allowed = int(str(row.get("allowed_outliers", "")).strip())
                    r_accepted = int(str(row.get("nodes_accepted", "")).strip())
                except ValueError as exc:
                    raise ValueError(
                        f"Malformed numeric growth field in growth_trajectory.csv for {run_id}: {exc}"
                    ) from exc
                if r_idx < 0 or r_init < 0 or r_final < 0 or r_allowed < 0 or r_accepted < 0:
                    raise ValueError(
                        f"Negative numeric growth field in growth_trajectory.csv for {run_id}: {row!r}"
                    )
                if r_idx in seen_rounds:
                    raise ValueError(
                        f"Duplicate round index {r_idx} in growth_trajectory.csv for {run_id} "
                        f"(class={class_id}, depth={_depth})"
                    )
                seen_rounds.add(r_idx)
                r_unres = _parse_csv_bool(
                    row.get("unresolved_outliers"),
                    field="unresolved_outliers",
                    run_id=run_id,
                )
                r_budget = _parse_csv_bool(
                    row.get("budget_exhausted"),
                    field="budget_exhausted",
                    run_id=run_id,
                )
                validated_rows.append(
                    (r_idx, r_init, r_final, r_allowed, r_accepted, r_unres, r_budget)
                )
            validated_rows.sort(key=lambda item: item[0])
            first_row = validated_rows[0]
            last_row = validated_rows[-1]
            initial_outliers = first_row[1]
            allowed_outliers = last_row[3]
            nodes_accepted = sum(item[4] for item in validated_rows)
            unresolved = last_row[5]
            budget_exhausted = last_row[6]
            had_demand = (initial_outliers > allowed_outliers) or (nodes_accepted > 0)
            if not had_demand:
                outcome = "no_demand"
            elif not unresolved:
                outcome = "active_quota_stop"
            elif budget_exhausted:
                outcome = "unresolved_exhausted"
            else:
                outcome = "unresolved_other"
            loop_records.append({"had_demand": had_demand, "outcome": outcome})
            class_key = (run_id, class_id)
            class_demand[class_key] = class_demand.get(class_key, False) or had_demand

        total_loops = len(loop_records)
        no_demand_loops = sum(1 for r in loop_records if r["outcome"] == "no_demand")
        active_loops = sum(1 for r in loop_records if r["had_demand"])
        active_quota_stop_loops = sum(
            1 for r in loop_records if r["outcome"] == "active_quota_stop"
        )
        unresolved_exhausted_loops = sum(
            1 for r in loop_records if r["outcome"] == "unresolved_exhausted"
        )
        unresolved_other_loops = sum(
            1 for r in loop_records if r["outcome"] == "unresolved_other"
        )
        overall_quota_stop_loops = no_demand_loops + active_quota_stop_loops
        active_frac = (
            active_quota_stop_loops / active_loops if active_loops > 0 else None
        )
        overall_frac = overall_quota_stop_loops / total_loops if total_loops > 0 else None
        active_class_cov = (
            sum(1 for had in class_demand.values() if had) / len(class_demand)
            if class_demand
            else None
        )
        if active_loops == 0:
            verdict = "no_active_demand"
        elif active_frac is not None and active_frac >= min_required:
            verdict = "passed"
        else:
            verdict = "failed"

        row_summary = {
            "condition": condition,
            "runs": len(run_ids),
            "total_loops": total_loops,
            "no_demand_loops": no_demand_loops,
            "active_loops": active_loops,
            "active_quota_stop_loops": active_quota_stop_loops,
            "unresolved_exhausted_loops": unresolved_exhausted_loops,
            "unresolved_other_loops": unresolved_other_loops,
            "active_quota_stop_fraction": active_frac,
            "overall_quota_stop_fraction": overall_frac,
            "active_class_coverage": active_class_cov,
            "min_required_fraction": min_required,
            "verdict": verdict,
        }
        summary_rows.append(row_summary)
        by_condition[condition] = row_summary

    if primary_cond not in by_condition:
        raise ValueError(
            f"Missing organic growth summary for primary treatment condition {primary_cond!r}"
        )
    return summary_rows, {
        "min_active_quota_stop_fraction": min_required,
        "primary_condition": primary_cond,
        "verdict": by_condition[primary_cond]["verdict"],
        "by_condition": by_condition,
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
    run_records: dict[str, dict] = {}
    for entry in manifest["runs"]:
        run_dir = campaign / entry["run_id"]
        record = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        run_records[entry["run_id"]] = record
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
    organic_rows, organic_summary = _organic_growth_summary(
        campaign, manifest, registry, run_records=run_records
    )
    result = {
        "claim": claim["id"],
        "verdict": verdict,
        "estimate": primary,
        "seeds": seeds,
        "secondary_verdicts": {"organic_capacity_discovery": organic_summary},
    }
    _write_csv(campaign / "paired_effects.csv", effects)
    _write_csv(campaign / "paired_summary.csv", summaries)
    if organic_rows:
        _write_csv(campaign / "organic_growth_summary.csv", organic_rows)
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
