"""Validate a paired SD-19 dataset-replay archive and render the feasibility figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

from scripts.analyze_replication_campaign import _class_history
from scripts.render_mnist_paper_parity import COLORS, curve, load_model, read_csv, save, write_csv
from scripts.run_experiments import _get_class_dataset, _instantiate_datamodule
from scripts.run_gpu_router_campaign import _validation_metrics
from scripts.run_sd19_comparison import evaluate_gate
from utils.replication_artifacts import restore_dataset_location

CONDITIONS = {"ndl_dataset_oracle": "ndl_dataset", "cl_dataset_oracle": "cl_dataset"}
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


@torch.inference_mode()
def analyze(archive: Path) -> dict:
    manifest = json.loads((archive / "campaign_manifest.json").read_text())
    seeds = sorted({row["seed"] for row in manifest["runs"]})
    expected = {f"{condition}_seed_{seed}" for condition in CONDITIONS for seed in seeds}
    if (
        len(seeds) < 3
        or manifest["counts"]["completed"] != len(expected)
        or len(manifest["runs"]) != len(expected)
        or {row["run_id"] for row in manifest["runs"]} != expected
        or (archive / "final_test_metrics.csv").exists()
    ):
        raise ValueError("SD-19 analysis requires complete validation-only seed pairs.")

    output = archive.parent
    rows, widths, order = [], [], None
    inputs = []
    by_condition = defaultdict(list)
    baseline = defaultdict(list)
    provenance = set()
    for seed in seeds:
        pair = {}
        for condition, label in CONDITIONS.items():
            run_id = f"{condition}_seed_{seed}"
            run = archive / run_id
            record = json.loads((run / "run_manifest.json").read_text())
            data = record["dataset_manifest"]
            if (
                record["status"] != "completed"
                or record["condition"] != condition
                or record["seed"] != seed
                or data["dataset"] != "sd19"
                or data["test_during_training"]
                or record["replay"]["mode"] != "dataset"
            ):
                raise ValueError(f"Invalid SD-19 validation run: {run_id}")
            provenance.add((
                record["git_commit"], record["source_sha256"],
                tuple(sorted(data["split_sha256"].items())),
            ))
            if order is None:
                order = record["class_order"]
                cfg = OmegaConf.load(run / "resolved_config.yaml")
                restore_dataset_location(cfg.data)
                dm = _instantiate_datamodule(cfg.data, cfg.model)
                if dm.dataset_manifest()["split_sha256"] != data["split_sha256"]:
                    raise ValueError("The local SD-19 split differs from the campaign split.")
                inputs = [
                    torch.stack([image.flatten() for image, _ in _get_class_dataset(dm, cls, split="val")])
                    for cls in order
                ]
            if order != record["class_order"]:
                raise ValueError(f"Unexpected class order in {run_id}")
            final = _validation_metrics(run, record)[len(order)]
            by_condition[condition].append(
                [final[f"validation/learned/class_{digit}/mse"] for digit in order]
            )
            model, base_sizes = load_model(run, "base")
            errors = []
            for batch in inputs:
                predictions = model.forward_partial(batch, len(base_sizes) - 1)
                errors.append(float((predictions - batch).square().mean()))
            baseline[condition].append(errors)
            rows.append({
                "condition": label, "seed": seed, "status": record["status"],
                "macro_mse": final["validation/macro_mse"],
                **_class_history(run, record),
            })
            pair[condition] = record
            if label == "ndl_dataset":
                growth = read_csv(run / "growth_trajectory.csv")
                sizes = {}
                for row in growth:
                    sizes[int(row["class_id"]), int(row["depth"])] = int(row["width_after"])
                widths.append([
                    [width, *(sizes[cls, level] for cls in record["incremental_classes"])]
                    for level, width in enumerate(base_sizes)
                ])
                if [values[-1] for values in widths[-1]] != record["final_widths"]:
                    raise ValueError(f"Growth trajectory endpoint disagrees with {run_id}")
        ndl, cl = (pair[name] for name in CONDITIONS)
        if (
            cl["source_ndl_run_id"] != ndl["run_id"]
            or cl["final_widths"] != ndl["final_widths"]
            or cl["parameter_count"] != ndl["parameter_count"]
        ):
            raise ValueError(f"Inexact SD-19 control at seed {seed}")
    if len(provenance) != 1 or not all(math.isfinite(row["macro_mse"]) for row in rows):
        raise ValueError("SD-19 pairs differ in split or source, or have invalid errors.")

    gate = evaluate_gate(rows)
    write_csv(output / "validation_pairs.csv", rows)
    (output / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), layout="constrained")
    stats = []
    for (condition, values), color in zip(by_condition.items(), COLORS):
        label = "Neurogenesis + dataset replay" if condition.startswith("ndl") else "Fixed + dataset replay"
        labels = [ALPHABET[i] for i in order]
        curve(axes[0], values, labels, f"{label}, final", "final_mse", stats, color)
        curve(axes[0], baseline[condition], labels, f"{label}, base", "base_mse", stats, color, linestyle="--")
    axes[0].set(ylabel="Validation MSE", xlabel="Character")
    letters = [ALPHABET[i] for i in ndl["incremental_classes"]]
    for level, color in enumerate(COLORS):
        sizes = np.asarray(widths)[:, level, :]
        label = f"Level {level + 1}"
        curve(axes[1], sizes, ["Base", *letters], label, "width", stats, color)
        curve(axes[2], np.diff(sizes, axis=1), letters, label, "neurons_added", stats, color)
    axes[1].set(ylabel="Neurons", xlabel="Character just learned")
    axes[2].set(ylabel="Neurons added", xlabel="Character just learned")
    for ax in axes:
        ax.legend(frameon=False)
    fig.suptitle(f"SD-19 dataset-replay feasibility screen · Mean ± seed SD · n={len(seeds)}")
    save(fig, output, "sd19-validation-and-growth")
    write_csv(output / "figure_statistics.csv", stats)
    return gate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(analyze(args.archive), indent=2))


if __name__ == "__main__":
    main()
