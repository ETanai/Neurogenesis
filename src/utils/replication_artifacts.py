"""MLflow-independent local artifact writer and campaign failure registry.

Implements the P0 required artifact contract in ``docs/replication_gap_closure_plan.md``
so every launched experiment run (including failures) produces an auditable local
directory under ``outputs/replication/<campaign_id>/<run_id>/``.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import os
import platform
import resource
import subprocess
import traceback
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf


EVALUATION_TRAJECTORY_FIELDS = [
    "run_id",
    "condition",
    "seed",
    "step",
    "new_class",
    "evaluated_class",
    "learned_status",
    "depth",
    "split",
    "sample_count",
    "mean_mse",
    "max_mse",
    "std_mse",
    "foreground_mse",
]

GROWTH_TRAJECTORY_FIELDS = [
    "run_id",
    "seed",
    "class_id",
    "depth",
    "round",
    "width_before",
    "width_after",
    "nodes_requested",
    "nodes_accepted",
    "threshold",
    "initial_outliers",
    "final_outliers",
    "allowed_outliers",
    "initial_mse",
    "final_mse",
    "plasticity_updates",
    "stability_updates",
    "next_layer_updates",
    "stop_reason",
    "budget_exhausted",
    "unresolved_outliers",
]

REPLAY_DIAGNOSTICS_FIELDS = [
    "run_id",
    "step",
    "replay_class",
    "real_count",
    "generated_count",
    "latent_mean_error",
    "covariance_error",
    "cov_condition",
    "round_trip_error",
    "nearest_neighbor_mean",
    "nearest_neighbor_p95",
    "generated_diversity",
    "real_error_p50",
    "real_error_p95",
    "generated_error_p50",
    "generated_error_p95",
]

QUALITATIVE_MANIFEST_FIELDS = [
    "figure",
    "row",
    "column",
    "condition",
    "seed",
    "dataset_split",
    "class_id",
    "source_index",
    "input_sha256",
    "curriculum_step",
    "last_learned_class",
    "depth",
    "architecture_widths",
    "full_mse",
    "foreground_mse",
    "input_path",
    "output_path",
    "checkpoint_path",
    "checkpoint_sha256",
    "config_sha256",
    "git_commit",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo_root: Path | None = None) -> dict[str, Any]:
    cwd = repo_root or Path(__file__).resolve().parents[2]
    commit = "unknown"
    dirty = False
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        status = (
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        dirty = bool(status)
    except Exception:
        pass
    return {"git_commit": commit, "git_dirty": dirty}


_TRACKED_SOURCE_SCRIPTS = (
    "scripts/run_experiments.py",
    "scripts/run_paper_config.py",
    "scripts/evaluate_replication_test.py",
    "scripts/analyze_replication_campaign.py",
    "scripts/run_gpu_router_campaign.py",
)


def training_source_sha256(repo_root: Path | None = None) -> str:
    """Compute a deterministic SHA-256 digest over training modules, configs, and runners."""
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    files: list[Path] = []
    src_dir = root / "src"
    if src_dir.is_dir():
        files.extend(sorted(p for p in src_dir.rglob("*.py") if p.is_file()))
    config_dir = root / "config"
    if config_dir.is_dir():
        files.extend(sorted(p for p in config_dir.rglob("*.yaml") if p.is_file()))
    for rel in _TRACKED_SOURCE_SCRIPTS:
        candidate = root / rel
        if candidate.is_file():
            files.append(candidate)

    h = hashlib.sha256()
    seen: set[Path] = set()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        rel_posix = path.relative_to(root).as_posix()
        h.update(rel_posix.encode("utf-8"))
        h.update(b"\0")
        with resolved.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


def _current_process_rss_bytes() -> int | None:
    """Read current Linux resident set size (VmRSS) from /proc/self/status in bytes."""
    status_path = Path("/proc/self/status")
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def uses_cuda_device(device_spec: Any) -> bool:
    """Return True only when CUDA is available and the configured device targets CUDA."""
    if not torch.cuda.is_available():
        return False
    req = str(device_spec or "auto").strip().lower()
    if req in {"", "auto"}:
        return True
    return req.startswith("cuda")


def reset_cuda_peak_memory() -> None:
    """Flush idle cache and reset CUDA peak memory counters before a condition run."""
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    count = int(torch.cuda.device_count())
    if count > 0:
        for idx in range(count):
            torch.cuda.reset_peak_memory_stats(idx)
    else:
        torch.cuda.reset_peak_memory_stats()


def restore_dataset_location(data_cfg: DictConfig) -> None:
    """Repoint an archived config to the dataset cache on the current machine."""
    env_var = {"mnist": "MNIST_DATA_DIR", "sd19": "SD19_DATA_DIR"}.get(data_cfg.name)
    if env_var and (location := os.environ.get(env_var)):
        data_cfg.data_dir = location
        return
    if data_cfg.name == "mnist" and not Path(str(data_cfg.data_dir)).exists():
        default_dir = Path(__file__).resolve().parents[2] / "data" / "MNIST"
        if (default_dir / "MNIST" / "raw").is_dir():
            data_cfg.data_dir = str(default_dir)


def _run_relative_path(path: str | Path, run_dir: Path) -> str:
    resolved = Path(path).resolve()
    root = run_dir.resolve()
    return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else str(path)


def collect_environment_info() -> dict[str, Any]:
    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "numpy": np.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    for pkg in ("torchvision", "pytorch_lightning", "mlflow", "hydra"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            versions[pkg] = None

    cuda_avail = torch.cuda.is_available()
    hardware = {
        "os": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cuda_available": cuda_avail,
        "gpu_model": torch.cuda.get_device_name(0) if cuda_avail else None,
        "gpu_count": torch.cuda.device_count() if cuda_avail else 0,
    }
    return {"versions": versions, "hardware": hardware}


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))


def _json_safe(value: Any) -> Any:
    """Recursively convert tensors, numpy arrays/scalars, and Paths to JSON-safe values."""
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, set):
        return [_json_safe(v) for v in sorted(value, key=str)]
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_evaluation_trajectory_rows(
    *,
    run_id: str,
    condition: str,
    seed: int,
    cfg: DictConfig,
    eval_records: Sequence[Mapping[str, Any]],
    dataset_manifest: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    base_classes = [int(c) for c in cfg.experiment.get("base_classes", [])]
    inc_classes = [int(c) for c in cfg.experiment.get("incremental_classes", [])]
    full_order = base_classes + inc_classes
    per_class_val_counts = (
        (dataset_manifest or {}).get("per_class_counts", {}).get("val", {})
        if isinstance(dataset_manifest, Mapping)
        else {}
    )
    rows: list[dict[str, Any]] = []
    for rec in eval_records:
        step = int(rec.get("step", len(base_classes)))
        learned_classes = full_order[:step] if step <= len(full_order) else full_order
        if "new_class" in rec and rec["new_class"] != "":
            new_class = rec["new_class"]
        else:
            new_class = (
                learned_classes[-1]
                if step > len(base_classes) and learned_classes
                else (base_classes[-1] if base_classes else "")
            )
        scope = str(rec.get("scope", "class"))
        raw_cls = rec.get("class_id", "")
        evaluated_class = "aggregate" if scope == "aggregate" or raw_cls == "" else int(raw_cls)
        if evaluated_class == "aggregate":
            learned_status = "aggregate"
            sample_count = sum(int(per_class_val_counts.get(str(c), 0)) for c in learned_classes)
        else:
            if "learned_status" in rec and rec["learned_status"]:
                learned_status = str(rec["learned_status"])
            else:
                learned_status = "learned" if int(evaluated_class) in learned_classes else "unlearned"
            sample_count = int(per_class_val_counts.get(str(evaluated_class), 0))
        rows.append(
            {
                "run_id": run_id,
                "condition": condition,
                "seed": int(seed),
                "step": step,
                "new_class": new_class,
                "evaluated_class": evaluated_class,
                "learned_status": learned_status,
                "depth": int(rec.get("layer", 0)),
                "split": str(rec.get("split", "val")),
                "sample_count": sample_count,
                "mean_mse": rec.get("mean"),
                "max_mse": rec.get("max"),
                "std_mse": rec.get("std"),
                "foreground_mse": rec.get("foreground_mse", ""),
            }
        )
    return rows


def build_growth_trajectory_rows(
    *,
    run_id: str,
    seed: int,
    growth_reports: Mapping[Any, Any] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not growth_reports:
        return rows
    for class_key, class_report in sorted(growth_reports.items(), key=lambda item: int(item[0])):
        class_id = int(class_key)
        levels = class_report.get("levels", []) if isinstance(class_report, Mapping) else []
        if isinstance(levels, Mapping):
            level_iter = sorted(levels.items(), key=lambda item: int(item[0]))
        else:
            level_iter = [
                (int(ld.get("level", idx)), ld)
                for idx, ld in enumerate(levels)
                if isinstance(ld, Mapping)
            ]
        for level_key, level_data in level_iter:
            depth = int(level_key)
            rounds = level_data.get("rounds", []) if isinstance(level_data, Mapping) else []
            stop_reason = level_data.get("stop_reason", "")
            budget_exhausted = bool(level_data.get("budget_exhausted", False))
            unresolved = bool(level_data.get("unresolved_outliers", False))
            if rounds:
                for r_idx, r_data in enumerate(rounds, start=1):
                    rows.append(
                        {
                            "run_id": run_id,
                            "seed": int(seed),
                            "class_id": class_id,
                            "depth": depth,
                            "round": int(r_data.get("round", r_idx)),
                            "width_before": r_data.get("size_before", level_data.get("initial_size", level_data.get("width_before"))),
                            "width_after": r_data.get("size_after", level_data.get("final_size", level_data.get("width_after"))),
                            "nodes_requested": r_data.get("nodes_requested", r_data.get("nodes_added", 0)),
                            "nodes_accepted": r_data.get("nodes_added", r_data.get("nodes_accepted", 0)),
                            "threshold": r_data.get("threshold", level_data.get("threshold")),
                            "initial_outliers": r_data.get("outliers_before", level_data.get("initial_outliers")),
                            "final_outliers": r_data.get("outliers_after", level_data.get("final_outliers")),
                            "allowed_outliers": r_data.get("max_outliers", level_data.get("max_outliers", level_data.get("allowed_outliers"))),
                            "initial_mse": r_data.get("loss_before", level_data.get("initial_loss", level_data.get("initial_mse", ""))),
                            "final_mse": r_data.get("loss_after", level_data.get("final_loss", level_data.get("final_mse", ""))),
                            "plasticity_updates": r_data.get("plasticity_updates", level_data.get("plasticity_updates", 0)),
                            "stability_updates": r_data.get("stability_updates", level_data.get("stability_updates", 0)),
                            "next_layer_updates": r_data.get("next_layer_updates", level_data.get("next_layer_updates", 0)),
                            "stop_reason": stop_reason,
                            "budget_exhausted": budget_exhausted,
                            "unresolved_outliers": unresolved,
                        }
                    )
            else:
                rows.append(
                    {
                        "run_id": run_id,
                        "seed": int(seed),
                        "class_id": class_id,
                        "depth": depth,
                        "round": 0,
                        "width_before": level_data.get("initial_size", level_data.get("width_before")),
                        "width_after": level_data.get("final_size", level_data.get("width_after")),
                        "nodes_requested": level_data.get("nodes_requested", level_data.get("nodes_added", 0)),
                        "nodes_accepted": level_data.get("nodes_added", level_data.get("nodes_accepted", 0)),
                        "threshold": level_data.get("threshold"),
                        "initial_outliers": level_data.get("initial_outliers"),
                        "final_outliers": level_data.get("final_outliers"),
                        "allowed_outliers": level_data.get("max_outliers", level_data.get("allowed_outliers")),
                        "initial_mse": level_data.get("initial_loss", level_data.get("initial_mse", "")),
                        "final_mse": level_data.get("final_loss", level_data.get("final_mse", "")),
                        "plasticity_updates": level_data.get("plasticity_updates", 0),
                        "stability_updates": level_data.get("stability_updates", 0),
                        "next_layer_updates": level_data.get("next_layer_updates", 0),
                        "stop_reason": stop_reason,
                        "budget_exhausted": budget_exhausted,
                        "unresolved_outliers": unresolved,
                    }
                )
    return rows


def build_replay_diagnostics_rows(
    *,
    run_id: str,
    replay: Any,
    learned_classes: Sequence[int],
    replay_diagnostics: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if replay_diagnostics:
        for rec in replay_diagnostics:
            rows.append(
                {
                    "run_id": run_id,
                    "step": int(rec.get("step", len(learned_classes))),
                    "replay_class": int(rec.get("replay_class", -1)),
                    "real_count": int(rec.get("real_count", 0)),
                    "generated_count": int(rec.get("generated_count", 0)),
                    "latent_mean_error": rec.get("latent_mean_error", ""),
                    "covariance_error": rec.get("covariance_error", ""),
                    "cov_condition": rec.get("cov_condition", ""),
                    "round_trip_error": rec.get("round_trip_error", ""),
                    "nearest_neighbor_mean": rec.get("nearest_neighbor_mean", ""),
                    "nearest_neighbor_p95": rec.get("nearest_neighbor_p95", ""),
                    "generated_diversity": rec.get("generated_diversity", ""),
                    "real_error_p50": rec.get("real_error_p50", ""),
                    "real_error_p95": rec.get("real_error_p95", ""),
                    "generated_error_p50": rec.get("generated_error_p50", ""),
                    "generated_error_p95": rec.get("generated_error_p95", ""),
                }
            )
        return rows
    if replay is None or not hasattr(replay, "describe"):
        return rows
    desc = replay.describe()
    step = len(learned_classes)
    for cls_key, stats in sorted(desc.items(), key=lambda item: int(item[0])):
        rows.append(
            {
                "run_id": run_id,
                "step": step,
                "replay_class": int(cls_key),
                "real_count": int(stats.get("count", 0)),
                "generated_count": int(stats.get("generated_count", 0)),
                "latent_mean_error": stats.get("latent_mean_error", ""),
                "covariance_error": stats.get("covariance_error", ""),
                "cov_condition": stats.get("cov_condition", ""),
                "round_trip_error": stats.get("roundtrip_mean", ""),
                "nearest_neighbor_mean": stats.get("pixel_nn_mean", ""),
                "nearest_neighbor_p95": stats.get("pixel_nn_p95", ""),
                "generated_diversity": stats.get("latent_var_mean", ""),
                "real_error_p50": stats.get("real_error_p50", ""),
                "real_error_p95": stats.get("real_error_p95", ""),
                "generated_error_p50": stats.get("generated_error_p50", ""),
                "generated_error_p95": stats.get("generated_error_p95", ""),
            }
        )
    return rows


def _render_single_run_recon_png(
    *,
    out_path: Path,
    title: str,
    inputs: Sequence[np.ndarray],
    recons: Sequence[np.ndarray],
    col_labels: Sequence[str],
) -> None:
    if not inputs:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_cols = len(inputs)
    fig, axes = plt.subplots(2, n_cols, figsize=(max(4.0, 1.8 * n_cols), 3.6), squeeze=False)
    for col_idx, (inp, rec, col_lbl) in enumerate(zip(inputs, recons, col_labels)):
        axes[0][col_idx].imshow(inp, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0][col_idx].set_title(col_lbl, fontsize=9)
        axes[0][col_idx].set_xticks([])
        axes[0][col_idx].set_yticks([])
        axes[1][col_idx].imshow(rec, cmap="gray", vmin=0.0, vmax=1.0)
        axes[1][col_idx].set_xticks([])
        axes[1][col_idx].set_yticks([])
    axes[0][0].set_ylabel("Input", fontsize=9)
    axes[1][0].set_ylabel("Recon", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def build_qualitative_manifest_rows(
    *,
    run_id: str,
    condition: str,
    seed: int,
    cfg: DictConfig,
    result: Mapping[str, Any],
    checkpoint_paths: Mapping[str, str],
    config_sha256: str,
    git_commit: str,
    run_dir: Path | None = None,
) -> list[dict[str, Any]]:
    dm = result.get("datamodule")
    model = result.get("model")
    if dm is None or model is None:
        return []
    base_classes = [int(c) for c in cfg.experiment.get("base_classes", [])]
    inc_classes = [int(c) for c in cfg.experiment.get("incremental_classes", [])]
    all_classes = base_classes + inc_classes
    last_class = all_classes[-1] if all_classes else -1
    step = len(all_classes)
    widths_json = json.dumps([int(w) for w in model.hidden_sizes], separators=(",", ":"))
    top_depth = len(model.hidden_sizes) - 1
    final_ckpt = checkpoint_paths.get("final") or checkpoint_paths.get(f"step_{step:02d}") or ""
    ckpt_hash = sha256_file(final_ckpt) or ""

    rows: list[dict[str, Any]] = []
    input_imgs: list[np.ndarray] = []
    recon_imgs: list[np.ndarray] = []
    col_labels: list[str] = []
    rel_out = f"figures/reconstructions_step_{step}.png"
    device = next(model.parameters()).device
    was_training = bool(getattr(model, "training", False))
    model.eval()
    with torch.no_grad():
        for cls in all_classes:
            try:
                subset = dm.get_class_dataset(cls, split="val")
                if len(subset) == 0:
                    continue
                sample = subset[0]
                img = sample[0] if isinstance(sample, (tuple, list)) else sample
                source_index = int(subset.indices[0]) if hasattr(subset, "indices") else 0
                img_t = img.float().to(device)
                flat = img_t.view(1, -1)
                recon = model.forward_partial(flat, top_depth)
                full_mse = float(((recon - flat) ** 2).mean().item())
                mask = flat > 0.1
                fg_mse = (
                    float(((recon - flat).pow(2)[mask]).mean().item())
                    if bool(mask.any())
                    else float("nan")
                )
                img_np = img_t.detach().cpu().squeeze().numpy()
                if img_np.ndim == 1:
                    side = int(round(img_np.size ** 0.5))
                    img_np = img_np.reshape(side, side)
                rec_np = np.clip(recon.detach().cpu().numpy().reshape(img_np.shape), 0.0, 1.0)
                input_imgs.append(img_np)
                recon_imgs.append(rec_np)
                col_labels.append(f"Class {cls}")

                img_bytes = np.ascontiguousarray(img_t.detach().cpu().numpy()).tobytes()
                rows.append(
                    {
                        "figure": "planned_reconstruction_grid",
                        "row": condition,
                        "column": f"class_{cls}",
                        "condition": condition,
                        "seed": int(seed),
                        "dataset_split": "val",
                        "class_id": int(cls),
                        "source_index": source_index,
                        "input_sha256": sha256_bytes(img_bytes),
                        "curriculum_step": step,
                        "last_learned_class": last_class,
                        "depth": top_depth,
                        "architecture_widths": widths_json,
                        "full_mse": full_mse,
                        "foreground_mse": fg_mse,
                        "input_path": f"val/class_{cls}/index_{source_index}",
                        "output_path": rel_out,
                        "checkpoint_path": _run_relative_path(final_ckpt, run_dir) if final_ckpt else "",
                        "checkpoint_sha256": ckpt_hash,
                        "config_sha256": config_sha256,
                        "git_commit": git_commit,
                    }
                )
            except Exception:
                continue
    model.train(was_training)
    if run_dir is not None and input_imgs:
        _render_single_run_recon_png(
            out_path=run_dir / rel_out,
            title=f"{condition} (seed {seed}, step {step})",
            inputs=input_imgs,
            recons=recon_imgs,
            col_labels=col_labels,
        )
    return rows


def render_matched_qualitative_grid(
    campaign_dir: Path,
    *,
    seed: int | None = None,
    output_png: Path | None = None,
    output_csv: Path | None = None,
    optimized_ndl_ckpt: Path | None = None,
) -> tuple[Path, Path]:
    """Render matched multi-row x 6-column reconstruction PNG and manifest from campaign checkpoints."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from models.ng_autoencoder import NGAutoEncoder
    from scripts.run_experiments import _instantiate_datamodule

    campaign_dir = campaign_dir.expanduser().resolve()
    manifest_file = campaign_dir / "campaign_manifest.json"
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Missing campaign_manifest.json in {campaign_dir}")
    campaign_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    runs_summary = campaign_manifest.get("runs") or []
    completed = [r for r in runs_summary if r.get("status") == "completed"]
    if not completed:
        raise ValueError(f"No completed runs found in {campaign_dir}")

    available_seeds = sorted({int(r["seed"]) for r in completed})
    chosen_seed = int(seed if seed is not None else available_seeds[0])
    by_cond: dict[str, Path] = {
        str(r["condition"]): campaign_dir / str(r["run_id"])
        for r in completed
        if int(r["seed"]) == chosen_seed
    }
    if not by_cond:
        raise ValueError(f"No completed runs found for seed {chosen_seed} in {campaign_dir}")

    row_specs: list[tuple[str, str, Path, str]] = []
    # Base model row from first available run (prefer ndl_intrinsic)
    base_cond = next(
        (c for c in ("ndl_intrinsic", "ndl_dataset_oracle", "ndl_no_replay") if c in by_cond),
        next(iter(by_cond)),
    )
    row_specs.append(("Base model", "base", by_cond[base_cond], "base"))
    for cond_key, label in (
        ("cl_no_replay", "CL, no replay"),
        ("ndl_no_replay", "NDL, no replay"),
        ("cl_dataset_oracle", "CL + original data"),
        ("ndl_dataset_oracle", "NDL + original data"),
        ("cl_intrinsic", "CL + intrinsic replay"),
        ("ndl_intrinsic", "NDL + intrinsic replay"),
    ):
        if cond_key in by_cond:
            row_specs.append((label, cond_key, by_cond[cond_key], "final"))

    # Use reference run config to build deterministic validation split & sample columns
    ref_dir = row_specs[0][2]
    ref_cfg = OmegaConf.load(ref_dir / "resolved_config.yaml")
    restore_dataset_location(ref_cfg.data)
    ref_manifest = json.loads((ref_dir / "run_manifest.json").read_text(encoding="utf-8"))
    dm = _instantiate_datamodule(ref_cfg.data, ref_cfg.model)
    recorded_splits = (ref_manifest.get("dataset_manifest") or {}).get("split_sha256")
    if recorded_splits and dm.dataset_manifest()["split_sha256"] != recorded_splits:
        raise ValueError("Qualitative grid dataset splits differ from the archived run")

    class_order = [int(c) for c in ref_manifest.get("class_order", [])]
    if not class_order:
        class_order = [int(c) for c in ref_cfg.experiment.base_classes] + [
            int(c) for c in ref_cfg.experiment.incremental_classes
        ]

    # Build up to 6 canonical columns (Base 1, Base 7, Early, Mid, Late, + 95th-pct Hard case)
    fixed_slots: list[tuple[str, int, int]] = []
    used_pairs: set[tuple[int, int]] = set()
    slot_candidates: list[tuple[str, int]] = []
    if len(class_order) >= 2:
        slot_candidates.append((f"Base {class_order[0]}", class_order[0]))
        slot_candidates.append((f"Base {class_order[1]}", class_order[1]))
    elif class_order:
        slot_candidates.append((f"Base {class_order[0]}", class_order[0]))
    if len(class_order) >= 3:
        slot_candidates.append((f"Early {class_order[2]}", class_order[2]))
    if len(class_order) >= 6:
        slot_candidates.append((f"Middle {class_order[5]}", class_order[5]))
    if len(class_order) >= 10:
        slot_candidates.append((f"Late {class_order[-1]}", class_order[-1]))
    elif len(class_order) >= 4:
        slot_candidates.append((f"Late {class_order[-1]}", class_order[-1]))

    for col_name, cls in slot_candidates:
        subset = dm.get_class_dataset(cls, split="val")
        if len(subset) > 0:
            src_idx = int(subset.indices[0]) if hasattr(subset, "indices") else 0
            fixed_slots.append((col_name, cls, src_idx))
            used_pairs.add((cls, src_idx))

    # Load base checkpoint to pick deterministic 95th-percentile hard case on validation split
    base_ckpt_path = ref_dir / "checkpoints" / "base.pt"
    if not base_ckpt_path.is_file():
        raise FileNotFoundError(f"Missing base checkpoint at {base_ckpt_path}")
    base_payload = torch.load(base_ckpt_path, map_location="cpu", weights_only=True)
    base_widths = [int(w) for w in base_payload.get("hidden_sizes", ref_cfg.model.hidden_sizes)]
    base_model = NGAutoEncoder(
        input_dim=int(ref_cfg.model.input_dim),
        hidden_sizes=base_widths,
        activation=ref_cfg.model.activation,
        activation_latent=ref_cfg.model.activation_latent,
        activation_last=ref_cfg.model.activation_last,
    )
    base_model.load_state_dict(base_payload["state_dict"], strict=True)
    base_model.eval()
    base_top = len(base_widths) - 1

    scored_candidates: list[tuple[float, int, int, torch.Tensor]] = []
    with torch.no_grad():
        for cls in class_order:
            subset = dm.get_class_dataset(cls, split="val")
            for pos in range(len(subset)):
                src_idx = int(subset.indices[pos]) if hasattr(subset, "indices") else pos
                item = subset[pos]
                img = item[0] if isinstance(item, (tuple, list)) else item
                flat = img.float().view(1, -1)
                rec = base_model.forward_partial(flat, base_top)
                err = float(((rec - flat) ** 2).mean().item())
                scored_candidates.append((err, cls, src_idx, img.float()))
    scored_candidates.sort(key=lambda tup: tup[0])
    hard_pos = min(len(scored_candidates) - 1, max(0, int(0.95 * (len(scored_candidates) - 1))))
    hard_err, hard_cls, hard_idx, _ = scored_candidates[hard_pos]
    fixed_slots.append((f"Hard {hard_cls} (p95)", hard_cls, hard_idx))

    # Materialize input images for all chosen columns
    slot_tensors: list[tuple[str, int, int, torch.Tensor, np.ndarray]] = []
    val_lookup: dict[tuple[int, int], torch.Tensor] = {
        (cls, src_idx): img for (_, cls, src_idx, img) in scored_candidates
    }
    for col_name, cls, src_idx in fixed_slots:
        img_t = val_lookup[(cls, src_idx)]
        img_np = img_t.detach().cpu().squeeze().numpy()
        if img_np.ndim == 1:
            side = int(round(img_np.size ** 0.5))
            img_np = img_np.reshape(side, side)
        slot_tensors.append((col_name, cls, src_idx, img_t, img_np))

    grid_rows: list[tuple[str, list[np.ndarray]]] = [
        ("Input", [s[4] for s in slot_tensors])
    ]
    manifest_rows: list[dict[str, Any]] = []
    png_target = (output_png or (campaign_dir / "planned_reconstruction_grid.png")).expanduser().resolve()
    csv_target = (output_csv or (campaign_dir / "qualitative_manifest.csv")).expanduser().resolve()

    def _eval_ckpt(row_label: str, cond_key: str, ckpt_path: Path, run_manifest: Mapping[str, Any], cfg_obj) -> None:
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        widths = [int(w) for w in payload.get("hidden_sizes", run_manifest.get("final_widths", []))]
        mdl = NGAutoEncoder(
            input_dim=int(cfg_obj.model.input_dim),
            hidden_sizes=widths,
            activation=cfg_obj.model.activation,
            activation_latent=cfg_obj.model.activation_latent,
            activation_last=cfg_obj.model.activation_last,
        )
        mdl.load_state_dict(payload["state_dict"], strict=True)
        mdl.eval()
        top_depth = len(widths) - 1
        widths_json = json.dumps(widths, separators=(",", ":"))
        ckpt_sha = sha256_file(ckpt_path) or ""
        step_val = len(payload.get("learned", payload.get("base_classes", []))) or len(class_order)
        last_cls = int((payload.get("learned") or class_order)[-1])
        row_imgs: list[np.ndarray] = []
        with torch.no_grad():
            for col_name, cls, src_idx, img_t, img_np in slot_tensors:
                flat = img_t.view(1, -1)
                rec = mdl.forward_partial(flat, top_depth)
                full_mse = float(((rec - flat) ** 2).mean().item())
                mask = flat > 0.1
                fg_mse = float(((rec - flat).pow(2)[mask]).mean().item()) if bool(mask.any()) else float("nan")
                rec_np = np.clip(rec.detach().cpu().numpy().reshape(img_np.shape), 0.0, 1.0)
                row_imgs.append(rec_np)
                img_bytes = np.ascontiguousarray(img_t.detach().cpu().numpy()).tobytes()
                manifest_rows.append(
                    {
                        "figure": "planned_reconstruction_grid",
                        "row": row_label,
                        "column": col_name,
                        "condition": cond_key,
                        "seed": chosen_seed,
                        "dataset_split": "val",
                        "class_id": cls,
                        "source_index": src_idx,
                        "input_sha256": sha256_bytes(img_bytes),
                        "curriculum_step": step_val,
                        "last_learned_class": last_cls,
                        "depth": top_depth,
                        "architecture_widths": widths_json,
                        "full_mse": full_mse,
                        "foreground_mse": fg_mse,
                        "input_path": f"val/class_{cls}/index_{src_idx}",
                        "output_path": str(png_target),
                        "checkpoint_path": str(ckpt_path),
                        "checkpoint_sha256": ckpt_sha,
                        "config_sha256": str(run_manifest.get("config_sha256", "")),
                        "git_commit": str(run_manifest.get("git_commit", "")),
                    }
                )
        grid_rows.append((row_label, row_imgs))

    for row_label, cond_key, r_dir, ckpt_kind in row_specs:
        rm = json.loads((r_dir / "run_manifest.json").read_text(encoding="utf-8"))
        rcfg = OmegaConf.load(r_dir / "resolved_config.yaml")
        ckpt_p = r_dir / "checkpoints" / f"{ckpt_kind}.pt"
        expected_sha = ((rm.get("checkpoints") or {}).get("sha256") or {}).get(ckpt_kind)
        actual_sha = sha256_file(ckpt_p)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {r_dir.name}/{ckpt_kind}.pt: {actual_sha} != {expected_sha}"
            )
        _eval_ckpt(row_label, cond_key, ckpt_p, rm, rcfg)

    if optimized_ndl_ckpt is not None and Path(optimized_ndl_ckpt).is_file():
        _eval_ckpt("Optimized NDL", "optimized_ndl", Path(optimized_ndl_ckpt), ref_manifest, ref_cfg)

    n_rows = len(grid_rows)
    n_cols = len(slot_tensors)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(max(6.0, 1.8 * n_cols), max(4.0, 1.35 * n_rows)), squeeze=False)
    for r_idx, (r_label, imgs_row) in enumerate(grid_rows):
        for c_idx in range(n_cols):
            ax = axes[r_idx][c_idx]
            ax.imshow(imgs_row[c_idx], cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(slot_tensors[c_idx][0], fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(r_label, rotation=0, labelpad=48, ha="right", va="center", fontsize=8)
    fig.suptitle(f"Matched Qualitative Reconstruction Grid (seed {chosen_seed})", fontsize=11)
    fig.tight_layout(rect=[0.08, 0, 1, 0.96])
    png_target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_target, dpi=160, bbox_inches="tight")
    plt.close(fig)

    _write_csv(csv_target, manifest_rows, QUALITATIVE_MANIFEST_FIELDS)
    return png_target, csv_target


def write_run_artifacts(
    *,
    run_dir: Path,
    campaign_id: str,
    run_id: str,
    condition: str,
    seed: int,
    cfg: DictConfig,
    status: str,
    started_at: str,
    completed_at: str,
    elapsed_seconds: float,
    result: Mapping[str, Any] | None = None,
    error: BaseException | None = None,
    paired_run_id: str | None = None,
    source_ndl_run_id: str | None = None,
    evidence_tier: str = "confirmatory",
    stdout_text: str = "",
    stderr_text: str = "",
    source_git: Mapping[str, Any] | None = None,
    rss_start_bytes: int | None = None,
    shared_process_condition_index: int | None = None,
) -> dict[str, Any]:
    """Write all P0 required per-run artifact files into ``run_dir``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)

    resolved_yaml = OmegaConf.to_yaml(cfg, resolve=True)
    config_path = run_dir / "resolved_config.yaml"
    config_path.write_text(resolved_yaml, encoding="utf-8")
    config_sha = sha256_bytes(resolved_yaml.encode("utf-8"))

    env_info = collect_environment_info()
    git = git_info() if source_git is None else dict(source_git)
    source_sha = str(git.get("source_sha256") or training_source_sha256())
    git.setdefault("source_sha256", source_sha)
    _write_json(run_dir / "environment.json", {**env_info, **git})

    (run_dir / "stdout.log").write_text(stdout_text, encoding="utf-8")
    (run_dir / "stderr.log").write_text(stderr_text, encoding="utf-8")

    tb_text = (
        "".join(traceback.format_exception(type(error), error, error.__traceback__))
        if error is not None
        else None
    )

    dataset_manifest = (result or {}).get("dataset_manifest") or {}
    _write_json(run_dir / "dataset_manifest.json", dataset_manifest)

    eval_records = (result or {}).get("eval_records") or []
    eval_rows = build_evaluation_trajectory_rows(
        run_id=run_id,
        condition=condition,
        seed=seed,
        cfg=cfg,
        eval_records=eval_records,
        dataset_manifest=dataset_manifest,
    )
    _write_csv(run_dir / "evaluation_trajectory.csv", eval_rows, EVALUATION_TRAJECTORY_FIELDS)

    growth_reports = (result or {}).get("growth_reports") or {}
    growth_rows = build_growth_trajectory_rows(
        run_id=run_id,
        seed=seed,
        growth_reports=growth_reports,
    )
    _write_csv(run_dir / "growth_trajectory.csv", growth_rows, GROWTH_TRAJECTORY_FIELDS)

    base_classes = [int(c) for c in cfg.experiment.get("base_classes", [])]
    inc_classes = [int(c) for c in cfg.experiment.get("incremental_classes", [])]
    learned_classes = base_classes + inc_classes
    replay_rows = build_replay_diagnostics_rows(
        run_id=run_id,
        replay=(result or {}).get("replay"),
        learned_classes=learned_classes,
        replay_diagnostics=(result or {}).get("replay_diagnostics"),
    )
    _write_csv(run_dir / "replay_diagnostics.csv", replay_rows, REPLAY_DIAGNOSTICS_FIELDS)

    threshold_history = (result or {}).get("threshold_history") or []
    _write_json(run_dir / "threshold_history.json", threshold_history)
    optimizer_diagnostics = (result or {}).get("optimizer_diagnostics") or {}
    _write_json(run_dir / "optimizer_diagnostics.json", optimizer_diagnostics)

    checkpoint_paths = dict((result or {}).get("checkpoint_paths") or {})
    checkpoint_hashes = {k: sha256_file(v) for k, v in checkpoint_paths.items()}

    qual_rows = build_qualitative_manifest_rows(
        run_id=run_id,
        condition=condition,
        seed=seed,
        cfg=cfg,
        result=result or {},
        checkpoint_paths=checkpoint_paths,
        config_sha256=config_sha,
        git_commit=git["git_commit"],
        run_dir=run_dir,
    )
    _write_csv(run_dir / "qualitative_manifest.csv", qual_rows, QUALITATIVE_MANIFEST_FIELDS)

    training_stats = dict((result or {}).get("training_stats") or {})
    cuda_used = uses_cuda_device(cfg.training.get("device", "auto"))
    dev_req = str(cfg.training.get("device", "auto") or "auto").strip().lower()
    if cuda_used and dev_req.startswith("cuda"):
        cuda_dev = torch.device(dev_req)
        peak_cuda_allocated = int(torch.cuda.max_memory_allocated(cuda_dev))
        peak_cuda_reserved = int(torch.cuda.max_memory_reserved(cuda_dev))
    elif cuda_used:
        peak_cuda_allocated = int(torch.cuda.max_memory_allocated())
        peak_cuda_reserved = int(torch.cuda.max_memory_reserved())
    else:
        peak_cuda_allocated = None
        peak_cuda_reserved = None
    rss_end = _current_process_rss_bytes()
    resource_metrics = {
        "run_id": run_id,
        "condition": condition,
        "seed": int(seed),
        "wall_seconds": float(elapsed_seconds),
        "pretrain_wall_seconds": float(training_stats.get("pretrain_wall_seconds", 0.0)),
        "incremental_training_wall_seconds": float(training_stats.get("incremental_training_wall_seconds", 0.0)),
        "threshold_wall_seconds": float(training_stats.get("threshold_wall_seconds", 0.0)),
        "plasticity_wall_seconds": float(training_stats.get("plasticity_wall_seconds", 0.0)),
        "stability_wall_seconds": float(training_stats.get("stability_wall_seconds", 0.0)),
        "next_layer_wall_seconds": float(training_stats.get("next_layer_wall_seconds", 0.0)),
        "global_coupling_wall_seconds": float(training_stats.get("global_coupling_wall_seconds", 0.0)),
        "replay_refresh_wall_seconds": float(training_stats.get("replay_refresh_wall_seconds", 0.0)),
        "replay_fit_wall_seconds": float(training_stats.get("replay_fit_wall_seconds", 0.0)),
        "eval_wall_seconds": float(training_stats.get("eval_wall_seconds", 0.0)),
        "total_wall_seconds": float(training_stats.get("total_wall_seconds", elapsed_seconds)),
        "pretrain_parameter_updates": int(training_stats.get("pretrain_parameter_updates", 0)),
        "plasticity_parameter_updates": int(training_stats.get("plasticity_parameter_updates", 0)),
        "stability_parameter_updates": int(training_stats.get("stability_parameter_updates", 0)),
        "next_layer_parameter_updates": int(training_stats.get("next_layer_parameter_updates", 0)),
        "global_coupling_parameter_updates": int(training_stats.get("global_coupling_parameter_updates", 0)),
        "neurogenesis_parameter_updates": int(training_stats.get("neurogenesis_parameter_updates", 0)),
        "incremental_parameter_updates": int(training_stats.get("incremental_parameter_updates", 0)),
        "total_parameter_updates": int(training_stats.get("total_parameter_updates", 0)),
        "peak_cuda_allocated_bytes": peak_cuda_allocated,
        "peak_cuda_reserved_bytes": peak_cuda_reserved,
        "peak_process_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        "rss_start_bytes": rss_start_bytes,
        "rss_end_bytes": rss_end,
        "rss_delta_bytes": (
            int(rss_end - rss_start_bytes)
            if (rss_start_bytes is not None and rss_end is not None)
            else None
        ),
        "peak_process_rss_is_process_lifetime": True,
        "shared_process_condition_index": shared_process_condition_index,
    }
    _write_json(run_dir / "resource_metrics.json", resource_metrics)

    model = (result or {}).get("model")
    final_widths = [int(w) for w in model.hidden_sizes] if model is not None else list(cfg.model.hidden_sizes)
    param_count = int(sum(p.numel() for p in model.parameters())) if model is not None else 0

    replay_enabled = (result or {}).get("replay") is not None
    replay_mode = str(cfg.replay.get("mode", "none")).lower() if replay_enabled else "none"
    old_data_isolated = (not replay_enabled) or (
        replay_mode == "intrinsic" and bool(cfg.replay.get("reuse_previous_stats", False))
    )

    status_payload = {
        "campaign_id": campaign_id,
        "run_id": run_id,
        "condition": condition,
        "seed": int(seed),
        "status": status,
        "started_at": started_at,
        "completed_at": completed_at,
        "elapsed_seconds": float(elapsed_seconds),
        "error": repr(error) if error is not None else None,
        "traceback": tb_text,
    }
    _write_json(run_dir / "status.json", status_payload)

    run_manifest = {
        "schema_version": 1,
        "campaign_id": campaign_id,
        "run_id": run_id,
        "condition": condition,
        "evidence_tier": evidence_tier,
        "status": status,
        "failure_traceback": tb_text,
        "seed": int(seed),
        "base_classes": base_classes,
        "incremental_classes": inc_classes,
        "class_order": learned_classes,
        "paired_run_id": paired_run_id,
        "source_ndl_run_id": source_ndl_run_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "elapsed_seconds": float(elapsed_seconds),
        "git_commit": git["git_commit"],
        "git_dirty": git["git_dirty"],
        "source_sha256": source_sha,
        "resolved_config_path": config_path.name,
        "config_sha256": config_sha,
        "environment": env_info,
        "dataset_manifest": dataset_manifest,
        "final_widths": final_widths,
        "mirrored_decoder_widths": list(reversed(final_widths[:-1])) + [int(cfg.model.input_dim)],
        "parameter_count": param_count,
        "training_stats": training_stats,
        "threshold_history": threshold_history,
        "checkpoints": {
            "paths": {key: _run_relative_path(path, run_dir) for key, path in checkpoint_paths.items()},
            "sha256": checkpoint_hashes,
        },
        "replay": {
            "enabled": replay_enabled,
            "mode": replay_mode,
            "reuse_previous_stats": bool(cfg.replay.get("reuse_previous_stats", False)),
            "old_data_isolated": old_data_isolated,
        },
    }
    _write_json(run_dir / "run_manifest.json", run_manifest)
    return run_manifest


def update_campaign_manifest(
    *,
    campaign_dir: Path,
    campaign_id: str,
    config_path: Path,
    run_manifests: Sequence[Mapping[str, Any]],
    source_git: Mapping[str, Any] | None = None,
    expected_run_ids: Sequence[str] | None = None,
    partial_seed_subset: bool = False,
    expected_config_sha256: str | None = None,
) -> dict[str, Any]:
    campaign_dir.mkdir(parents=True, exist_ok=True)
    actual_config_sha256 = sha256_file(config_path)
    if expected_config_sha256 is not None and (
        not actual_config_sha256 or actual_config_sha256 != expected_config_sha256
    ):
        raise ValueError(
            f"Campaign config {config_path} drifted before manifest update: "
            f"expected SHA-256 {expected_config_sha256}, found {actual_config_sha256!r}"
        )
    completed = 0
    failed = 0
    for rm in run_manifests:
        st = str(rm.get("status", ""))
        if st == "completed":
            completed += 1
        elif st == "failed":
            failed += 1
    expected_list = [str(r) for r in expected_run_ids] if expected_run_ids is not None else None
    if expected_list is not None:
        pending = max(0, len(expected_list) - completed - failed)
        counts: dict[str, int] = {
            "completed": completed,
            "failed": failed,
            "pending": pending,
            "total": len(expected_list),
        }
    else:
        counts = {"completed": completed, "failed": failed, "total": len(run_manifests)}

    git_payload = dict(git_info() if source_git is None else source_git)
    if not git_payload.get("source_sha256"):
        git_payload["source_sha256"] = training_source_sha256()
    payload = {
        "schema_version": 1,
        "campaign_id": campaign_id,
        "config_path": _run_relative_path(config_path, campaign_dir),
        "config_sha256": actual_config_sha256,
        "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        **git_payload,
        "counts": counts,
        **(
            {
                "expected_run_ids": expected_list,
                "partial_seed_subset": bool(partial_seed_subset),
            }
            if expected_list is not None
            else {}
        ),
        "runs": [
            {
                "run_id": rm.get("run_id"),
                "condition": rm.get("condition"),
                "seed": rm.get("seed"),
                "status": rm.get("status"),
                "final_widths": rm.get("final_widths"),
                "parameter_count": rm.get("parameter_count"),
                "source_ndl_run_id": rm.get("source_ndl_run_id"),
                "failure_traceback": rm.get("failure_traceback"),
            }
            for rm in run_manifests
        ],
    }
    _write_json(campaign_dir / "campaign_manifest.json", payload)
    return payload
