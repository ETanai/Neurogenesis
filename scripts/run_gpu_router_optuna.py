"""Constrained Stage-2 Optuna hyperparameter optimization on Vast.ai via GPU Router."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any, Mapping

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from scripts.run_gpu_router_campaign import resolve_mlflow_config
from scripts.run_paper_config import REPO_ROOT, _compose_cfg, _validate_paper_run, run_from_config
from utils.replication_artifacts import sha256_file, training_source_sha256

if TYPE_CHECKING:
    from gpu_router.worker.context import TrialContext

CLAIMS_REL = "config/paper/claims.yaml"
EXPERIMENT_NAME = "optuna_ir_stage2"
RUN_NAME = "ndl_ir_optuna"

WARM_STARTS: list[dict[str, float | int]] = [
    {"stability_lr_ratio": 0.050, "plasticity_decoder_lr_ratio": 0.050, "gc_epochs": 5, "gc_lr_ratio": 0.100},
    {"stability_lr_ratio": 0.040, "plasticity_decoder_lr_ratio": 0.020, "gc_epochs": 6, "gc_lr_ratio": 0.100},
    {"stability_lr_ratio": 0.050, "plasticity_decoder_lr_ratio": 0.025, "gc_epochs": 7, "gc_lr_ratio": 0.120},
    {"stability_lr_ratio": 0.060, "plasticity_decoder_lr_ratio": 0.040, "gc_epochs": 5, "gc_lr_ratio": 0.070},
]


def _parse_bool(val: Any) -> bool:
    text = str(val).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", ""}:
        return False
    raise ValueError(f"Malformed boolean CSV value: {val!r}")


def build_trial_config(
    *,
    seed: int,
    stability_lr_ratio: float,
    plasticity_decoder_lr_ratio: float,
    gc_epochs: int,
    gc_lr_ratio: float,
    campaign_name: str = EXPERIMENT_NAME,
) -> dict[str, Any]:
    """Construct a single-run exploratory paper config with locked structural invariants."""
    overrides = [
        "data=mnist",
        "data.validation_fraction=0.1",
        "data.split_seed=20260819",
        "data.test_during_training=false",
        "experiment=mnist_incremental",
        "experiment.base_classes=[1,7]",
        "experiment.incremental_classes=[0,2,3,4,5,6,8,9]",
        "model.activation=sigmoid",
        "model.activation_latent=identity",
        "training.base_lr=0.001",
        "training.pretrain_epochs=50",
        "training.pretrain_mode=stacked_denoising",
        "training.denoising_dropout=0.1",
        "training.denoising_std=0.0",
        "training.pretrain_finetune_epochs=0",
        "experiment.threshold.percentile=0.985",
        "experiment.threshold.refresh_before_class=false",
        "experiment.regime=ndl_ir",
        "replay.enabled=true",
        "replay.mode=intrinsic",
        "replay.reuse_previous_stats=true",
        "replay.ir_sampling_mode=gaussian_full",
        "replay.sampling_mode=paper",
        "replay.per_class_batch_ratio=1.0",
        "neurogenesis.thresholds=null",
        "neurogenesis.objective_mode=paper_level_ae",
        "neurogenesis.next_layer_optimization=paper_columns",
        "neurogenesis.plasticity_new_decoder_lr_mode=full_lr",
        "neurogenesis.stability_replay_source=frozen_pre_growth",
        "neurogenesis.new_decoder_column_init_scale=1.0",
        "neurogenesis.early_stop=null",
        "neurogenesis.shape_pressure_mode=none",
        "neurogenesis.max_outlier_fraction=0.1",
        "neurogenesis.unresolved_outlier_action=record",
        "neurogenesis.plasticity_epochs=3",
        "neurogenesis.stability_epochs=11",
        "neurogenesis.next_layer_epochs=3",
        f"neurogenesis.plasticity_decoder_lr_ratio={float(plasticity_decoder_lr_ratio):.6f}",
        f"neurogenesis.stability_lr_ratio={float(stability_lr_ratio):.6f}",
        f"neurogenesis.next_layer_lr_ratio={float(stability_lr_ratio):.6f}",
        "neurogenesis.stability_replay_mode=paper",
        "neurogenesis.stability_replay_per_class_ratio=1.0",
        "neurogenesis.stability_schedule=mixed",
        "neurogenesis.growth_mode=absolute",
        "neurogenesis.absolute_new_nodes=1",
        "neurogenesis.factor_new_nodes=0.01",
        "neurogenesis.max_nodes_per_class=[20,20,20,20]",
        "neurogenesis.max_nodes_stream=null",
        "neurogenesis.global_coupling.enabled=true",
        "neurogenesis.global_coupling.trigger=after_class",
        f"neurogenesis.global_coupling.epochs={int(gc_epochs)}",
        f"neurogenesis.global_coupling.lr_ratio={float(gc_lr_ratio):.6f}",
        "neurogenesis.global_coupling.scope=all",
        "neurogenesis.global_coupling.replay=stability",
    ]
    return {
        "description": "Constrained Stage-2 Optuna IR trial (split == val only).",
        "evidence_tier": "exploratory",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": int(seed), "strategy": "sequential"},
        "claims_file": CLAIMS_REL,
        "mlflow": {"experiment_name": campaign_name, "run_name_prefix": campaign_name},
        "runs": [
            {
                "name": RUN_NAME,
                "description": "Optuna Stage-2 constrained IR run.",
                "overrides": overrides,
            }
        ],
    }


def compute_trial_metrics(run_dir: Path, manifest: Mapping[str, Any]) -> dict[str, float]:
    """Compute validation macro/foreground MSE, forgetting, quota-stop, and penalized objective."""
    class_order = [int(c) for c in manifest["class_order"]]
    base_count = len(manifest["base_classes"])
    last_step = len(class_order)
    top_depth = len(manifest["final_widths"]) - 1

    learned: dict[int, dict[int, float]] = {}
    final_class_mse: dict[int, float] = {}
    final_class_fg_mse: dict[int, float] = {}

    with (run_dir / "evaluation_trajectory.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] != "val" or row["evaluated_class"] == "aggregate":
                continue
            step = int(row["step"])
            depth = int(row["depth"])
            if depth != top_depth or row["learned_status"] != "learned":
                continue
            digit = int(row["evaluated_class"])
            mse = float(row["mean_mse"])
            learned.setdefault(digit, {})[step] = mse
            if step == last_step:
                final_class_mse[digit] = mse
                final_class_fg_mse[digit] = float(row["foreground_mse"])

    if set(final_class_mse) != set(class_order):
        raise ValueError(f"{manifest['run_id']} missing final class MSE entries: {set(class_order) - set(final_class_mse)}")

    forgetting_vals: list[float] = []
    for idx, digit in enumerate(class_order, start=1):
        acq = max(idx, base_count)
        hist = learned[digit]
        if set(hist) != set(range(acq, last_step + 1)):
            raise ValueError(f"Incomplete trajectory for {manifest['run_id']}, class {digit}")
        forgetting_vals.append(hist[last_step] - min(hist.values()))

    val_macro_mse = mean(final_class_mse[d] for d in class_order)
    val_fg_mse = mean(final_class_fg_mse[d] for d in class_order)
    mean_pos_forg = mean(forgetting_vals)
    max_pos_forg = max(forgetting_vals)

    # Organic growth loop termination stats
    loops: dict[tuple[int, int], list[dict[str, str]]] = defaultdict(list)
    with (run_dir / "growth_trajectory.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            loops[(int(row["class_id"]), int(row["depth"]))].append(row)

    active_loops = 0
    active_quota_stop_loops = 0
    unresolved_exhausted = 0
    for lrows in loops.values():
        lrows_sorted = sorted(lrows, key=lambda r: int(r["round"]))
        init_out = int(lrows_sorted[0]["initial_outliers"])
        allowed_out = int(lrows_sorted[-1]["allowed_outliers"])
        nodes_acc = sum(int(r["nodes_accepted"]) for r in lrows_sorted)
        unres = _parse_bool(lrows_sorted[-1]["unresolved_outliers"])
        b_exh = _parse_bool(lrows_sorted[-1]["budget_exhausted"])
        had_demand = (init_out > allowed_out) or (nodes_acc > 0)
        if had_demand:
            active_loops += 1
            if not unres:
                active_quota_stop_loops += 1
            elif b_exh:
                unresolved_exhausted += 1

    active_quota_frac = (active_quota_stop_loops / active_loops) if active_loops > 0 else 1.0
    quota_penalty = 0.05 * max(0.0, 0.85 - active_quota_frac)
    forgetting_penalty = 2.0 * max(0.0, mean_pos_forg - 0.0040)
    penalized_score = val_macro_mse + quota_penalty + forgetting_penalty

    resources = json.loads((run_dir / "resource_metrics.json").read_text(encoding="utf-8"))
    stats = manifest.get("training_stats") or resources
    metrics: dict[str, float] = {
        "validation/macro_mse": float(val_macro_mse),
        "validation/fg_mse": float(val_fg_mse),
        "validation/mean_positive_forgetting": float(mean_pos_forg),
        "validation/max_positive_forgetting": float(max_pos_forg),
        "growth/active_quota_stop_fraction": float(active_quota_frac),
        "growth/unresolved_exhausted": float(unresolved_exhausted),
        "growth/parameter_count": float(manifest["parameter_count"]),
        "resources/wall_seconds": float(resources.get("wall_seconds", manifest.get("elapsed_seconds", 0.0))),
        "resources/total_parameter_updates": float(stats.get("total_parameter_updates", 0.0)),
        "optuna/penalized_score": float(penalized_score),
        "optuna/quota_penalty": float(quota_penalty),
        "optuna/forgetting_penalty": float(forgetting_penalty),
    }
    for idx, width in enumerate(manifest["final_widths"], start=1):
        metrics[f"growth/width_{idx}"] = float(width)
    return metrics


def train_optuna_trial(params: dict[str, Any], ctx: TrialContext, shared_state: Any) -> float:
    """GPU Router objective evaluating one Optuna sample on validation split."""
    del shared_state
    if params["require_cuda"]:
        import torch

        if not ctx.device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError(f"GPU Optuna trial requires CUDA, worker selected {ctx.device}")

    worker_source_sha = training_source_sha256(REPO_ROOT)
    expected_source_sha = params.get("source_sha256")
    if expected_source_sha and worker_source_sha != str(expected_source_sha):
        raise ValueError(
            f"Worker training source hash mismatch: {worker_source_sha} != {expected_source_sha}"
        )

    source_git = {
        "git_commit": params["commit"],
        "git_dirty": False,
        "source_sha256": worker_source_sha,
    }

    with tempfile.TemporaryDirectory(dir=ctx.staging_dir) as scratch:
        scratch_dir = Path(scratch)
        trial_cfg = build_trial_config(
            seed=int(params["seed"]),
            stability_lr_ratio=float(params["stability_lr_ratio"]),
            plasticity_decoder_lr_ratio=float(params["plasticity_decoder_lr_ratio"]),
            gc_epochs=int(params["gc_epochs"]),
            gc_lr_ratio=float(params["gc_lr_ratio"]),
            campaign_name=str(params["campaign_id"]),
        )
        cfg_path = scratch_dir / "trial_config.yaml"
        cfg_path.write_text(yaml.safe_dump(trial_cfg, sort_keys=False), encoding="utf-8")

        campaign_dir = scratch_dir / "campaign"
        campaign_dir.mkdir()
        reported: dict[str, float] = {}

        def report_run(run_dir: Path, manifest: Mapping[str, Any]) -> None:
            metrics = compute_trial_metrics(run_dir, manifest)
            reported.update(metrics)
            ctx.report(step=len(manifest["class_order"]), metrics=metrics)
            for fname in (
                "evaluation_trajectory.csv",
                "growth_trajectory.csv",
                "replay_diagnostics.csv",
                "resource_metrics.json",
                "resolved_config.yaml",
                "run_manifest.json",
            ):
                fpath = run_dir / fname
                if fpath.exists():
                    ctx.log_artifact(fpath, artifact_path=f"runs/{run_dir.name}")

        run_from_config(
            cfg_path,
            output_dir=campaign_dir,
            selected_seed=int(params["seed"]),
            device=ctx.device,
            on_run_completed=report_run,
            source_git=source_git,
        )
        return float(reported["optuna/penalized_score"])


def _export_commit(revision: str, destination: Path) -> None:
    archive_bytes = subprocess.check_output(
        [
            "git",
            "archive",
            revision,
            "--",
            "config",
            "scripts",
            "src",
            "pyproject.toml",
            "uv.lock",
            "README.md",
        ],
        cwd=REPO_ROOT,
    )
    bundle = destination.parent / "source.tar"
    bundle.write_bytes(archive_bytes)
    with tarfile.open(bundle) as archive:
        archive.extractall(destination, filter="data")
    bundle.unlink()


def _dry_validate_configs(seed: int) -> None:
    from omegaconf import OmegaConf
    from src.training.neurogenesis_trainer import NeurogenesisTrainer

    samples = list(WARM_STARTS) + [
        {"stability_lr_ratio": 0.035, "plasticity_decoder_lr_ratio": 0.010, "gc_epochs": 4, "gc_lr_ratio": 0.050},
        {"stability_lr_ratio": 0.070, "plasticity_decoder_lr_ratio": 0.050, "gc_epochs": 8, "gc_lr_ratio": 0.160},
    ]
    for idx, sample in enumerate(samples):
        trial_doc = build_trial_config(seed=seed, **sample)
        run = trial_doc["runs"][0]
        cfg = _compose_cfg(run["overrides"])
        _validate_paper_run(cfg, run_name=run["name"], allow_unresolved_record=True)
        assert str(cfg.replay.mode) == "intrinsic"
        assert bool(cfg.replay.reuse_previous_stats) is True
        assert str(cfg.neurogenesis.global_coupling.scope) == "all"
        ng = OmegaConf.to_container(cfg.neurogenesis, resolve=True)
        trainer = NeurogenesisTrainer(
            ae=None,
            ir=None,
            thresholds=ng.get("thresholds"),
            max_nodes=ng.get("max_nodes"),
            max_outliers=ng.get("max_outliers"),
            max_nodes_scope=ng.get("max_nodes_scope", "per_class"),
            max_nodes_per_class=ng.get("max_nodes_per_class"),
            max_nodes_stream=ng.get("max_nodes_stream"),
            unresolved_outlier_action=ng.get("unresolved_outlier_action", "record"),
            objective_mode=ng.get("objective_mode", "paper_level_ae"),
            plasticity_decoder_lr_ratio=ng.get("plasticity_decoder_lr_ratio", 0.01),
            plasticity_new_decoder_lr_mode=ng.get("plasticity_new_decoder_lr_mode", "decoder_ratio"),
            new_decoder_column_init_scale=ng.get("new_decoder_column_init_scale", 1.0),
            stability_lr_ratio=ng.get("stability_lr_ratio", 0.01),
            next_layer_lr_ratio=ng.get("next_layer_lr_ratio", 0.01),
            next_layer_stability_lr_ratio=ng.get("next_layer_stability_lr_ratio"),
            next_layer_optimization=ng.get("next_layer_optimization", "broad"),
            stability_replay_source=ng.get("stability_replay_source", "frozen_pre_growth"),
            global_coupling_cfg=ng.get("global_coupling"),
        )
        print(
            f"DRY-VALID sample {idx}: stab={trainer.stability_lr_ratio:.3f}, "
            f"dec={trainer.plasticity_decoder_lr_ratio:.3f}, gc={trainer.global_coupling_cfg}"
        )


def _export_trials_json(study: Any, out_path: Path) -> None:
    rows = []
    for t in study.trials:
        rows.append(
            {
                "number": t.number,
                "state": t.state.name,
                "value": t.value,
                "params": t.params,
                "datetime_start": t.datetime_start.isoformat() if t.datetime_start else None,
                "datetime_complete": t.datetime_complete.isoformat() if t.datetime_complete else None,
            }
        )
    out_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def submit(args: argparse.Namespace) -> Path:
    import optuna

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    optuna_db = f"sqlite:///{output / 'optuna_study.db'}"
    sampler = optuna.samplers.TPESampler(
        multivariate=True,
        constant_liar=True,
        n_startup_trials=6,
        seed=2026,
    )
    study = optuna.create_study(
        study_name=EXPERIMENT_NAME,
        storage=optuna_db,
        load_if_exists=True,
        direction="minimize",
        sampler=sampler,
        pruner=optuna.pruners.NopPruner(),
    )
    if len(study.trials) == 0:
        for ws in WARM_STARTS:
            study.enqueue_trial(ws)

    def _suggest(trial: optuna.Trial, extra: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "stability_lr_ratio": trial.suggest_float("stability_lr_ratio", 0.035, 0.070),
            "plasticity_decoder_lr_ratio": trial.suggest_float("plasticity_decoder_lr_ratio", 0.010, 0.050),
            "gc_epochs": trial.suggest_int("gc_epochs", 4, 8),
            "gc_lr_ratio": trial.suggest_float("gc_lr_ratio", 0.050, 0.160),
            **extra,
        }

    if args.dry_run:
        _dry_validate_configs(args.seed)
        probe_trial = study.ask()
        sampled = _suggest(probe_trial, {"seed": args.seed, "dry_run": True})
        print("DRY-RUN Optuna ask sample:", sampled)
        study.tell(probe_trial, 0.021)
        _export_trials_json(study, output / "optuna_trials.json")
        return output / "optuna_trials.json"

    from gpu_router import (
        ClusterPool,
        DataSpec,
        EnvSpec,
        LocalProvider,
        ResourceSpec,
        SafetySpec,
        VastAIProvider,
    )

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    cloud = args.provider == "vastai"
    workers = min(args.workers, args.n_trials)

    with tempfile.TemporaryDirectory(prefix="neurogenesis-optuna-") as temp:
        source = Path(temp) / "source"
        source.mkdir()
        _export_commit(revision, source)
        source_sha = training_source_sha256(source)
        script_rel = "scripts/run_gpu_router_optuna.py"
        if sha256_file(source / script_rel) != sha256_file(REPO_ROOT / script_rel):
            raise ValueError("Commit scripts/run_gpu_router_optuna.py before remote submission")
        claims_path = source / CLAIMS_REL
        if sha256_file(claims_path) != sha256_file(REPO_ROOT / CLAIMS_REL):
            raise ValueError("Commit claims.yaml before remote submission")

        dataset = args.mnist_root.resolve()
        if not (dataset / "MNIST" / "raw").is_dir():
            raise FileNotFoundError(f"MNIST cache is missing from {dataset}")

        experiment_name = str(getattr(args, "experiment_name", EXPERIMENT_NAME) or EXPERIMENT_NAME)
        tracking_uri, artifact_location = resolve_mlflow_config(
            getattr(args, "tracking_uri", None),
            getattr(args, "artifact_root", None),
        )
        extra_params = {
            "seed": int(args.seed),
            "campaign_id": experiment_name,
            "commit": revision,
            "source_sha256": source_sha,
            "require_cuda": cloud,
        }
        metadata = {
            "campaign_id": experiment_name,
            "experiment": experiment_name,
            "commit": revision,
            "source_sha256": source_sha,
            "seed": int(args.seed),
            "n_trials": int(args.n_trials),
            "workers": int(workers),
            "provider": args.provider,
            "tracking_uri": tracking_uri,
            "artifact_root": artifact_location,
            "optuna_db": optuna_db,
        }
        job_path = output / "router_job.json"
        job_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        provider = (
            VastAIProvider(ssh_key_path=str(args.ssh_key.expanduser()))
            if cloud
            else LocalProvider(max_slots=workers, workdir=source, extract_bundles=False)
        )
        resources = (
            ResourceSpec(
                gpu=["RTX_3060", "RTX_3090", "RTX_4090", "RTX_A5000", "RTX_A6000"],
                min_vram_gb=8,
                min_disk_gb=40,
                max_dph=args.max_dph,
                min_reliability=args.min_reliability,
                min_inet_down_mbps=args.min_inet_down,
                boot_timeout_sec=480,
            )
            if cloud
            else ResourceSpec(boot_timeout_sec=90)
        )
        env = EnvSpec(
            sync_code=str(source) if cloud else None,
            deps="pyproject.toml" if cloud else None,
            env_vars={
                "MNIST_DATA_DIR": f".data/{dataset.name}" if cloud else str(dataset),
                "OMP_NUM_THREADS": str(args.cpu_threads),
                "MKL_NUM_THREADS": str(args.cpu_threads),
            },
        )
        pool = ClusterPool(
            provider=provider,
            resources=resources,
            env=env,
            data=DataSpec(upload_paths=[str(dataset)]) if cloud else DataSpec(),
            safety=SafetySpec(
                max_budget_usd=args.max_budget,
                max_runtime_minutes=args.minutes,
                max_instance_ttl_sec=args.minutes * 60,
            ),
            max_workers=workers,
            top_k_checkpoints=3,
            mlflow_experiment=experiment_name,
            mlflow_unique_experiment=False,
            mlflow_tracking_uri=tracking_uri,
            artifact_location=artifact_location,
            dashboard=bool(getattr(args, "ui", True)),
            dashboard_host=str(getattr(args, "ui_host", "127.0.0.1")),
            dashboard_port=getattr(args, "ui_port", None),
            state_db_path=output / "router_state.db",
        )

        def trial_params(trial: optuna.Trial) -> dict[str, Any]:
            return _suggest(trial, extra_params)

        summary = pool.optimize(
            study,
            "scripts.run_gpu_router_optuna:train_optuna_trial",
            args.n_trials,
            trial_params,
        )
        (output / "router_summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
        metadata.update(
            {
                "study_run_id": summary.summary_run_id or summary.parent_run_id,
                "cluster_run_id": summary.cluster_run_id,
                "experiment": summary.mlflow_experiment_name or experiment_name,
                "dashboard_url": summary.dashboard_url,
            }
        )
        job_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        _export_trials_json(study, output / "optuna_trials.json")
        logging.info("GPU Router Optuna summary: %s", summary)
    return output / "optuna_trials.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment-name", default=EXPERIMENT_NAME)
    parser.add_argument("--provider", choices=("local", "vastai"), default="local")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--mnist-root", type=Path, default=REPO_ROOT / "data" / "MNIST")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--ssh-key", type=Path, default=Path("~/.ssh/vastai_ed25519"))
    parser.add_argument("--max-dph", type=float, default=0.30)
    parser.add_argument("--min-reliability", type=float, default=0.97)
    parser.add_argument("--min-inet-down", type=float, default=200.0)
    parser.add_argument("--max-budget", type=float, default=5.0)
    parser.add_argument("--minutes", type=int, default=95)
    parser.add_argument("--tracking-uri", default=None, help="Shared MLflow tracking URI (defaults to repo mlflow.db)")
    parser.add_argument("--artifact-root", default=None, help="Shared MLflow artifact root (defaults to repo mlartifacts)")
    parser.add_argument("--ui", action=argparse.BooleanOptionalAction, default=True, help="Auto-start or reuse detached MLflow UI")
    parser.add_argument("--ui-host", default="127.0.0.1")
    parser.add_argument("--ui-port", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if min(args.workers, args.n_trials, args.cpu_threads, args.minutes, args.max_dph, args.max_budget) <= 0:
        parser.error("Worker, trial, thread, runtime, rate, and budget limits must be positive")
    logging.basicConfig(level=logging.INFO)
    print(submit(args))


if __name__ == "__main__":
    main()
