"""Run fixed replication seeds through GPU Router and restore their archives."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any, Mapping
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from scripts.run_paper_config import REPO_ROOT, _generate_seeds, run_from_config
from utils.replication_artifacts import (
    sha256_file,
    training_source_sha256,
    update_campaign_manifest,
)

if TYPE_CHECKING:
    from gpu_router.worker.context import TrialContext

DEFAULT_CONFIG = "config/paper/mnist_smoke.yaml"
DEFAULT_MLFLOW_DB = (REPO_ROOT / "mlflow.db").resolve()
DEFAULT_MLFLOW_ARTIFACT_ROOT = (REPO_ROOT / "mlartifacts").resolve()
ARCHIVE_NAME = "campaign.tar.gz"
CHECKPOINT_ARTIFACT = f"checkpoints/campaign/{ARCHIVE_NAME}"
ARCHIVE_PART_BYTES = 16 * 1024 * 1024
ARCHIVE_PART_PATTERN = re.compile(rf"{re.escape(ARCHIVE_NAME)}\.part-(\d+)-of-(\d+)$")
LOSS_PREFIXES = ("pretrain/", "incremental/", "plasticity/", "stability/", "next_layer/", "coupling/")
LIVE_METRICS = {
    "architecture/parameter_count",
    "metrics/val_foreground_mse",
    "validation/macro_mse",
    "timing/pretrain_epoch_sec",
    "timing/learn_class_sec",
}


def resolve_mlflow_config(
    tracking_uri: str | None = None,
    artifact_root: Path | str | None = None,
) -> tuple[str, str | None]:
    """Resolve the shared MLflow SQLite tracking URI and artifact root."""
    explicit_uri = str(tracking_uri).strip() if tracking_uri is not None else ""
    env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if explicit_uri:
        resolved_uri = explicit_uri
    elif env_uri:
        resolved_uri = env_uri
    else:
        DEFAULT_MLFLOW_DB.parent.mkdir(parents=True, exist_ok=True)
        resolved_uri = f"sqlite:///{DEFAULT_MLFLOW_DB.as_posix()}"

    if artifact_root is not None and str(artifact_root).strip():
        raw_art = str(artifact_root).strip()
        parsed_art = urlparse(raw_art)
        has_uri_scheme = bool(parsed_art.scheme) and not (
            len(parsed_art.scheme) == 1 and parsed_art.scheme.isalpha()
        )
        if has_uri_scheme:
            return resolved_uri, raw_art
        resolved_art = Path(raw_art).expanduser().resolve()
        resolved_art.mkdir(parents=True, exist_ok=True)
        return resolved_uri, str(resolved_art)

    if urlparse(resolved_uri).scheme.lower() in {"http", "https"}:
        return resolved_uri, None

    DEFAULT_MLFLOW_ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    return resolved_uri, str(DEFAULT_MLFLOW_ARTIFACT_ROOT)


def _validation_metrics(
    run_dir: Path, manifest: Mapping[str, Any]
) -> dict[int, dict[str, float]]:
    by_step: dict[int, dict[str, float]] = {}
    final_step = len(manifest["class_order"])
    depth = len(manifest["final_widths"]) - 1
    with (run_dir / "evaluation_trajectory.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if (
                row["split"] == "val"
                and int(row["depth"]) == depth
                and row["learned_status"] in {"learned", "unlearned"}
            ):
                metrics = by_step.setdefault(int(row["step"]), {})
                status = row["learned_status"]
                label = f"validation/{status}/class_{row['evaluated_class']}"
                metrics[f"{label}/mse"] = float(row["mean_mse"])
                if row["foreground_mse"]:
                    metrics[f"{label}/foreground_mse"] = float(row["foreground_mse"])
    final = by_step.get(final_step, {})
    final_class_mses = [
        val for key, val in final.items()
        if key.startswith("validation/learned/") and key.endswith("/mse")
    ]
    if len(final_class_mses) != final_step:
        raise ValueError(f"{manifest['run_id']} lacks a final validation MSE for each class")
    final["validation/macro_mse"] = mean(final_class_mses)
    final["architecture/parameter_count"] = float(manifest["parameter_count"])
    for index, width in enumerate(manifest["final_widths"], start=1):
        final[f"architecture/width_{index}"] = float(width)
    with (run_dir / "resource_metrics.json").open(encoding="utf-8") as source:
        resources = json.load(source)
    final.update(
        {
            f"resources/{name}": float(value)
            for name, value in resources.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and name not in {"seed", "shared_process_condition_index"}
        }
    )
    return by_step


def _pack_campaign(campaign: Path, archive_path: Path) -> None:
    with tarfile.open(archive_path, "w:gz", compresslevel=3) as archive:
        for path in sorted(campaign.iterdir()):
            archive.add(path, arcname=path.name)


def _stage_campaign_checkpoint(archive: Path, ctx: TrialContext) -> None:
    # GPU Router bounds each SCP transfer to two minutes.
    num_parts = (archive.stat().st_size + ARCHIVE_PART_BYTES - 1) // ARCHIVE_PART_BYTES
    if num_parts <= 1:
        ctx.log_checkpoint(archive, stage="campaign")
        return
    with archive.open("rb") as source:
        for index in range(1, num_parts + 1):
            part = archive.with_name(f"{archive.name}.part-{index:05d}-of-{num_parts:05d}")
            part.write_bytes(source.read(ARCHIVE_PART_BYTES))
            ctx.log_checkpoint(part, stage="campaign")


def train_seed(params: dict[str, Any], ctx: TrialContext, shared_state: Any) -> float:
    """GPU Router objective. Keep each adaptive model and its fixed controls together."""
    del shared_state
    if params["require_cuda"]:
        import torch

        if not ctx.device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError(f"GPU campaign requires usable CUDA, worker selected {ctx.device}")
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
        campaign = Path(scratch) / params["campaign_id"]
        campaign.mkdir()
        scores: list[float] = []

        def report_live_metrics(condition: str, metrics: dict, step: int | None) -> None:
            if step is None:
                return
            live = {
                f"{condition}/live/{name}": float(value)
                for name, value in metrics.items()
                if (
                    (name.startswith(LOSS_PREFIXES) and name.endswith("loss"))
                    or name.startswith(("metrics/val_mean_level_", "architecture/width_"))
                    or name in LIVE_METRICS
                )
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            }
            if live:
                ctx.report(step=step, metrics=live)

        def report_run(run_dir: Path, manifest: Mapping[str, Any]) -> None:
            condition = manifest["condition"]
            by_step = _validation_metrics(run_dir, manifest)
            for step, metrics in sorted(by_step.items()):
                ctx.report(
                    step=step,
                    metrics={f"{condition}/{name}": value for name, value in metrics.items()},
                )
            scores.append(by_step[len(manifest["class_order"])]["validation/macro_mse"])
            for name in (
                "evaluation_trajectory.csv",
                "growth_trajectory.csv",
                "replay_diagnostics.csv",
                "qualitative_manifest.csv",
                "resource_metrics.json",
            ):
                ctx.log_artifact(run_dir / name, artifact_path=f"runs/{run_dir.name}")
            for figure in sorted((run_dir / "figures").glob("*.png")):
                ctx.log_artifact(figure, artifact_path=f"runs/{run_dir.name}/figures")

        archive = Path(scratch) / ARCHIVE_NAME
        try:
            run_from_config(
                REPO_ROOT / params["config"],
                output_dir=campaign,
                selected_seed=params["seed"],
                device=ctx.device,
                on_run_completed=report_run,
                on_metrics=report_live_metrics,
                source_git=source_git,
            )
        except Exception:
            _pack_campaign(campaign, archive)
            ctx.log_artifact(archive, artifact_path="failed_campaign")
            raise

        _pack_campaign(campaign, archive)
        _stage_campaign_checkpoint(archive, ctx)
    return mean(scores)


def _verify_shard(
    directory: Path, seed: int, metadata: Mapping[str, Any], config_path: Path
) -> list[dict[str, Any]]:
    manifest = json.loads((directory / "campaign_manifest.json").read_text(encoding="utf-8"))
    expected_ids = {f"{condition}_seed_{seed}" for condition in metadata["conditions"]}
    expected_source_sha = metadata.get("source_sha256")
    manifest_source_sha = manifest.get("source_sha256")
    if (
        manifest["campaign_id"] != metadata["campaign_id"]
        or manifest["git_commit"] != metadata["commit"]
        or manifest["git_dirty"]
        or not manifest_source_sha
        or (expected_source_sha and manifest_source_sha != expected_source_sha)
        or manifest["config_sha256"] != sha256_file(config_path)
        or manifest["counts"]["completed"] != len(expected_ids)
        or len(manifest["runs"]) != len(expected_ids)
        or {entry["run_id"] for entry in manifest["runs"]} != expected_ids
    ):
        raise ValueError(f"Unexpected or incomplete campaign archive for seed {seed}")

    run_manifests = []
    for run in manifest["runs"]:
        run_dir = directory / run["run_id"]
        record = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if (
            record["run_id"] != run["run_id"]
            or record["seed"] != seed
            or record["status"] != "completed"
            or record["git_commit"] != metadata["commit"]
            or record["git_dirty"]
            or record.get("source_sha256") != manifest_source_sha
            or sha256_file(run_dir / "resolved_config.yaml") != record["config_sha256"]
        ):
            raise ValueError(f"Invalid run manifest for {run['run_id']}")
        checkpoints = record["checkpoints"]["sha256"]
        steps = range(len(record["base_classes"]) + 1, len(record["class_order"]) + 1)
        required = {"base", "final", *(f"step_{step:02d}" for step in steps)}
        if not required <= checkpoints.keys():
            raise ValueError(f"Missing curriculum checkpoints for {run['run_id']}")
        for stage, digest in checkpoints.items():
            name = Path(record["checkpoints"]["paths"][stage]).name
            if not digest or sha256_file(run_dir / "checkpoints" / name) != digest:
                raise ValueError(f"Checkpoint checksum mismatch for {run['run_id']}/{name}")
        run_manifests.append(record)
    return run_manifests


def _find_campaign_archive_parts(client: Any, run_id: str) -> list[str]:
    """Resolve the staged campaign archive path under ``checkpoints/campaign``."""
    stage_path = CHECKPOINT_ARTIFACT.rsplit("/", 1)[0]
    archives = []
    parts = []
    for item in client.list_artifacts(run_id, path=stage_path):
        if item.is_dir:
            continue
        name = Path(item.path).name
        if name == ARCHIVE_NAME or name.endswith(f"_{ARCHIVE_NAME}"):
            archives.append(item.path)
        elif match := ARCHIVE_PART_PATTERN.search(name):
            parts.append((int(match[1]), int(match[2]), item.path))
    if len(archives) == 1 and not parts:
        return archives

    parts.sort()
    if archives or not parts or any(
        (index, total) != (expected, len(parts))
        for expected, (index, total, _) in enumerate(parts, start=1)
    ):
        raise ValueError(f"Missing, incomplete, or ambiguous campaign archive for run {run_id}")
    return [path for _, _, path in parts]


def _download_campaign_archive(client: Any, run_id: str, destination: Path) -> Path:
    parts = _find_campaign_archive_parts(client, run_id)
    if len(parts) == 1:
        return Path(client.download_artifacts(run_id, parts[0], dst_path=str(destination)))
    combined = destination / ARCHIVE_NAME
    with combined.open("wb") as buffer:
        for artifact_path in parts:
            part = Path(client.download_artifacts(run_id, artifact_path, dst_path=str(destination)))
            with part.open("rb") as source:
                shutil.copyfileobj(source, buffer)
            part.unlink()
    return combined


def _resolve_study_run_id(output: Path, metadata: Mapping[str, Any]) -> str | None:
    study_run_id = metadata.get("study_run_id") or metadata.get("parent_run_id")
    if study_run_id:
        return str(study_run_id)
    summary_path = output / "router_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        fallback = summary.get("summary_run_id") or summary.get("parent_run_id")
        if fallback:
            return str(fallback)
    return None


def collect(output: Path, metadata: Mapping[str, Any], config_path: Path) -> Path:
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=metadata["tracking_uri"])
    experiment = client.get_experiment_by_name(metadata["experiment"])
    if experiment is None:
        raise ValueError(f"Missing MLflow experiment {metadata['experiment']}")
    study_run_id = _resolve_study_run_id(output, metadata)
    retry_studies = {
        int(seed): str(study) for seed, study in metadata.get("retry_studies", {}).items()
    }
    if not retry_studies.keys() <= set(metadata["seeds"]):
        raise ValueError("Retry studies must correspond to seeds in the campaign")
    completed: dict[int, str] = {}
    for run in client.search_runs([experiment.experiment_id], max_results=1000):
        if run.data.tags.get("gpu_router.role") != "trial" or run.info.status != "FINISHED":
            continue
        seed_param = run.data.params.get("seed")
        if seed_param is None:
            continue
        seed = int(seed_param)
        expected_study = retry_studies.get(seed, study_run_id)
        if expected_study is not None:
            run_study_id = run.data.tags.get("gpu_router.study_run_id") or run.data.tags.get(
                "mlflow.parentRunId"
            )
            if run_study_id != expected_study:
                continue
        if seed in completed:
            raise ValueError(f"Multiple completed GPU Router trials for seed {seed}")
        completed[seed] = run.info.run_id
    if set(completed) != set(metadata["seeds"]):
        raise ValueError(f"Missing seed archives: {sorted(set(metadata['seeds']) - set(completed))}")

    campaign = output / metadata["campaign_id"]
    if campaign.exists():
        raise FileExistsError(campaign)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        scratch = Path(temp)
        merged = scratch / "merged"
        merged.mkdir()
        manifests = []
        for seed in metadata["seeds"]:
            download = scratch / "download"
            download.mkdir(exist_ok=True)
            archive_path = _download_campaign_archive(client, completed[seed], download)
            shard = scratch / f"seed_{seed}"
            shard.mkdir()
            with tarfile.open(archive_path) as archive:
                archive.extractall(shard, filter="data")
            records = _verify_shard(shard, seed, metadata, config_path)
            manifests.extend(records)
            claims = shard / "claims.yaml"
            if sha256_file(claims) != metadata["claims_sha256"]:
                raise ValueError(f"Claims hash mismatch for seed {seed}")
            if not (merged / claims.name).exists():
                claims.rename(merged / claims.name)
            for record in records:
                run_id = record["run_id"]
                (shard / run_id).rename(merged / run_id)
            Path(archive_path).unlink()
        source_shas = {str(rec.get("source_sha256") or "") for rec in manifests}
        expected_source_sha = str(metadata.get("source_sha256") or "")
        if len(source_shas) != 1 or "" in source_shas or (
            expected_source_sha and source_shas != {expected_source_sha}
        ):
            raise ValueError(
                f"Inconsistent or missing source_sha256 across shards: {sorted(source_shas)}"
            )
        verified_source_sha = next(iter(source_shas))
        expected_run_ids = [
            f"{condition}_seed_{seed}"
            for seed in metadata["seeds"]
            for condition in metadata["conditions"]
        ]
        shutil.copy2(config_path, merged / "campaign_config.yaml")
        update_campaign_manifest(
            campaign_dir=merged,
            campaign_id=campaign.name,
            config_path=merged / "campaign_config.yaml",
            run_manifests=manifests,
            source_git={
                "git_commit": metadata["commit"],
                "git_dirty": False,
                "source_sha256": verified_source_sha,
            },
            expected_run_ids=expected_run_ids,
        )
        merged.rename(campaign)
    return campaign


def _export_commit(revision: str, destination: Path) -> None:
    archive_bytes = subprocess.check_output(
        ["git", "archive", revision, "--", "config", "scripts", "src", "pyproject.toml", "uv.lock",
         "README.md"],
        cwd=REPO_ROOT,
    )
    bundle = destination.parent / "source.tar"
    bundle.write_bytes(archive_bytes)
    with tarfile.open(bundle) as archive:
        archive.extractall(destination, filter="data")
    bundle.unlink()


def submit(args: argparse.Namespace) -> Path:
    import optuna
    from gpu_router import (
        ClusterPool,
        DataSpec,
        EnvSpec,
        LocalProvider,
        ResourceSpec,
        SafetySpec,
        VastAIProvider,
    )
    from omegaconf import OmegaConf

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    job_path = output / "router_job.json"
    if args.collect_only:
        metadata = json.loads(job_path.read_text(encoding="utf-8"))
        return collect(output, metadata, REPO_ROOT / metadata["config"])
    if job_path.exists():
        raise FileExistsError(f"GPU Router output already exists at {output}")

    config_path = (REPO_ROOT / args.config).resolve()
    config_rel = config_path.relative_to(REPO_ROOT).as_posix()
    spec = OmegaConf.load(config_path)
    if spec.seed.strategy != "sequential":
        raise ValueError("GPU Router campaigns require a reproducible sequential seed list")
    seeds = _generate_seeds(spec.repetitions, dict(spec.seed))
    if args.seeds is not None:
        requested = set(args.seeds)
        if not requested <= set(seeds):
            raise ValueError(f"Seeds {sorted(requested - set(seeds))} are absent from {config_path}")
        seeds = [seed for seed in seeds if seed in requested]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    workers = min(args.workers, len(seeds))
    cloud = args.provider == "vastai"

    with tempfile.TemporaryDirectory(prefix="neurogenesis-router-") as temp:
        source = Path(temp) / "source"
        source.mkdir()
        _export_commit(revision, source)
        source_sha = training_source_sha256(source)
        claims_path = source / str(spec.claims_file)
        if (
            sha256_file(source / config_rel) != sha256_file(config_path)
            or sha256_file(claims_path) != sha256_file(REPO_ROOT / str(spec.claims_file))
        ):
            raise ValueError("Commit the campaign config and claims before submission")
        tracking_uri, artifact_location = resolve_mlflow_config(
            getattr(args, "tracking_uri", None),
            getattr(args, "artifact_root", None),
        )
        metadata = {
            "campaign_id": config_path.stem,
            "commit": revision,
            "source_sha256": source_sha,
            "config": config_rel,
            "claims_sha256": sha256_file(claims_path),
            "conditions": [str(run.name) for run in spec.runs],
            "seeds": seeds,
            "tracking_uri": tracking_uri,
            "artifact_root": artifact_location,
            "experiment": config_path.stem,
            "provider": args.provider,
        }
        dataset = getattr(args, "dataset", "mnist")
        if dataset == "mnist":
            dataset_root = args.mnist_root.resolve()
            if not (dataset_root / "MNIST" / "raw").is_dir():
                raise FileNotFoundError(f"MNIST cache is missing from {dataset_root}")
            dataset_env = {"MNIST_DATA_DIR": f".data/{dataset_root.name}" if cloud else str(dataset_root)}
            data_spec = DataSpec(upload_paths=[str(dataset_root)]) if cloud else DataSpec()
        else:
            if any("data=sd19" not in run.overrides for run in spec.runs):
                raise ValueError("Every SD-19 campaign run must select data=sd19")
            # Cloud workers fetch the official SD-19 archive directly through the data module.
            dataset_root = Path("data/SD19/by_class") if cloud else args.sd19_root.resolve()
            dataset_env = {
                "SD19_DATA_DIR": str(dataset_root),
                "SD19_DOWNLOAD_DIR": str(dataset_root.parent),
            }
            data_spec = DataSpec()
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
                boot_timeout_sec=480,
            )
            if cloud
            else ResourceSpec(boot_timeout_sec=90)
        )
        env = EnvSpec(
            sync_code=str(source) if cloud else None,
            deps="pyproject.toml" if cloud else None,
            env_vars={
                **dataset_env,
                "OMP_NUM_THREADS": str(args.cpu_threads),
                "MKL_NUM_THREADS": str(args.cpu_threads),
            },
        )
        pool = ClusterPool(
            provider=provider,
            resources=resources,
            env=env,
            data=data_spec,
            safety=SafetySpec(
                max_budget_usd=args.max_budget,
                max_runtime_minutes=args.minutes,
                max_instance_ttl_sec=args.minutes * 60,
            ),
            max_workers=workers,
            top_k_checkpoints=len(seeds),
            snapshot_drain_timeout=900.0,
            mlflow_experiment=metadata["experiment"],
            mlflow_unique_experiment=False,
            mlflow_tracking_uri=tracking_uri,
            artifact_location=artifact_location,
            dashboard=bool(getattr(args, "ui", True)),
            dashboard_host=str(getattr(args, "ui_host", "127.0.0.1")),
            dashboard_port=getattr(args, "ui_port", None),
            state_db_path=output / "router_state.db",
        )
        study = optuna.create_study(
            study_name=metadata["experiment"], pruner=optuna.pruners.NopPruner()
        )
        for seed in seeds:
            study.enqueue_trial({"seed": seed})

        def trial_params(trial: optuna.Trial) -> dict[str, Any]:
            return {
                "seed": trial.suggest_categorical("seed", seeds),
                "config": config_rel,
                "campaign_id": metadata["campaign_id"],
                "commit": revision,
                "source_sha256": metadata["source_sha256"],
                "require_cuda": cloud,
            }

        job_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        summary = pool.optimize(study, "scripts.run_gpu_router_campaign:train_seed", len(seeds), trial_params)
        (output / "router_summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
        metadata.update(
            {
                "study_run_id": summary.summary_run_id or summary.parent_run_id,
                "cluster_run_id": summary.cluster_run_id,
                "experiment": summary.mlflow_experiment_name or metadata["experiment"],
                "dashboard_url": summary.dashboard_url,
            }
        )
        job_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        logging.info("GPU Router result: %s", summary)
    return collect(output, metadata, config_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--provider", choices=("local", "vastai"), default="local")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", help="Run a subset of the frozen seed list")
    parser.add_argument("--dataset", choices=("mnist", "sd19"), default="mnist")
    parser.add_argument("--mnist-root", type=Path, default=REPO_ROOT / "data" / "MNIST")
    parser.add_argument("--sd19-root", type=Path, default=REPO_ROOT / "data" / "SD19" / "by_class")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--ssh-key", type=Path, default=Path("~/.ssh/vastai_ed25519"))
    parser.add_argument("--max-dph", type=float, default=0.40)
    parser.add_argument("--max-budget", type=float, default=3.0)
    parser.add_argument("--minutes", type=int, default=45)
    parser.add_argument("--tracking-uri", default=None, help="Shared MLflow tracking URI (defaults to repo mlflow.db)")
    parser.add_argument("--artifact-root", default=None, help="Shared MLflow artifact root (defaults to repo mlartifacts)")
    parser.add_argument("--ui", action=argparse.BooleanOptionalAction, default=True, help="Auto-start or reuse detached MLflow UI")
    parser.add_argument("--ui-host", default="127.0.0.1")
    parser.add_argument("--ui-port", type=int, default=None)
    parser.add_argument("--collect-only", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if min(args.workers, args.cpu_threads, args.minutes, args.max_dph, args.max_budget) <= 0:
        parser.error("Worker, thread, runtime, rate, and budget limits must be positive")
    logging.basicConfig(level=logging.INFO)
    print(submit(args))


if __name__ == "__main__":
    main()
