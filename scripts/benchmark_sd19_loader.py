"""Compare on-demand, RAM-cached and CUDA-cached SD-19 training on one GPU."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import torch

from data.cached_batch_loader import CachedSamples, batch_loader
from data.sd19_datamodule import SD19DataModule
from models.ng_autoencoder import NGAutoEncoder
from training.base_pretrainer import AutoencoderPretrainer, PretrainingConfig
from training.incremental_trainer import IncrementalTrainer


MODES = ("disk", "ram", "vram")
BASE = tuple(range(10))
INCOMING = (10, 11)
WIDTHS = (1000, 500, 250, 50)
BATCH_SIZE = 128
WORKERS = 4
SEED = 100


def benchmark(data_dir, output, device, *, modes=MODES, pretrain_epochs=20,
              class_epochs=2, train_limit=2048, val_limit=256, workers=WORKERS, report=None):
    if pretrain_epochs <= 0 or pretrain_epochs % len(WIDTHS):
        raise ValueError("Total pretraining epochs must be a positive multiple of four.")
    if min(class_epochs, train_limit, val_limit) <= 0:
        raise ValueError("The per-class budgets and split limits must be positive.")
    device = torch.device(device)
    if "vram" in modes and device.type != "cuda":
        raise ValueError("The VRAM condition requires CUDA.")
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    output.mkdir(parents=True, exist_ok=True)

    start = perf_counter()
    dm = SD19DataModule(
        data_dir=str(data_dir), image_size=28, offline_resize=False, invert_colors=True,
        split_seed=20260819, test_during_training=False, batch_size=BATCH_SIZE,
        num_workers=workers, default_per_class_limit_train=train_limit,
        default_per_class_limit_val=val_limit,
    )
    dm.setup()
    datasets = [
        dm.get_combined_dataset(BASE, split="train"),
        dm.get_combined_dataset(BASE, split="val"),
        *(dm.get_class_dataset(cls) for cls in INCOMING),
    ]
    manifest = dm.dataset_manifest()
    (output / "workload.json").write_text(json.dumps({
        "seed": SEED, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dataset_setup_seconds": perf_counter() - start,
        "base_train_samples": len(datasets[0]), "base_val_samples": len(datasets[1]),
        "incoming_train_samples": dict(zip(INCOMING, map(len, datasets[2:]))),
        "split_sha256": manifest["split_sha256"], "widths": WIDTHS,
        "pretraining_epochs": pretrain_epochs, "epochs_per_incoming_class": class_epochs,
        "batch_size": BATCH_SIZE, "disk_workers": workers, "incoming_classes": INCOMING,
    }, indent=2) + "\n")

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    rows = []
    for mode in modes:
        torch.manual_seed(SEED)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        samples = datasets if mode == "disk" else [
            CachedSamples(
                ds, device=device if mode == "vram" else "cpu",
                batch_size=BATCH_SIZE, workers=workers,
            ) for ds in datasets
        ]
        synchronize()
        cache_seconds = perf_counter() - start if mode != "disk" else 0.0
        loaders = [
            batch_loader(ds, batch_size=BATCH_SIZE, workers=workers, shuffle=i != 1, seed=SEED + i)
            for i, ds in enumerate(samples)
        ]
        model = NGAutoEncoder(784, list(WIDTHS), activation="sigmoid").to(device)
        pretrainer = AutoencoderPretrainer(model, PretrainingConfig(
            epochs=pretrain_epochs // len(WIDTHS), device=str(device), mode="stacked_denoising",
            denoising_dropout=0.1,
        ))
        trainer = IncrementalTrainer(ae=model, ir=None, base_lr=0.001, epochs=class_epochs)
        synchronize()
        start = perf_counter()
        history = pretrainer.fit(loaders[0], val_loader=loaders[1])
        synchronize()
        pretrain_seconds = perf_counter() - start

        start = perf_counter()
        for cls, loader in zip(INCOMING, loaders[2:], strict=True):
            trainer.learn_class(cls, loader)
        synchronize()
        incremental_seconds = perf_counter() - start
        row = {
            "mode": mode, "cache_seconds": cache_seconds, "pretrain_seconds": pretrain_seconds,
            "incremental_seconds": incremental_seconds,
            "training_seconds": pretrain_seconds + incremental_seconds,
            "total_seconds": cache_seconds + pretrain_seconds + incremental_seconds,
            "pretrain_updates": pretrainer.update_steps, "incremental_updates": trainer.update_steps,
            "final_pretrain_val_loss": history["val_loss"][-1],
            "final_incremental_loss": trainer.history[INCOMING[-1]]["train_loss"][-1],
            "peak_cuda_mib": (torch.cuda.max_memory_allocated(device) / 1024**2
                              if device.type == "cuda" else None),
        }
        rows.append(row)
        with (output / "measurements.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(row), flush=True)
        if report:
            report(row, len(rows))
        del loaders, loader, samples, trainer, pretrainer, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len({(row["pretrain_updates"], row["incremental_updates"]) for row in rows}) != 1:
        raise RuntimeError("The three loader modes did not execute equal optimizer updates.")
    return rows


def train_trial(params, ctx, shared_state):
    del shared_state
    with tempfile.TemporaryDirectory(dir=ctx.staging_dir) as temp:
        output = Path(temp)

        def report(row, step):
            ctx.report(step=step, metrics={
                f'{row["mode"]}/{key}': value for key, value in row.items()
                if key != "mode" and value is not None
            })

        rows = benchmark(Path("data/SD19/by_class"), output, ctx.device, report=report, **params)
        for path in output.iterdir():
            ctx.log_artifact(path, artifact_path="loader_benchmark")
    return rows[-1]["total_seconds"]


def launch_cloud(output, options):
    import optuna
    from gpu_router import ClusterPool, EnvSpec, ResourceSpec, SafetySpec, VastAIProvider
    from mlflow import MlflowClient
    from scripts.run_gpu_router_campaign import _export_commit, resolve_mlflow_config

    output.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (output / "source_commit.txt").write_text(revision + "\n")
    uri, artifacts = resolve_mlflow_config()
    name = "sd19_loader_benchmark"
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "source"
        source.mkdir()
        _export_commit(revision, source)
        pool = ClusterPool(
            provider=VastAIProvider(ssh_key_path=str(Path("~/.ssh/vastai_ed25519").expanduser())),
            resources=ResourceSpec(
                gpu=["RTX_3060", "RTX_3090", "RTX_4090"], min_vram_gb=8,
                min_disk_gb=40, max_dph=0.25, boot_timeout_sec=480,
            ),
            env=EnvSpec(
                sync_code=str(source), deps="pyproject.toml",
                env_vars={"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
            ),
            safety=SafetySpec(
                max_budget_usd=1.0, max_runtime_minutes=45, max_instance_ttl_sec=45 * 60,
            ),
            max_workers=1, mlflow_experiment=name, mlflow_unique_experiment=False,
            mlflow_tracking_uri=uri, artifact_location=artifacts, dashboard=False,
            state_db_path=output / "router_state.db",
        )
        study = optuna.create_study(study_name=name, direction="minimize")
        summary = pool.optimize(
            study, "scripts.benchmark_sd19_loader:train_trial", 1, lambda trial: options,
        )
        (output / "router_summary.json").write_text(summary.model_dump_json(indent=2) + "\n")
    client = MlflowClient(tracking_uri=uri)
    parent = client.get_run(summary.summary_run_id)
    trials = client.search_runs(
        [parent.info.experiment_id],
        filter_string=f"tags.`gpu_router.study_run_id` = '{parent.info.run_id}' "
                      "AND tags.`gpu_router.role` = 'trial' AND attributes.status = 'FINISHED'",
    )
    if len(trials) != 1:
        raise RuntimeError("The cloud benchmark did not complete successfully.")
    client.download_artifacts(trials[0].info.run_id, "loader_benchmark", str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cloud", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data/SD19/by_class"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--class-epochs", type=int, default=2)
    parser.add_argument("--train-limit", type=int, default=2048)
    parser.add_argument("--val-limit", type=int, default=256)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    if args.pretrain_epochs <= 0 or args.pretrain_epochs % len(WIDTHS):
        parser.error("--pretrain-epochs must be a positive multiple of four.")
    if min(args.class_epochs, args.train_limit, args.val_limit) <= 0 or args.workers < 0:
        parser.error("Epochs and sample limits must be positive, and workers cannot be negative.")
    options = {
        "modes": list(args.modes), "pretrain_epochs": args.pretrain_epochs,
        "class_epochs": args.class_epochs, "train_limit": args.train_limit,
        "val_limit": args.val_limit, "workers": args.workers,
    }
    if args.cloud:
        launch_cloud(args.output.resolve(), options)
    else:
        benchmark(args.data_dir, args.output, args.device, **options)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)
    main()
