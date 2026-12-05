"""SD-19 model metrics reach tracking during routed training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from PIL import Image

from scripts import run_gpu_router_campaign as campaign


def _write_smoke_config(tmp_path: Path, tracking_uri: str) -> Path:
    data = tmp_path / "sd19"
    for label in range(4):
        folder = data / str(label)
        folder.mkdir(parents=True)
        for sample in range(8):
            rng = np.random.default_rng(label * 8 + sample)
            Image.fromarray(rng.integers(0, 256, (28, 28), dtype=np.uint8)).save(
                folder / f"{sample}.png"
            )

    overrides = [
        "data=sd19",
        "experiment=sd19_incremental",
        f"data.data_dir={data}",
        "data.download=false",
        "data.offline_resize=false",
        "data.test_during_training=false",
        "data.batch_size=4",
        "experiment.base_classes=[0,1]",
        "experiment.incremental_classes=[2,3]",
        "model.hidden_sizes=[8,4]",
        "training.pretrain_epochs=2",
        "training.incremental_epochs=1",
        "training.log_pretrain_thresholds=false",
        "neurogenesis.plasticity_epochs=1",
        "neurogenesis.stability_epochs=1",
        "neurogenesis.next_layer_epochs=1",
        "replay.enabled=true",
        "replay.mode=dataset",
    ]
    config = tmp_path / "sd19_smoke.yaml"
    config.write_text(
        json.dumps(
            {
                "mlflow": {"tracking_uri": tracking_uri},
                "runs": [
                    {
                        "name": "ndl_dataset",
                        "overrides": overrides
                        + ["experiment.regime=ndl_ir", "neurogenesis.thresholds=[1,1]"],
                    },
                    {"name": "cl_dataset", "overrides": overrides + ["experiment.regime=cl_ir"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    return config


def test_sd19_streams_model_metrics_during_training(tmp_path):
    context = pytest.importorskip("gpu_router.worker.context")
    protocol = pytest.importorskip("gpu_router.worker.protocol")
    tracking = pytest.importorskip("gpu_router.tracking.mlflow_bridge")
    tracking_uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    config = _write_smoke_config(tmp_path, tracking_uri)
    client = MlflowClient(tracking_uri)
    staged = []
    observed_before_completion = set()
    staging = tmp_path / "stage"
    staging.mkdir()

    with tracking.MLflowBridge(
        experiment_name="routed_sd19_smoke",
        tracking_uri=tracking_uri,
        artifact_location=(tmp_path / "artifacts").as_uri(),
    ) as bridge:
        bridge.start_study_run("routed_sd19_smoke")
        run_id = bridge.start_trial_run(0)

        def receive(msg):
            if isinstance(msg, protocol.LogMetricsMsg):
                bridge.log_metrics(run_id, msg.metrics, step=msg.step)
                for condition in ("ndl_dataset", "cl_dataset"):
                    key = f"{condition}/live/validation/macro_mse"
                    if msg.step == 3 and key in msg.metrics:
                        bridge.flush()
                        run = client.get_run(run_id)
                        assert run.info.status == "RUNNING"
                        assert run.data.metrics[key] == msg.metrics[key]
                        assert f"{condition}/live/pretrain/level_0_train_loss" in run.data.metrics
                        observed_before_completion.add(condition)
            elif isinstance(msg, protocol.ArtifactStagedMsg):
                staged.append(msg)

        ctx = context.TrialContext(
            trial_id=0,
            staging_dir=staging,
            send_message=receive,
            wait_prune_decision=lambda *_: False,
        )
        campaign.train_seed(
            {
                "campaign_id": "sd19_smoke",
                "config": str(config),
                "seed": 42,
                "commit": "smoke",
                "require_cuda": False,
            },
            ctx,
            None,
        )
        bridge.flush()

    assert observed_before_completion == {"ndl_dataset", "cl_dataset"}
    for condition in observed_before_completion:
        for metric, steps in {
            "pretrain/level_0_train_loss": [0, 1],
            "pretrain/level_1_train_loss": [2, 3],
            "timing/pretrain_epoch_sec": [0, 1, 2, 3],
            "validation/macro_mse": [2, 3, 4],
            "architecture/parameter_count": [2, 3, 4],
            "architecture/width_1": [2, 3, 4],
            "architecture/width_2": [2, 3, 4],
        }.items():
            points = client.get_metric_history(run_id, f"{condition}/live/{metric}")
            assert sorted(point.step for point in points) == steps, (condition, metric)
        assert not client.get_metric_history(run_id, f"{condition}/live/global_level_0_size")
    assert any(msg.stage == "campaign" for msg in staged)
    assert any(msg.artifact_path == "runs/ndl_dataset_seed_42" for msg in staged)
