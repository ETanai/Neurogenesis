"""Unit and integration tests for Issues #11 and #12 (P0-A and P0-B gap closure)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from data.mnist_datamodule import MNISTDataModule
import scripts.export_replication_figure_data as exporter
from scripts.evaluate_replication_test import evaluate_campaign_test
from scripts.run_paper_config import (
    _compose_cfg,
    assert_paired_capacity_parity,
    run_from_config,
)
from utils.replication_artifacts import (
    render_matched_qualitative_grid,
    update_campaign_manifest,
    write_run_artifacts,
)


class _DummyMNIST(Dataset):
    def __init__(self, train: bool = True):
        n = 40 if train else 20
        g = torch.Generator().manual_seed(123 if train else 456)
        self.data = (torch.rand(n, 28, 28, generator=g) * 255).to(torch.uint8)
        self.targets = torch.tensor([i % 10 for i in range(n)], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx].float().unsqueeze(0) / 255.0, int(self.targets[idx])


@pytest.fixture
def patched_mnist(monkeypatch):
    import torchvision.datasets as vdatasets

    monkeypatch.setattr(
        vdatasets,
        "MNIST",
        lambda data_dir, train=True, download=True, transform=None: _DummyMNIST(train=train),
    )
    yield


def test_disjoint_stratified_train_val_and_sealed_test_split(patched_mnist):
    dm = MNISTDataModule(
        batch_size=8,
        num_workers=0,
        data_dir=".",
        validation_fraction=0.25,
        split_seed=20260819,
        test_during_training=False,
    )
    dm.setup()
    manifest = dm.dataset_manifest()

    train_set = set(dm._split_indices["train"])
    val_set = set(dm._split_indices["val"])
    assert train_set.isdisjoint(val_set)
    assert len(train_set) + len(val_set) == 40
    assert manifest["split_counts"]["train"] == 30
    assert manifest["split_counts"]["val"] == 10
    assert manifest["split_counts"]["test"] == 20
    assert all(len(h) == 64 for h in manifest["split_sha256"].values())

    # Sealed test split must reject validation_fraction=0.0 when test_during_training=False
    with pytest.raises(ValueError, match="requires validation_fraction in"):
        MNISTDataModule(
            batch_size=8,
            num_workers=0,
            data_dir=".",
            validation_fraction=0.0,
            test_during_training=False,
        ).setup()

    # Sealed test split must reject access during training
    with pytest.raises(RuntimeError, match="test_during_training=False"):
        dm.get_class_dataset(0, split="test")
    with pytest.raises(RuntimeError, match="test_during_training=False"):
        dm.test_dataloader()

    # Sealed evaluator access with allow_sealed_test=True must succeed
    test_subset = dm.get_class_dataset(0, split="test", allow_sealed_test=True)
    assert len(test_subset) == 2


def test_dynamic_capacity_matching_assertions():
    cl_cfg = _compose_cfg(
        [
            "data=mnist",
            "experiment=mnist_incremental",
            "experiment.regime=cl_ir",
            "experiment.control_hidden_sizes=[208,106,77,23]",
            "replay.enabled=true",
            "replay.mode=intrinsic",
            "replay.reuse_previous_stats=true",
            "seed=100",
        ]
    )
    from scripts.run_experiments import (
        _apply_control_model_overrides,
        _apply_experiment_model_overrides,
    )

    _apply_experiment_model_overrides(cl_cfg)
    _apply_control_model_overrides(cl_cfg)

    source_manifest = {
        "final_widths": [208, 106, 77, 23],
        "mirrored_decoder_widths": [77, 106, 208, 784],
        "parameter_count": 391695,
        "seed": 100,
        "class_order": [1, 7, 0, 2, 3, 4, 5, 6, 8, 9],
        "replay": {"enabled": True, "mode": "intrinsic"},
    }
    assert_paired_capacity_parity(
        cl_cfg=cl_cfg,
        source_manifest=source_manifest,
        run_name="cl_intrinsic",
    )

    bad_manifest = {**source_manifest, "final_widths": [207, 105, 77, 23]}
    with pytest.raises(ValueError, match="do not match source NDL final_widths"):
        assert_paired_capacity_parity(
            cl_cfg=cl_cfg,
            source_manifest=bad_manifest,
            run_name="cl_intrinsic",
        )


def test_local_artifact_writer_failure_registry_and_standalone_export(
    tmp_path: Path, patched_mnist
):
    campaign_dir = tmp_path / "smoke_campaign"
    cfg_ndl = _compose_cfg(
        [
            "data=mnist",
            "data.validation_fraction=0.25",
            "data.test_during_training=false",
            "experiment=mnist_incremental",
            "experiment.base_classes=[1,7]",
            "experiment.incremental_classes=[0]",
            "experiment.regime=ndl",
            "replay.enabled=false",
            "training.pretrain_epochs=1",
            "neurogenesis.plasticity_epochs=2",
            "neurogenesis.stability_epochs=2",
            "neurogenesis.next_layer_epochs=2",
            "logging.mlflow.enabled=false",
            "seed=100",
        ]
    )
    from scripts.run_experiments import run

    ndl_dir = campaign_dir / "ndl_no_replay_seed_100"
    cfg_ndl.training.checkpoint_dir = str(ndl_dir / "checkpoints")
    res_ndl = run(cfg_ndl)
    rm_ndl = write_run_artifacts(
        run_dir=ndl_dir,
        campaign_id="smoke_campaign",
        run_id="ndl_no_replay_seed_100",
        condition="ndl_no_replay",
        seed=100,
        cfg=cfg_ndl,
        status="completed",
        started_at="2026-11-23T18:00:00Z",
        completed_at="2026-11-23T18:00:05Z",
        elapsed_seconds=5.0,
        result=res_ndl,
    )

    assert (ndl_dir / "run_manifest.json").is_file()
    assert (ndl_dir / "evaluation_trajectory.csv").is_file()
    assert (ndl_dir / "growth_trajectory.csv").is_file()
    assert (ndl_dir / "qualitative_manifest.csv").is_file()
    assert (ndl_dir / "resource_metrics.json").is_file()
    assert (ndl_dir / "checkpoints" / "base.pt").is_file()
    assert (ndl_dir / "checkpoints" / "step_03.pt").is_file()
    assert (ndl_dir / "checkpoints" / "final.pt").is_file()

    # Paired CL run matching NDL final widths
    widths_str = ",".join(str(w) for w in rm_ndl["final_widths"])
    cfg_cl = _compose_cfg(
        [
            "data=mnist",
            "data.validation_fraction=0.25",
            "data.test_during_training=false",
            "experiment=mnist_incremental",
            "experiment.base_classes=[1,7]",
            "experiment.incremental_classes=[0]",
            "experiment.regime=cl",
            f"experiment.control_hidden_sizes=[{widths_str}]",
            "replay.enabled=false",
            "training.pretrain_epochs=1",
            "training.incremental_epochs=1",
            "logging.mlflow.enabled=false",
            "seed=100",
        ]
    )
    cl_dir = campaign_dir / "cl_no_replay_seed_100"
    cfg_cl.training.checkpoint_dir = str(cl_dir / "checkpoints")
    res_cl = run(cfg_cl)
    rm_cl = write_run_artifacts(
        run_dir=cl_dir,
        campaign_id="smoke_campaign",
        run_id="cl_no_replay_seed_100",
        condition="cl_no_replay",
        seed=100,
        cfg=cfg_cl,
        status="completed",
        started_at="2026-11-23T18:00:06Z",
        completed_at="2026-11-23T18:00:10Z",
        elapsed_seconds=4.0,
        result=res_cl,
        paired_run_id="ndl_no_replay_seed_100",
        source_ndl_run_id="ndl_no_replay_seed_100",
    )

    # Also test failed-run traceback persistence
    fail_dir = campaign_dir / "failed_run_seed_100"
    try:
        raise RuntimeError("Simulated run failure")
    except RuntimeError as err:
        rm_fail = write_run_artifacts(
            run_dir=fail_dir,
            campaign_id="smoke_campaign",
            run_id="failed_run_seed_100",
            condition="ndl_intrinsic",
            seed=100,
            cfg=cfg_ndl,
            status="failed",
            started_at="2026-11-23T18:00:11Z",
            completed_at="2026-11-23T18:00:12Z",
            elapsed_seconds=1.0,
            result=None,
            error=err,
        )
    assert rm_fail["status"] == "failed"
    assert "Simulated run failure" in (rm_fail["failure_traceback"] or "")

    cfg_file = tmp_path / "dummy_config.yaml"
    cfg_file.write_text("repetitions: 1\n", encoding="utf-8")
    cm_with_fail = update_campaign_manifest(
        campaign_dir=campaign_dir,
        campaign_id="smoke_campaign",
        config_path=cfg_file,
        run_manifests=[rm_ndl, rm_cl, rm_fail],
    )
    assert cm_with_fail["counts"] == {"completed": 2, "failed": 1, "total": 3}

    # Both sealed evaluator and standalone exporter must reject campaigns with failed/incomplete runs
    with pytest.raises(ValueError, match="incomplete or has failed runs"):
        evaluate_campaign_test(campaign_dir)
    export_dir = tmp_path / "exported"
    with pytest.raises(ValueError, match="incomplete or inconsistent"):
        exporter.main(["--campaign", str(campaign_dir), "--output", str(export_dir)])

    # Once campaign manifest has only completed paired runs, evaluation and export succeed
    cm = update_campaign_manifest(
        campaign_dir=campaign_dir,
        campaign_id="smoke_campaign",
        config_path=cfg_file,
        run_manifests=[rm_ndl, rm_cl],
    )
    assert cm["counts"] == {"completed": 2, "failed": 0, "total": 2}

    # Sealed final test evaluation
    test_csv = evaluate_campaign_test(campaign_dir)
    assert test_csv.is_file()
    with test_csv.open(encoding="utf-8", newline="") as fh:
        test_rows = list(csv.DictReader(fh))
    assert any(r["evaluated_class"] == "aggregate" and r["split"] == "test" for r in test_rows)

    # Standalone campaign export
    exporter.main(["--campaign", str(campaign_dir), "--output", str(export_dir)])
    bundle = json.loads((export_dir / "campaign_export_bundle.json").read_text(encoding="utf-8"))
    assert bundle["campaign_id"] == "smoke_campaign"
    assert bundle["row_counts"]["evaluation_trajectory"] > 0

    # P0 gaps: threshold_history, optimizer_diagnostics, per-run recon PNG, pre-acq unlearned status,
    # phase resource metrics, checkpoint payload keys, and standalone 6-col qualitative grid.
    assert (ndl_dir / "threshold_history.json").is_file()
    thr_hist = json.loads((ndl_dir / "threshold_history.json").read_text(encoding="utf-8"))
    assert len(thr_hist) >= 1 and thr_hist[0]["stage"] == "initial"
    assert (ndl_dir / "optimizer_diagnostics.json").is_file()
    assert (ndl_dir / "figures" / "reconstructions_step_3.png").is_file()

    with (ndl_dir / "evaluation_trajectory.csv").open(encoding="utf-8", newline="") as fh:
        ndl_eval_rows = list(csv.DictReader(fh))
    assert any(
        r["learned_status"] == "unlearned"
        and r["evaluated_class"] == "0"
        and r["new_class"] == "0"
        for r in ndl_eval_rows
    )
    assert any(r["learned_status"] == "learned" for r in ndl_eval_rows)

    res_metrics = json.loads((ndl_dir / "resource_metrics.json").read_text(encoding="utf-8"))
    for key in (
        "plasticity_wall_seconds",
        "stability_wall_seconds",
        "next_layer_wall_seconds",
        "global_coupling_wall_seconds",
        "eval_wall_seconds",
        "threshold_wall_seconds",
        "plasticity_parameter_updates",
        "stability_parameter_updates",
    ):
        assert key in res_metrics
    assert float(res_metrics["eval_wall_seconds"]) > 0.0

    ckpt_step3 = torch.load(
        ndl_dir / "checkpoints" / "step_03.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert "replay_diagnostics" in ckpt_step3
    assert isinstance(ckpt_step3["threshold_history"], list) and len(ckpt_step3["threshold_history"]) >= 1

    grid_png, grid_csv = render_matched_qualitative_grid(campaign_dir)
    assert grid_png == (campaign_dir / "planned_reconstruction_grid.png").resolve()
    assert grid_png.is_file()
    assert grid_csv == (campaign_dir / "qualitative_manifest.csv").resolve()
    assert grid_csv.is_file()
    with grid_csv.open(encoding="utf-8", newline="") as fh:
        grid_rows = list(csv.DictReader(fh))
    grid_conds = {r["condition"] for r in grid_rows}
    assert {"base", "cl_no_replay", "ndl_no_replay"}.issubset(grid_conds)


def test_intrinsic_replay_step_diagnostics_and_paper_runner_logs(
    tmp_path: Path, patched_mnist, capsys
):
    import math
    import yaml

    out_dir = tmp_path / "ir_campaign"
    run_dir = out_dir / "ndl_intrinsic_seed_100"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Seed a prior failed attempt to verify archiving under attempts/attempt_01
    (run_dir / "status.json").write_text(
        json.dumps({"status": "failed", "attempt": 1, "run_id": "ndl_intrinsic_seed_100"}),
        encoding="utf-8",
    )
    (run_dir / "stdout.log").write_text("prior failed stdout\n", encoding="utf-8")
    (run_dir / "stderr.log").write_text("prior failed stderr\n", encoding="utf-8")

    cfg_path = tmp_path / "mini_ir.yaml"
    cfg_data = {
        "description": "Mini IR smoke test",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {
            "run_name_prefix": "mini_ir",
            "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        },
        "runs": [
            {
                "name": "ndl_intrinsic",
                "description": "Mini NDL + intrinsic replay",
                "overrides": [
                    "data=mnist",
                    "data.validation_fraction=0.25",
                    "data.split_seed=20260819",
                    "data.test_during_training=false",
                    "experiment=mnist_incremental",
                    "experiment.base_classes=[1,7]",
                    "experiment.incremental_classes=[0]",
                    "experiment.incremental_train_limit_per_class=8",
                    "experiment.regime=ndl_ir",
                    "experiment.threshold.percentile=0.01",
                    "replay.enabled=true",
                    "replay.mode=intrinsic",
                    "replay.reuse_previous_stats=true",
                    "replay.ir_sampling_mode=gaussian_full",
                    "training.pretrain_epochs=1",
                    "neurogenesis.plasticity_epochs=2",
                    "neurogenesis.stability_epochs=2",
                    "neurogenesis.next_layer_epochs=2",
                    "neurogenesis.max_nodes=[2,2,2,2]",
                    "neurogenesis.thresholds=null",
                    "neurogenesis.objective_mode=paper_level_ae",
                    "neurogenesis.next_layer_optimization=paper_columns",
                    "neurogenesis.early_stop=null",
                    "neurogenesis.unresolved_outlier_action=record",
                    "logging.mlflow.enabled=false",
                ],
            }
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    summary_root = run_from_config(cfg_path, output_dir=out_dir, resume=False)
    assert summary_root == out_dir.resolve()

    archived_dir = run_dir / "attempts" / "attempt_01"
    assert (archived_dir / "status.json").is_file()
    assert (archived_dir / "stdout.log").read_text(encoding="utf-8") == "prior failed stdout\n"
    assert (archived_dir / "stderr.log").read_text(encoding="utf-8") == "prior failed stderr\n"

    final_status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert final_status["status"] == "completed"
    live_stdout = (run_dir / "stdout.log").read_text(encoding="utf-8")
    assert live_stdout.strip() != ""
    assert (run_dir / "stderr.log").is_file()
    # Tee must keep pytest capsys functional
    captured = capsys.readouterr()
    assert captured.out.strip() != ""

    with (run_dir / "growth_trajectory.csv").open(encoding="utf-8", newline="") as fh:
        growth_rows = list(csv.DictReader(fh))
    assert growth_rows
    assert any(
        int(r["plasticity_updates"]) > 0 and int(r["stability_updates"]) > 0
        for r in growth_rows
    )

    with (run_dir / "replay_diagnostics.csv").open(encoding="utf-8", newline="") as fh:
        rep_rows = list(csv.DictReader(fh))
    assert rep_rows
    assert {int(r["step"]) for r in rep_rows} == {2, 3}
    step3_rows = [r for r in rep_rows if int(r["step"]) == 3]
    assert {int(r["replay_class"]) for r in step3_rows} == {0, 1, 7}
    for row in rep_rows:
        for col in ("latent_mean_error", "covariance_error", "cov_condition", "round_trip_error"):
            assert math.isfinite(float(row[col]))
    # Base classes replayed during incremental step 3 must report generated_count > 0
    assert any(
        int(r["replay_class"]) in {1, 7} and int(r["generated_count"]) > 0
        for r in step3_rows
    )


def test_paired_dataset_oracle_preserves_replay_state_and_rejects_disabled_source(
    tmp_path: Path, patched_mnist
):
    import yaml

    out_dir = tmp_path / "dataset_oracle_campaign"
    cfg_path = tmp_path / "mini_dataset_oracle.yaml"
    cfg_data = {
        "description": "Mini dataset-oracle paired test",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {
            "run_name_prefix": "mini_do",
            "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        },
        "runs": [
            {
                "name": "ndl_dataset_oracle",
                "description": "Mini NDL + dataset replay",
                "overrides": [
                    "data=mnist",
                    "data.validation_fraction=0.25",
                    "data.split_seed=20260819",
                    "data.test_during_training=false",
                    "experiment=mnist_incremental",
                    "experiment.base_classes=[1,7]",
                    "experiment.incremental_classes=[0]",
                    "experiment.incremental_train_limit_per_class=8",
                    "experiment.regime=ndl_ir",
                    "experiment.threshold.percentile=0.01",
                    "replay.enabled=true",
                    "replay.mode=dataset",
                    "training.pretrain_epochs=1",
                    "neurogenesis.plasticity_epochs=2",
                    "neurogenesis.stability_epochs=2",
                    "neurogenesis.next_layer_epochs=2",
                    "neurogenesis.max_nodes=[2,2,2,2]",
                    "neurogenesis.thresholds=null",
                    "neurogenesis.objective_mode=paper_level_ae",
                    "neurogenesis.next_layer_optimization=paper_columns",
                    "neurogenesis.early_stop=null",
                    "neurogenesis.unresolved_outlier_action=record",
                    "logging.mlflow.enabled=false",
                ],
            },
            {
                "name": "cl_dataset_oracle",
                "description": "Mini CL + dataset replay",
                "control_size_from": "ndl_dataset_oracle",
                "overrides": [
                    "data=mnist",
                    "data.validation_fraction=0.25",
                    "data.split_seed=20260819",
                    "data.test_during_training=false",
                    "experiment=mnist_incremental",
                    "experiment.base_classes=[1,7]",
                    "experiment.incremental_classes=[0]",
                    "experiment.incremental_train_limit_per_class=8",
                    "experiment.regime=cl_ir",
                    "replay.enabled=true",
                    "replay.mode=dataset",
                    "training.pretrain_epochs=1",
                    "training.incremental_epochs=1",
                    "logging.mlflow.enabled=false",
                ],
            },
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    summary_root = run_from_config(cfg_path, output_dir=out_dir, resume=False)
    assert summary_root == out_dir.resolve()

    for run_id in ("ndl_dataset_oracle_seed_100", "cl_dataset_oracle_seed_100"):
        run_dir = out_dir / run_id
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        assert manifest["replay"]["enabled"] is True
        assert manifest["replay"]["mode"] == "dataset"

        ckpt = torch.load(run_dir / "checkpoints" / "final.pt", map_location="cpu", weights_only=True)
        replay_payload = ckpt["replay"]
        assert isinstance(replay_payload, dict)
        assert replay_payload["storage"] == "datamodule"
        assert replay_payload["classes"] == [0, 1, 7]
        assert all(int(v) > 0 for v in replay_payload["counts"].values())

        with (run_dir / "replay_diagnostics.csv").open(encoding="utf-8", newline="") as fh:
            rep_rows = list(csv.DictReader(fh))
        step3_classes = {int(r["replay_class"]) for r in rep_rows if int(r["step"]) == 3}
        assert step3_classes == {0, 1, 7}

    ndl_manifest = json.loads(
        (out_dir / "ndl_dataset_oracle_seed_100" / "run_manifest.json").read_text(encoding="utf-8")
    )
    from scripts.run_experiments import (
        _apply_control_model_overrides,
        _apply_experiment_model_overrides,
    )

    cl_cfg = _compose_cfg(
        [
            *cfg_data["runs"][1]["overrides"],
            f"experiment.control_hidden_sizes=[{','.join(str(w) for w in ndl_manifest['final_widths'])}]",
            "seed=100",
        ]
    )
    _apply_experiment_model_overrides(cl_cfg)
    _apply_control_model_overrides(cl_cfg)
    bad_source = {**ndl_manifest, "replay": {"enabled": False, "mode": "none"}}
    with pytest.raises(ValueError, match="replay mode 'dataset' does not match source NDL replay mode 'none'"):
        assert_paired_capacity_parity(
            cl_cfg=cl_cfg,
            source_manifest=bad_source,
            run_name="cl_dataset_oracle",
        )


def test_analyze_campaign_computes_active_organic_growth_verdict(tmp_path: Path):
    import yaml

    from scripts.analyze_replication_campaign import analyze
    from utils.replication_artifacts import GROWTH_TRAJECTORY_FIELDS

    campaign = tmp_path / "campaign"
    campaign.mkdir()
    conditions = [
        "ndl_dataset_oracle",
        "cl_dataset_oracle",
        "ndl_intrinsic",
        "cl_intrinsic",
        "ndl_no_replay",
        "cl_no_replay",
    ]
    base_classes = [1, 7]
    class_order = [1, 7, 0]
    (campaign / "claims.yaml").write_text(
        yaml.safe_dump(
            {
                "primary_mnist_claim": {
                    "id": "ndl_ir_beats_cl_ir",
                    "treatment_condition": "ndl_intrinsic",
                    "control_condition": "cl_intrinsic",
                    "primary_endpoint": "final_test_macro_mse",
                    "paired_seeds_required": 1,
                    "materiality_relative_threshold": 0.05,
                    "decision_rules": {
                        "replicated": {"min_treatment_wins": 1, "ci95_upper_bound_below": 0.0},
                        "contradicted": {"min_control_wins": 1},
                    },
                },
                "secondary_mnist_claims": [
                    {
                        "id": "organic_capacity_discovery",
                        "min_active_quota_stop_fraction": 0.80,
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    final_rows = []
    manifest_runs = []
    for cond in conditions:
        run_id = f"{cond}_seed_100"
        run_dir = campaign / run_id
        run_dir.mkdir()
        (run_dir / "run_manifest.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "condition": cond,
                    "seed": 100,
                    "evidence_tier": "exploratory",
                    "source_ndl_run_id": (
                        f"ndl_{cond.removeprefix('cl_')}_seed_100"
                        if cond.startswith("cl_")
                        else None
                    ),
                    "parameter_count": 1000,
                    "final_widths": [200, 100],
                    "base_classes": base_classes,
                    "class_order": class_order,
                    "dataset_manifest": {"split_sha256": {"test": "abc"}},
                }
            ),
            encoding="utf-8",
        )
        with (run_dir / "evaluation_trajectory.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(
                fh,
                fieldnames=[
                    "split",
                    "depth",
                    "evaluated_class",
                    "step",
                    "mean_mse",
                    "learned_status",
                ],
            )
            w.writeheader()
            for c, st in ((1, 2), (7, 2), (1, 3), (7, 3), (0, 3)):
                w.writerow(
                    {
                        "split": "val",
                        "depth": 1,
                        "evaluated_class": c,
                        "step": st,
                        "mean_mse": 0.02,
                        "learned_status": "learned",
                    }
                )
            w.writerow(
                {
                    "split": "val",
                    "depth": 1,
                    "evaluated_class": 0,
                    "step": 3,
                    "mean_mse": 0.05,
                    "learned_status": "unlearned",
                }
            )
        final_rows.append(
            {
                "run_id": run_id,
                "seed": 100,
                "condition": cond,
                "evaluated_class": "aggregate",
                "macro_mse": 0.02,
                "foreground_mse": 0.08,
            }
        )
        final_rows.append(
            {
                "run_id": run_id,
                "seed": 100,
                "condition": cond,
                "evaluated_class": "0",
                "macro_mse": 0.02,
                "foreground_mse": 0.08,
            }
        )
        manifest_runs.append(
            {
                "run_id": run_id,
                "condition": cond,
                "seed": 100,
                "status": "completed",
            }
        )

    def _row(run_id, depth, rnd, init_out, final_out, nodes, reason, unres):
        return {
            "run_id": run_id,
            "seed": 100,
            "class_id": 0,
            "depth": depth,
            "round": rnd,
            "width_before": 10,
            "width_after": 10 + nodes,
            "nodes_requested": nodes,
            "nodes_accepted": nodes,
            "threshold": 0.05,
            "initial_outliers": init_out,
            "final_outliers": final_out,
            "allowed_outliers": 10,
            "initial_mse": 0.06,
            "final_mse": 0.03,
            "plasticity_updates": 1,
            "stability_updates": 1,
            "next_layer_updates": 0,
            "stop_reason": reason,
            "budget_exhausted": unres,
            "unresolved_outliers": unres,
        }

    # ndl_intrinsic has 1 no-demand loop (depth 0) + 1 active quota-stop multi-round loop (depth 1)
    with (campaign / "ndl_intrinsic_seed_100" / "growth_trajectory.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_intrinsic_seed_100", 0, 0, 5, 5, 0, "outlier_quota_reached", False))
        w.writerow(_row("ndl_intrinsic_seed_100", 1, 1, 30, 15, 1, "outlier_quota_reached", False))
        w.writerow(_row("ndl_intrinsic_seed_100", 1, 2, 15, 8, 1, "outlier_quota_reached", False))

    # ndl_dataset_oracle has 1 unresolved loop; ndl_no_replay has 1 active quota-stop loop
    with (campaign / "ndl_dataset_oracle_seed_100" / "growth_trajectory.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_dataset_oracle_seed_100", 0, 1, 30, 20, 1, "class_cap_exhausted", True))
    with (campaign / "ndl_no_replay_seed_100" / "growth_trajectory.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_no_replay_seed_100", 0, 1, 25, 9, 1, "outlier_quota_reached", False))

    with (campaign / "final_test_metrics.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(final_rows[0]))
        w.writeheader()
        w.writerows(final_rows)

    (campaign / "campaign_manifest.json").write_text(
        json.dumps({"counts": {"failed": 0}, "runs": manifest_runs}), encoding="utf-8"
    )

    result = analyze(campaign)
    assert (campaign / "organic_growth_summary.csv").is_file()
    sec = result["secondary_verdicts"]["organic_capacity_discovery"]
    ir = sec["by_condition"]["ndl_intrinsic"]
    assert ir["total_loops"] == 2
    assert ir["no_demand_loops"] == 1
    assert ir["active_loops"] == 1
    assert ir["active_quota_stop_loops"] == 1
    assert ir["active_quota_stop_fraction"] == pytest.approx(1.0)
    assert sec["verdict"] == "passed"


def test_run_paper_config_resume_rejects_commit_and_config_mismatch(tmp_path: Path, patched_mnist):
    import yaml

    out_dir = tmp_path / "resume_guard"
    cfg_path = tmp_path / "mini_resume.yaml"
    cfg_data = {
        "description": "Mini resume guard test",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {
            "run_name_prefix": "mini_resume",
            "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        },
        "runs": [
            {
                "name": "cl_no_replay",
                "description": "Mini CL",
                "overrides": [
                    "data=mnist",
                    "data.validation_fraction=0.25",
                    "data.split_seed=20260819",
                    "data.test_during_training=false",
                    "experiment=mnist_incremental",
                    "experiment.base_classes=[1,7]",
                    "experiment.incremental_classes=[0]",
                    "experiment.incremental_train_limit_per_class=4",
                    "experiment.regime=cl",
                    "replay.enabled=false",
                    "training.pretrain_epochs=1",
                    "training.incremental_epochs=1",
                    "logging.mlflow.enabled=false",
                ],
            }
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    run_from_config(
        cfg_path,
        output_dir=out_dir,
        resume=False,
        source_git={"git_commit": "commit_aaa", "git_dirty": False},
    )

    with pytest.raises(ValueError, match="git commit changed"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_bbb", "git_dirty": False},
        )

    # Matching campaign commit but stale run commit must also reject
    cm_path = out_dir / "campaign_manifest.json"
    cm = json.loads(cm_path.read_text(encoding="utf-8"))
    cm["git_commit"] = "commit_bbb"
    cm_path.write_text(json.dumps(cm), encoding="utf-8")
    with pytest.raises(ValueError, match="cached git_commit commit_aaa"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_bbb", "git_dirty": False},
        )

    # Restore commit_aaa and tamper with resolved_config.yaml -> SHA mismatch rejected
    cm["git_commit"] = "commit_aaa"
    cm_path.write_text(json.dumps(cm), encoding="utf-8")
    resolved = out_dir / "cl_no_replay_seed_100" / "resolved_config.yaml"
    resolved.write_text(resolved.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="resolved_config.yaml missing or SHA-256 mismatch"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_aaa", "git_dirty": False},
        )


def test_diagnostic_ir_logging_preserves_training_rng(tmp_path: Path):
    import random
    import numpy as np
    from torch.utils.data import DataLoader, TensorDataset

    from models.ng_autoencoder import NGAutoEncoder
    from scripts.run_experiments import (
        _log_intrinsic_replay_examples,
        _log_ir_quality_diagnostics,
    )
    from utils.intrinsic_replay import IntrinsicReplay

    class _DummyLogger:
        def log_metrics(self, *args, **kwargs):
            return None

        def log_dict(self, *args, **kwargs):
            return None

        def log_image(self, *args, **kwargs):
            return None

        def log_figure(self, *args, **kwargs):
            return None

    class _DM:
        def get_class_dataset(self, cls, split="val"):
            return TensorDataset(torch.rand(6, 1, 2, 2), torch.full((6,), int(cls)))

    ae = NGAutoEncoder(
        input_dim=4,
        hidden_sizes=[2],
        activation="sigmoid",
        activation_latent="identity",
        activation_last="sigmoid",
    )
    ir = IntrinsicReplay(ae.encoder, ae.decoder, device=torch.device("cpu"))
    ir.fit(DataLoader(TensorDataset(torch.rand(6, 4), torch.zeros(6, dtype=torch.long)), batch_size=3))

    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    expected_py = random.random()
    expected_np = float(np.random.rand())
    expected_torch = torch.rand(4)

    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    cfg = OmegaConf.create({"model": {"input_dim": 4}, "logging": {}})
    _log_intrinsic_replay_examples(
        ir,
        classes=[0],
        view_shape=(1, 2, 2),
        logger=_DummyLogger(),
        step=1,
        samples_per_class=2,
    )
    _log_ir_quality_diagnostics(
        ir,
        ae,
        _DM(),
        [0],
        view_shape=(1, 2, 2),
        cfg=cfg,
        device=torch.device("cpu"),
        logger=_DummyLogger(),
        step=1,
    )
    assert random.random() == expected_py
    assert float(np.random.rand()) == expected_np
    assert torch.equal(torch.rand(4), expected_torch)
    assert ir.generated_counts == {}
    assert ir.diagnostic_generated_counts[0] == 2
