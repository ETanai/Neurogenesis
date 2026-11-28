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
        expected_run_ids=["ndl_no_replay_seed_100", "cl_no_replay_seed_100"],
    )
    assert cm["counts"] == {"completed": 2, "failed": 0, "pending": 0, "total": 2}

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

    def _row(
        run_id,
        depth,
        rnd,
        init_out,
        final_out,
        nodes,
        reason,
        unres,
        budget_exh=None,
    ):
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
            "budget_exhausted": unres if budget_exh is None else budget_exh,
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

    # ndl_dataset_oracle has 1 budget-exhausted loop (depth 0) + 1 non-exhausted unresolved loop (depth 1)
    with (campaign / "ndl_dataset_oracle_seed_100" / "growth_trajectory.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_dataset_oracle_seed_100", 0, 1, 30, 20, 1, "class_cap_exhausted", True, True))
        w.writerow(_row("ndl_dataset_oracle_seed_100", 1, 1, 25, 18, 1, "quality_gate_failed", True, False))
    with (campaign / "ndl_no_replay_seed_100" / "growth_trajectory.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_no_replay_seed_100", 0, 1, 25, 9, 1, "outlier_quota_reached", False))
        w.writerow(_row("ndl_no_replay_seed_100", 1, 0, 4, 4, 0, "outlier_quota_reached", False))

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

    oracle = sec["by_condition"]["ndl_dataset_oracle"]
    assert oracle["active_loops"] == 2
    assert oracle["unresolved_exhausted_loops"] == 1
    assert oracle["unresolved_other_loops"] == 1
    assert oracle["active_quota_stop_fraction"] == pytest.approx(0.0)
    assert oracle["verdict"] == "failed"

    # Missing depth row on a treatment run must fail rather than drop failed evidence
    incomplete_csv = campaign / "ndl_dataset_oracle_seed_100" / "growth_trajectory.csv"
    saved_csv = incomplete_csv.read_text(encoding="utf-8")
    with incomplete_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_dataset_oracle_seed_100", 0, 1, 30, 20, 1, "class_cap_exhausted", True, True))
    with pytest.raises(ValueError, match="Incomplete growth_trajectory.csv"):
        analyze(campaign)
    incomplete_csv.write_text(saved_csv, encoding="utf-8")

    # Missing growth_trajectory.csv on primary condition must fail rather than substitute another condition
    primary_csv = campaign / "ndl_intrinsic_seed_100" / "growth_trajectory.csv"
    primary_saved = primary_csv.read_text(encoding="utf-8")
    primary_csv.unlink()
    with pytest.raises(ValueError, match="Missing growth_trajectory.csv"):
        analyze(campaign)
    primary_csv.write_text(primary_saved, encoding="utf-8")

    # Malformed CSV fields (blank run_id, blank unresolved_outliers) and missing final_widths must fail
    bad_blank_id = _row("ndl_intrinsic_seed_100", 1, 1, 30, 20, 1, "outlier_quota_reached", False)
    bad_blank_id["run_id"] = ""
    with primary_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_intrinsic_seed_100", 0, 0, 5, 5, 0, "outlier_quota_reached", False))
        w.writerow(bad_blank_id)
    with pytest.raises(ValueError, match="Mismatched or blank run_id"):
        analyze(campaign)

    bad_unres = _row("ndl_intrinsic_seed_100", 1, 1, 30, 20, 1, "outlier_quota_reached", False)
    bad_unres["unresolved_outliers"] = ""
    with primary_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_intrinsic_seed_100", 0, 0, 5, 5, 0, "outlier_quota_reached", False))
        w.writerow(bad_unres)
    with pytest.raises(ValueError, match="unresolved_outliers"):
        analyze(campaign)

    # Blank terminal allowed_outliers on multi-round loop must fail (no fallback to first row)
    bad_term_allowed = _row("ndl_intrinsic_seed_100", 1, 2, 15, 8, 1, "outlier_quota_reached", False)
    bad_term_allowed["allowed_outliers"] = ""
    with primary_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_intrinsic_seed_100", 0, 0, 5, 5, 0, "outlier_quota_reached", False))
        w.writerow(_row("ndl_intrinsic_seed_100", 1, 1, 30, 15, 1, "outlier_quota_reached", False))
        w.writerow(bad_term_allowed)
    with pytest.raises(ValueError, match="Malformed numeric growth field"):
        analyze(campaign)

    # Malformed earlier-round booleans must fail even if terminal row is well-formed
    bad_early_bool = _row("ndl_intrinsic_seed_100", 1, 1, 30, 15, 1, "outlier_quota_reached", False)
    bad_early_bool["budget_exhausted"] = "maybe"
    with primary_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_intrinsic_seed_100", 0, 0, 5, 5, 0, "outlier_quota_reached", False))
        w.writerow(bad_early_bool)
        w.writerow(_row("ndl_intrinsic_seed_100", 1, 2, 15, 8, 1, "outlier_quota_reached", False))
    with pytest.raises(ValueError, match="budget_exhausted"):
        analyze(campaign)
    # Duplicate round index or negative count in a loop must fail
    dup_row = _row("ndl_intrinsic_seed_100", 1, 1, 30, 15, 1, "outlier_quota_reached", False)
    with primary_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_intrinsic_seed_100", 0, 0, 5, 5, 0, "outlier_quota_reached", False))
        w.writerow(dup_row)
        w.writerow(dup_row)
    with pytest.raises(ValueError, match="Duplicate round index"):
        analyze(campaign)

    neg_row = _row("ndl_intrinsic_seed_100", 1, 1, 30, 15, 1, "outlier_quota_reached", False)
    neg_row["final_outliers"] = "-1"
    with primary_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GROWTH_TRAJECTORY_FIELDS)
        w.writeheader()
        w.writerow(_row("ndl_intrinsic_seed_100", 0, 0, 5, 5, 0, "outlier_quota_reached", False))
        w.writerow(neg_row)
    with pytest.raises(ValueError, match="Negative numeric growth field"):
        analyze(campaign)
    primary_csv.write_text(primary_saved, encoding="utf-8")

    from scripts.analyze_replication_campaign import _organic_growth_summary

    manifest_file = campaign / "ndl_intrinsic_seed_100" / "run_manifest.json"
    saved_manifest = manifest_file.read_text(encoding="utf-8")
    m_obj = json.loads(saved_manifest)
    m_obj["final_widths"] = []
    manifest_file.write_text(json.dumps(m_obj), encoding="utf-8")
    cm_obj = json.loads((campaign / "campaign_manifest.json").read_text(encoding="utf-8"))
    reg_obj = yaml.safe_load((campaign / "claims.yaml").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="Missing final_widths"):
        _organic_growth_summary(campaign, cm_obj, reg_obj)
    manifest_file.write_text(saved_manifest, encoding="utf-8")


def test_run_paper_config_resume_rejects_commit_and_config_mismatch(
    tmp_path: Path, patched_mnist, monkeypatch
):
    import scripts.run_paper_config as rpc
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

    with pytest.raises(ValueError, match="dirty git working tree"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_aaa", "git_dirty": True},
        )

    with pytest.raises(ValueError, match="git commit changed"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_bbb", "git_dirty": False},
        )

    # Matching commit but edited training source must reject on source_sha256 mismatch
    with pytest.raises(ValueError, match="training source hash changed"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={
                "git_commit": "commit_aaa",
                "git_dirty": False,
                "source_sha256": "deadbeef" * 8,
            },
        )

    # Matching campaign commit but stale run commit must also reject; verify archived campaign_config.yaml
    cm_path = out_dir / "campaign_manifest.json"
    cm = json.loads(cm_path.read_text(encoding="utf-8"))
    assert cm["config_path"] == "campaign_config.yaml"
    assert (out_dir / "campaign_config.yaml").is_file()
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
    orig_resolved = resolved.read_text(encoding="utf-8")
    resolved.write_text(orig_resolved + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="resolved_config.yaml missing or SHA-256 mismatch"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_aaa", "git_dirty": False},
        )

    # Restore resolved_config.yaml; changing cfg_path + manifest SHA without matching archived YAML rejects
    from utils.replication_artifacts import sha256_file

    resolved.write_text(orig_resolved, encoding="utf-8")
    cfg_data_edited = yaml.safe_load(yaml.safe_dump(cfg_data, sort_keys=False))
    cfg_data_edited["runs"][0]["overrides"].append("training.base_lr=0.002")
    cfg_path.write_text(yaml.safe_dump(cfg_data_edited, sort_keys=False), encoding="utf-8")
    cm["config_sha256"] = sha256_file(cfg_path)
    cm_path.write_text(json.dumps(cm), encoding="utf-8")
    with pytest.raises(ValueError, match="archived campaign_config.yaml hash"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_aaa", "git_dirty": False},
        )

    # Restore cfg_path and simulate Hydra-default effective config drift via _compose_cfg
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    cm["config_sha256"] = sha256_file(cfg_path)
    cm_path.write_text(json.dumps(cm), encoding="utf-8")
    orig_compose = rpc._compose_cfg

    def _drifted_compose(overrides):
        drifted = orig_compose(overrides)
        from omegaconf import open_dict

        with open_dict(drifted):
            drifted.training.base_lr = float(drifted.training.base_lr) * 2.0
        return drifted

    monkeypatch.setattr(rpc, "_compose_cfg", _drifted_compose)
    with pytest.raises(ValueError, match="effective training configuration changed"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_aaa", "git_dirty": False},
        )
    monkeypatch.setattr(rpc, "_compose_cfg", orig_compose)

    # Non-object campaign manifests ("null", '"foo"', "[]") must fail on sequential resume
    orig_cm_raw = cm_path.read_text(encoding="utf-8")
    for raw_bad in ("null", '"foo"', "[]"):
        cm_path.write_text(raw_bad, encoding="utf-8")
        with pytest.raises(ValueError, match="must be a JSON object"):
            run_from_config(
                cfg_path,
                output_dir=out_dir,
                resume=True,
                source_git={"git_commit": "commit_aaa", "git_dirty": False},
            )
    cm_path.write_text(orig_cm_raw, encoding="utf-8")

    # Non-object run_manifest.json ("null", '"foo"', "[]") and stringified final_widths must fail on resume
    rm_file = out_dir / "cl_no_replay_seed_100" / "run_manifest.json"
    orig_rm_raw = rm_file.read_text(encoding="utf-8")
    for raw_bad in ("null", '"foo"', "[]"):
        rm_file.write_text(raw_bad, encoding="utf-8")
        with pytest.raises(ValueError, match="must be a JSON object"):
            run_from_config(
                cfg_path,
                output_dir=out_dir,
                resume=True,
                source_git={"git_commit": "commit_aaa", "git_dirty": False},
            )
    rm_str_w = json.loads(orig_rm_raw)
    rm_str_w["final_widths"] = [str(w) for w in rm_str_w["final_widths"]]
    rm_file.write_text(json.dumps(rm_str_w), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid integer"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_aaa", "git_dirty": False},
        )
    rm_file.write_text(orig_rm_raw, encoding="utf-8")

    # Verify clean resume skips execution completely
    monkeypatch.setattr(
        rpc,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not re-run")),
    )
    run_from_config(
        cfg_path,
        output_dir=out_dir,
        resume=True,
        source_git={"git_commit": "commit_aaa", "git_dirty": False},
    )

    # Changed live dataset split hash or missing recorded split hash must reject on resume
    rm_path = out_dir / "cl_no_replay_seed_100" / "run_manifest.json"
    rm_obj = json.loads(rm_path.read_text(encoding="utf-8"))
    orig_splits = dict(rm_obj["dataset_manifest"]["split_sha256"])
    rm_obj["dataset_manifest"]["split_sha256"] = {"train": "changed", "val": "changed", "test": "changed"}
    rm_path.write_text(json.dumps(rm_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="live dataset split_sha256"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_aaa", "git_dirty": False},
        )
    rm_obj["dataset_manifest"] = {}
    rm_path.write_text(json.dumps(rm_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="live dataset split_sha256"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_aaa", "git_dirty": False},
        )
    rm_obj["dataset_manifest"] = {"split_sha256": orig_splits}
    rm_path.write_text(json.dumps(rm_obj), encoding="utf-8")


def test_run_paper_config_resume_handles_incremental_checkpoint_grown_widths(
    tmp_path: Path, patched_mnist, monkeypatch
):
    import scripts.run_paper_config as rpc
    import yaml

    from models.ng_autoencoder import NGAutoEncoder

    monkeypatch.setenv("HOME", str(tmp_path))

    # Save a standalone grown incremental checkpoint matching MNIST base classes [1, 7]
    ckpt_path = tmp_path / "grown_base.pt"
    grown_ae = NGAutoEncoder(
        input_dim=784,
        hidden_sizes=[202, 100, 75, 20],
        activation="relu",
        activation_latent="identity",
        activation_last="sigmoid",
    )
    torch.save(
        {
            "state_dict": grown_ae.state_dict(),
            "hidden_sizes": [202, 100, 75, 20],
            "input_dim": 784,
            "base_classes": [1, 7],
            "learned": [1, 7],
            "thresholds": [0.05, 0.05, 0.05, 0.05],
            "eval_records": [],
            "training_stats": {},
            "replay_mode": "intrinsic",
            "replay": None,
            "growth_reports": {},
            "replay_diagnostics": [],
            "threshold_history": [],
        },
        ckpt_path,
    )

    out_dir = tmp_path / "inc_ckpt_resume"
    cfg_path = tmp_path / "mini_inc_resume.yaml"
    cfg_data = {
        "description": "Incremental checkpoint resume equivalence test",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {"run_name_prefix": "mini_inc_resume"},
        "runs": [
            {
                "name": "cl_no_replay",
                "description": "Resume from checkpoint",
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
                    'training.incremental_checkpoint="~/grown_base.pt"',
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
        source_git={"git_commit": "commit_inc", "git_dirty": False},
    )

    monkeypatch.setattr(
        rpc,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not re-run")),
    )
    run_from_config(
        cfg_path,
        output_dir=out_dir,
        resume=True,
        source_git={"git_commit": "commit_inc", "git_dirty": False},
    )


def test_evaluate_campaign_test_rejects_partial_campaign(
    tmp_path: Path, patched_mnist, monkeypatch
):
    import shutil
    import yaml

    import scripts.evaluate_replication_test as eval_mod
    from utils.replication_artifacts import sha256_file

    out_dir = tmp_path / "partial_eval"
    cfg_path = tmp_path / "mini_two_conds.yaml"
    base_overrides = [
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
    ]
    cfg_data = {
        "description": "Two-condition partial campaign rejection test",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {"run_name_prefix": "mini_partial"},
        "runs": [
            {"name": "cl_no_replay", "description": "Cond A", "overrides": base_overrides},
            {"name": "cl_no_replay_b", "description": "Cond B", "overrides": base_overrides},
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    # Run only the first condition, leaving the manifest as a partial campaign
    from scripts.run_experiments import run as real_run

    run1_cfg = _compose_cfg([*base_overrides, "seed=100"])
    run1_dir = out_dir / "cl_no_replay_seed_100"
    run1_cfg.training.checkpoint_dir = str(run1_dir / "checkpoints")
    res1 = real_run(run1_cfg)
    rm1 = write_run_artifacts(
        run_dir=run1_dir,
        campaign_id="partial_eval",
        run_id="cl_no_replay_seed_100",
        condition="cl_no_replay",
        seed=100,
        cfg=run1_cfg,
        status="completed",
        started_at="2026-11-28T16:00:00Z",
        completed_at="2026-11-28T16:00:05Z",
        elapsed_seconds=5.0,
        result=res1,
    )
    local_cfg = out_dir / "campaign_config.yaml"
    local_cfg.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    # 0) Relative --config path archives campaign_config.yaml and passes sealed test evaluation
    with monkeypatch.context() as m_rel:
        m_rel.chdir(tmp_path)
        rel_cfg_dir = Path("config/paper")
        rel_cfg_dir.mkdir(parents=True, exist_ok=True)
        rel_cfg_path = rel_cfg_dir / "mini_rel.yaml"
        rel_out = Path("artifacts/rel_campaign")
        rel_cfg_data = {
            "description": "Relative config sealed evaluation test",
            "evidence_tier": "smoke",
            "allow_unresolved_record": True,
            "repetitions": 1,
            "seed": {"base": 100, "strategy": "sequential"},
            "mlflow": {
                "run_name_prefix": "mini_rel",
                "tracking_uri": f"sqlite:///{(tmp_path / 'rel_mlflow.db').as_posix()}",
            },
            "runs": [
                {"name": "cl_no_replay", "description": "Cond A", "overrides": base_overrides},
            ],
        }
        rel_cfg_path.write_text(yaml.safe_dump(rel_cfg_data, sort_keys=False), encoding="utf-8")
        from scripts.run_paper_config import run_from_config

        run_from_config(
            rel_cfg_path,
            output_dir=rel_out,
            resume=False,
            source_git={"git_commit": "commit_rel", "git_dirty": False},
        )
        rel_cm = json.loads((rel_out / "campaign_manifest.json").read_text(encoding="utf-8"))
        assert rel_cm["config_path"] == "campaign_config.yaml"
        assert (rel_out / "campaign_config.yaml").is_file()
        assert evaluate_campaign_test(rel_out).is_file()

    # 1) Partial manifest produced with expected_run_ids / pending count must fail
    cm_partial = update_campaign_manifest(
        campaign_dir=out_dir,
        campaign_id="partial_eval",
        config_path=local_cfg,
        run_manifests=[rm1],
        expected_run_ids=["cl_no_replay_seed_100", "cl_no_replay_b_seed_100"],
    )
    with pytest.raises(ValueError, match="incomplete or has failed runs"):
        evaluate_campaign_test(out_dir)

    # Negative and non-integer pending counts must also fail
    cm_neg = dict(cm_partial)
    cm_neg["counts"] = {"completed": 1, "failed": 0, "pending": -1, "total": 1}
    (out_dir / "campaign_manifest.json").write_text(json.dumps(cm_neg), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete or has failed runs"):
        evaluate_campaign_test(out_dir)

    cm_float = dict(cm_partial)
    cm_float["counts"] = {"completed": 1, "failed": 0, "pending": 0.5, "total": 1}
    (out_dir / "campaign_manifest.json").write_text(json.dumps(cm_float), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid integer"):
        evaluate_campaign_test(out_dir)

    # 2) Even if expected_run_ids is omitted and counts.total=1, frozen config roster rejects it
    update_campaign_manifest(
        campaign_dir=out_dir,
        campaign_id="partial_eval",
        config_path=local_cfg,
        run_manifests=[rm1],
    )
    with pytest.raises(ValueError, match="incomplete against frozen config"):
        evaluate_campaign_test(out_dir)

    # 3) Random-seed config with 4 runs (4 == 2*2) across 4 distinct seeds missing condition coverage must fail
    rand_cfg = dict(cfg_data)
    rand_cfg["repetitions"] = 2
    rand_cfg["seed"] = {"base": 100, "strategy": "random"}
    local_cfg.write_text(yaml.safe_dump(rand_cfg, sort_keys=False), encoding="utf-8")
    update_campaign_manifest(
        campaign_dir=out_dir,
        campaign_id="partial_eval",
        config_path=local_cfg,
        run_manifests=[
            dict(rm1, run_id=f"cl_no_replay_seed_{s}", condition="cl_no_replay", seed=s)
            for s in (100, 101, 102, 103)
        ],
    )
    with pytest.raises(ValueError, match="incomplete seed/condition coverage"):
        evaluate_campaign_test(out_dir)

    # 4) Missing or unhashed referenced campaign config YAML must fail rather than skipping roster check
    local_cfg.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    update_campaign_manifest(
        campaign_dir=out_dir,
        campaign_id="partial_eval",
        config_path=local_cfg,
        run_manifests=[rm1],
    )
    local_cfg.unlink()
    with pytest.raises(ValueError, match="Campaign config file referenced by manifest is missing"):
        evaluate_campaign_test(out_dir)

    local_cfg.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "campaign_manifest.json").write_text(
        json.dumps(
            {
                "campaign_id": "partial_eval",
                "config_path": "campaign_config.yaml",
                "counts": {"completed": 1, "failed": 0, "pending": 0, "total": 1},
                "runs": [
                    {"run_id": rm1["run_id"], "condition": rm1["condition"], "seed": rm1["seed"], "status": "completed"},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Campaign config SHA-256 missing or mismatch"):
        evaluate_campaign_test(out_dir)

    # 5) Preflight must reject copied/mismatched or mislabeled 2nd run BEFORE evaluating run 1 on test split
    eval_calls: list[Path] = []
    monkeypatch.setattr(
        eval_mod,
        "evaluate_run_on_test",
        lambda path, **kw: (eval_calls.append(path), [])[1],
    )
    run2_dir = out_dir / "cl_no_replay_b_seed_100"
    shutil.copytree(run1_dir, run2_dir)
    rm2_fake = dict(rm1, run_id="cl_no_replay_b_seed_100", condition="cl_no_replay_b")
    base_cm = {
        "campaign_id": "partial_eval",
        "config_path": "campaign_config.yaml",
        "config_sha256": sha256_file(local_cfg),
        "counts": {"completed": 2, "failed": 0, "pending": 0, "total": 2},
        "expected_run_ids": ["cl_no_replay_seed_100", "cl_no_replay_b_seed_100"],
        "runs": [
            {"run_id": rm1["run_id"], "condition": rm1["condition"], "seed": rm1["seed"], "status": "completed"},
            {"run_id": rm2_fake["run_id"], "condition": rm2_fake["condition"], "seed": rm2_fake["seed"], "status": "completed"},
        ],
    }
    (out_dir / "campaign_manifest.json").write_text(json.dumps(base_cm), encoding="utf-8")
    with pytest.raises(ValueError, match="Run identity mismatch"):
        evaluate_campaign_test(out_dir)
    assert eval_calls == []

    # Mislabeled run matching run_manifest.json wrong condition/seed must still fail before evaluation
    run2_rm = json.loads((run2_dir / "run_manifest.json").read_text(encoding="utf-8"))
    run2_rm["run_id"] = "cl_no_replay_b_seed_100"
    run2_rm["condition"] = "cl_no_replay"
    run2_rm["seed"] = 200
    (run2_dir / "run_manifest.json").write_text(json.dumps(run2_rm), encoding="utf-8")
    mislabeled_cm = dict(base_cm)
    mislabeled_cm["runs"] = [
        {"run_id": rm1["run_id"], "condition": rm1["condition"], "seed": rm1["seed"], "status": "completed"},
        {"run_id": "cl_no_replay_b_seed_100", "condition": "cl_no_replay", "seed": 200, "status": "completed"},
    ]
    (out_dir / "campaign_manifest.json").write_text(json.dumps(mislabeled_cm), encoding="utf-8")
    with pytest.raises(ValueError, match="Run identity mismatch"):
        evaluate_campaign_test(out_dir)
    assert eval_calls == []

    # Omitting condition, seed, or campaign_id must also fail preflight before evaluation
    for bad_key in ("condition", "seed"):
        omitted_cm = json.loads(json.dumps(base_cm))
        del omitted_cm["runs"][1][bad_key]
        (out_dir / "campaign_manifest.json").write_text(json.dumps(omitted_cm), encoding="utf-8")
        with pytest.raises(ValueError):
            evaluate_campaign_test(out_dir)
        assert eval_calls == []

    no_camp_id_cm = json.loads(json.dumps(base_cm))
    no_camp_id_cm["campaign_id"] = ""
    (out_dir / "campaign_manifest.json").write_text(json.dumps(no_camp_id_cm), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required campaign_id"):
        evaluate_campaign_test(out_dir)
    assert eval_calls == []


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


def test_evaluate_run_on_test_rejects_modified_resolved_config(tmp_path: Path, patched_mnist):
    import yaml

    from scripts.evaluate_replication_test import evaluate_run_on_test

    out_dir = tmp_path / "sealed_eval_guard"
    cfg_path = tmp_path / "mini_eval.yaml"
    cfg_data = {
        "description": "Sealed evaluator resolved_config tamper check",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {"run_name_prefix": "mini_eval"},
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
    run_from_config(cfg_path, output_dir=out_dir, resume=False)

    run_dir = out_dir / "cl_no_replay_seed_100"
    resolved_path = run_dir / "resolved_config.yaml"
    resolved_cfg = OmegaConf.load(resolved_path)
    resolved_cfg.model.activation = "tanh"
    resolved_path.write_text(OmegaConf.to_yaml(resolved_cfg, resolve=True), encoding="utf-8")

    with pytest.raises(ValueError, match="Resolved config SHA-256 mismatch"):
        evaluate_run_on_test(run_dir)


def test_threshold_refresh_preserves_training_rng_for_dataset_and_replay():
    import random
    import numpy as np
    from torch.utils.data import DataLoader, TensorDataset

    from data.mnist_datamodule import _ListSampler
    from models.ng_autoencoder import NGAutoEncoder
    from scripts.run_experiments import _refresh_thresholds_for_learned_classes
    from utils.dataset_replay import DatasetReplay
    from utils.intrinsic_replay import IntrinsicReplay

    class _DummyLogger:
        def log_metrics(self, *args, **kwargs):
            return None

    class _DM:
        def __init__(self, dataset):
            self.dataset = dataset

        def get_combined_dataset(self, classes, split="train"):
            return self.dataset

        def get_combined_dataloader(self, classes, split="train", shuffle=False):
            return DataLoader(self.dataset, batch_size=3, shuffle=shuffle)

    torch.manual_seed(7)
    train_ds = TensorDataset(torch.rand(6, 4), torch.zeros(6, dtype=torch.long))
    dm = _DM(train_ds)
    ae = NGAutoEncoder(
        input_dim=4,
        hidden_sizes=[2],
        activation="sigmoid",
        activation_latent="identity",
        activation_last="sigmoid",
    )
    ir = IntrinsicReplay(ae.encoder, ae.decoder, device=torch.device("cpu"))
    ir.fit(DataLoader(train_ds, batch_size=3))
    dr = DatasetReplay(input_dim=4)
    dr.fit(DataLoader(train_ds, batch_size=3))

    def _baseline():
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)
        sampler = _ListSampler(list(range(10)), shuffle=True)
        return random.random(), float(np.random.rand()), torch.rand(4), list(iter(sampler))

    exp_py, exp_np, exp_t, exp_perm = _baseline()
    for source, rep in (("dataset", None), ("replay", ir), ("replay", dr)):
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)
        cfg = OmegaConf.create(
            {
                "data": {"batch_size": 3, "num_workers": 0},
                "training": {"device": "cpu"},
                "experiment": {
                    "threshold": {
                        "percentile": 0.9,
                        "margin": 0.0,
                        "minimum": 0.0,
                        "refresh_source": source,
                        "refresh_samples_per_class": 4,
                    }
                },
            }
        )
        vals = _refresh_thresholds_for_learned_classes(
            ae, dm, cfg, learned=[0], logger=_DummyLogger(), replay=rep, before_class=1
        )
        assert len(vals) == 1
        sampler = _ListSampler(list(range(10)), shuffle=True)
        assert random.random() == exp_py
        assert float(np.random.rand()) == exp_np
        assert torch.equal(torch.rand(4), exp_t)
        assert list(iter(sampler)) == exp_perm


def test_dataset_replay_refresh_preserves_generated_counts_in_diagnostics(patched_mnist):
    from scripts.run_experiments import _bootstrap_replay, run

    cfg = _compose_cfg(
        [
            "data=mnist",
            "data.batch_size=4",
            "data.num_workers=0",
            "data.validation_fraction=0.25",
            "data.split_seed=20260819",
            "data.test_during_training=false",
            "experiment=mnist_incremental",
            "experiment.base_classes=[1]",
            "experiment.incremental_classes=[0,2]",
            "experiment.incremental_train_limit_per_class=4",
            "experiment.regime=cl_ir",
            "replay.enabled=true",
            "replay.mode=dataset",
            "replay.reuse_previous_stats=false",
            "training.pretrain_epochs=1",
            "training.incremental_epochs=1",
            "training.device=cpu",
            "logging.mlflow.enabled=false",
            "seed=13",
        ]
    )
    res = run(cfg)
    replay = res["replay"]
    assert sum(replay.generated_counts.values()) > 0
    step_final = [r for r in res["replay_diagnostics"] if int(r["step"]) == 3]
    assert step_final
    assert any(int(r["generated_count"]) > 0 for r in step_final)

    # Verify preserve_counts=True keeps BOTH train and diagnostic counters, while preserve_counts=False clears both
    replay.sample_images(1, 2, counter="diagnostic")
    saved_train = dict(replay.generated_counts)
    saved_diag = dict(replay.diagnostic_generated_counts)
    assert sum(saved_diag.values()) > 0
    _bootstrap_replay(
        replay,
        res["datamodule"],
        [1, 0, 2],
        batch_size=4,
        num_workers=0,
        reset_stats=True,
        preserve_counts=True,
    )
    assert replay.generated_counts == saved_train
    assert replay.diagnostic_generated_counts == saved_diag

    _bootstrap_replay(
        replay,
        res["datamodule"],
        [1],
        batch_size=4,
        num_workers=0,
        reset_stats=True,
        preserve_counts=False,
    )
    assert replay.generated_counts == {}
    assert replay.diagnostic_generated_counts == {}


def test_run_from_config_resets_cuda_peak_memory_between_conditions(
    tmp_path: Path, patched_mnist, monkeypatch
):
    import yaml
    from omegaconf import open_dict

    from scripts.run_gpu_router_campaign import _validation_metrics

    out_cpu = tmp_path / "cpu_only_visible_gpu"
    out_cuda = tmp_path / "cuda_peak_reset"
    cfg_path = tmp_path / "mini_two_conds.yaml"
    base_overrides = [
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
    ]
    cfg_data = {
        "description": "Two-condition CUDA peak reset test",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {"run_name_prefix": "mini_cuda"},
        "runs": [
            {"name": "cl_no_replay", "description": "Cond A", "overrides": base_overrides},
            {"name": "cl_no_replay_b", "description": "Cond B", "overrides": base_overrides},
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    reset_calls: list[tuple[int, ...]] = []
    empty_cache_calls: list[int] = []
    peak_seq = iter([1111, 2222])
    current_peak = {"alloc": 0, "resv": 0}
    cuda_flag = {"on": True}

    def _fake_reset(*args):
        reset_calls.append(tuple(int(a) for a in args))
        val = next(peak_seq)
        current_peak["alloc"] = val
        current_peak["resv"] = val * 2

    def _fake_empty_cache():
        empty_cache_calls.append(1)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_flag["on"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_args, **_kwargs: "MockGPU")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", _fake_empty_cache)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", _fake_reset)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args, **kwargs: current_peak["alloc"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *args, **kwargs: current_peak["resv"])

    # Keep CPU training unaffected while preserving configured device for artifact metadata
    import scripts.run_paper_config as rpc
    from scripts.run_experiments import run as real_run

    def _run_with_real_cpu(cfg):
        prev_device = cfg.training.device
        cuda_flag["on"] = False
        with open_dict(cfg):
            cfg.training.device = "cpu"
        try:
            return real_run(cfg)
        finally:
            with open_dict(cfg):
                cfg.training.device = prev_device
            cuda_flag["on"] = True

    monkeypatch.setattr(rpc, "run", _run_with_real_cpu)

    # 1) CPU-explicit run must not reset, empty CUDA cache, or record CUDA peak stats even when a GPU is visible
    run_from_config(cfg_path, output_dir=out_cpu, resume=False, device="cpu")
    assert reset_calls == []
    assert empty_cache_calls == []
    cpu_m0 = json.loads((out_cpu / "cl_no_replay_seed_100" / "resource_metrics.json").read_text(encoding="utf-8"))
    assert cpu_m0["peak_cuda_allocated_bytes"] is None
    assert cpu_m0["peak_cuda_reserved_bytes"] is None

    # 2) Auto/CUDA-targeted run must reset peak stats and flush cache between conditions (pre + post per run = 4)
    run_from_config(cfg_path, output_dir=out_cuda, resume=False, device="auto")
    assert reset_calls == [(0,), (0,)]
    assert len(empty_cache_calls) == 4
    m0 = json.loads((out_cuda / "cl_no_replay_seed_100" / "resource_metrics.json").read_text(encoding="utf-8"))
    m1 = json.loads((out_cuda / "cl_no_replay_b_seed_100" / "resource_metrics.json").read_text(encoding="utf-8"))
    assert m0["peak_cuda_allocated_bytes"] == 1111
    assert m1["peak_cuda_allocated_bytes"] == 2222
    assert m0["peak_process_rss_is_process_lifetime"] is True
    assert m0["shared_process_condition_index"] == 0
    assert m1["shared_process_condition_index"] == 1

    rm0 = json.loads((out_cuda / "cl_no_replay_seed_100" / "run_manifest.json").read_text(encoding="utf-8"))
    val_metrics = _validation_metrics(out_cuda / "cl_no_replay_seed_100", rm0)
    final_step = val_metrics[len(rm0["class_order"])]
    assert "resources/peak_process_rss_is_process_lifetime" not in final_step
    assert "resources/shared_process_condition_index" not in final_step


def _mini_cl_overrides() -> list[str]:
    return [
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
    ]


def test_evaluate_campaign_test_rejects_wrong_seed_copied_artifacts(
    tmp_path: Path, patched_mnist, monkeypatch
):
    import scripts.evaluate_replication_test as eval_mod
    import shutil
    import yaml

    out_dir = tmp_path / "wrong_seed_eval"
    cfg_path = tmp_path / "mini_one_rep.yaml"
    cfg_data = {
        "description": "Copied wrong-seed preflight rejection test",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {"run_name_prefix": "mini_seed"},
        "runs": [
            {"name": "cl_no_replay", "description": "Cond A", "overrides": _mini_cl_overrides()},
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    run_from_config(cfg_path, output_dir=out_dir, resume=False)

    run100_dir = out_dir / "cl_no_replay_seed_100"
    run101_dir = out_dir / "cl_no_replay_seed_101"
    shutil.copytree(run100_dir, run101_dir)
    rm100 = json.loads((run100_dir / "run_manifest.json").read_text(encoding="utf-8"))
    rm101 = json.loads((run101_dir / "run_manifest.json").read_text(encoding="utf-8"))
    rm101["run_id"] = "cl_no_replay_seed_101"
    rm101["seed"] = 101
    (run101_dir / "run_manifest.json").write_text(json.dumps(rm101), encoding="utf-8")

    cfg_two_rep = dict(cfg_data, repetitions=2)
    arch_cfg = out_dir / "campaign_config.yaml"
    arch_cfg.write_text(yaml.safe_dump(cfg_two_rep, sort_keys=False), encoding="utf-8")
    update_campaign_manifest(
        campaign_dir=out_dir,
        campaign_id=out_dir.name,
        config_path=arch_cfg,
        run_manifests=[rm100, rm101],
        expected_run_ids=["cl_no_replay_seed_100", "cl_no_replay_seed_101"],
    )

    orig_eval = eval_mod.evaluate_run_on_test
    eval_calls: list[Path] = []
    monkeypatch.setattr(
        eval_mod,
        "evaluate_run_on_test",
        lambda path, **kw: (eval_calls.append(path), [])[1],
    )

    # 1) Copied resolved_config.yaml still records seed 100 -> rejected in preflight before eval
    with pytest.raises(ValueError, match="Resolved config seed mismatch"):
        evaluate_campaign_test(out_dir)
    assert eval_calls == []

    # 2) Even if resolved_config.yaml is rewritten to seed 101 with matching hash, final.pt still records seed 100
    from omegaconf import open_dict
    from utils.replication_artifacts import sha256_file

    resolved101 = run101_dir / "resolved_config.yaml"
    cfg101 = OmegaConf.load(resolved101)
    with open_dict(cfg101):
        cfg101.seed = 101
    resolved101.write_text(OmegaConf.to_yaml(cfg101, resolve=True), encoding="utf-8")
    rm101["config_sha256"] = sha256_file(resolved101)
    (run101_dir / "run_manifest.json").write_text(json.dumps(rm101), encoding="utf-8")

    with pytest.raises(ValueError, match="Checkpoint seed mismatch"):
        evaluate_campaign_test(out_dir)
    assert eval_calls == []

    # Direct evaluate_run_on_test must also reject the checkpoint seed mismatch
    monkeypatch.setattr(eval_mod, "evaluate_run_on_test", orig_eval)
    with pytest.raises(ValueError, match="Checkpoint seed mismatch"):
        orig_eval(run101_dir)


def test_run_paper_config_rejects_campaign_config_archive_drift(
    tmp_path: Path, patched_mnist, monkeypatch
):
    import scripts.run_paper_config as rpc
    from scripts.run_experiments import run as real_run
    from utils.replication_artifacts import sha256_bytes
    import yaml

    cfg_path = tmp_path / "mini_two_conds.yaml"
    cfg_data = {
        "description": "Archive drift rejection test",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {"run_name_prefix": "mini_drift"},
        "runs": [
            {"name": "cl_no_replay", "description": "Cond A", "overrides": _mini_cl_overrides()},
            {"name": "cl_no_replay_b", "description": "Cond B", "overrides": _mini_cl_overrides()},
        ],
    }
    raw_bytes = yaml.safe_dump(cfg_data, sort_keys=False).encode("utf-8")
    cfg_path.write_bytes(raw_bytes)
    orig_sha = sha256_bytes(raw_bytes)

    # 1) Archive tampered between runs via on_run_completed must fail immediately after run 1
    out_between = tmp_path / "drift_between"

    def _tamper_between(run_dir: Path, rm: dict) -> None:
        if rm["condition"] == "cl_no_replay":
            (out_between / "campaign_config.yaml").write_bytes(raw_bytes + b"\n# drifted between runs\n")

    with pytest.raises(ValueError, match="drifted"):
        run_from_config(cfg_path, output_dir=out_between, resume=False, on_run_completed=_tamper_between)

    cm_between = json.loads((out_between / "campaign_manifest.json").read_text(encoding="utf-8"))
    assert cm_between["config_sha256"] == orig_sha
    assert not (out_between / "cl_no_replay_b_seed_100").exists()

    # 2) Archive tampered mid-run must fail before certifying edited YAML, and restoring + resuming reconciles
    out_during = tmp_path / "drift_during"
    call_counter = {"n": 0}

    def _run_and_tamper_second(cfg):
        call_counter["n"] += 1
        res = real_run(cfg)
        if call_counter["n"] == 2:
            (out_during / "campaign_config.yaml").write_bytes(raw_bytes + b"\n# drifted mid-run\n")
        return res

    monkeypatch.setattr(rpc, "run", _run_and_tamper_second)
    with pytest.raises(ValueError, match="drifted before manifest update"):
        run_from_config(
            cfg_path,
            output_dir=out_during,
            resume=False,
            source_git={"git_commit": "commit_drift", "git_dirty": False},
        )

    cm_during = json.loads((out_during / "campaign_manifest.json").read_text(encoding="utf-8"))
    assert cm_during["config_sha256"] == orig_sha
    assert cm_during["counts"]["pending"] == 1
    assert len(cm_during["runs"]) == 1
    rm2 = json.loads((out_during / "cl_no_replay_b_seed_100" / "run_manifest.json").read_text(encoding="utf-8"))
    assert rm2["status"] == "completed"

    (out_during / "campaign_config.yaml").write_bytes(raw_bytes)
    monkeypatch.setattr(
        rpc,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not re-run completed cached runs")),
    )
    run_from_config(
        cfg_path,
        output_dir=out_during,
        resume=True,
        source_git={"git_commit": "commit_drift", "git_dirty": False},
    )
    cm_reconciled = json.loads((out_during / "campaign_manifest.json").read_text(encoding="utf-8"))
    assert cm_reconciled["counts"] == {"completed": 2, "failed": 0, "pending": 0, "total": 2}
    assert len(cm_reconciled["runs"]) == 2
    assert evaluate_campaign_test(out_during).is_file()

    # 3) Archive tampered in final run's on_run_completed callback must raise rather than succeed
    monkeypatch.setattr(rpc, "run", real_run)
    cfg_one_path = tmp_path / "mini_one_cond_cb.yaml"
    cfg_one_data = dict(cfg_data, runs=[cfg_data["runs"][0]])
    one_bytes = yaml.safe_dump(cfg_one_data, sort_keys=False).encode("utf-8")
    cfg_one_path.write_bytes(one_bytes)
    out_final_cb = tmp_path / "drift_final_cb"

    def _tamper_final_cb(run_dir: Path, rm: dict) -> None:
        (out_final_cb / "campaign_config.yaml").write_bytes(one_bytes + b"\n# drifted in final callback\n")

    with pytest.raises(ValueError, match="drifted after"):
        run_from_config(cfg_one_path, output_dir=out_final_cb, resume=False, on_run_completed=_tamper_final_cb)


def test_run_paper_config_random_seed_resume_preserves_frozen_roster(
    tmp_path: Path, patched_mnist, monkeypatch
):
    import scripts.run_paper_config as rpc
    from scripts.run_experiments import run as real_run
    import yaml

    out_dir = tmp_path / "random_resume"
    cfg_path = tmp_path / "mini_random_resume.yaml"
    cfg_data = {
        "description": "Random-seed resume preserves frozen roster",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 2,
        "seed": {"base": 100, "strategy": "random"},
        "mlflow": {"run_name_prefix": "mini_rand_resume"},
        "runs": [
            {"name": "cl_no_replay", "description": "Cond A", "overrides": _mini_cl_overrides()},
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    # Initial attempt draws [100, 101]; interrupt during seed 101
    monkeypatch.setattr(rpc, "_generate_seeds", lambda *_a, **_kw: [100, 101])

    def _interrupt_on_101(cfg):
        if int(cfg.seed) == 101:
            raise RuntimeError("simulated interruption at seed 101")
        return real_run(cfg)

    monkeypatch.setattr(rpc, "run", _interrupt_on_101)
    with pytest.raises(RuntimeError, match="simulated interruption at seed 101"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=False,
            source_git={"git_commit": "commit_rand", "git_dirty": False},
        )

    cm_partial = json.loads((out_dir / "campaign_manifest.json").read_text(encoding="utf-8"))
    assert cm_partial["expected_run_ids"] == ["cl_no_replay_seed_100", "cl_no_replay_seed_101"]

    # Non-object campaign_manifest.json ("[]", "null", '"foo"') must fail instead of falling through to seed generation
    from utils.replication_artifacts import sha256_file

    orig_cfg_text = cfg_path.read_text(encoding="utf-8")
    orig_arch_bytes = (out_dir / "campaign_config.yaml").read_bytes()
    orig_cm_text = (out_dir / "campaign_manifest.json").read_text(encoding="utf-8")
    for raw_bad in ("[]", "null", '"foo"'):
        (out_dir / "campaign_manifest.json").write_text(raw_bad, encoding="utf-8")
        with pytest.raises(ValueError, match="must be a JSON object"):
            run_from_config(
                cfg_path,
                output_dir=out_dir,
                resume=True,
                source_git={"git_commit": "commit_rand", "git_dirty": False},
            )

    # Restore valid state and test non-object run_manifest.json ("[]", "null", '"foo"') on random resume
    (out_dir / "campaign_manifest.json").write_text(orig_cm_text, encoding="utf-8")
    rm100_file = out_dir / "cl_no_replay_seed_100" / "run_manifest.json"
    orig_rm100_text = rm100_file.read_text(encoding="utf-8")
    for raw_bad in ("[]", "null", '"foo"'):
        rm100_file.write_text(raw_bad, encoding="utf-8")
        with pytest.raises(ValueError, match="must be a JSON object"):
            run_from_config(
                cfg_path,
                output_dir=out_dir,
                resume=True,
                source_git={"git_commit": "commit_rand", "git_dirty": False},
            )
    rm100_file.write_text(orig_rm100_text, encoding="utf-8")

    # Multi-rep random resume must still enforce exact integer seed.base even with matching digests
    bad_base_cfg = dict(cfg_data, seed={"base": 100.5, "strategy": "random"})
    bad_base_yaml = yaml.safe_dump(bad_base_cfg, sort_keys=False)
    cfg_path.write_text(bad_base_yaml, encoding="utf-8")
    (out_dir / "campaign_config.yaml").write_text(bad_base_yaml, encoding="utf-8")
    bad_cm = json.loads(orig_cm_text)
    bad_cm["config_sha256"] = sha256_file(cfg_path)
    (out_dir / "campaign_manifest.json").write_text(json.dumps(bad_cm), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid integer"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            source_git={"git_commit": "commit_rand", "git_dirty": False},
        )

    # Restore valid state before clean resume verification
    cfg_path.write_text(orig_cfg_text, encoding="utf-8")
    (out_dir / "campaign_config.yaml").write_bytes(orig_arch_bytes)
    (out_dir / "campaign_manifest.json").write_text(orig_cm_text, encoding="utf-8")

    # On resume, even if _generate_seeds would draw [102, 103], runner recovers [100, 101] and skips 100
    monkeypatch.setattr(rpc, "_generate_seeds", lambda *_a, **_kw: [102, 103])
    executed_seeds: list[int] = []

    def _track_resumed(cfg):
        executed_seeds.append(int(cfg.seed))
        return real_run(cfg)

    monkeypatch.setattr(rpc, "run", _track_resumed)
    run_from_config(
        cfg_path,
        output_dir=out_dir,
        resume=True,
        source_git={"git_commit": "commit_rand", "git_dirty": False},
    )

    assert executed_seeds == [101]
    assert not (out_dir / "cl_no_replay_seed_102").exists()
    cm_final = json.loads((out_dir / "campaign_manifest.json").read_text(encoding="utf-8"))
    assert cm_final["expected_run_ids"] == ["cl_no_replay_seed_100", "cl_no_replay_seed_101"]
    assert cm_final["counts"] == {"completed": 2, "failed": 0, "pending": 0, "total": 2}
    assert evaluate_campaign_test(out_dir).is_file()

    # Cached selected_seed resume against a completed multi-seed campaign must reject without mutating manifest
    cm_before = (out_dir / "campaign_manifest.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot resume selected_seed=100"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            selected_seed=100,
            source_git={"git_commit": "commit_rand", "git_dirty": False},
        )
    assert (out_dir / "campaign_manifest.json").read_text(encoding="utf-8") == cm_before
    assert evaluate_campaign_test(out_dir, overwrite=True).is_file()


def test_single_rep_random_campaign_enforces_exact_int_seed_base(tmp_path: Path, patched_mnist):
    from utils.replication_artifacts import sha256_file
    import yaml

    out_bad = tmp_path / "bad_base_run"
    bad_cfg = tmp_path / "bad_base.yaml"
    bad_data = {
        "description": "Float seed.base rejection",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100.5, "strategy": "random"},
        "mlflow": {"run_name_prefix": "mini_bad_base"},
        "runs": [
            {"name": "cl_no_replay", "description": "Cond A", "overrides": _mini_cl_overrides()},
        ],
    }
    bad_cfg.write_text(yaml.safe_dump(bad_data, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid integer"):
        run_from_config(bad_cfg, output_dir=out_bad, resume=False)

    out_dir = tmp_path / "single_rep_random"
    cfg_path = tmp_path / "single_rep_random.yaml"
    cfg_data = dict(bad_data, seed={"base": 100, "strategy": "random"})
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    run_from_config(cfg_path, output_dir=out_dir, resume=False)

    arch_cfg = out_dir / "campaign_config.yaml"
    cm_path = out_dir / "campaign_manifest.json"
    cm = json.loads(cm_path.read_text(encoding="utf-8"))

    # 1) Mismatched integer base on 1-rep random campaign must be rejected
    arch_cfg.write_text(
        yaml.safe_dump(dict(cfg_data, seed={"base": 200, "strategy": "random"}), sort_keys=False),
        encoding="utf-8",
    )
    cm["config_sha256"] = sha256_file(arch_cfg)
    cm_path.write_text(json.dumps(cm), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete against frozen config"):
        evaluate_campaign_test(out_dir)

    # 2) Float base on 1-rep and 2-rep random configs must be rejected
    for reps in (1, 2):
        arch_cfg.write_text(
            yaml.safe_dump(
                dict(cfg_data, repetitions=reps, seed={"base": 100.5, "strategy": "random"}),
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        cm["config_sha256"] = sha256_file(arch_cfg)
        cm_path.write_text(json.dumps(cm), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid integer"):
            evaluate_campaign_test(out_dir)


def test_evaluate_campaign_test_uses_preflight_verified_artifacts_and_strict_fields(
    tmp_path: Path, patched_mnist, monkeypatch
):
    import scripts.evaluate_replication_test as eval_mod
    from utils.replication_artifacts import sha256_file
    import yaml

    out_dir = tmp_path / "strict_preflight_eval"
    cfg_path = tmp_path / "mini_two.yaml"
    cfg_data = {
        "description": "Strict preflight and TOCTOU test",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {"run_name_prefix": "mini_strict"},
        "runs": [
            {"name": "cl_no_replay", "description": "Cond A", "overrides": _mini_cl_overrides()},
            {"name": "cl_no_replay_b", "description": "Cond B", "overrides": _mini_cl_overrides()},
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    run_from_config(cfg_path, output_dir=out_dir, resume=False)

    orig_eval = eval_mod.evaluate_run_on_test
    run2_dir = out_dir / "cl_no_replay_b_seed_100"
    run2_rm_path = run2_dir / "run_manifest.json"
    orig_run2_rm_text = run2_rm_path.read_text(encoding="utf-8")
    seen_calls: list[Path] = []

    def _eval_and_mutate_second(path: Path, **kwargs):
        seen_calls.append(path)
        rows = orig_eval(path, **kwargs)
        if len(seen_calls) == 1:
            tampered = json.loads(orig_run2_rm_text)
            tampered["campaign_id"] = "tampered_campaign"
            run2_rm_path.write_text(json.dumps(tampered), encoding="utf-8")
        return rows

    monkeypatch.setattr(eval_mod, "evaluate_run_on_test", _eval_and_mutate_second)
    out_csv = evaluate_campaign_test(out_dir)
    assert len(seen_calls) == 2
    with out_csv.open(encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert {r["campaign_id"] for r in csv_rows} == {out_dir.name}

    # Restore real evaluator & run2 manifest
    monkeypatch.setattr(eval_mod, "evaluate_run_on_test", orig_eval)
    run2_rm_path.write_text(orig_run2_rm_text, encoding="utf-8")

    # Removing learned classes from final.pt must fail even with updated SHA-256
    ckpt2_path = run2_dir / "checkpoints" / "final.pt"
    orig_ckpt2_bytes = ckpt2_path.read_bytes()
    payload = torch.load(ckpt2_path, map_location="cpu", weights_only=True)
    payload.pop("learned", None)
    torch.save(payload, ckpt2_path)
    rm_no_learned = json.loads(orig_run2_rm_text)
    rm_no_learned["checkpoints"]["sha256"]["final"] = sha256_file(ckpt2_path)
    run2_rm_path.write_text(json.dumps(rm_no_learned), encoding="utf-8")
    with pytest.raises(ValueError, match="learned"):
        evaluate_campaign_test(out_dir, overwrite=True)

    # Restore checkpoint; empty final_widths in run_manifest.json must fail
    ckpt2_path.write_bytes(orig_ckpt2_bytes)
    rm_empty_widths = json.loads(orig_run2_rm_text)
    rm_empty_widths["final_widths"] = []
    run2_rm_path.write_text(json.dumps(rm_empty_widths), encoding="utf-8")
    with pytest.raises(ValueError, match="final_widths"):
        evaluate_campaign_test(out_dir, overwrite=True)

    # Stringified integer values in manifest and checkpoint fields must fail even with valid hashes
    for rm_field in ("final_widths", "class_order", "parameter_count"):
        rm_str = json.loads(orig_run2_rm_text)
        if isinstance(rm_str[rm_field], list):
            rm_str[rm_field] = [str(v) for v in rm_str[rm_field]]
        else:
            rm_str[rm_field] = str(rm_str[rm_field])
        run2_rm_path.write_text(json.dumps(rm_str), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid integer"):
            evaluate_campaign_test(out_dir, overwrite=True)
    run2_rm_path.write_text(orig_run2_rm_text, encoding="utf-8")

    for ckpt_field in ("hidden_sizes", "learned"):
        ckpt_str = torch.load(ckpt2_path, map_location="cpu", weights_only=True)
        ckpt_str[ckpt_field] = [str(v) for v in ckpt_str[ckpt_field]]
        torch.save(ckpt_str, ckpt2_path)
        rm_ckpt_str = json.loads(orig_run2_rm_text)
        rm_ckpt_str["checkpoints"]["sha256"]["final"] = sha256_file(ckpt2_path)
        run2_rm_path.write_text(json.dumps(rm_ckpt_str), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid integer"):
            evaluate_campaign_test(out_dir, overwrite=True)
        ckpt2_path.write_bytes(orig_ckpt2_bytes)
    run2_rm_path.write_text(orig_run2_rm_text, encoding="utf-8")


def test_run_paper_config_summary_plotting_uses_archived_config(
    tmp_path: Path, patched_mnist, monkeypatch
):
    import scripts.run_paper_config as rpc
    import yaml

    out_dir = tmp_path / "plot_pin"
    cfg_path = tmp_path / "mini_plot_pin.yaml"
    cfg_data = {
        "description": "Pin summary plotting to archived YAML",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 1,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {
            "experiment_name": "plot_pin_exp",
            "run_name_prefix": "mini_plot",
            "tracking_uri": f"sqlite:///{(tmp_path / 'plot_mlflow.db').as_posix()}",
        },
        "runs": [
            {"name": "cl_no_replay", "description": "Original Desc", "overrides": _mini_cl_overrides()},
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    captured: dict[str, object] = {}

    def _fake_plot(cp: Path, output_path: Path, **kwargs):
        captured["config_path"] = cp
        captured["description"] = yaml.safe_load(Path(cp).read_text(encoding="utf-8"))["runs"][0]["description"]

    monkeypatch.setattr(rpc, "plot_from_config", _fake_plot)
    monkeypatch.setattr(rpc, "_log_summary_run", lambda *_a, **_kw: None)

    def _edit_caller_cfg(run_dir: Path, rm: dict) -> None:
        edited = yaml.safe_load(yaml.safe_dump(cfg_data, sort_keys=False))
        edited["runs"][0]["description"] = "Edited Mid-Run"
        cfg_path.write_text(yaml.safe_dump(edited, sort_keys=False), encoding="utf-8")

    run_from_config(cfg_path, output_dir=out_dir, resume=False, on_run_completed=_edit_caller_cfg)

    assert captured["config_path"] == out_dir / "campaign_config.yaml"
    assert captured["description"] == "Original Desc"


def test_selected_seed_resume_rejects_missing_or_malformed_expected_run_ids(
    tmp_path: Path, patched_mnist
):
    import yaml

    out_dir = tmp_path / "selected_seed_guard"
    cfg_path = tmp_path / "mini_two_seeds.yaml"
    cfg_data = {
        "description": "Selected-seed resume roster validation",
        "evidence_tier": "smoke",
        "allow_unresolved_record": True,
        "repetitions": 2,
        "seed": {"base": 100, "strategy": "sequential"},
        "mlflow": {"run_name_prefix": "mini_sel"},
        "runs": [
            {"name": "cl_no_replay", "description": "Cond A", "overrides": _mini_cl_overrides()},
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    run_from_config(
        cfg_path,
        output_dir=out_dir,
        resume=False,
        selected_seed=100,
        source_git={"git_commit": "commit_sel", "git_dirty": False},
    )

    cm_path = out_dir / "campaign_manifest.json"
    orig_cm = json.loads(cm_path.read_text(encoding="utf-8"))

    # Missing expected_run_ids must reject selected_seed=101 resume without running seed 101
    cm_missing = dict(orig_cm)
    cm_missing.pop("expected_run_ids", None)
    missing_text = json.dumps(cm_missing)
    cm_path.write_text(missing_text, encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot resume selected_seed=101"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            selected_seed=101,
            source_git={"git_commit": "commit_sel", "git_dirty": False},
        )
    assert not (out_dir / "cl_no_replay_seed_101").exists()
    assert cm_path.read_text(encoding="utf-8") == missing_text

    # Non-list expected_run_ids must also reject selected_seed=101 resume without running seed 101
    cm_malformed = dict(orig_cm, expected_run_ids="cl_no_replay_seed_101")
    cm_path.write_text(json.dumps(cm_malformed), encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot resume selected_seed=101"):
        run_from_config(
            cfg_path,
            output_dir=out_dir,
            resume=True,
            selected_seed=101,
            source_git={"git_commit": "commit_sel", "git_dirty": False},
        )
    assert not (out_dir / "cl_no_replay_seed_101").exists()

    # Conflicting row seed/condition, non-list runs ({}), or non-string run_id must reject with ValueError
    bad_manifests = [
        dict(orig_cm, runs=[dict(orig_cm["runs"][0], seed=101)]),
        dict(orig_cm, runs=[dict(orig_cm["runs"][0], condition="other_cond")]),
        dict(orig_cm, runs={}),
        dict(orig_cm, runs=[dict(orig_cm["runs"][0], run_id=["cl_no_replay_seed_100"])]),
    ]
    for bad_cm in bad_manifests:
        bad_text = json.dumps(bad_cm)
        cm_path.write_text(bad_text, encoding="utf-8")
        with pytest.raises(ValueError, match="Cannot resume selected_seed=100"):
            run_from_config(
                cfg_path,
                output_dir=out_dir,
                resume=True,
                selected_seed=100,
                source_git={"git_commit": "commit_sel", "git_dirty": False},
            )
        assert cm_path.read_text(encoding="utf-8") == bad_text
