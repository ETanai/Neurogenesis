"""Tests for unified repo MLflow tracking, job-scoped collect(), UI flags, and DB migration."""

from __future__ import annotations

import json
import sqlite3
import tarfile
from pathlib import Path

import pytest
from mlflow import MlflowClient

from scripts import migrate_mlflow_dbs as migrate_mod
from scripts import run_gpu_router_campaign as campaign_mod
from scripts import run_gpu_router_optuna as optuna_mod
from utils.replication_artifacts import sha256_file


def _write_fake_shard_archive(
    archive_path: Path,
    *,
    campaign_id: str,
    condition: str,
    seed: int,
    commit: str,
    source_sha: str,
    config_path: Path,
    claims_path: Path,
    run_marker: str,
) -> None:
    shard_dir = archive_path.parent / f"shard_{seed}_{run_marker}"
    run_id = f"{condition}_seed_{seed}"
    run_dir = shard_dir / run_id
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)

    (shard_dir / "claims.yaml").write_text(claims_path.read_text(encoding="utf-8"), encoding="utf-8")
    resolved_cfg = run_dir / "resolved_config.yaml"
    resolved_cfg.write_text(f"seed: {seed}\nmarker: {run_marker}\n", encoding="utf-8")

    ckpt_paths = {}
    ckpt_shas = {}
    for stage, fname in (("base", "base.pt"), ("step_03", "step_03.pt"), ("final", "final.pt")):
        f = ckpt_dir / fname
        f.write_bytes(f"ckpt:{run_marker}:{stage}".encode("utf-8"))
        ckpt_paths[stage] = f"checkpoints/{fname}"
        ckpt_shas[stage] = sha256_file(f)

    run_manifest = {
        "run_id": run_id,
        "condition": condition,
        "seed": seed,
        "status": "completed",
        "git_commit": commit,
        "git_dirty": False,
        "source_sha256": source_sha,
        "config_sha256": sha256_file(resolved_cfg),
        "base_classes": [1, 7],
        "class_order": [1, 7, 0],
        "final_widths": [200, 100, 75, 20],
        "parameter_count": 12345,
        "checkpoints": {"paths": ckpt_paths, "sha256": ckpt_shas},
        "marker": run_marker,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(run_manifest), encoding="utf-8")

    campaign_manifest = {
        "campaign_id": campaign_id,
        "git_commit": commit,
        "git_dirty": False,
        "source_sha256": source_sha,
        "config_sha256": sha256_file(config_path),
        "counts": {"completed": 1, "failed": 0, "pending": 0, "total": 1},
        "runs": [
            {
                "run_id": run_id,
                "condition": condition,
                "seed": seed,
                "status": "completed",
                "final_widths": [200, 100, 75, 20],
                "parameter_count": 12345,
                "source_ndl_run_id": None,
                "failure_traceback": None,
            }
        ],
    }
    (shard_dir / "campaign_manifest.json").write_text(
        json.dumps(campaign_manifest), encoding="utf-8"
    )

    with tarfile.open(archive_path, "w:gz") as tar:
        for item in sorted(shard_dir.iterdir()):
            tar.add(item, arcname=item.name)


def test_resolve_mlflow_config_defaults_and_overrides(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    fake_db = tmp_path / "repo" / "mlflow.db"
    fake_art = tmp_path / "repo" / "mlartifacts"
    monkeypatch.setattr(campaign_mod, "DEFAULT_MLFLOW_DB", fake_db)
    monkeypatch.setattr(campaign_mod, "DEFAULT_MLFLOW_ARTIFACT_ROOT", fake_art)

    uri, art = campaign_mod.resolve_mlflow_config()
    assert uri == f"sqlite:///{fake_db.resolve().as_posix()}"
    assert art == str(fake_art.resolve())
    assert fake_art.is_dir()

    # Env override takes precedence over repo default, explicit CLI overrides env.
    env_db = tmp_path / "env.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{env_db.as_posix()}")
    uri_env, art_env = campaign_mod.resolve_mlflow_config()
    assert uri_env == f"sqlite:///{env_db.as_posix()}"
    assert art_env == str(fake_art.resolve())

    custom_art = tmp_path / "custom_art"
    uri_cli, art_cli = campaign_mod.resolve_mlflow_config(
        tracking_uri="sqlite:////tmp/override.db",
        artifact_root=str(custom_art),
    )
    assert uri_cli == "sqlite:////tmp/override.db"
    assert art_cli == str(custom_art.resolve())
    assert custom_art.is_dir()

    # Explicit URI scheme for artifact root is preserved intact; HTTP omits local artifact root.
    uri_s3, art_s3 = campaign_mod.resolve_mlflow_config(
        tracking_uri="http://127.0.0.1:5000",
        artifact_root="s3://bucket/mlflow-art",
    )
    assert uri_s3 == "http://127.0.0.1:5000"
    assert art_s3 == "s3://bucket/mlflow-art"

    uri_http, art_http = campaign_mod.resolve_mlflow_config(tracking_uri="https://mlflow.local:8443")
    assert uri_http == "https://mlflow.local:8443"
    assert art_http is None


def test_repo_default_paths_point_to_repo_root() -> None:
    assert campaign_mod.DEFAULT_MLFLOW_DB == (campaign_mod.REPO_ROOT / "mlflow.db").resolve()
    assert campaign_mod.DEFAULT_MLFLOW_ARTIFACT_ROOT == (
        campaign_mod.REPO_ROOT / "mlartifacts"
    ).resolve()


def test_cli_parsers_expose_shared_tracking_and_ui_flags(tmp_path: Path) -> None:
    c_args = campaign_mod.build_parser().parse_args(["--output-dir", str(tmp_path)])
    assert c_args.ui is True
    assert c_args.ui_host == "127.0.0.1"
    assert c_args.ui_port is None
    assert c_args.tracking_uri is None
    assert c_args.artifact_root is None

    c_no_ui = campaign_mod.build_parser().parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--no-ui",
            "--ui-host",
            "0.0.0.0",
            "--ui-port",
            "5055",
            "--tracking-uri",
            "sqlite:///custom.db",
            "--artifact-root",
            "mlflow-artifacts:/custom",
        ]
    )
    assert c_no_ui.ui is False
    assert c_no_ui.ui_host == "0.0.0.0"
    assert c_no_ui.ui_port == 5055
    assert c_no_ui.tracking_uri == "sqlite:///custom.db"
    assert c_no_ui.artifact_root == "mlflow-artifacts:/custom"

    o_args = optuna_mod.build_parser().parse_args(["--output-dir", str(tmp_path), "--no-ui"])
    assert o_args.ui is False
    assert o_args.experiment_name == optuna_mod.EXPERIMENT_NAME


def test_collect_scopes_trials_by_study_run_id_in_shared_experiment(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "shared_mlflow.db"
    art_root = tmp_path / "mlartifacts"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    client = MlflowClient(tracking_uri=tracking_uri)
    exp_id = client.create_experiment("mnist_smoke", artifact_location=str(art_root))

    cfg_path = tmp_path / "mnist_smoke.yaml"
    cfg_path.write_text("seed:\n  base: 101\n", encoding="utf-8")
    claims_path = tmp_path / "claims.yaml"
    claims_path.write_text("primary: ok\n", encoding="utf-8")

    # Log two studies in the SAME experiment both for seed 101.
    summary_old = client.create_run(
        exp_id, run_name="study-summary", tags={"gpu_router.role": "summary"}
    )
    client.set_terminated(summary_old.info.run_id, "FINISHED")
    summary_new = client.create_run(
        exp_id, run_name="study-summary", tags={"gpu_router.role": "summary"}
    )
    client.set_terminated(summary_new.info.run_id, "FINISHED")

    for tag_study_id, marker in (
        (summary_old.info.run_id, "old"),
        (summary_new.info.run_id, "new"),
    ):
        trial = client.create_run(
            exp_id,
            run_name=f"trial_{marker}",
            tags={"gpu_router.role": "trial", "gpu_router.study_run_id": tag_study_id},
        )
        client.log_param(trial.info.run_id, "seed", "101")
        archive = tmp_path / f"stage_{marker}" / "campaign.tar.gz"
        archive.parent.mkdir(parents=True, exist_ok=True)
        _write_fake_shard_archive(
            archive,
            campaign_id="mnist_smoke",
            condition="ndl",
            seed=101,
            commit="abc1234",
            source_sha="deadbeef",
            config_path=cfg_path,
            claims_path=claims_path,
            run_marker=marker,
        )
        if marker == "old":
            client.log_artifact(trial.info.run_id, str(archive), artifact_path="checkpoints/campaign")
        else:
            monkeypatch.setattr(campaign_mod, "ARCHIVE_PART_BYTES", 256)

            class TrialContext:
                def log_checkpoint(self, path, stage):
                    client.log_artifact(
                        trial.info.run_id, str(path), artifact_path=f"checkpoints/{stage}"
                    )

            campaign_mod._stage_campaign_checkpoint(archive, TrialContext())
        client.set_terminated(trial.info.run_id, "FINISHED")

    # Test 1: Explicit study_run_id in metadata collects only 'new'.
    out1 = tmp_path / "out_meta"
    out1.mkdir()
    meta1 = {
        "campaign_id": "mnist_smoke",
        "commit": "abc1234",
        "source_sha256": "deadbeef",
        "claims_sha256": sha256_file(claims_path),
        "conditions": ["ndl"],
        "seeds": [101],
        "tracking_uri": tracking_uri,
        "experiment": "mnist_smoke",
        "study_run_id": summary_new.info.run_id,
    }
    collected1 = campaign_mod.collect(out1, meta1, cfg_path)
    manifest1 = json.loads((collected1 / "ndl_seed_101" / "run_manifest.json").read_text())
    assert manifest1["marker"] == "new"

    # Test 2: Fallback reads summary_run_id from router_summary.json when absent from metadata.
    out2 = tmp_path / "out_fallback"
    out2.mkdir()
    (out2 / "router_summary.json").write_text(
        json.dumps({"summary_run_id": summary_old.info.run_id}), encoding="utf-8"
    )
    meta2 = {k: v for k, v in meta1.items() if k != "study_run_id"}
    collected2 = campaign_mod.collect(out2, meta2, cfg_path)
    manifest2 = json.loads((collected2 / "ndl_seed_101" / "run_manifest.json").read_text())
    assert manifest2["marker"] == "old"

    out_retry = tmp_path / "out_retry"
    out_retry.mkdir()
    retried = campaign_mod.collect(
        out_retry, {**meta1, "retry_studies": {"101": summary_old.info.run_id}}, cfg_path
    )
    assert json.loads((retried / "ndl_seed_101" / "run_manifest.json").read_text())["marker"] == "old"


def test_collect_rejects_an_incomplete_chunked_archive(tmp_path: Path) -> None:
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    exp_id = client.create_experiment("incomplete", artifact_location=str(tmp_path / "artifacts"))
    run_id = client.create_run(exp_id).info.run_id
    part = tmp_path / "campaign.tar.gz.part-00001-of-00002"
    part.write_bytes(b"first part")
    client.log_artifact(run_id, str(part), artifact_path="checkpoints/campaign")

    with pytest.raises(ValueError, match="incomplete"):
        campaign_mod._download_campaign_archive(client, run_id, tmp_path)


def test_migrate_mlflow_dbs_merges_and_is_idempotent(tmp_path: Path) -> None:
    src1 = tmp_path / "c1" / "mlflow.db"
    src2 = tmp_path / "c2" / "mlflow.db"
    art1 = tmp_path / "c1" / "artifacts"
    art2 = tmp_path / "c2" / "artifacts"
    src1.parent.mkdir()
    src2.parent.mkdir()

    c1 = MlflowClient(tracking_uri=f"sqlite:///{src1.as_posix()}")
    e1 = c1.create_experiment("exp_one", artifact_location=str(art1))
    r1 = c1.create_run(e1, run_name="trial_0", tags={"gpu_router.role": "trial"})
    c1.log_param(r1.info.run_id, "lr", "0.045")
    c1.log_metric(r1.info.run_id, "val_mse", 0.0191, step=10, timestamp=1000)
    note1 = tmp_path / "note1.txt"
    note1.write_text("from c1", encoding="utf-8")
    c1.log_artifact(r1.info.run_id, str(note1), artifact_path="logs")
    c1.set_terminated(r1.info.run_id, "FINISHED")

    c2 = MlflowClient(tracking_uri=f"sqlite:///{src2.as_posix()}")
    e2 = c2.create_experiment("exp_two", artifact_location=str(art2))
    r2 = c2.create_run(e2, run_name="trial_0", tags={"gpu_router.role": "trial"})
    c2.log_param(r2.info.run_id, "epochs", "10")
    c2.log_metric(r2.info.run_id, "system/gpu_util_pct", 88.5, step=5, timestamp=2000)
    c2.set_terminated(r2.info.run_id, "FINISHED")

    target = tmp_path / "unified" / "mlflow.db"
    first = migrate_mod.migrate_mlflow_dbs([src1, src2], target, tmp_path / "unified" / "mlartifacts")
    assert first["experiments_created"] == 2
    assert first["runs_imported"] == 2
    assert first["runs_skipped"] == 0

    with sqlite3.connect(target) as con:
        mode = con.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

    uc = MlflowClient(tracking_uri=f"sqlite:///{target.as_posix()}")
    exp_names = {e.name for e in uc.search_experiments()}
    assert {"exp_one", "exp_two"} <= exp_names

    migrated_r1 = uc.get_run(r1.info.run_id)
    assert migrated_r1.data.params["lr"] == "0.045"
    assert migrated_r1.data.metrics["val_mse"] == 0.0191
    assert any(a.path.endswith("note1.txt") for a in uc.list_artifacts(r1.info.run_id, path="logs"))

    migrated_r2 = uc.get_run(r2.info.run_id)
    assert migrated_r2.data.params["epochs"] == "10"
    assert migrated_r2.data.metrics["system/gpu_util_pct"] == 88.5

    second = migrate_mod.migrate_mlflow_dbs([src1, src2], target)
    assert second["experiments_created"] == 0
    assert second["experiments_reused"] == 2
    assert second["runs_imported"] == 0
    assert second["runs_skipped"] == 2
