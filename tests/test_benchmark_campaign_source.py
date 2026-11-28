import json
import os
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from scripts import benchmark_training_resources as benchmark
from scripts import run_gpu_router_campaign as router_campaign
from utils import replication_artifacts as ra
from utils.replication_artifacts import sha256_file


def test_benchmark_uses_current_campaign_seed_and_passes_it_to_worker(tmp_path, monkeypatch):
    campaign = tmp_path / "campaign"
    output = tmp_path / "benchmark"
    monkeypatch.setattr(benchmark, "SEED", 101)
    for index, condition in enumerate(benchmark.BUNDLE_KEYS.values()):
        run_dir = campaign / f"{condition}_seed_101"
        run_dir.mkdir(parents=True)
        config = run_dir / "resolved_config.yaml"
        config.write_text(f"seed: 101\ncondition: {condition}\n", encoding="utf-8")
        (run_dir / "run_manifest.json").write_text(
            json.dumps(
                {
                    "seed": 101,
                    "condition": condition,
                    "status": "completed",
                    "final_widths": [200 + index, 100],
                    "config_sha256": sha256_file(config),
                }
            ),
            encoding="utf-8",
        )

    commands = []
    stale = output / "per_condition" / "ndl_intrinsic_replay.json"
    stale.parent.mkdir(parents=True)
    stale.write_text(
        json.dumps({"seed": 42, "status": "completed", "final_widths": [201, 100]}),
        encoding="utf-8",
    )

    def record_worker(command, **kwargs):
        assert kwargs["env"]["PYTHONHASHSEED"] == "101"
        commands.append(command)

    monkeypatch.setattr(benchmark.subprocess, "run", record_worker)
    benchmark._orchestrate(output, {"ndl_intrinsic_replay"}, resume=True, campaign=campaign)

    assert len(commands) == 1
    command = commands[0]
    assert command[command.index("--seeds") + 1] == "101"
    assert Path(command[command.index("--campaign") + 1]) == campaign
    specs = benchmark.condition_specs(campaign)
    assert specs["standard_end_to_end_intrinsic_replay_size"]["expected_widths"] == [201, 100]
    assert specs["ndl_intrinsic_replay"]["resolved_config"].parent.name == "ndl_intrinsic_seed_101"


def test_find_campaign_archive_handles_prefixed_and_exact_names():
    class _StubClient:
        def __init__(self, paths: list[tuple[str, bool]]):
            self._items = [SimpleNamespace(path=p, is_dir=d) for p, d in paths]

        def list_artifacts(self, run_id: str, path: str | None = None):
            assert path == "checkpoints/campaign"
            return self._items

    prefixed = _StubClient([
        ("checkpoints/campaign/other", True),
        ("checkpoints/campaign/notes.txt", False),
        ("checkpoints/campaign/1b0d323bf2_campaign.tar.gz", False),
    ])
    assert router_campaign._find_campaign_archive(prefixed, "run1") == (
        "checkpoints/campaign/1b0d323bf2_campaign.tar.gz"
    )

    exact = _StubClient([("checkpoints/campaign/campaign.tar.gz", False)])
    assert router_campaign._find_campaign_archive(exact, "run1") == (
        "checkpoints/campaign/campaign.tar.gz"
    )

    missing = _StubClient([("checkpoints/campaign/1b0d323bf2_other.tar.gz", False)])
    with pytest.raises(ValueError, match="Expected one campaign.tar.gz"):
        router_campaign._find_campaign_archive(missing, "run1")

    ambiguous = _StubClient([
        ("checkpoints/campaign/aaaa_campaign.tar.gz", False),
        ("checkpoints/campaign/bbbb_campaign.tar.gz", False),
    ])
    with pytest.raises(ValueError, match="Expected one campaign.tar.gz"):
        router_campaign._find_campaign_archive(ambiguous, "run1")


def test_pack_campaign_deduplicates_hardlinked_checkpoints_on_extract(tmp_path):
    campaign = tmp_path / "campaign"
    ckpt_dir = campaign / "run_a" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    payload = os.urandom(256 * 1024)
    step_named = ckpt_dir / "step_03_class_0.pt"
    step_alias = ckpt_dir / "step_03.pt"
    step_named.write_bytes(payload)
    os.link(step_named, step_alias)

    linked_tar = tmp_path / "linked.tar.gz"
    router_campaign._pack_campaign(campaign, linked_tar)

    step_alias.unlink()
    step_alias.write_bytes(payload)
    copied_tar = tmp_path / "copied.tar.gz"
    router_campaign._pack_campaign(campaign, copied_tar)
    assert linked_tar.stat().st_size < copied_tar.stat().st_size * 0.6

    extracted = tmp_path / "extracted"
    extracted.mkdir()
    with tarfile.open(linked_tar) as archive:
        archive.extractall(extracted, filter="data")
    assert (extracted / "run_a" / "checkpoints" / "step_03_class_0.pt").read_bytes() == payload
    assert (extracted / "run_a" / "checkpoints" / "step_03.pt").read_bytes() == payload


def test_restore_dataset_location_falls_back_to_local_mnist_cache(tmp_path, monkeypatch):
    fake_module = tmp_path / "repo" / "src" / "utils" / "replication_artifacts.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.write_text("# stub\n", encoding="utf-8")
    local_cache = tmp_path / "repo" / "data" / "MNIST"
    (local_cache / "MNIST" / "raw").mkdir(parents=True)
    monkeypatch.setattr(ra, "__file__", str(fake_module))
    monkeypatch.delenv("MNIST_DATA_DIR", raising=False)

    cfg = OmegaConf.create({"name": "mnist", "data_dir": ".data/MNIST"})
    ra.restore_dataset_location(cfg)
    assert cfg.data_dir == str(local_cache)

    monkeypatch.setenv("MNIST_DATA_DIR", "/custom/mnist")
    ra.restore_dataset_location(cfg)
    assert cfg.data_dir == "/custom/mnist"


def test_gpu_router_collect_preserves_worker_source_sha256(tmp_path, monkeypatch):
    import mlflow.tracking

    config_path = tmp_path / "campaign_config.yaml"
    config_path.write_text("repetitions: 1\n", encoding="utf-8")
    claims_text = "primary_mnist_claim: {}\n"

    worker_source_sha = "worker_source_sha_abc123"
    shard_tar = tmp_path / "worker_shard.tar.gz"
    shard_dir = tmp_path / "worker_shard"
    run_id = "ndl_intrinsic_seed_100"
    ckpt_dir = shard_dir / run_id / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    resolved_cfg = shard_dir / run_id / "resolved_config.yaml"
    resolved_cfg.write_text("seed: 100\n", encoding="utf-8")
    claims_file = shard_dir / "claims.yaml"
    claims_file.write_text(claims_text, encoding="utf-8")

    ckpt_hashes = {}
    ckpt_paths = {}
    for stage in ("base", "step_03", "final"):
        ckpt = ckpt_dir / f"{stage}.pt"
        ckpt.write_bytes(stage.encode("utf-8"))
        ckpt_hashes[stage] = sha256_file(ckpt)
        ckpt_paths[stage] = f"checkpoints/{stage}.pt"

    run_manifest = {
        "run_id": run_id,
        "condition": "ndl_intrinsic",
        "seed": 100,
        "status": "completed",
        "git_commit": "commit_worker_1",
        "git_dirty": False,
        "source_sha256": worker_source_sha,
        "config_sha256": sha256_file(resolved_cfg),
        "base_classes": [1, 7],
        "class_order": [1, 7, 0],
        "final_widths": [200, 100],
        "parameter_count": 1000,
        "checkpoints": {"paths": ckpt_paths, "sha256": ckpt_hashes},
    }
    (shard_dir / run_id / "run_manifest.json").write_text(
        json.dumps(run_manifest), encoding="utf-8"
    )
    campaign_manifest = {
        "campaign_id": "test_camp",
        "git_commit": "commit_worker_1",
        "git_dirty": False,
        "source_sha256": worker_source_sha,
        "config_sha256": sha256_file(config_path),
        "counts": {"completed": 1, "failed": 0, "total": 1},
        "runs": [{"run_id": run_id}],
    }
    (shard_dir / "campaign_manifest.json").write_text(
        json.dumps(campaign_manifest), encoding="utf-8"
    )

    with tarfile.open(shard_tar, "w:gz") as archive:
        for child in sorted(shard_dir.iterdir()):
            archive.add(child, arcname=child.name)

    metadata = {
        "campaign_id": "test_camp",
        "commit": "commit_worker_1",
        "source_sha256": worker_source_sha,
        "claims_sha256": sha256_file(claims_file),
        "conditions": ["ndl_intrinsic"],
        "seeds": [100],
        "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        "experiment": "test_camp",
    }

    # Verify _verify_shard rejects source_sha256 mismatch
    bad_shard = tmp_path / "bad_shard"
    with tarfile.open(shard_tar) as archive:
        archive.extractall(bad_shard, filter="data")
    bad_cm = json.loads((bad_shard / "campaign_manifest.json").read_text(encoding="utf-8"))
    bad_cm["source_sha256"] = "wrong_worker_sha"
    (bad_shard / "campaign_manifest.json").write_text(json.dumps(bad_cm), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected or incomplete campaign archive"):
        router_campaign._verify_shard(bad_shard, 100, metadata, config_path)

    # Simulate a locally edited collector checkout with a DIFFERENT training_source_sha256()
    monkeypatch.setattr(ra, "training_source_sha256", lambda *_a, **_kw: "collector_local_dirty_999")

    class _FakeClient:
        def __init__(self, tracking_uri: str):
            self.tracking_uri = tracking_uri

        def get_experiment_by_name(self, name: str):
            return SimpleNamespace(experiment_id="exp1")

        def search_runs(self, exp_ids, max_results=1000):
            return [
                SimpleNamespace(
                    data=SimpleNamespace(
                        tags={"gpu_router.role": "trial"}, params={"seed": "100"}
                    ),
                    info=SimpleNamespace(status="FINISHED", run_id="trial_100"),
                )
            ]

        def list_artifacts(self, run_id: str, path: str | None = None):
            return [SimpleNamespace(path="checkpoints/campaign/campaign.tar.gz", is_dir=False)]

        def download_artifacts(self, run_id: str, artifact_path: str, dst_path: str):
            dst = Path(dst_path) / "campaign.tar.gz"
            dst.write_bytes(shard_tar.read_bytes())
            return str(dst)

    monkeypatch.setattr(mlflow.tracking, "MlflowClient", _FakeClient)
    monkeypatch.setattr(mlflow, "MlflowClient", _FakeClient)

    out_root = tmp_path / "collected"
    out_root.mkdir()
    merged = router_campaign.collect(out_root, metadata, config_path)
    merged_cm = json.loads((merged / "campaign_manifest.json").read_text(encoding="utf-8"))
    assert merged_cm["source_sha256"] == worker_source_sha
    assert merged_cm["expected_run_ids"] == [run_id]
