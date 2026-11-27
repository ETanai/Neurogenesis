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
