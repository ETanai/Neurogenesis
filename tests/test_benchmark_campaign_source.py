import json
from pathlib import Path

from scripts import benchmark_training_resources as benchmark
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
