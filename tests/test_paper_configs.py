from pathlib import Path

import pytest
from omegaconf import OmegaConf

from scripts.run_paper_config import _compose_cfg, _validate_paper_run
from scripts.run_experiments import _neurogenesis_early_stop_cfg, _replay_refresh_plan
from scripts.run_paper_experiments import PAPER_EXPERIMENTS


PAPER_DIR = Path(__file__).resolve().parents[1] / "config" / "paper"


def _resolved_runs(filename: str):
    data = OmegaConf.to_container(OmegaConf.load(PAPER_DIR / filename), resolve=True)
    for run in data["runs"]:
        yield run["name"], _compose_cfg(run["overrides"])


@pytest.mark.parametrize(
    "filename",
    ["figure4.yaml", "mnist_cl_ir.yaml", "mnist_ndl_ir.yaml", "sd19_ndl_ir.yaml"],
)
def test_paper_ir_runs_resolve_to_isolated_intrinsic_replay(filename):
    found_ir = False
    for run_name, cfg in _resolved_runs(filename):
        if str(cfg.experiment.regime).lower() not in {"cl_ir", "ndl_ir"}:
            continue
        found_ir = True
        _validate_paper_run(cfg, run_name=run_name)
        assert cfg.replay.mode == "intrinsic"
        assert cfg.replay.reuse_previous_stats is True
    assert found_ir


def test_dataset_replay_control_is_preserved():
    [(run_name, cfg)] = list(_resolved_runs("sd19_ndl.yaml"))

    _validate_paper_run(cfg, run_name=run_name)

    assert cfg.experiment.regime == "ndl_ir"
    assert cfg.replay.enabled is True
    assert cfg.replay.mode == "dataset"


def test_figure4_controls_depend_on_corresponding_grown_networks():
    data = OmegaConf.to_container(OmegaConf.load(PAPER_DIR / "figure4.yaml"), resolve=True)
    runs = {run["name"]: run for run in data["runs"]}
    order = [run["name"] for run in data["runs"]]

    assert runs["cl"]["control_size_from"] == "ndl"
    assert runs["cl_ir"]["control_size_from"] == "ndl_ir"
    assert order.index("ndl") < order.index("cl")
    assert order.index("ndl_ir") < order.index("cl_ir")


def test_sd19_growth_config_requests_twenty_shuffled_curricula():
    data = OmegaConf.to_container(
        OmegaConf.load(PAPER_DIR / "sd19_growth_20.yaml"), resolve=True
    )

    assert data["repetitions"] == 20
    assert data["runs"][0]["shuffle_incremental_classes"] is True
    assert "replay.mode=dataset" in data["runs"][0]["overrides"]


@pytest.mark.parametrize(
    "filename", ["sd19_ndl.yaml", "sd19_ndl_ir.yaml", "sd19_growth_20.yaml"]
)
def test_sd19_paper_configs_resolve_published_architecture(filename):
    for _, cfg in _resolved_runs(filename):
        assert list(cfg.model.hidden_sizes) == [1000, 500, 250, 50]


def test_legacy_sd19_runner_uses_published_architecture_and_intrinsic_replay():
    sd19 = {
        experiment.name: experiment
        for experiment in PAPER_EXPERIMENTS
        if experiment.name.startswith("sd19_")
    }
    assert set(sd19) == {"sd19_ndl", "sd19_ndl_ir"}
    for experiment in sd19.values():
        assert "model.hidden_sizes=[1000,500,250,50]" in experiment.overrides
    assert "replay.mode=intrinsic" in sd19["sd19_ndl_ir"].overrides
    assert "replay.reuse_previous_stats=true" in sd19["sd19_ndl_ir"].overrides


def test_ir_validation_rejects_dataset_replay_label():
    cfg = _compose_cfg(
        [
            "data=mnist",
            "experiment=mnist_incremental",
            "experiment.regime=ndl_ir",
            "replay.enabled=true",
            "replay.mode=dataset",
        ]
    )

    with pytest.raises(ValueError, match="dataset-replay control"):
        _validate_paper_run(cfg, run_name="mislabeled_ir")


def test_ir_validation_rejects_old_data_refresh():
    cfg = _compose_cfg(
        [
            "data=mnist",
            "experiment=mnist_incremental",
            "experiment.regime=ndl_ir",
            "replay.enabled=true",
            "replay.mode=intrinsic",
            "replay.reuse_previous_stats=false",
        ]
    )

    with pytest.raises(ValueError, match="reuse_previous_stats=true"):
        _validate_paper_run(cfg, run_name="leaky_ir")


def test_intrinsic_refresh_never_reopens_old_class_data():
    classes, reset = _replay_refresh_plan(
        replay_mode="intrinsic",
        reuse_previous_stats=False,
        learned_so_far=[1, 7, 0],
        incoming_class=0,
    )

    assert classes == [0]
    assert reset is False


def test_dataset_refresh_keeps_clean_replay_upper_bound():
    classes, reset = _replay_refresh_plan(
        replay_mode="dataset",
        reuse_previous_stats=False,
        learned_so_far=[1, 7, 0],
        incoming_class=0,
    )

    assert classes == [1, 7, 0]
    assert reset is True


def test_paper_run_accepts_disabled_phase_early_stopping():
    cfg = _compose_cfg(
        [
            "data=mnist",
            "experiment=mnist_incremental",
            "neurogenesis.early_stop=null",
        ]
    )

    assert _neurogenesis_early_stop_cfg(cfg) == {}


@pytest.mark.parametrize(
    "filename",
    [
        "figure4.yaml",
        "mnist_ndl.yaml",
        "mnist_ndl_ir.yaml",
        "sd19_growth_20.yaml",
        "sd19_ndl.yaml",
        "sd19_ndl_ir.yaml",
    ],
)
def test_paper_ndl_runs_fail_on_exhausted_unresolved_outliers(filename):
    found_ndl = False
    for run_name, cfg in _resolved_runs(filename):
        if str(cfg.experiment.regime).lower() not in {"ndl", "ndl_ir"}:
            continue
        found_ndl = True
        _validate_paper_run(cfg, run_name=run_name)
        assert cfg.neurogenesis.unresolved_outlier_action == "error"
    assert found_ndl


def test_paper_validator_rejects_silent_unresolved_outliers():
    cfg = _compose_cfg(
        [
            "data=mnist",
            "experiment=mnist_incremental",
            "experiment.regime=ndl",
            "neurogenesis.unresolved_outlier_action=record",
        ]
    )

    with pytest.raises(ValueError, match="unresolved_outlier_action=error"):
        _validate_paper_run(cfg, run_name="silent_ndl")


@pytest.mark.parametrize("regime", ["ndl", "cl"])
def test_paper_validator_rejects_replay_enabled_in_no_replay_regime(regime):
    cfg = _compose_cfg(
        [
            "data=mnist",
            "experiment=mnist_incremental",
            f"experiment.regime={regime}",
            "replay.enabled=true",
            "replay.mode=dataset",
            "neurogenesis.unresolved_outlier_action=error",
        ]
    )

    with pytest.raises(ValueError, match="no-replay regime"):
        _validate_paper_run(cfg, run_name="contradictory_dataset_oracle")


@pytest.mark.parametrize("filename", ["mnist_smoke.yaml", "mnist_confirmation.yaml"])
def test_mnist_paper_configs_dataset_oracle_uses_replay_regimes(filename):
    data = OmegaConf.to_container(OmegaConf.load(PAPER_DIR / filename), resolve=True)
    allow_record = bool(data.get("allow_unresolved_record", False))
    runs = dict(_resolved_runs(filename))

    for run_name, cfg in runs.items():
        _validate_paper_run(cfg, run_name=run_name, allow_unresolved_record=allow_record)

    assert runs["ndl_dataset_oracle"].experiment.regime == "ndl_ir"
    assert runs["ndl_dataset_oracle"].replay.enabled is True
    assert runs["ndl_dataset_oracle"].replay.mode == "dataset"
    assert runs["cl_dataset_oracle"].experiment.regime == "cl_ir"
    assert runs["cl_dataset_oracle"].replay.enabled is True
    assert runs["cl_dataset_oracle"].replay.mode == "dataset"


def test_mnist_confirmation_matches_frozen_confirmatory_candidate():
    data = OmegaConf.to_container(
        OmegaConf.load(PAPER_DIR / "mnist_confirmation.yaml"), resolve=True
    )
    assert data["seed"] == {"base": 200, "strategy": "sequential"}
    assert data["repetitions"] == 10
    runs = dict(_resolved_runs("mnist_confirmation.yaml"))
    assert set(runs) == {
        "ndl_dataset_oracle",
        "cl_dataset_oracle",
        "ndl_intrinsic",
        "cl_intrinsic",
        "ndl_no_replay",
        "cl_no_replay",
    }

    for run_name, cfg in runs.items():
        assert cfg.model.activation == "sigmoid"
        assert cfg.model.activation_latent == "identity"
        assert cfg.training.base_lr == pytest.approx(0.001)
        assert cfg.training.pretrain_epochs == 50
        assert cfg.experiment.threshold.percentile == pytest.approx(0.985)
        assert list(cfg.experiment.base_classes) == [1, 7]
        assert list(cfg.experiment.incremental_classes) == [0, 2, 3, 4, 5, 6, 8, 9]
        if run_name.startswith("ndl_"):
            assert cfg.experiment.threshold.refresh_before_class is False
            assert cfg.neurogenesis.plasticity_epochs == 3
            assert cfg.neurogenesis.stability_epochs == 11
            assert cfg.neurogenesis.next_layer_epochs == 3
            assert cfg.neurogenesis.growth_mode == "absolute"
            assert cfg.neurogenesis.absolute_new_nodes == 1
            assert list(cfg.neurogenesis.max_nodes_per_class) == [20, 20, 20, 20]
            assert cfg.neurogenesis.max_nodes_stream is None
            assert cfg.neurogenesis.plasticity_new_decoder_lr_mode == "full_lr"
            assert cfg.neurogenesis.stability_replay_source == "frozen_pre_growth"
            assert cfg.neurogenesis.new_decoder_column_init_scale == pytest.approx(1.0)
            assert cfg.neurogenesis.plasticity_decoder_lr_ratio == pytest.approx(0.050)
            assert cfg.neurogenesis.stability_lr_ratio == pytest.approx(0.045)
            assert cfg.neurogenesis.next_layer_lr_ratio == pytest.approx(0.045)
            assert cfg.neurogenesis.stability_replay_mode == "paper"
        else:
            assert cfg.training.incremental_epochs == 3
        if cfg.replay.enabled:
            assert cfg.replay.sampling_mode == "paper"

    for replay_ndl in ("ndl_dataset_oracle", "ndl_intrinsic"):
        gc = runs[replay_ndl].neurogenesis.global_coupling
        assert gc.enabled is True
        assert gc.trigger == "after_class"
        assert gc.epochs == 10
        assert gc.lr_ratio == pytest.approx(0.123)
        assert gc.scope == "all"
        assert gc.replay == "stability"

    assert runs["ndl_no_replay"].replay.enabled is False
    assert runs["ndl_no_replay"].neurogenesis.global_coupling.enabled is False


def test_mnist_emergent_validation_uses_fixed_base_thresholds_and_loose_caps():
    data = OmegaConf.to_container(
        OmegaConf.load(PAPER_DIR / "mnist_emergent_validation.yaml"), resolve=True
    )
    allow_record = bool(data.get("allow_unresolved_record", False))
    runs = dict(_resolved_runs("mnist_emergent_validation.yaml"))
    assert data["evidence_tier"] == "exploratory"
    assert data["repetitions"] == 2
    assert set(runs) == {
        "ndl_dataset_oracle",
        "cl_dataset_oracle",
        "ndl_intrinsic",
        "cl_intrinsic",
        "ndl_no_replay",
        "cl_no_replay",
    }

    for run_name, cfg in runs.items():
        _validate_paper_run(cfg, run_name=run_name, allow_unresolved_record=allow_record)
        assert cfg.model.activation == "sigmoid"
        assert cfg.model.activation_latent == "identity"
        if run_name.startswith("ndl_"):
            assert cfg.experiment.threshold.refresh_before_class is False
            assert list(cfg.neurogenesis.max_nodes_per_class) == [20, 20, 20, 20]
            assert cfg.neurogenesis.max_nodes_stream is None
            assert cfg.neurogenesis.stability_replay_source == "frozen_pre_growth"
            assert cfg.neurogenesis.plasticity_new_decoder_lr_mode == "full_lr"
            assert cfg.neurogenesis.next_layer_optimization == "paper_columns"
