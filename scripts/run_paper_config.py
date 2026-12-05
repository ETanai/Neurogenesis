"""Run one or more Neurogenesis experiments defined in a paper config."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import datetime as _dt
from functools import partial
import gc
import io
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf, open_dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from models.ng_autoencoder import NGAutoEncoder
from scripts.plot_paper_results import plot_figure4_panels, plot_from_config
from scripts.run_experiments import (
    _apply_control_model_overrides,
    _apply_experiment_model_overrides,
    _instantiate_datamodule,
    _read_incremental_checkpoint,
    _resolve_regime,
    run,
)
from utils.replication_artifacts import (
    _current_process_rss_bytes,
    git_info,
    reset_cuda_peak_memory,
    sha256_bytes,
    sha256_file,
    training_source_sha256,
    update_campaign_manifest,
    uses_cuda_device,
    write_run_artifacts,
)

_DEFAULT_MLFLOW_DB = (REPO_ROOT / "mlflow.db").resolve()

try:
    import mlflow
except ImportError:  # pragma: no cover - optional dependency
    mlflow = None


def _parse_exact_int(value: Any, *, field: str, context: str, allow_str: bool = False) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Invalid integer value {value!r} for field {field!r} in {context}")
    if isinstance(value, int):
        return value
    if allow_str and isinstance(value, str):
        raw = value.strip()
        if not raw or raw != value:
            raise ValueError(f"Invalid integer value {value!r} for field {field!r} in {context}")
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid integer value {value!r} for field {field!r} in {context}") from exc
    raise ValueError(f"Invalid integer value {value!r} for field {field!r} in {context}")


def _generate_seeds(num_reps: int, seed_cfg: dict) -> list[int]:
    base = _parse_exact_int(seed_cfg.get("base", 42), field="seed.base", context="paper config")
    strategy = str(seed_cfg.get("strategy", "sequential")).lower()
    if num_reps <= 1:
        return [base]
    if strategy == "random":
        rng = random.SystemRandom()
        drawn: list[int] = []
        seen: set[int] = set()
        while len(drawn) < num_reps:
            candidate = rng.randrange(1, 2**32 - 1)
            if candidate not in seen:
                seen.add(candidate)
                drawn.append(candidate)
        return drawn
    return [base + i for i in range(num_reps)]


def _validate_manifest_runs_roster(
    existing_campaign: Mapping[str, Any],
    *,
    allowed_conditions: set[str],
    allowed_seeds: set[int],
    summary_root: Path,
    context_label: str,
) -> None:
    raw_runs = existing_campaign.get("runs")
    if not isinstance(raw_runs, list):
        raise ValueError(
            f"Cannot resume {context_label} in {summary_root}: "
            "campaign_manifest.json 'runs' must be a list."
        )
    seen_ids: set[str] = set()
    for entry in raw_runs:
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"Cannot resume {context_label} in {summary_root}: "
                f"invalid run manifest row {entry!r}."
            )
        entry_rid = entry.get("run_id")
        entry_cond = entry.get("condition")
        if not isinstance(entry_rid, str) or not isinstance(entry_cond, str):
            raise ValueError(
                f"Cannot resume {context_label} in {summary_root}: "
                f"non-string run_id or condition in row {entry!r}."
            )
        entry_seed = _parse_exact_int(
            entry.get("seed"),
            field="seed",
            context=f"{summary_root}/campaign_manifest.json",
        )
        if (
            entry_cond not in allowed_conditions
            or entry_seed not in allowed_seeds
            or entry_rid != f"{entry_cond}_seed_{entry_seed}"
            or entry_rid in seen_ids
        ):
            raise ValueError(
                f"Cannot resume {context_label} in {summary_root}: "
                f"conflicting or out-of-roster manifest entry {entry!r}."
            )
        seen_ids.add(entry_rid)


def _recover_resume_seeds(
    existing_campaign: Mapping[str, Any],
    *,
    run_names: Sequence[str],
    repetitions: int,
    summary_root: Path,
    selected_seed: int | None,
) -> list[int]:
    expected_ids = existing_campaign.get("expected_run_ids")
    if not isinstance(expected_ids, list) or not expected_ids:
        raise ValueError(
            f"Cannot resume random-seed campaign in {summary_root}: "
            "campaign_manifest.json lacks expected_run_ids."
        )
    expected_cond_set = set(run_names)
    conds_by_seed: dict[int, set[str]] = {}
    recovered_seeds: list[int] = []
    for raw_rid in expected_ids:
        rid = str(raw_rid).strip()
        cond_part, sep, seed_part = rid.rpartition("_seed_")
        if sep != "_seed_" or cond_part not in expected_cond_set:
            raise ValueError(
                f"Cannot resume campaign in {summary_root}: invalid expected_run_id {raw_rid!r}."
            )
        seed_int = _parse_exact_int(
            seed_part,
            field="seed",
            context=f"{summary_root}/campaign_manifest.json ({rid})",
            allow_str=True,
        )
        if seed_int not in conds_by_seed:
            conds_by_seed[seed_int] = set()
            recovered_seeds.append(seed_int)
        conds_by_seed[seed_int].add(cond_part)

    if bool(existing_campaign.get("partial_seed_subset", False)):
        if selected_seed is None or recovered_seeds != [selected_seed]:
            raise ValueError(
                f"Cannot resume partial-seed campaign in {summary_root} without matching selected_seed "
                f"(recovered={recovered_seeds}, selected_seed={selected_seed})."
            )
    else:
        if (
            len(recovered_seeds) != repetitions
            or len(expected_ids) != repetitions * len(run_names)
            or any(seen != expected_cond_set for seen in conds_by_seed.values())
        ):
            raise ValueError(
                f"Cannot resume random-seed campaign in {summary_root}: "
                "inconsistent frozen seed roster in expected_run_ids."
            )

    _validate_manifest_runs_roster(
        existing_campaign,
        allowed_conditions=expected_cond_set,
        allowed_seeds=set(recovered_seeds),
        summary_root=summary_root,
        context_label="campaign",
    )
    return recovered_seeds


def _compose_cfg(overrides: Sequence[str]):
    config_dir = Path(__file__).resolve().parents[1] / "config"
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="train", overrides=list(overrides))
    return cfg


def _ensure_runs(runs: Iterable[dict]) -> list[dict]:
    run_list = [dict(run) for run in runs]
    if not run_list:
        raise ValueError("Paper config must define at least one run under 'runs'.")
    return run_list


def _require_unresolved_error(cfg, *, run_name: str, allow_unresolved_record: bool) -> None:
    allowed_actions = {"error", "record"} if allow_unresolved_record else {"error"}
    action_spec = f" in {sorted(allowed_actions)}" if allow_unresolved_record else "=error"
    unresolved_action = str(
        cfg.neurogenesis.get("unresolved_outlier_action", "record")
    ).lower()
    if unresolved_action not in allowed_actions:
        raise ValueError(
            f"Paper NDL run '{run_name}' must set "
            f"neurogenesis.unresolved_outlier_action{action_spec} so exhausted "
            "capacity with unresolved outliers cannot pass silently."
        )


def _validate_paper_run(cfg, *, run_name: str, allow_unresolved_record: bool = False) -> None:
    """Reject paper runs whose resolved replay behavior contradicts their regime."""
    regime = str(cfg.experiment.get("regime", "")).lower()
    if regime == "ndl":
        _require_unresolved_error(
            cfg, run_name=run_name, allow_unresolved_record=allow_unresolved_record
        )
    if regime in {"cl", "ndl"} and bool(cfg.replay.get("enabled", False)):
        raise ValueError(f"Paper run '{run_name}' enables replay in no-replay regime {regime!r}.")
    if regime not in {"cl_ir", "ndl_ir"}:
        return
    if not bool(cfg.replay.get("enabled", False)):
        raise ValueError(f"Paper IR run '{run_name}' resolves with replay disabled.")
    replay_mode = str(cfg.replay.get("mode", "")).lower()
    if replay_mode == "dataset":
        if not ("dataset" in run_name.lower() or "oracle" in run_name.lower() or "clean" in run_name.lower()):
            raise ValueError(
                f"Paper IR run '{run_name}' resolves to replay.mode={replay_mode!r}; "
                "use replay.mode=intrinsic or label it as a dataset-replay control."
            )
    elif replay_mode != "intrinsic":
        raise ValueError(
            f"Paper IR run '{run_name}' resolves to replay.mode={replay_mode!r}; "
            "use replay.mode=intrinsic or label it as a dataset-replay control."
        )
    elif not bool(cfg.replay.get("reuse_previous_stats", False)):
        raise ValueError(
            f"Paper IR run '{run_name}' must set replay.reuse_previous_stats=true "
            "so old original samples are not revisited."
        )
    if regime == "ndl_ir":
        _require_unresolved_error(
            cfg, run_name=run_name, allow_unresolved_record=allow_unresolved_record
        )


def assert_paired_capacity_parity(
    *,
    cl_cfg,
    source_manifest: Mapping[str, Any],
    run_name: str,
) -> None:
    """Assert exact encoder widths, mirrored decoder widths, parameter count, seed, split provenance, and curriculum parity."""
    for req_key in ("final_widths", "mirrored_decoder_widths", "parameter_count", "seed", "class_order", "replay"):
        if req_key not in source_manifest or source_manifest.get(req_key) is None:
            raise ValueError(
                f"Source NDL manifest for paired CL control '{run_name}' is missing required key '{req_key}'."
            )
    for list_key in ("final_widths", "mirrored_decoder_widths", "class_order"):
        if not isinstance(source_manifest[list_key], list):
            raise ValueError(
                f"Source NDL manifest for paired CL control '{run_name}' invalid list field '{list_key}'."
            )
    ctx = f"source_manifest ({run_name})"
    source_widths = [
        _parse_exact_int(w, field="final_widths", context=ctx) for w in source_manifest["final_widths"]
    ]
    cl_widths = [int(w) for w in cl_cfg.model.hidden_sizes]
    if not source_widths or cl_widths != source_widths:
        raise ValueError(
            f"Paired CL control '{run_name}' hidden_sizes {cl_widths} do not match "
            f"source NDL final_widths {source_widths}."
        )
    input_dim = int(cl_cfg.model.input_dim)
    expected_decoder = list(reversed(cl_widths[:-1])) + [input_dim]
    source_decoder = [
        _parse_exact_int(w, field="mirrored_decoder_widths", context=ctx)
        for w in source_manifest["mirrored_decoder_widths"]
    ]
    if expected_decoder != source_decoder:
        raise ValueError(
            f"Paired CL control '{run_name}' mirrored decoder widths {expected_decoder} "
            f"do not match source NDL {source_decoder}."
        )
    probe_model = NGAutoEncoder(
        input_dim=input_dim,
        hidden_sizes=cl_widths,
        activation=cl_cfg.model.activation,
        activation_latent=cl_cfg.model.activation_latent,
        activation_last=cl_cfg.model.activation_last,
    )
    cl_params = int(sum(p.numel() for p in probe_model.parameters()))
    source_params = _parse_exact_int(source_manifest["parameter_count"], field="parameter_count", context=ctx)
    if source_params <= 0 or cl_params != source_params:
        raise ValueError(
            f"Paired CL control '{run_name}' parameter count {cl_params} does not match "
            f"source NDL parameter count {source_params}."
        )
    source_seed = _parse_exact_int(source_manifest["seed"], field="seed", context=ctx)
    if int(cl_cfg.seed) != source_seed:
        raise ValueError(
            f"Paired CL control '{run_name}' seed {cl_cfg.seed} does not match "
            f"source NDL seed {source_manifest.get('seed')}."
        )
    cl_order = [int(c) for c in cl_cfg.experiment.base_classes] + [
        int(c) for c in cl_cfg.experiment.incremental_classes
    ]
    source_order = [
        _parse_exact_int(c, field="class_order", context=ctx) for c in source_manifest["class_order"]
    ]
    if not source_order or cl_order != source_order:
        raise ValueError(
            f"Paired CL control '{run_name}' class order {cl_order} does not match "
            f"source NDL class order {source_order}."
        )
    _, cl_regime_replay = _resolve_regime(cl_cfg)
    cl_replay_enabled = cl_regime_replay and bool(cl_cfg.replay.get("enabled", True))
    cl_replay_mode = str(cl_cfg.replay.get("mode", "none")).lower() if cl_replay_enabled else "none"
    source_replay = source_manifest["replay"]
    if not isinstance(source_replay, Mapping) or "enabled" not in source_replay or "mode" not in source_replay:
        raise ValueError(f"Source NDL manifest for '{run_name}' has incomplete replay metadata: {source_replay}")
    source_replay_mode = (
        str(source_replay["mode"]).lower()
        if bool(source_replay["enabled"])
        else "none"
    )
    if cl_replay_mode != source_replay_mode:
        raise ValueError(
            f"Paired CL control '{run_name}' replay mode {cl_replay_mode!r} does not match "
            f"source NDL replay mode {source_replay_mode!r}."
        )
    source_ds = source_manifest.get("dataset_manifest")
    if isinstance(source_ds, Mapping) and source_ds:
        cl_split_seed = int(cl_cfg.data.get("split_seed", 20260819) or 20260819)
        if "split_seed" in source_ds and int(source_ds["split_seed"]) != cl_split_seed:
            raise ValueError(
                f"Paired CL control '{run_name}' split_seed {cl_split_seed} does not match "
                f"source NDL split_seed {source_ds['split_seed']}."
            )
        cl_val_frac = float(cl_cfg.data.get("validation_fraction", 0.0) or 0.0)
        if "validation_fraction" in source_ds and abs(float(source_ds["validation_fraction"]) - cl_val_frac) > 1e-9:
            raise ValueError(
                f"Paired CL control '{run_name}' validation_fraction {cl_val_frac} does not match "
                f"source NDL validation_fraction {source_ds['validation_fraction']}."
            )


def _make_summary_paths(
    config_path: Path, timestamp: str, output_dir: Path | None = None
) -> tuple[Path, Path, Path]:
    root = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else (
            Path(__file__).resolve().parents[1]
            / "outputs"
            / "paper_runs"
            / config_path.stem
            / timestamp
        )
    )
    root.mkdir(parents=True, exist_ok=True)
    figure_path = root / f"{config_path.stem}_summary.png"
    json_path = root / f"{config_path.stem}_summary.json"
    return root, figure_path, json_path


def _log_summary_run(
    *,
    experiment_name: str,
    tracking_uri: str | None,
    config_path: Path,
    repetitions: int,
    runs_per_rep: int,
    seeds: list[int],
    artifact_paths: list[Path],
) -> None:
    if mlflow is None:
        print(
            "[run_paper_config] mlflow is not installed; skipping summary run logging "
            f"for experiment '{experiment_name}'."
        )
        return
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    run_name = f"{config_path.stem}_summary"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "paper_config": config_path.as_posix(),
                "repetitions": repetitions,
                "runs_per_repetition": runs_per_rep,
                "seeds": ",".join(str(s) for s in seeds),
            }
        )
        mlflow.log_metrics(
            {
                "summary/total_child_runs": repetitions * runs_per_rep,
                "summary/repetitions": repetitions,
            }
        )
        for artifact in artifact_paths:
            if artifact.exists():
                mlflow.log_artifact(str(artifact), artifact_path="summary")


def _default_tracking_uri() -> str:
    """Return a SQLite MLflow tracking URI compatible with MLflow 3.x."""
    _DEFAULT_MLFLOW_DB.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{_DEFAULT_MLFLOW_DB.as_posix()}"


class _StreamTee:
    """Tee writes to the original stream and an in-memory StringIO buffer."""

    def __init__(self, primary, buffer: io.StringIO) -> None:
        self._primary = primary
        self._buffer = buffer

    def write(self, data: str) -> int:
        if data:
            self._buffer.write(data)
            self._primary.write(data)
        return len(data)

    def flush(self) -> None:
        self._primary.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._primary, "isatty", lambda: False)())

    @property
    def encoding(self) -> str:
        return getattr(self._primary, "encoding", "utf-8")


@contextmanager
def _capture_stdio():
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = _StreamTee(old_out, out_buf)
    sys.stderr = _StreamTee(old_err, err_buf)
    try:
        yield out_buf, err_buf
    finally:
        sys.stdout = old_out
        sys.stderr = old_err


def _archive_prior_attempt(run_dir: Path) -> int:
    """Preserve prior failed/interrupted attempt files under run_dir/attempts/attempt_XX."""
    attempts_dir = run_dir / "attempts"
    existing_nums = [
        int(p.name.removeprefix("attempt_"))
        for p in attempts_dir.glob("attempt_*")
        if p.is_dir() and p.name.removeprefix("attempt_").isdigit()
    ] if attempts_dir.is_dir() else []
    status_file = run_dir / "status.json"
    if status_file.is_file():
        prior_attempt = (max(existing_nums) + 1) if existing_nums else 1
        try:
            st_data = json.loads(status_file.read_text(encoding="utf-8"))
            if isinstance(st_data, dict) and str(st_data.get("attempt", "")).isdigit():
                prior_attempt = int(st_data["attempt"])
        except Exception:
            pass
        dest = attempts_dir / f"attempt_{prior_attempt:02d}"
        dest.mkdir(parents=True, exist_ok=True)
        for fname in ("status.json", "run_manifest.json", "stdout.log", "stderr.log"):
            src = run_dir / fname
            if src.is_file():
                shutil.copy2(src, dest / fname)
        return max([prior_attempt, *existing_nums], default=0) + 1
    return (max(existing_nums) + 1) if existing_nums else 1


def _canonical_effective_config(cfg: Any) -> dict[str, Any]:
    """Return a resolved config dict stripped only of non-training runtime metadata."""
    container = OmegaConf.to_container(cfg, resolve=True) if not isinstance(cfg, dict) else cfg
    payload = copy.deepcopy(dict(container)) if isinstance(container, Mapping) else {}
    payload.pop("logging", None)
    training = payload.get("training")
    if isinstance(training, dict):
        training.pop("checkpoint_dir", None)
    data = payload.get("data")
    if isinstance(data, dict):
        data.pop("data_dir", None)
        data.pop("download_root", None)
    return payload


def run_from_config(
    config_path: Path,
    *,
    output_dir: Path | None = None,
    resume: bool = False,
    selected_seed: int | None = None,
    device: str | None = None,
    on_run_completed: Callable[[Path, Mapping[str, Any]], None] | None = None,
    on_metrics: Callable[[str, dict, int | None], None] | None = None,
    source_git: Mapping[str, Any] | None = None,
) -> Path:
    raw_config_bytes = config_path.read_bytes()
    pinned_config_sha256 = sha256_bytes(raw_config_bytes)
    data = OmegaConf.to_container(
        OmegaConf.create(raw_config_bytes.decode("utf-8")), resolve=True
    )
    if not isinstance(data, dict):
        raise ValueError(f"Paper config {config_path} must be a mapping at the top level.")

    repetitions = max(
        _parse_exact_int(data.get("repetitions", 1), field="repetitions", context=str(config_path)),
        1,
    )
    seed_cfg = data.get("seed", {}) or {}
    _parse_exact_int(seed_cfg.get("base", 42), field="seed.base", context=str(config_path))
    strategy = str(seed_cfg.get("strategy", "sequential")).lower()
    runs = _ensure_runs(data.get("runs", []))
    run_names = [str(run_spec.get("name", "run")) for run_spec in runs]
    mlflow_cfg = data.get("mlflow", {}) or {}
    experiment_name_base = mlflow_cfg.get("experiment_name")
    tracking_uri = mlflow_cfg.get("tracking_uri")
    if tracking_uri:
        resolved_tracking_uri = tracking_uri
    else:
        resolved_tracking_uri = _default_tracking_uri()
        print(
            "[run_paper_config] No MLflow tracking URI provided; defaulting to local SQLite store "
            f"at {resolved_tracking_uri}."
        )
    run_prefix = mlflow_cfg.get("run_name_prefix", config_path.stem)
    timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{experiment_name_base}_{timestamp}" if experiment_name_base else None
    summary_root, figure_path, json_path = _make_summary_paths(config_path, timestamp, output_dir)
    campaign_id = summary_root.name
    extra_artifacts: list[Path] = []

    evidence_tier = str(data.get("evidence_tier", "smoke" if "smoke" in config_path.stem.lower() else "confirmatory"))
    allow_unresolved_record = bool(data.get("allow_unresolved_record", evidence_tier == "smoke"))
    current_git = dict(source_git) if source_git is not None else git_info(REPO_ROOT)
    current_commit = str(current_git.get("git_commit", "unknown") or "unknown")
    current_source_sha = str(
        current_git.get("source_sha256") or training_source_sha256(REPO_ROOT)
    )
    current_git["source_sha256"] = current_source_sha

    claims_rel = data.get("claims_file")
    claims_src = (REPO_ROOT / str(claims_rel)).resolve() if claims_rel else None
    archived_claims = summary_root / "claims.yaml"
    archived_config = summary_root / "campaign_config.yaml"

    seeds: list[int] | None = None
    existing_campaign: dict[str, Any] | None = None
    campaign_manifest_path = summary_root / "campaign_manifest.json"
    if resume and campaign_manifest_path.is_file():
        existing_campaign = json.loads(campaign_manifest_path.read_text(encoding="utf-8"))
        if not isinstance(existing_campaign, dict):
            raise ValueError(
                f"Cannot resume campaign in {summary_root}: "
                f"{campaign_manifest_path.name} must be a JSON object."
            )
        if bool(current_git.get("git_dirty", False)) or bool(
            existing_campaign.get("git_dirty", False)
        ):
            raise ValueError(
                f"Cannot resume campaign in {summary_root}: dirty git working tree detected "
                f"(current_dirty={bool(current_git.get('git_dirty', False))}, "
                f"cached_dirty={bool(existing_campaign.get('git_dirty', False))})."
            )
        old_hash = existing_campaign.get("config_sha256")
        cur_hash = pinned_config_sha256
        if old_hash and cur_hash and old_hash != cur_hash:
            raise ValueError(
                f"Cannot resume campaign in {summary_root}: config hash changed "
                f"({old_hash} != {cur_hash})."
            )
        if archived_config.is_file():
            arch_hash = sha256_file(archived_config)
            if old_hash and arch_hash and old_hash != arch_hash:
                raise ValueError(
                    f"Cannot resume campaign in {summary_root}: archived campaign_config.yaml hash changed "
                    f"({old_hash} != {arch_hash})."
                )
            if cur_hash and arch_hash and cur_hash != arch_hash:
                raise ValueError(
                    f"Cannot resume campaign in {summary_root}: archived campaign_config.yaml hash differs "
                    f"from {config_path} ({arch_hash} != {cur_hash})."
                )
        old_commit = str(existing_campaign.get("git_commit", "") or "")
        if (
            old_commit
            and current_commit != "unknown"
            and old_commit != "unknown"
            and old_commit != current_commit
        ):
            raise ValueError(
                f"Cannot resume campaign in {summary_root}: git commit changed "
                f"({old_commit} != {current_commit})."
            )
        old_source_sha = existing_campaign.get("source_sha256")
        if old_source_sha and old_source_sha != current_source_sha:
            raise ValueError(
                f"Cannot resume campaign in {summary_root}: training source hash changed "
                f"({old_source_sha} != {current_source_sha})."
            )
        if claims_src and claims_src.is_file() and archived_claims.is_file():
            if sha256_file(claims_src) != sha256_file(archived_claims):
                raise ValueError(
                    f"Cannot resume campaign in {summary_root}: claims.yaml hash changed."
                )
        if selected_seed is not None:
            existing_partial = existing_campaign.get("partial_seed_subset") is True
            existing_expected = existing_campaign.get("expected_run_ids")
            selected_expected = [f"{name}_seed_{selected_seed}" for name in run_names]
            selected_expected_set = set(selected_expected)
            if (
                not existing_partial
                or not isinstance(existing_expected, list)
                or len(existing_expected) != len(selected_expected)
                or any(not isinstance(rid, str) for rid in existing_expected)
                or set(existing_expected) != selected_expected_set
            ):
                raise ValueError(
                    f"Cannot resume selected_seed={selected_seed} into campaign {summary_root}: "
                    "existing campaign_manifest.json tracks a full, malformed, or different campaign roster."
                )
            _validate_manifest_runs_roster(
                existing_campaign,
                allowed_conditions=set(run_names),
                allowed_seeds={selected_seed},
                summary_root=summary_root,
                context_label=f"selected_seed={selected_seed}",
            )
        if strategy == "random" and repetitions > 1:
            seeds = _recover_resume_seeds(
                existing_campaign,
                run_names=run_names,
                repetitions=repetitions,
                summary_root=summary_root,
                selected_seed=selected_seed,
            )

    if seeds is None:
        seeds = _generate_seeds(repetitions, seed_cfg)
    if selected_seed is not None and selected_seed not in seeds:
        raise ValueError(f"Seed {selected_seed} is absent from the frozen campaign: {seeds}")
    if resume and existing_campaign is not None and selected_seed is None and not (
        strategy == "random" and repetitions > 1
    ):
        _validate_manifest_runs_roster(
            existing_campaign,
            allowed_conditions=set(run_names),
            allowed_seeds=set(seeds),
            summary_root=summary_root,
            context_label="campaign",
        )

    if claims_src and claims_src.is_file():
        shutil.copy2(claims_src, archived_claims)
    summary_root.mkdir(parents=True, exist_ok=True)
    if not archived_config.is_file() or (
        not resume and config_path.resolve() != archived_config.resolve()
    ):
        tmp_arch = archived_config.with_name(archived_config.name + ".tmp")
        tmp_arch.write_bytes(raw_config_bytes)
        tmp_arch.replace(archived_config)
    if sha256_file(archived_config) != pinned_config_sha256:
        raise ValueError(
            f"Archived campaign config {archived_config} does not match parsed bytes ({pinned_config_sha256})."
        )

    run_manifests: list[dict[str, Any]] = []
    manifest_synced = False
    process_run_index = 0
    active_seeds = [selected_seed] if selected_seed is not None else list(seeds)
    expected_run_ids = [
        f"{str(run_spec.get('name', 'run'))}_seed_{seed_val}"
        for seed_val in active_seeds
        for run_spec in runs
    ]
    partial_seed_subset = selected_seed is not None
    live_splits_cache: dict[str, Any] = {}

    for rep_idx, seed_value in enumerate(seeds):
        if selected_seed is not None and seed_value != selected_seed:
            continue
        rep_suffix = f"_rep{rep_idx + 1}" if repetitions > 1 else ""
        completed_sizes: dict[str, list[int]] = {}
        completed_manifests: dict[str, dict[str, Any]] = {}
        for run_spec in runs:
            run_name = str(run_spec.get("name", "run"))
            description = run_spec.get("description", run_name)
            run_id = f"{run_name}_seed_{seed_value}"
            run_dir = summary_root / run_id
            run_manifest_file = run_dir / "run_manifest.json"

            overrides: list[str] = list(run_spec.get("overrides", []))
            if not overrides:
                raise ValueError(
                    f"Run '{run_name}' in {config_path} must specify Hydra overrides."
                )
            control_size_from = run_spec.get("control_size_from")
            source_ndl_run_id: str | None = None
            if control_size_from:
                source_name = str(control_size_from)
                if source_name not in completed_sizes:
                    raise ValueError(
                        f"Run '{run_name}' requires sizes from '{source_name}', but that run "
                        "has not completed in this repetition. Order the source run first."
                    )
                sizes = ",".join(str(size) for size in completed_sizes[source_name])
                overrides.append(f"experiment.control_hidden_sizes=[{sizes}]")
                source_ndl_run_id = f"{source_name}_seed_{seed_value}"
            mlflow_run_name = f"{run_prefix}_{run_name}{rep_suffix}_{timestamp}"
            overrides.extend(
                [
                    f"logging.mlflow.run_name={mlflow_run_name}",
                    f"seed={seed_value}",
                ]
            )
            cfg = _compose_cfg(overrides)
            if bool(run_spec.get("shuffle_incremental_classes", False)):
                incremental = [int(cls) for cls in cfg.experiment.incremental_classes]
                random.Random(seed_value).shuffle(incremental)
                with open_dict(cfg):
                    cfg.experiment.incremental_classes = incremental
            with open_dict(cfg):
                if device is not None:
                    cfg.training.device = device
                    cfg.logging.mlflow.enabled = False
                cfg.paper_experiment = f"{config_path.stem}/{run_name}{rep_suffix}"
                if experiment_name:
                    cfg.logging.mlflow.experiment_name = experiment_name
                cfg.logging.mlflow.tracking_uri = resolved_tracking_uri
                if not cfg.training.get("checkpoint_dir"):
                    cfg.training.checkpoint_dir = str((run_dir / "checkpoints").resolve())
            _apply_experiment_model_overrides(cfg)
            _apply_control_model_overrides(cfg)
            inc_ckpt = cfg.training.get("incremental_checkpoint", None)
            if inc_ckpt and Path(str(inc_ckpt)).expanduser().resolve().is_file():
                _, resume_payload = _read_incremental_checkpoint(inc_ckpt, cfg)
                if isinstance(resume_payload, Mapping) and resume_payload.get("hidden_sizes"):
                    with open_dict(cfg):
                        cfg.model.hidden_sizes = [
                            int(size) for size in resume_payload.get("hidden_sizes", [])
                        ]

            if resume and run_manifest_file.is_file():
                cached_rm = json.loads(run_manifest_file.read_text(encoding="utf-8"))
                if not isinstance(cached_rm, dict):
                    raise ValueError(
                        f"Cannot resume {run_id}: {run_manifest_file.name} must be a JSON object."
                    )
                if cached_rm.get("status") == "completed":
                    if bool(current_git.get("git_dirty", False)) or bool(
                        cached_rm.get("git_dirty", False)
                    ):
                        raise ValueError(
                            f"Cannot resume {run_id}: dirty git working tree detected "
                            f"(current_dirty={bool(current_git.get('git_dirty', False))}, "
                            f"cached_dirty={bool(cached_rm.get('git_dirty', False))})."
                        )
                    cached_commit = str(cached_rm.get("git_commit", "") or "")
                    if (
                        cached_commit
                        and current_commit != "unknown"
                        and cached_commit != "unknown"
                        and cached_commit != current_commit
                    ):
                        raise ValueError(
                            f"Cannot resume {run_id}: cached git_commit {cached_commit} "
                            f"does not match current commit {current_commit}."
                        )
                    cached_source_sha = cached_rm.get("source_sha256")
                    if cached_source_sha and cached_source_sha != current_source_sha:
                        raise ValueError(
                            f"Cannot resume {run_id}: cached source_sha256 {cached_source_sha} "
                            f"does not match current training source {current_source_sha}."
                        )
                    resolved_cfg_file = run_dir / "resolved_config.yaml"
                    rec_cfg_sha = cached_rm.get("config_sha256")
                    if (
                        not resolved_cfg_file.is_file()
                        or not rec_cfg_sha
                        or sha256_file(resolved_cfg_file) != rec_cfg_sha
                    ):
                        raise ValueError(
                            f"Cannot resume {run_id}: cached resolved_config.yaml missing or SHA-256 mismatch."
                        )
                    cached_cfg = OmegaConf.load(resolved_cfg_file)
                    if _canonical_effective_config(cached_cfg) != _canonical_effective_config(cfg):
                        raise ValueError(
                            f"Cannot resume {run_id}: effective training configuration changed "
                            "compared to cached resolved_config.yaml."
                        )
                    final_ckpt = run_dir / "checkpoints" / "final.pt"
                    rec_ckpt_sha = ((cached_rm.get("checkpoints") or {}).get("sha256") or {}).get("final")
                    if not final_ckpt.is_file() or not rec_ckpt_sha or sha256_file(final_ckpt) != rec_ckpt_sha:
                        raise ValueError(
                            f"Cannot resume {run_id}: cached final.pt missing or SHA-256 mismatch."
                        )
                    data_key = json.dumps(
                        {
                            "data": OmegaConf.to_container(cfg.data, resolve=True),
                            "input_dim": int(cfg.model.input_dim),
                        },
                        sort_keys=True,
                        default=str,
                    )
                    if data_key not in live_splits_cache:
                        dm = _instantiate_datamodule(cfg.data, cfg.model)
                        live_splits_cache[data_key] = (
                            dm.dataset_manifest().get("split_sha256")
                            if hasattr(dm, "dataset_manifest")
                            else None
                        )
                    live_splits = live_splits_cache[data_key]
                    rec_splits = (cached_rm.get("dataset_manifest") or {}).get("split_sha256")
                    if live_splits:
                        if not rec_splits or live_splits != rec_splits:
                            raise ValueError(
                                f"Cannot resume {run_id}: live dataset split_sha256 {live_splits} "
                                f"does not match cached {rec_splits}."
                            )
                    elif rec_splits:
                        raise ValueError(
                            f"Cannot resume {run_id}: cached dataset split_sha256 {rec_splits} "
                            "could not be verified against live datamodule."
                        )
                    if cached_rm.get("run_id") != run_id or cached_rm.get("condition") != run_name:
                        raise ValueError(
                            f"Cannot resume {run_id}: cached run_manifest.json identity mismatch "
                            f"(run_id={cached_rm.get('run_id')!r}, condition={cached_rm.get('condition')!r})."
                        )
                    cached_seed = _parse_exact_int(
                        cached_rm.get("seed"),
                        field="seed",
                        context=f"{run_id}/run_manifest.json",
                    )
                    if cached_seed != seed_value:
                        raise ValueError(
                            f"Cannot resume {run_id}: cached seed {cached_seed} != expected {seed_value}."
                        )
                    raw_cached_widths = cached_rm.get("final_widths")
                    if not isinstance(raw_cached_widths, list) or not raw_cached_widths:
                        raise ValueError(
                            f"Cannot resume {run_id}: cached run_manifest.json missing valid final_widths."
                        )
                    cached_widths = [
                        _parse_exact_int(w, field="final_widths", context=f"{run_id}/run_manifest.json")
                        for w in raw_cached_widths
                    ]
                    if any(w <= 0 for w in cached_widths):
                        raise ValueError(
                            f"Cannot resume {run_id}: non-positive cached final_widths {cached_widths}."
                        )
                    completed_sizes[run_name] = cached_widths
                    completed_manifests[run_name] = cached_rm
                    run_manifests.append(cached_rm)
                    manifest_synced = False
                    continue

            if sha256_file(archived_config) != pinned_config_sha256:
                raise ValueError(
                    f"Archived campaign config {archived_config} drifted before running {run_id}: "
                    f"expected {pinned_config_sha256}, found {sha256_file(archived_config)!r}."
                )
            print(
                "\n=== Running {cfg_name}: {desc} | repeat {cur}/{total} | seed={seed} ===".format(
                    cfg_name=config_path.stem,
                    desc=description,
                    cur=rep_idx + 1,
                    total=repetitions,
                    seed=seed_value,
                )
            )
            started_at = _dt.datetime.now(_dt.timezone.utc).isoformat()
            run_dir.mkdir(parents=True, exist_ok=True)
            attempt_num = _archive_prior_attempt(run_dir)
            (run_dir / "status.json").write_text(
                json.dumps(
                    {
                        "campaign_id": campaign_id,
                        "run_id": run_id,
                        "condition": run_name,
                        "seed": int(seed_value),
                        "status": "running",
                        "attempt": attempt_num,
                        "started_at": started_at,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            cond_index = process_run_index
            process_run_index += 1
            cuda_used = uses_cuda_device(cfg.training.get("device", "auto"))
            rss_start: int | None = None
            t0 = time.perf_counter()
            result = None
            try:
                _validate_paper_run(
                    cfg,
                    run_name=run_name,
                    allow_unresolved_record=allow_unresolved_record,
                )
                if control_size_from and str(control_size_from) in completed_manifests:
                    assert_paired_capacity_parity(
                        cl_cfg=cfg,
                        source_manifest=completed_manifests[str(control_size_from)],
                        run_name=run_name,
                    )

                gc.collect()
                if cuda_used:
                    reset_cuda_peak_memory()
                rss_start = _current_process_rss_bytes()
                t0 = time.perf_counter()
                with _capture_stdio() as (out_buf, err_buf):
                    if on_metrics is None:
                        result = run(cfg)
                    else:
                        result = run(cfg, on_metrics=partial(on_metrics, run_name))
                if control_size_from and str(control_size_from) in completed_manifests:
                    source_ds = completed_manifests[str(control_size_from)].get("dataset_manifest") or {}
                    cur_ds = result.get("dataset_manifest") or {}
                    if source_ds.get("split_sha256") != cur_ds.get("split_sha256"):
                        raise ValueError(
                            f"Paired CL control '{run_name}' dataset split_sha256 {cur_ds.get('split_sha256')} "
                            f"does not match source NDL {source_ds.get('split_sha256')}."
                        )
            except Exception as err:
                elapsed = time.perf_counter() - t0
                completed_at = _dt.datetime.now(_dt.timezone.utc).isoformat()
                rm = write_run_artifacts(
                    run_dir=run_dir,
                    campaign_id=campaign_id,
                    run_id=run_id,
                    condition=run_name,
                    seed=seed_value,
                    cfg=cfg,
                    status="failed",
                    started_at=started_at,
                    completed_at=completed_at,
                    elapsed_seconds=elapsed,
                    result=None,
                    error=err,
                    paired_run_id=source_ndl_run_id,
                    source_ndl_run_id=source_ndl_run_id,
                    evidence_tier=evidence_tier,
                    stdout_text=out_buf.getvalue(),
                    stderr_text=err_buf.getvalue(),
                    source_git=current_git,
                    rss_start_bytes=rss_start,
                    shared_process_condition_index=cond_index,
                )
                run_manifests.append(rm)
                update_campaign_manifest(
                    campaign_dir=summary_root,
                    campaign_id=campaign_id,
                    config_path=archived_config,
                    run_manifests=run_manifests,
                    source_git=current_git,
                    expected_run_ids=expected_run_ids,
                    partial_seed_subset=partial_seed_subset,
                    expected_config_sha256=pinned_config_sha256,
                )
                raise
            else:
                elapsed = time.perf_counter() - t0
                completed_at = _dt.datetime.now(_dt.timezone.utc).isoformat()
                rm = write_run_artifacts(
                    run_dir=run_dir,
                    campaign_id=campaign_id,
                    run_id=run_id,
                    condition=run_name,
                    seed=seed_value,
                    cfg=cfg,
                    status="completed",
                    started_at=started_at,
                    completed_at=completed_at,
                    elapsed_seconds=elapsed,
                    result=result,
                    paired_run_id=source_ndl_run_id,
                    source_ndl_run_id=source_ndl_run_id,
                    evidence_tier=evidence_tier,
                    stdout_text=out_buf.getvalue(),
                    stderr_text=err_buf.getvalue(),
                    source_git=current_git,
                    rss_start_bytes=rss_start,
                    shared_process_condition_index=cond_index,
                )
                run_manifests.append(rm)
                update_campaign_manifest(
                    campaign_dir=summary_root,
                    campaign_id=campaign_id,
                    config_path=archived_config,
                    run_manifests=run_manifests,
                    source_git=current_git,
                    expected_run_ids=expected_run_ids,
                    partial_seed_subset=partial_seed_subset,
                    expected_config_sha256=pinned_config_sha256,
                )
                manifest_synced = True
                completed_sizes[run_name] = [int(size) for size in result["model"].hidden_sizes]
                completed_manifests[run_name] = rm
            finally:
                result = None
                gc.collect()
                if cuda_used:
                    torch.cuda.empty_cache()
            if on_run_completed is not None:
                on_run_completed(run_dir, rm)
            if sha256_file(archived_config) != pinned_config_sha256:
                raise ValueError(
                    f"Archived campaign config {archived_config} drifted after {run_id}: "
                    f"expected {pinned_config_sha256}, found {sha256_file(archived_config)!r}."
                )

    if run_manifests and not manifest_synced:
        update_campaign_manifest(
            campaign_dir=summary_root,
            campaign_id=campaign_id,
            config_path=archived_config,
            run_manifests=run_manifests,
            source_git=current_git,
            expected_run_ids=expected_run_ids,
            partial_seed_subset=partial_seed_subset,
            expected_config_sha256=pinned_config_sha256,
        )

    if experiment_name and selected_seed is None:
        if sha256_file(archived_config) != pinned_config_sha256:
            raise ValueError(
                f"Archived campaign config {archived_config} drifted before summary plotting: "
                f"expected {pinned_config_sha256}, found {sha256_file(archived_config)!r}."
            )
        print(f"\n=== Generating summary artifacts for experiment '{experiment_name}' ===")
        try:
            plot_from_config(
                archived_config,
                figure_path,
                json_path=json_path,
                experiment_name_override=experiment_name,
            )

            if config_path.stem == "figure4":
                panels_path = summary_root / f"{config_path.stem}_panels.png"
                plot_figure4_panels(
                    archived_config,
                    panels_path,
                    experiment_name_override=experiment_name,
                )
                extra_artifacts.append(panels_path)

            _log_summary_run(
                experiment_name=experiment_name,
                tracking_uri=resolved_tracking_uri,
                config_path=config_path,
                repetitions=repetitions,
                runs_per_rep=len(runs),
                seeds=seeds,
                artifact_paths=[figure_path, json_path, *extra_artifacts],
            )
        except Exception as exc:
            print(f"[run_paper_config] Warning: summary plotting skipped ({exc})")

    return summary_root


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run paper experiments defined in config/paper/*.yaml"
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the paper config YAML (e.g., config/paper/mnist_confirmation.yaml)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional campaign output directory (defaults to outputs/paper_runs/<stem>/<timestamp>)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing campaign directory, skipping completed run_ids",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_from_config(args.config, output_dir=args.output_dir, resume=args.resume)


if __name__ == "__main__":
    main()
