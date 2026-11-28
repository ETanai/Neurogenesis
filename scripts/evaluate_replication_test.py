"""Read-only final test evaluator for frozen replication campaign archives.

Loads frozen final checkpoints (``checkpoints/final.pt``) from each completed run
in ``--campaign <path>``, evaluates once on the sealed official test split
(``allow_sealed_test=True``) without training or refitting replay statistics,
and writes ``final_test_metrics.csv`` to the campaign root.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from scripts.run_experiments import (
    _build_model,
    _dataloader,
    _foreground_reconstruction_mse,
    _instantiate_datamodule,
)
from utils.replication_artifacts import restore_dataset_location, sha256_bytes, sha256_file


FINAL_TEST_FIELDS = [
    "campaign_id",
    "run_id",
    "condition",
    "seed",
    "split",
    "evaluated_class",
    "sample_count",
    "macro_mse",
    "foreground_mse",
    "final_widths",
    "parameter_count",
]


def _parse_exact_int(value: Any, *, field: str, context: str) -> int:
    if isinstance(value, (bool, float)) or value is None:
        raise ValueError(f"Invalid integer value {value!r} for field {field!r} in {context}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError(f"Blank integer value for field {field!r} in {context}")
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid integer value {value!r} for field {field!r} in {context}") from exc
    raise ValueError(f"Invalid integer value {value!r} for field {field!r} in {context}")


def _load_and_verify_run_artifacts(
    run_dir: Path,
    *,
    expected_condition: str | None = None,
    expected_seed: int | None = None,
    expected_campaign_id: str | None = None,
) -> tuple[dict[str, Any], Any, dict[str, Any], list[int], list[int]]:
    manifest_path = run_dir / "run_manifest.json"
    config_path = run_dir / "resolved_config.yaml"
    final_ckpt = run_dir / "checkpoints" / "final.pt"
    if not manifest_path.is_file() or not config_path.is_file() or not final_ckpt.is_file():
        raise FileNotFoundError(f"Incomplete run directory for test evaluation: {run_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if str(manifest.get("run_id") or "") != run_dir.name:
        raise ValueError(
            f"Run identity mismatch for directory {run_dir.name}: "
            f"run_manifest.json run_id={manifest.get('run_id')!r}"
        )
    if manifest.get("status") != "completed":
        raise ValueError(f"Cannot evaluate non-completed run {run_dir.name} (status={manifest.get('status')!r})")

    cond_raw = str(manifest.get("condition") or "").strip()
    seed_int = _parse_exact_int(
        manifest.get("seed"),
        field="seed",
        context=f"{run_dir.name}/run_manifest.json",
    )
    if not cond_raw or run_dir.name != f"{cond_raw}_seed_{seed_int}":
        raise ValueError(
            f"Run identity mismatch for directory {run_dir.name}: "
            f"run_manifest.json run_id={manifest.get('run_id')!r}, "
            f"condition={manifest.get('condition')!r}, seed={manifest.get('seed')!r}"
        )
    if expected_condition is not None and cond_raw != expected_condition:
        raise ValueError(
            f"Condition mismatch for {run_dir.name}: roster={expected_condition!r} vs manifest={manifest.get('condition')!r}"
        )
    if expected_seed is not None and seed_int != expected_seed:
        raise ValueError(
            f"Seed mismatch for {run_dir.name}: roster={expected_seed!r} vs manifest={manifest.get('seed')!r}"
        )
    rm_campaign_id = str(manifest.get("campaign_id") or "").strip()
    if not rm_campaign_id:
        raise ValueError(f"Run manifest missing required campaign_id in {run_dir.name}")
    if expected_campaign_id is not None and rm_campaign_id != expected_campaign_id:
        raise ValueError(
            f"Campaign ID mismatch for {run_dir.name}: expected {expected_campaign_id!r}, got {manifest.get('campaign_id')!r}"
        )

    recorded_ckpt_sha = ((manifest.get("checkpoints") or {}).get("sha256") or {}).get("final")
    raw_ckpt_bytes = final_ckpt.read_bytes()
    actual_ckpt_sha = sha256_bytes(raw_ckpt_bytes)
    if not recorded_ckpt_sha or recorded_ckpt_sha != actual_ckpt_sha:
        raise ValueError(
            f"Final checkpoint SHA-256 mismatch for {run_dir.name}: "
            f"manifest={recorded_ckpt_sha!r} vs disk={actual_ckpt_sha!r}"
        )

    recorded_cfg_sha = manifest.get("config_sha256")
    raw_cfg_bytes = config_path.read_bytes()
    actual_cfg_sha = sha256_bytes(raw_cfg_bytes)
    if not recorded_cfg_sha or recorded_cfg_sha != actual_cfg_sha:
        raise ValueError(
            f"Resolved config SHA-256 mismatch for {run_dir.name}: "
            f"manifest={recorded_cfg_sha!r} vs disk={actual_cfg_sha!r}"
        )

    cfg = OmegaConf.create(raw_cfg_bytes.decode("utf-8"))
    cfg_seed = _parse_exact_int(
        cfg.get("seed"),
        field="seed",
        context=f"{run_dir.name}/resolved_config.yaml",
    )
    if cfg_seed != seed_int:
        raise ValueError(
            f"Resolved config seed mismatch for {run_dir.name}: "
            f"manifest={seed_int} vs config={cfg_seed}"
        )

    payload = torch.load(io.BytesIO(raw_ckpt_bytes), map_location="cpu", weights_only=True)
    ckpt_seed = _parse_exact_int(
        payload.get("seed"),
        field="seed",
        context=f"{run_dir.name}/checkpoints/final.pt",
    )
    if ckpt_seed != seed_int:
        raise ValueError(
            f"Checkpoint seed mismatch for {run_dir.name}: "
            f"manifest={seed_int} vs checkpoint={ckpt_seed}"
        )

    raw_stored_widths = payload.get("hidden_sizes")
    raw_manifest_widths = manifest.get("final_widths")
    if not isinstance(raw_stored_widths, list) or not raw_stored_widths:
        raise ValueError(f"Checkpoint missing required hidden_sizes in {run_dir.name}")
    if not isinstance(raw_manifest_widths, list) or not raw_manifest_widths:
        raise ValueError(f"Run manifest missing required final_widths in {run_dir.name}")
    stored_widths = [
        _parse_exact_int(w, field="hidden_sizes", context=f"{run_dir.name}/checkpoints/final.pt")
        for w in raw_stored_widths
    ]
    manifest_widths = [
        _parse_exact_int(w, field="final_widths", context=f"{run_dir.name}/run_manifest.json")
        for w in raw_manifest_widths
    ]
    if any(w <= 0 for w in stored_widths) or stored_widths != manifest_widths:
        raise ValueError(
            f"Checkpoint hidden_sizes {stored_widths} do not match manifest final_widths {manifest_widths} in {run_dir.name}"
        )

    raw_learned = payload.get("learned")
    raw_order = manifest.get("class_order")
    if not isinstance(raw_learned, list) or not raw_learned:
        raise ValueError(f"Checkpoint missing required learned classes in {run_dir.name}")
    if not isinstance(raw_order, list) or not raw_order:
        raise ValueError(f"Run manifest missing required class_order in {run_dir.name}")
    learned_classes = [
        _parse_exact_int(c, field="learned", context=f"{run_dir.name}/checkpoints/final.pt")
        for c in raw_learned
    ]
    expected_order = [
        _parse_exact_int(c, field="class_order", context=f"{run_dir.name}/run_manifest.json")
        for c in raw_order
    ]
    if learned_classes != expected_order:
        raise ValueError(
            f"Checkpoint learned classes {learned_classes} do not match expected class_order {expected_order} in {run_dir.name}"
        )
    return manifest, cfg, payload, stored_widths, learned_classes


def evaluate_run_on_test(
    run_dir: Path,
    *,
    device: torch.device | None = None,
    _verified_artifacts: tuple[dict[str, Any], Any, dict[str, Any], list[int], list[int]] | None = None,
) -> list[dict[str, Any]]:
    if _verified_artifacts is not None:
        manifest, cfg, payload, stored_widths, learned_classes = _verified_artifacts
    else:
        manifest, cfg, payload, stored_widths, learned_classes = _load_and_verify_run_artifacts(run_dir)
    restore_dataset_location(cfg.data)
    cfg.model.hidden_sizes = stored_widths
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = _build_model(cfg, dev)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    dm = _instantiate_datamodule(cfg.data, cfg.model)
    if hasattr(dm, "dataset_manifest"):
        live_ds_manifest = dm.dataset_manifest()
        recorded_ds_manifest = manifest.get("dataset_manifest") or {}
        rec_splits = recorded_ds_manifest.get("split_sha256")
        live_splits = live_ds_manifest.get("split_sha256")
        if not rec_splits or rec_splits != live_splits:
            raise ValueError(
                f"Dataset split SHA-256 mismatch for {run_dir.name}: "
                f"recorded={rec_splits} vs live={live_splits}"
            )

    top_level = len(stored_widths) - 1
    param_count = int(sum(p.numel() for p in model.parameters()))
    manifest_param_count = _parse_exact_int(
        manifest.get("parameter_count"),
        field="parameter_count",
        context=f"{run_dir.name}/run_manifest.json",
    )
    if manifest_param_count <= 0 or manifest_param_count != param_count:
        raise ValueError(
            f"Parameter count mismatch in {run_dir.name}: model={param_count} vs manifest={manifest.get('parameter_count')}"
        )
    widths_json = json.dumps(stored_widths, separators=(",", ":"))

    rows: list[dict[str, Any]] = []
    class_mses: list[float] = []
    class_fg_mses: list[float] = []
    total_samples = 0

    with torch.no_grad():
        for cls in learned_classes:
            if not hasattr(dm, "get_class_dataset"):
                raise RuntimeError(f"DataModule {type(dm).__name__} does not implement get_class_dataset")
            subset = dm.get_class_dataset(cls, split="test", allow_sealed_test=True)
            n_samples = len(subset)
            if n_samples == 0:
                raise ValueError(f"Empty sealed test split for class {cls} in {run_dir.name}")
            loader = _dataloader(
                subset,
                batch_size=int(cfg.data.batch_size),
                num_workers=0,
                shuffle=False,
            )
            sq_errs: list[torch.Tensor] = []
            for batch in loader:
                x = batch[0].to(dev, non_blocking=True)
                recon = model.forward_partial(x, top_level)
                err = model.reconstruction_error(recon, x)
                sq_errs.append(err.detach().cpu())
            cls_mse = float(torch.cat(sq_errs).mean().item()) if sq_errs else float("nan")
            cls_fg = _foreground_reconstruction_mse(model, loader, level=top_level)
            class_mses.append(cls_mse)
            if not (cls_fg != cls_fg):  # not NaN
                class_fg_mses.append(cls_fg)
            total_samples += n_samples
            rows.append(
                {
                    "campaign_id": manifest.get("campaign_id", run_dir.parent.name),
                    "run_id": manifest.get("run_id", run_dir.name),
                    "condition": manifest.get("condition", ""),
                    "seed": int(manifest.get("seed", 0)),
                    "split": "test",
                    "evaluated_class": int(cls),
                    "sample_count": n_samples,
                    "macro_mse": cls_mse,
                    "foreground_mse": cls_fg,
                    "final_widths": widths_json,
                    "parameter_count": param_count,
                }
            )

    agg_mse = sum(class_mses) / len(class_mses) if class_mses else float("nan")
    agg_fg = sum(class_fg_mses) / len(class_fg_mses) if class_fg_mses else float("nan")
    rows.insert(
        0,
        {
            "campaign_id": manifest.get("campaign_id", run_dir.parent.name),
            "run_id": manifest.get("run_id", run_dir.name),
            "condition": manifest.get("condition", ""),
            "seed": int(manifest.get("seed", 0)),
            "split": "test",
            "evaluated_class": "aggregate",
            "sample_count": total_samples,
            "macro_mse": agg_mse,
            "foreground_mse": agg_fg,
            "final_widths": widths_json,
            "parameter_count": param_count,
        },
    )
    return rows


def evaluate_campaign_test(
    campaign_dir: Path,
    *,
    output_csv: Path | None = None,
    overwrite: bool = False,
) -> Path:
    campaign_dir = campaign_dir.expanduser().resolve()
    if not campaign_dir.is_dir():
        raise FileNotFoundError(f"Campaign directory not found: {campaign_dir}")

    target = output_csv or (campaign_dir / "final_test_metrics.csv")
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"Sealed test evaluation already exists at {target}. Pass overwrite=True to replace."
        )

    campaign_manifest_path = campaign_dir / "campaign_manifest.json"
    if not campaign_manifest_path.is_file():
        raise FileNotFoundError(f"Missing campaign_manifest.json in {campaign_dir}")
    campaign_manifest = json.loads(campaign_manifest_path.read_text(encoding="utf-8"))
    if bool(campaign_manifest.get("partial_seed_subset", False)):
        raise ValueError(
            f"Campaign {campaign_dir.name} is a partial seed subset and cannot be used for sealed test evaluation."
        )
    counts = campaign_manifest.get("counts") or {}
    if not isinstance(counts, dict):
        raise ValueError(f"Campaign {campaign_dir.name} manifest missing valid counts dictionary.")
    counts_ctx = f"{campaign_dir.name}/campaign_manifest.json"
    expected_total = _parse_exact_int(counts.get("total", 0), field="counts.total", context=counts_ctx)
    completed_count = _parse_exact_int(counts.get("completed", 0), field="counts.completed", context=counts_ctx)
    failed_count = _parse_exact_int(counts.get("failed", 0), field="counts.failed", context=counts_ctx)
    pending_count = _parse_exact_int(counts.get("pending", 0), field="counts.pending", context=counts_ctx)
    if (
        pending_count != 0
        or expected_total <= 0
        or completed_count != expected_total
        or failed_count > 0
    ):
        raise ValueError(
            f"Campaign {campaign_dir.name} is incomplete or has failed runs: counts={counts}"
        )

    expected_campaign_id = str(campaign_manifest.get("campaign_id") or "").strip()
    if not expected_campaign_id:
        raise ValueError(f"Campaign {campaign_dir.name} manifest missing required campaign_id.")

    manifest_runs = campaign_manifest.get("runs") or []
    if len(manifest_runs) != expected_total:
        raise ValueError(
            f"Campaign {campaign_dir.name} run list length {len(manifest_runs)} != expected total {expected_total}"
        )

    actual_ids = [str(rm_entry.get("run_id") or "").strip() for rm_entry in manifest_runs]
    if any(not rid for rid in actual_ids) or len(set(actual_ids)) != len(actual_ids):
        raise ValueError(
            f"Campaign {campaign_dir.name} contains blank or duplicate run_id entries: {actual_ids}"
        )

    expected_ids = campaign_manifest.get("expected_run_ids")
    if expected_ids is not None:
        expected_list = [str(rid) for rid in expected_ids]
        if (
            len(expected_list) != expected_total
            or len(actual_ids) != len(expected_list)
            or set(actual_ids) != set(expected_list)
        ):
            raise ValueError(
                f"Campaign {campaign_dir.name} is incomplete: actual run_ids {sorted(actual_ids)} "
                f"do not match expected_run_ids {sorted(expected_list)}"
            )

    has_frozen_runs_roster = False
    cfg_rel = campaign_manifest.get("config_path")
    if cfg_rel:
        cfg_ref = Path(str(cfg_rel))
        cfg_file = cfg_ref if cfg_ref.is_absolute() else (campaign_dir / cfg_ref)
        if not cfg_file.is_file():
            raise ValueError(
                f"Campaign config file referenced by manifest is missing: {cfg_file}"
            )
        raw_camp_bytes = cfg_file.read_bytes()
        rec_camp_sha = str(campaign_manifest.get("config_sha256") or "").strip()
        if not rec_camp_sha or sha256_bytes(raw_camp_bytes) != rec_camp_sha:
            raise ValueError(
                f"Campaign config SHA-256 missing or mismatch for {cfg_file}: manifest={rec_camp_sha!r}"
            )
        spec = OmegaConf.to_container(
            OmegaConf.create(raw_camp_bytes.decode("utf-8")), resolve=True
        )
        if isinstance(spec, dict) and isinstance(spec.get("runs"), list) and spec["runs"]:
            has_frozen_runs_roster = True
            reps = max(
                _parse_exact_int(
                    spec.get("repetitions", 1),
                    field="repetitions",
                    context=str(cfg_file),
                ),
                1,
            )
            seed_cfg = spec.get("seed", {}) or {}
            strategy = str(seed_cfg.get("strategy", "sequential")).lower()
            base_seed = _parse_exact_int(
                seed_cfg.get("base", 42),
                field="seed.base",
                context=str(cfg_file),
            )
            frozen_conds = [str(r.get("name", "run")) for r in spec["runs"]]
            expected_cond_set = set(frozen_conds)
            if strategy != "random" or reps <= 1:
                frozen_seeds = [base_seed] if reps <= 1 else [base_seed + i for i in range(reps)]
                frozen_expected = [
                    f"{cond}_seed_{seed}" for seed in frozen_seeds for cond in frozen_conds
                ]
                if len(actual_ids) != len(frozen_expected) or set(actual_ids) != set(frozen_expected):
                    raise ValueError(
                        f"Campaign {campaign_dir.name} is incomplete against frozen config "
                        f"{cfg_file.name}: actual run_ids {sorted(actual_ids)} vs expected {sorted(frozen_expected)}"
                    )
                frozen_seed_set = set(frozen_seeds)
                for rm_entry in manifest_runs:
                    cond_name = str(rm_entry.get("condition") or "").strip()
                    seed_int = _parse_exact_int(
                        rm_entry.get("seed"),
                        field="seed",
                        context=counts_ctx,
                    )
                    if (
                        cond_name not in expected_cond_set
                        or seed_int not in frozen_seed_set
                        or str(rm_entry.get("run_id") or "") != f"{cond_name}_seed_{seed_int}"
                    ):
                        raise ValueError(
                            f"Run identity mismatch in {campaign_dir.name}: {rm_entry!r}"
                        )
            else:
                if len(actual_ids) != reps * len(frozen_conds):
                    raise ValueError(
                        f"Campaign {campaign_dir.name} is incomplete against random-seed config "
                        f"{cfg_file.name}: expected {reps * len(frozen_conds)} runs, found {len(actual_ids)}"
                    )
                conds_by_seed: dict[int, set[str]] = {}
                for rm_entry in manifest_runs:
                    cond_name = str(rm_entry.get("condition") or "").strip()
                    seed_int = _parse_exact_int(
                        rm_entry.get("seed"),
                        field="seed",
                        context=counts_ctx,
                    )
                    if cond_name not in expected_cond_set:
                        raise ValueError(
                            f"Invalid condition/seed entry in {campaign_dir.name}: {rm_entry!r}"
                        )
                    if str(rm_entry.get("run_id") or "") != f"{cond_name}_seed_{seed_int}":
                        raise ValueError(
                            f"Run ID mismatch in {campaign_dir.name}: {rm_entry!r}"
                        )
                    conds_by_seed.setdefault(seed_int, set()).add(cond_name)
                if len(conds_by_seed) != reps or any(
                    seen != expected_cond_set for seen in conds_by_seed.values()
                ):
                    raise ValueError(
                        f"Campaign {campaign_dir.name} has incomplete seed/condition coverage "
                        f"against frozen config {cfg_file.name}"
                    )

    if expected_ids is None and not has_frozen_runs_roster:
        raise ValueError(
            f"Campaign {campaign_dir.name} lacks verifiable expected_run_ids or frozen config runs roster."
        )

    preflight_items: list[
        tuple[Path, tuple[dict[str, Any], Any, dict[str, Any], list[int], list[int]]]
    ] = []
    for rm_entry in manifest_runs:
        run_id = str(rm_entry.get("run_id") or "").strip()
        entry_cond = str(rm_entry.get("condition") or "").strip()
        entry_seed = _parse_exact_int(
            rm_entry.get("seed"),
            field="seed",
            context=f"{counts_ctx} ({run_id})",
        )
        if not entry_cond or run_id != f"{entry_cond}_seed_{entry_seed}":
            raise ValueError(
                f"Roster identity mismatch for {run_id!r}: "
                f"condition={rm_entry.get('condition')!r}, seed={rm_entry.get('seed')!r}"
            )
        run_dir = campaign_dir / run_id
        verified = _load_and_verify_run_artifacts(
            run_dir,
            expected_condition=entry_cond,
            expected_seed=entry_seed,
            expected_campaign_id=expected_campaign_id,
        )
        preflight_items.append((run_dir, verified))

    all_rows: list[dict[str, Any]] = []
    while preflight_items:
        run_dir, verified = preflight_items.pop(0)
        all_rows.extend(evaluate_run_on_test(run_dir, _verified_artifacts=verified))

    if not all_rows:
        raise ValueError(f"No test evaluation rows produced for campaign {campaign_dir}")

    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FINAL_TEST_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaign",
        type=Path,
        required=True,
        help="Path to the campaign archive directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output CSV path (defaults to <campaign>/final_test_metrics.csv)",
    )
    args = parser.parse_args()
    out = evaluate_campaign_test(args.campaign, output_csv=args.output)
    print(f"Wrote sealed test evaluation to {out}")


if __name__ == "__main__":
    main()
