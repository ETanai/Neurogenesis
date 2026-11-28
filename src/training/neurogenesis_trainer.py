import inspect
import math
import time
import warnings
from collections.abc import Mapping
from typing import Any, Callable, List, Optional

import torch
from pytorch_lightning.loggers import MLFlowLogger
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from models.ng_autoencoder import NGAutoEncoder
from utils.intrinsic_replay import IntrinsicReplay


class NeurogenesisTrainer:
    """
    Orchestrates sequential class learning with neurogenesis.
    Stores per-class, per-layer reconstruction-error history for analysis.
    """

    def __init__(
        self,
        ae: NGAutoEncoder,
        ir: IntrinsicReplay,
        thresholds: List[float],
        max_nodes: List[int],
        max_outliers: float,
        max_nodes_scope: str = "per_class",
        initial_hidden_sizes: List[int] | None = None,
        max_nodes_per_class: List[int] | None = None,
        max_nodes_stream: List[int] | None = None,
        unresolved_outlier_action: str = "record",
        base_lr: float = 1e-3,
        weight_decay: float = 0.0,
        plasticity_epochs: int = 5,
        stability_epochs: int = 2,
        next_layer_epochs: int = 1,
        factor_max_new_nodes: float = 0.1,
        factor_new_nodes: float = 0.1,
        logger: MLFlowLogger = None,
        mean_layer_losses=None,
        early_stop_cfg: dict = None,
        objective_mode: str = "paper_level_ae",
        plasticity_decoder_lr_ratio: float = 0.01,
        plasticity_new_decoder_lr_mode: str = "decoder_ratio",
        new_decoder_column_init_scale: float = 1.0,
        stability_lr_ratio: float = 0.01,
        next_layer_lr_ratio: float = 0.01,
        next_layer_stability_lr_ratio: float | None = None,
        next_layer_optimization: str = "broad",
        stability_replay_source: str = "frozen_pre_growth",
        fit_replay_after_class: bool = True,
        replay_old_limit: int | None = None,
        stability_replay_mode: str = "ratio",
        stability_replay_ratio: float = 1.0,
        stability_replay_ratio_base: float = 1.0,
        stability_replay_ratio_max: float = 4.0,
        stability_replay_balanced_max_ratio: float = 4.0,
        stability_replay_per_class_ratio: float = 1.0,
        stability_replay_class_weights: dict | None = None,
        stability_replay_loss_weight: float = 1.0,
        stability_schedule: str = "mixed",
        stability_current_epochs_ratio: float = 1.0,
        stability_replay_epochs_ratio: float = 1.0,
        growth_mode: str = "proportional",
        growth_mode_by_level: dict | None = None,
        absolute_new_nodes: int = 1,
        absolute_new_nodes_by_level: dict | None = None,
        factor_new_nodes_by_level: dict | None = None,
        factor_max_new_nodes_by_level: dict | None = None,
        shape_pressure_mode: str = "none",
        shape_target_ratio: float = 1.0,
        shape_target_ratio_by_level: dict | None = None,
        shape_min_growth_scale: float = 0.25,
        shape_growth_scale_power: float = 1.0,
        shape_gate_power: float = 1.0,
        shape_max_gate_multiplier: float = 10.0,
        max_outliers_by_level: dict | None = None,
        max_outlier_fraction_by_level: dict | None = None,
        global_coupling_cfg: dict | None = None,
        outlier_criterion_diagnostics: dict | None = None,
        quality_growth_gate: dict | None = None,
        adaptive_outlier_threshold: dict | None = None,
    ):
        self.ae = ae
        self.ir = ir
        self.thresholds = thresholds
        self.max_nodes = max_nodes
        self.max_nodes_scope = str(max_nodes_scope or "per_class").lower()
        if self.max_nodes_scope not in {"per_class", "global"}:
            raise ValueError(
                f"Unknown max_nodes_scope {max_nodes_scope!r}. Expected 'per_class' or 'global'."
            )
        if initial_hidden_sizes is None and ae is not None:
            initial_hidden_sizes = list(ae.hidden_sizes)
        self.initial_hidden_sizes = [int(value) for value in (initial_hidden_sizes or [])]
        if self.max_nodes_scope == "global" and len(self.initial_hidden_sizes) != len(max_nodes):
            raise ValueError(
                "global max_nodes_scope requires one initial_hidden_sizes entry per level"
            )
        self.max_nodes_per_class = self._optional_node_limits(
            max_nodes_per_class, "max_nodes_per_class", len(max_nodes)
        )
        self.max_nodes_stream = self._optional_node_limits(
            max_nodes_stream, "max_nodes_stream", len(max_nodes)
        )
        self._uses_explicit_growth_limits = (
            self.max_nodes_per_class is not None or self.max_nodes_stream is not None
        )
        if self.max_nodes_stream is not None and len(self.initial_hidden_sizes) != len(max_nodes):
            raise ValueError(
                "max_nodes_stream requires one initial_hidden_sizes entry per level"
            )
        self.unresolved_outlier_action = str(
            unresolved_outlier_action or "record"
        ).lower()
        if self.unresolved_outlier_action not in {"record", "warn", "error"}:
            raise ValueError(
                "Unknown unresolved_outlier_action "
                f"{unresolved_outlier_action!r}. Expected 'record', 'warn', or 'error'."
            )
        self.max_outliers = max_outliers
        self.max_outliers_by_level = self._plain_mapping(max_outliers_by_level or {})
        self.max_outlier_fraction_by_level = self._plain_mapping(
            max_outlier_fraction_by_level or {}
        )
        self.base_lr = base_lr
        self.weight_decay = float(weight_decay)
        self.logger = logger
        self.factor_max_new_nodes = factor_max_new_nodes
        self.factor_new_nodes = factor_new_nodes
        self.growth_mode = str(growth_mode or "proportional").lower()
        self.growth_mode_by_level = self._plain_mapping(growth_mode_by_level or {})
        self.absolute_new_nodes = int(absolute_new_nodes)
        self.absolute_new_nodes_by_level = self._plain_mapping(
            absolute_new_nodes_by_level or {}
        )
        self.factor_new_nodes_by_level = self._plain_mapping(
            factor_new_nodes_by_level or {}
        )
        self.factor_max_new_nodes_by_level = self._plain_mapping(
            factor_max_new_nodes_by_level or {}
        )
        self.shape_pressure_mode = str(shape_pressure_mode or "none").lower()
        self.shape_target_ratio = float(shape_target_ratio)
        self.shape_target_ratio_by_level = self._plain_mapping(
            shape_target_ratio_by_level or {}
        )
        self.shape_min_growth_scale = float(shape_min_growth_scale)
        self.shape_growth_scale_power = float(shape_growth_scale_power)
        self.shape_gate_power = float(shape_gate_power)
        self.shape_max_gate_multiplier = float(shape_max_gate_multiplier)
        valid_growth_modes = {"proportional", "absolute"}
        configured_growth_modes = {
            self.growth_mode,
            *[str(value).lower() for value in self.growth_mode_by_level.values()],
        }
        unknown_growth_modes = configured_growth_modes - valid_growth_modes
        if unknown_growth_modes:
            raise ValueError(
                "Unknown neurogenesis growth_mode "
                f"{sorted(unknown_growth_modes)}. Expected one of "
                f"{sorted(valid_growth_modes)}."
            )
        valid_shape_pressure_modes = {"none", "scale_growth", "scale_gate", "scale_both"}
        if self.shape_pressure_mode not in valid_shape_pressure_modes:
            raise ValueError(
                "Unknown neurogenesis shape_pressure_mode "
                f"'{shape_pressure_mode}'. Expected one of "
                f"{sorted(valid_shape_pressure_modes)}."
            )
        self.mean_layer_losses = mean_layer_losses
        self.early_stop_cfg = early_stop_cfg
        self.plasticity_decoder_lr_ratio = float(plasticity_decoder_lr_ratio)
        self.plasticity_new_decoder_lr_mode = str(
            plasticity_new_decoder_lr_mode or "decoder_ratio"
        ).lower()
        if self.plasticity_new_decoder_lr_mode not in {"decoder_ratio", "full_lr"}:
            raise ValueError(
                "Unknown plasticity_new_decoder_lr_mode "
                f"'{plasticity_new_decoder_lr_mode}'. Expected 'decoder_ratio' or 'full_lr'."
            )
        self.new_decoder_column_init_scale = float(new_decoder_column_init_scale)
        if self.new_decoder_column_init_scale < 0.0:
            raise ValueError("new_decoder_column_init_scale must be non-negative")
        self.stability_lr_ratio = float(stability_lr_ratio)
        self.next_layer_lr_ratio = float(next_layer_lr_ratio)
        self.next_layer_stability_lr_ratio = (
            None
            if next_layer_stability_lr_ratio is None
            else float(next_layer_stability_lr_ratio)
        )
        self.next_layer_optimization = str(next_layer_optimization or "broad").lower()
        if self.next_layer_optimization not in {"broad", "paper_columns"}:
            raise ValueError(
                "Unknown next_layer_optimization "
                f"'{next_layer_optimization}'. Expected 'broad' or 'paper_columns'."
            )
        self.stability_replay_source = str(
            stability_replay_source or "frozen_pre_growth"
        ).lower()
        if self.stability_replay_source not in {"frozen_pre_growth", "live"}:
            raise ValueError(
                "Unknown stability_replay_source "
                f"'{stability_replay_source}'. Expected 'frozen_pre_growth' or 'live'."
            )
        self.fit_replay_after_class = bool(fit_replay_after_class)
        # Some integrations construct the controller before the model is
        # attached (for example, Lightning wrappers and lightweight test
        # doubles).  Keep construction side-effect free in that case; the real
        # model receives these settings when it is supplied normally.
        if self.ae is not None:
            self.ae.neurogenesis_weight_decay = self.weight_decay
            self.ae.plasticity_decoder_lr_ratio = self.plasticity_decoder_lr_ratio
            self.ae.plasticity_new_decoder_lr_mode = self.plasticity_new_decoder_lr_mode
            self.ae.new_decoder_column_init_scale = self.new_decoder_column_init_scale
            self.ae.stability_lr_ratio = self.stability_lr_ratio
            self.ae.next_layer_optimization = self.next_layer_optimization
        self.objective_mode = str(objective_mode or "paper_level_ae").lower()
        valid_objective_modes = {
            "paper_level_ae",
            "paper_local",
            "global_partial",
            "full_reconstruction",
            "local_plasticity_full_stability",
        }
        if self.objective_mode not in valid_objective_modes:
            raise ValueError(
                f"Unknown neurogenesis objective_mode '{objective_mode}'. "
                f"Expected one of {sorted(valid_objective_modes)}."
            )
        self.replay_old_limit = None if replay_old_limit is None else int(replay_old_limit)
        self.stability_replay_mode = str(stability_replay_mode or "ratio").lower()
        valid_replay_modes = {"ratio", "ratio_schedule", "balanced", "only", "paper"}
        if self.stability_replay_mode not in valid_replay_modes:
            raise ValueError(
                f"Unknown stability_replay_mode '{stability_replay_mode}'. "
                f"Expected one of {sorted(valid_replay_modes)}."
            )
        self.stability_replay_ratio = float(stability_replay_ratio)
        self.stability_replay_ratio_base = float(stability_replay_ratio_base)
        self.stability_replay_ratio_max = float(stability_replay_ratio_max)
        self.stability_replay_balanced_max_ratio = float(
            stability_replay_balanced_max_ratio
        )
        self.stability_replay_per_class_ratio = float(stability_replay_per_class_ratio)
        self.stability_replay_class_weights = self._plain_mapping(
            stability_replay_class_weights or {}
        )
        self.stability_replay_loss_weight = float(stability_replay_loss_weight)
        self.stability_schedule = str(stability_schedule or "mixed").lower()
        valid_stability_schedules = {
            "mixed",
            "current_then_replay",
            "replay_then_current",
            "interleave_epochs",
            "interleave_batches",
        }
        if self.stability_schedule not in valid_stability_schedules:
            raise ValueError(
                f"Unknown stability_schedule {stability_schedule!r}. "
                f"Expected one of {sorted(valid_stability_schedules)}."
            )
        self.stability_current_epochs_ratio = float(stability_current_epochs_ratio)
        self.stability_replay_epochs_ratio = float(stability_replay_epochs_ratio)
        self.global_coupling_cfg = self._normalize_global_coupling_cfg(
            global_coupling_cfg or {}
        )
        self.outlier_criterion_diagnostics = self._normalize_outlier_criterion_diagnostics(
            outlier_criterion_diagnostics or {}
        )
        self.quality_growth_gate = self._normalize_quality_growth_gate(
            quality_growth_gate or {}
        )
        self.adaptive_outlier_threshold = self._normalize_adaptive_outlier_threshold(
            adaptive_outlier_threshold or {}
        )
        self._latest_outlier_stats: dict[tuple[str, int, int], dict[str, float]] = {}
        self._phase_loss_history: dict[tuple[Any, int, int, str], list[float]] = {}
        self._recon_eval_batch: torch.Tensor | None = None
        self._replay_counters: dict[str, Any] = {
            "samples": 0,
            "by_class": {},
        }
        self.phase_metrics: dict[str, float | int] = {
            "plasticity_wall_seconds": 0.0,
            "stability_wall_seconds": 0.0,
            "next_layer_wall_seconds": 0.0,
            "global_coupling_wall_seconds": 0.0,
            "replay_fit_wall_seconds": 0.0,
            "plasticity_parameter_updates": 0,
            "stability_parameter_updates": 0,
            "next_layer_parameter_updates": 0,
            "global_coupling_parameter_updates": 0,
        }

        # counter for how many classes we've learned so far
        self._class_count = 0

        # epoch settings per phase
        self.plasticity_epochs = plasticity_epochs
        self.stability_epochs = stability_epochs
        self.next_layer_epochs = next_layer_epochs

        # History: class_id -> {'layer_errors': List[List[Tensor]]}
        self.history: dict[Any, dict[str, List[List[Tensor]]]] = {}
        # JSON-serializable evidence for architecture growth and per-class updates.
        self.class_reports: dict[Any, dict[str, Any]] = {}

    @staticmethod
    def _optional_node_limits(
        values: List[int] | None, name: str, expected_length: int
    ) -> list[int] | None:
        if values is None:
            return None
        result = [int(value) for value in values]
        if len(result) != expected_length:
            raise ValueError(
                f"{name} requires {expected_length} entries, received {len(result)}"
            )
        if any(value < 0 for value in result):
            raise ValueError(f"{name} entries must be non-negative")
        return result

    @staticmethod
    def _normalize_outlier_criterion_diagnostics(cfg: Mapping | dict) -> dict[str, Any]:
        source = NeurogenesisTrainer._plain_mapping(cfg or {})
        raw_levels = source.get("levels", [])
        if raw_levels is None:
            levels: set[int] = set()
        elif isinstance(raw_levels, (int, str)):
            levels = {int(raw_levels)}
        else:
            levels = {int(level) for level in raw_levels}
        return {
            "enabled": bool(source.get("enabled", False)),
            "levels": levels,
            "percentiles": [
                float(percentile)
                for percentile in source.get("percentiles", [0.95, 0.975, 0.99])
            ],
        }

    @staticmethod
    def _normalize_quality_growth_gate(cfg: Mapping | dict) -> dict[str, Any]:
        source = NeurogenesisTrainer._plain_mapping(cfg or {})
        raw_levels = source.get("levels", [])
        if raw_levels is None:
            levels: set[int] = set()
        elif isinstance(raw_levels, (int, str)):
            levels = {int(raw_levels)}
        else:
            levels = {int(level) for level in raw_levels}
        min_mean_error = source.get("min_mean_error", None)
        return {
            "enabled": bool(source.get("enabled", False)),
            "levels": levels,
            "threshold_factor": float(source.get("threshold_factor", 1.0)),
            "threshold_factor_by_level": NeurogenesisTrainer._plain_mapping(
                source.get("threshold_factor_by_level", {})
            ),
            "min_mean_error": None
            if min_mean_error is None
            else float(min_mean_error),
            "min_mean_error_by_level": NeurogenesisTrainer._plain_mapping(
                source.get("min_mean_error_by_level", {})
            ),
        }

    @staticmethod
    def _normalize_adaptive_outlier_threshold(cfg: Mapping | dict) -> dict[str, Any]:
        source = NeurogenesisTrainer._plain_mapping(cfg or {})
        raw_levels = source.get("levels", [])
        if raw_levels is None:
            levels: set[int] = set()
        elif isinstance(raw_levels, (int, str)):
            levels = {int(raw_levels)}
        else:
            levels = {int(level) for level in raw_levels}
        percentile = float(source.get("percentile", 0.55))
        if not 0.0 <= percentile <= 1.0:
            raise ValueError("adaptive_outlier_threshold.percentile must be in [0, 1].")
        min_iteration = int(source.get("min_iteration", 1))
        return {
            "enabled": bool(source.get("enabled", False)),
            "levels": levels,
            "percentile": percentile,
            "percentile_by_level": NeurogenesisTrainer._plain_mapping(
                source.get("percentile_by_level", {})
            ),
            "min_iteration": min_iteration,
            "min_iteration_by_level": NeurogenesisTrainer._plain_mapping(
                source.get("min_iteration_by_level", {})
            ),
            "mode": str(source.get("mode", "max_base_quantile") or "max_base_quantile").lower(),
        }

    def _normalize_global_coupling_cfg(self, cfg: Mapping | dict) -> dict[str, Any]:
        source = self._plain_mapping(cfg or {})
        enabled = bool(source.get("enabled", False))
        trigger = str(source.get("trigger", "none") or "none").lower()
        scope = str(source.get("scope", "all") or "all").lower()
        replay = str(source.get("replay", "stability") or "stability").lower()
        valid_triggers = {"none", "after_base", "after_growth_round", "after_level", "after_class"}
        valid_scopes = {"all", "decoder_only", "freeze_old_encoder"}
        valid_replay = {"stability"}
        if trigger not in valid_triggers:
            raise ValueError(
                f"Unknown neurogenesis.global_coupling.trigger '{trigger}'. "
                f"Expected one of {sorted(valid_triggers)}."
            )
        if scope not in valid_scopes:
            raise ValueError(
                f"Unknown neurogenesis.global_coupling.scope '{scope}'. "
                f"Expected one of {sorted(valid_scopes)}."
            )
        if replay not in valid_replay:
            raise ValueError(
                f"Unknown neurogenesis.global_coupling.replay '{replay}'. "
                f"Expected one of {sorted(valid_replay)}."
            )
        early_stop = source.get("early_stop", None)
        if early_stop is not None:
            early_stop = self._plain_mapping(early_stop)
        return {
            "enabled": enabled,
            "trigger": trigger if enabled else "none",
            "epochs": int(source.get("epochs", 5) or 0),
            "lr_ratio": float(source.get("lr_ratio", 0.01) or 0.0),
            "scope": scope,
            "replay": replay,
            "early_stop": early_stop,
        }

    def _log_outlier_metrics(
        self,
        *,
        class_id: Any,
        level: int,
        iteration: int,
        n_outliers: int,
        total_seen: int,
    ) -> None:
        if not self.logger:
            return
        fraction = n_outliers / max(total_seen, 1)
        metric_prefix = f"class_{class_id}"
        metrics = {
            f"{metric_prefix}/level_{level}_n_outliers_round": n_outliers,
            f"{metric_prefix}/level_{level}_outlier_fraction_round": fraction,
        }
        self.logger.log_metrics(metrics, step=iteration)

    def _build_replay_sampler(
        self, device: torch.device, *, n_old_classes: int
    ) -> tuple[Callable[[int], Optional[torch.Tensor]] | None, bool]:
        if self.ir is None or not self.ir.available_classes():
            return None, False
        remaining = self.replay_old_limit
        mode = self.stability_replay_mode
        replay_only = mode == "only"
        old_classes = [int(cls) for cls in self.ir.available_classes()]
        if mode == "ratio_schedule":
            ratio = min(
                self.stability_replay_ratio_base * max(n_old_classes, 1),
                self.stability_replay_ratio_max,
            )
        elif mode == "balanced":
            ratio = min(max(n_old_classes, 1), self.stability_replay_balanced_max_ratio)
        else:
            ratio = self.stability_replay_ratio

        ratio = max(float(ratio), 0.0)

        active_ir = self.ir
        if self.stability_replay_source == "frozen_pre_growth":
            snapshot_fn = getattr(self.ir, "snapshot_for_stabilization", None)
            if callable(snapshot_fn):
                active_ir = snapshot_fn()

        def _set_remaining(value: int | None) -> None:
            nonlocal remaining
            remaining = value

        def _sample(batch_size: int) -> Optional[torch.Tensor]:
            sync_fn = getattr(active_ir, "sync_encoder_latent_dim", None)
            if callable(sync_fn):
                try:
                    sync_fn()
                except Exception:
                    pass
            nonlocal remaining
            if mode == "paper":
                return self._sample_paper_replay(
                    batch_size,
                    old_classes=old_classes,
                    device=device,
                    remaining_ref=lambda: remaining,
                    update_remaining=_set_remaining,
                    replay_source=active_ir,
                )
            take = int(math.ceil(batch_size * ratio))
            if take <= 0:
                return None
            if remaining is not None:
                if remaining <= 0:
                    return None
                take = min(take, remaining)
                remaining -= take
            labels = None
            if hasattr(active_ir, "sample_images_with_labels"):
                replay_flat, labels = active_ir.sample_images_with_labels(None, take)
            else:
                replay_flat = active_ir.sample_images(None, take)
            actual_take = int(replay_flat.size(0))
            self._replay_counters["samples"] = (
                int(self._replay_counters.get("samples", 0)) + actual_take
            )
            if labels is not None:
                by_class = self._replay_counters.setdefault("by_class", {})
                for label in labels.detach().cpu().tolist():
                    cls = int(label)
                    by_class[cls] = int(by_class.get(cls, 0)) + 1
            return replay_flat.to(device, non_blocking=True)

        return _sample, replay_only

    def _sample_paper_replay(
        self,
        batch_size: int,
        *,
        old_classes: list[int],
        device: torch.device,
        remaining_ref: Callable[[], int | None],
        update_remaining: Callable[[int | None], None],
        replay_source: Any = None,
    ) -> Optional[torch.Tensor]:
        """Sample replay examples from every old class, matching the paper description."""
        source_ir = self.ir if replay_source is None else replay_source
        if not old_classes:
            return None
        per_class = int(
            math.ceil(batch_size * max(self.stability_replay_per_class_ratio, 0.0))
        )
        if per_class <= 0:
            return None
        requested = per_class * len(old_classes)
        remaining = remaining_ref()
        if remaining is not None:
            if remaining <= 0:
                return None
            requested = min(requested, remaining)
            update_remaining(remaining - requested)
        counts = self._weighted_replay_counts(old_classes, requested)

        chunks: list[torch.Tensor] = []
        labels_all: list[torch.Tensor] = []
        for cls, take in counts.items():
            if take <= 0:
                continue
            labels = None
            if hasattr(source_ir, "sample_images_with_labels"):
                replay_flat, labels = source_ir.sample_images_with_labels(cls, take)
            else:
                replay_flat = source_ir.sample_images(cls, take)
                labels = torch.full(
                    (int(replay_flat.size(0)),), int(cls), dtype=torch.long
                )
            if replay_flat.numel() == 0:
                continue
            chunks.append(replay_flat)
            if labels is not None:
                labels_all.append(labels.detach().cpu())

        if not chunks:
            return None
        replay = torch.cat(chunks, dim=0)
        actual_take = int(replay.size(0))
        self._replay_counters["samples"] = (
            int(self._replay_counters.get("samples", 0)) + actual_take
        )
        if labels_all:
            by_class = self._replay_counters.setdefault("by_class", {})
            for label in torch.cat(labels_all, dim=0).tolist():
                cls = int(label)
                by_class[cls] = int(by_class.get(cls, 0)) + 1
        return replay.to(device, non_blocking=True)

    def _weighted_replay_counts(
        self, old_classes: list[int], requested: int
    ) -> dict[int, int]:
        if requested <= 0 or not old_classes:
            return {cls: 0 for cls in old_classes}
        weights = {}
        for cls in old_classes:
            raw_weight = self.stability_replay_class_weights.get(
                str(cls), self.stability_replay_class_weights.get(cls, 1.0)
            )
            weights[cls] = max(float(raw_weight), 0.0)
        total_weight = sum(weights.values())
        if total_weight <= 0:
            return {cls: 0 for cls in old_classes}

        raw = {cls: requested * weights[cls] / total_weight for cls in old_classes}
        counts = {cls: int(math.floor(raw[cls])) for cls in old_classes}
        assigned = sum(counts.values())
        leftovers = max(int(requested) - assigned, 0)
        order = sorted(old_classes, key=lambda cls: (raw[cls] - counts[cls], -cls), reverse=True)
        for cls in order[:leftovers]:
            counts[cls] += 1
        return counts

    def _build_phase_early_stop_cfg(
        self, level: Optional[int] = None, *, phase: Optional[str] = None
    ) -> Optional[dict]:
        """Return a per-phase early-stop config with optional threshold goal."""
        if not self.early_stop_cfg:
            return None
        source = self._plain_mapping(self.early_stop_cfg)
        cfg = dict(source)
        by_phase = self._plain_mapping(cfg.pop("early_stop_by_phase", {}))
        by_level = self._plain_mapping(cfg.pop("early_stop_by_level", {}))
        by_phase_and_level = self._plain_mapping(
            cfg.pop("early_stop_by_phase_and_level", {})
        )

        phase_key = str(phase or "").lower()
        if phase_key and phase_key in by_phase:
            cfg.update(self._plain_mapping(by_phase[phase_key]))
        if level is not None:
            level_key = str(int(level))
            if level_key in by_level:
                cfg.update(self._plain_mapping(by_level[level_key]))
            phase_level_cfg = self._phase_level_early_stop_cfg(
                by_phase_and_level, phase_key=phase_key, level_key=level_key
            )
            if phase_level_cfg:
                cfg.update(phase_level_cfg)

        use_goal = cfg.pop("use_threshold_goal", False)
        factor = cfg.pop("threshold_goal_factor", 1.0)
        factor_plasticity = cfg.pop("threshold_goal_factor_plasticity", None)
        factor_stability = cfg.pop("threshold_goal_factor_stability", None)
        if phase == "plasticity" and factor_plasticity is not None:
            factor = float(factor_plasticity)
        elif phase == "stability" and factor_stability is not None:
            factor = float(factor_stability)
        if use_goal and self.thresholds:
            idx = len(self.thresholds) - 1 if level is None else max(level, 0)
            idx = min(idx, len(self.thresholds) - 1)
            cfg["goal"] = self.thresholds[idx] * factor
        return cfg

    @classmethod
    def _plain_mapping(cls, value: Any) -> dict:
        """Convert OmegaConf/dict-like config nodes into plain string-key dicts."""
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            return value
        out: dict[str, Any] = {}
        for key, item in value.items():
            out[str(key)] = cls._plain_mapping(item) if isinstance(item, Mapping) else item
        return out

    @staticmethod
    def _phase_level_early_stop_cfg(
        mapping: dict, *, phase_key: str, level_key: str
    ) -> dict:
        """Read either phase->level or level->phase override maps."""
        if not mapping:
            return {}
        phase_first = mapping.get(phase_key, {})
        if isinstance(phase_first, Mapping) and level_key in phase_first:
            return dict(phase_first[level_key])
        level_first = mapping.get(level_key, {})
        if isinstance(level_first, Mapping) and phase_key in level_first:
            return dict(level_first[phase_key])
        return {}

    def _call_stability_phase(self, **kwargs):
        accepted = inspect.signature(self.ae.stability_phase).parameters
        return self.ae.stability_phase(
            **{key: value for key, value in kwargs.items() if key in accepted}
        )

    def _scheduled_stability_phase(self, **kwargs):
        """Run stability either mixed or as current/replay-only sub-phases."""
        schedule = self.stability_schedule
        if schedule == "mixed" or kwargs.get("old_x") is None:
            hist = self._call_stability_phase(**kwargs)
            hist["_new_epochs"] = len(hist.get("epoch_loss", []))
            return hist

        if schedule == "interleave_batches":
            interleave_kwargs = dict(kwargs)
            interleave_kwargs["replay_interleave_batches"] = True
            hist = self._call_stability_phase(**interleave_kwargs)
            hist["_new_epochs"] = len(hist.get("epoch_loss", []))
            hist["_schedule"] = ["interleave_batches"] * len(hist.get("epoch_loss", []))
            return hist

        base_epochs = int(kwargs.get("epochs", 0))
        current_epochs = max(1, int(math.ceil(base_epochs * self.stability_current_epochs_ratio)))
        replay_epochs = max(1, int(math.ceil(base_epochs * self.stability_replay_epochs_ratio)))

        current_kwargs = dict(kwargs)
        current_kwargs.update({"epochs": current_epochs, "old_x": None, "replay_only": False})
        replay_kwargs = dict(kwargs)
        replay_kwargs.update({"epochs": replay_epochs, "replay_only": True})

        if schedule == "interleave_epochs":
            merged: dict[str, list[float] | int | list[str]] = {
                "epoch_loss": [],
                "_new_epochs": 0,
                "_schedule": [],
            }
            remaining = {"current": current_epochs, "replay": replay_epochs}
            phase_kwargs_by_name = {"current": current_kwargs, "replay": replay_kwargs}
            while remaining["current"] > 0 or remaining["replay"] > 0:
                for phase_name in ("current", "replay"):
                    if remaining[phase_name] <= 0:
                        continue
                    phase_kwargs = dict(phase_kwargs_by_name[phase_name])
                    phase_kwargs["epochs"] = 1
                    hist = self._call_stability_phase(**phase_kwargs)
                    losses = list(hist.get("epoch_loss", []))
                    merged["epoch_loss"].extend(losses)
                    merged["_schedule"].extend([phase_name] * len(losses))
                    if phase_name == "current":
                        merged["_new_epochs"] = int(merged["_new_epochs"]) + len(losses)
                    remaining[phase_name] -= 1
            return merged

        phases = (
            ("current", current_kwargs),
            ("replay", replay_kwargs),
        )
        if schedule == "replay_then_current":
            phases = tuple(reversed(phases))

        merged: dict[str, list[float] | int | list[str]] = {
            "epoch_loss": [],
            "_new_epochs": 0,
            "_schedule": [],
        }
        for phase_name, phase_kwargs in phases:
            hist = self._call_stability_phase(**phase_kwargs)
            losses = list(hist.get("epoch_loss", []))
            merged["epoch_loss"].extend(losses)
            merged["_schedule"].extend([phase_name] * len(losses))
            if phase_name == "current":
                merged["_new_epochs"] = int(merged["_new_epochs"]) + len(losses)
        return merged

    def _phase_forward_fn(self, level: int, phase: str):
        """Return the diagnostic reconstruction objective for a neurogenesis phase."""
        phase = str(phase).lower()
        if self.objective_mode == "full_reconstruction":
            return None
        if (
            self.objective_mode == "local_plasticity_full_stability"
            and phase == "stability"
        ):
            return None
        if self.objective_mode in {"paper_level_ae", "paper_local"}:
            return lambda x, _level=level: self.ae.forward_level_ae(
                x, _level, ret_target=True
            )
        return lambda x, _level=level: self.ae.forward_partial(x, _level)

    def _max_outliers_allowed(self, total_seen: int, level: int | None = None) -> int:
        """Return the growth quota for a level, as an absolute count."""
        if level is not None:
            level_key = str(int(level))
            if level_key in self.max_outliers_by_level:
                return int(self.max_outliers_by_level[level_key])
            if level_key in self.max_outlier_fraction_by_level:
                fraction = float(self.max_outlier_fraction_by_level[level_key])
                return int(math.ceil(max(total_seen, 1) * fraction))
        if self.max_outliers < 1:
            return int(math.ceil(max(total_seen, 1) * float(self.max_outliers)))
        return int(self.max_outliers)

    def _level_override(self, mapping: dict, level: int, default: Any) -> Any:
        if not mapping:
            return default
        level_key = str(int(level))
        return mapping.get(level_key, default)

    def _growth_request(
        self,
        *,
        level: int,
        n_outliers: int,
        nodes_existing: int,
        n_plastic_neurons: int,
        shape_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute requested and capped new-node counts for one growth round."""
        shape_info = shape_info or self._shape_pressure(level)
        mode = str(
            self._level_override(self.growth_mode_by_level, level, self.growth_mode)
        ).lower()
        factor_new = float(
            self._level_override(
                self.factor_new_nodes_by_level, level, self.factor_new_nodes
            )
        )
        factor_max = float(
            self._level_override(
                self.factor_max_new_nodes_by_level, level, self.factor_max_new_nodes
            )
        )
        absolute_new = int(
            self._level_override(
                self.absolute_new_nodes_by_level, level, self.absolute_new_nodes
            )
        )
        if mode == "proportional":
            requested_raw = int(math.ceil(factor_new * int(n_outliers)))
        elif mode == "absolute":
            requested_raw = absolute_new
        else:
            raise ValueError(
                f"Unknown neurogenesis growth_mode '{mode}'. "
                "Expected 'proportional' or 'absolute'."
            )
        requested = requested_raw
        if self.shape_pressure_mode in {"scale_growth", "scale_both"}:
            growth_scale = float(shape_info.get("growth_scale", 1.0))
            if requested_raw > 0:
                requested = max(1, int(math.ceil(requested_raw * growth_scale)))
        per_round_cap = int(math.ceil(factor_max * int(nodes_existing)))
        budget = self._growth_budget_state(level, n_plastic_neurons)
        remaining = int(budget["remaining"])
        actual = int(min(requested, per_round_cap, remaining))
        return {
            "growth_mode": mode,
            "requested_new_nodes_before_shape": requested_raw,
            "requested_new_nodes": requested,
            "actual_new_nodes": actual,
            "factor_new_nodes_used": factor_new,
            "factor_max_new_nodes_used": factor_max,
            "absolute_new_nodes_used": absolute_new,
            "remaining_new_nodes_before_growth": remaining,
            "class_remaining_before_growth": budget["class_remaining"],
            "stream_remaining_before_growth": budget["stream_remaining"],
            "per_round_cap": per_round_cap,
            **shape_info,
        }

    def _growth_budget_remaining(self, level: int, n_plastic_neurons: int = 0) -> int:
        """Return the tightest unspent class-local or stream-global budget."""
        return int(self._growth_budget_state(level, n_plastic_neurons)["remaining"])

    def _growth_budget_state(
        self, level: int, n_plastic_neurons: int = 0
    ) -> dict[str, int | None]:
        """Describe independent per-class throttles and stream-wide ceilings.

        ``max_nodes``/``max_nodes_scope`` remain the backwards-compatible
        interface. Supplying either explicit limit switches to the independent
        interface, where an omitted side is unbounded.
        """
        current = int(self.ae.hidden_sizes[level])
        consumed_stream = max(current - int(self.initial_hidden_sizes[level]), 0)
        consumed_class = max(int(n_plastic_neurons), 0)

        if self._uses_explicit_growth_limits:
            class_limit = (
                None
                if self.max_nodes_per_class is None
                else int(self.max_nodes_per_class[level])
            )
            stream_limit = (
                None if self.max_nodes_stream is None else int(self.max_nodes_stream[level])
            )
        elif self.max_nodes_scope == "global":
            class_limit = None
            stream_limit = int(self.max_nodes[level])
        else:
            class_limit = int(self.max_nodes[level])
            stream_limit = None

        class_remaining = (
            None if class_limit is None else max(class_limit - consumed_class, 0)
        )
        stream_remaining = (
            None if stream_limit is None else max(stream_limit - consumed_stream, 0)
        )
        finite_remaining = [
            remaining
            for remaining in (class_remaining, stream_remaining)
            if remaining is not None
        ]
        if not finite_remaining:
            raise ValueError(
                "Growth requires max_nodes, max_nodes_per_class, or max_nodes_stream"
            )
        return {
            "remaining": min(finite_remaining),
            "class_limit": class_limit,
            "class_consumed": consumed_class,
            "class_remaining": class_remaining,
            "stream_limit": stream_limit,
            "stream_consumed": consumed_stream,
            "stream_remaining": stream_remaining,
        }

    @staticmethod
    def _budget_stop_reason(budget: dict[str, int | None]) -> str:
        class_exhausted = budget.get("class_remaining") == 0
        stream_exhausted = budget.get("stream_remaining") == 0
        if class_exhausted and stream_exhausted:
            return "class_and_stream_cap_exhausted"
        if class_exhausted:
            return "class_cap_exhausted"
        if stream_exhausted:
            return "stream_cap_exhausted"
        return "growth_budget_available"

    def _shape_pressure(self, level: int) -> dict[str, Any]:
        """Return soft funnel-shape pressure for a growth decision."""
        target_ratio = float(
            self._level_override(
                self.shape_target_ratio_by_level, level, self.shape_target_ratio
            )
        )
        base = {
            "shape_pressure_mode": self.shape_pressure_mode,
            "shape_target_ratio": target_ratio,
            "shape_size_ratio": 0.0,
            "shape_over_target": 1.0,
            "growth_scale": 1.0,
            "gate_multiplier": 1.0,
        }
        if (
            self.shape_pressure_mode == "none"
            or level <= 0
            or target_ratio <= 0
            or level >= len(self.ae.hidden_sizes)
        ):
            return base
        prev_size = max(float(self.ae.hidden_sizes[level - 1]), 1.0)
        this_size = float(self.ae.hidden_sizes[level])
        size_ratio = this_size / prev_size
        over_target = max(size_ratio / target_ratio, 1.0)
        growth_scale = 1.0
        gate_multiplier = 1.0
        if over_target > 1.0:
            growth_scale = max(
                self.shape_min_growth_scale,
                over_target ** (-max(self.shape_growth_scale_power, 0.0)),
            )
            gate_multiplier = min(
                self.shape_max_gate_multiplier,
                over_target ** max(self.shape_gate_power, 0.0),
            )
        base.update(
            {
                "shape_size_ratio": size_ratio,
                "shape_over_target": over_target,
                "growth_scale": growth_scale,
                "gate_multiplier": gate_multiplier,
            }
        )
        return base

    def _effective_max_outliers_allowed(
        self, *, level: int, total_seen: int, shape_info: dict[str, Any]
    ) -> int:
        base_allowed = self._max_outliers_allowed(total_seen, level=level)
        if self.shape_pressure_mode not in {"scale_gate", "scale_both"}:
            return base_allowed
        multiplier = max(float(shape_info.get("gate_multiplier", 1.0)), 1.0)
        return int(math.ceil(base_allowed * multiplier))

    def _effective_outlier_threshold(
        self, *, errors: Tensor, level: int, iteration: int
    ) -> dict[str, Any]:
        base_threshold = float(self.thresholds[level])
        cfg = self.adaptive_outlier_threshold
        levels = cfg.get("levels", set())
        enabled = bool(cfg.get("enabled", False)) and (
            not levels or int(level) in levels
        )
        min_iteration = int(
            self._level_override(
                cfg.get("min_iteration_by_level", {}),
                level,
                cfg.get("min_iteration", 1),
            )
        )
        percentile = float(
            self._level_override(
                cfg.get("percentile_by_level", {}),
                level,
                cfg.get("percentile", 0.55),
            )
        )
        percentile = min(max(percentile, 0.0), 1.0)
        active = bool(enabled and int(iteration) >= min_iteration and errors.numel() > 0)
        adaptive_threshold = base_threshold
        if active:
            adaptive_threshold = float(torch.quantile(errors, percentile).item())
        mode = str(cfg.get("mode", "max_base_quantile") or "max_base_quantile").lower()
        if mode == "quantile":
            threshold = adaptive_threshold if active else base_threshold
        elif mode == "max_base_quantile":
            threshold = max(base_threshold, adaptive_threshold) if active else base_threshold
        else:
            raise ValueError(
                "Unknown adaptive_outlier_threshold.mode "
                f"{mode!r}. Expected max_base_quantile or quantile."
            )
        return {
            "enabled": enabled,
            "active": active,
            "threshold": threshold,
            "base_threshold": base_threshold,
            "adaptive_threshold": adaptive_threshold,
            "percentile": percentile,
            "min_iteration": min_iteration,
            "mode": mode,
        }

    def _quality_growth_gate(
        self, *, class_id: Any, level: int, iteration: int
    ) -> dict[str, Any]:
        cfg = self.quality_growth_gate
        levels = cfg.get("levels", set())
        enabled = bool(cfg.get("enabled", False)) and (
            not levels or int(level) in levels
        )
        stats = self._latest_outlier_stats.get(
            (str(class_id), int(level), int(iteration)), {}
        )
        mean_error = float(stats.get("pixel_mean", float("nan")))
        threshold_factor = float(
            self._level_override(
                cfg.get("threshold_factor_by_level", {}),
                level,
                cfg.get("threshold_factor", 1.0),
            )
        )
        min_mean_by_level = cfg.get("min_mean_error_by_level", {})
        configured_min = self._level_override(
            min_mean_by_level, level, cfg.get("min_mean_error", None)
        )
        if configured_min is None:
            required_mean = float(self.thresholds[level]) * threshold_factor
        else:
            required_mean = float(configured_min)
        quality_passes = True
        if enabled:
            quality_passes = bool(math.isfinite(mean_error) and mean_error > required_mean)
        return {
            "enabled": enabled,
            "mean_error": mean_error,
            "required_mean_error": required_mean,
            "threshold_factor": threshold_factor,
            "quality_passes": quality_passes,
        }

    def _log_adaptive_outlier_threshold(
        self,
        *,
        class_id: Any,
        level: int,
        iteration: int,
        total_seen: int,
        threshold_info: dict[str, Any],
    ) -> None:
        if not self.logger:
            return
        prefix = (
            f"diagnostics/adaptive_threshold/class_{class_id}/"
            f"level_{level}/iteration_{iteration}"
        )
        self.logger.log_metrics(
            {
                f"{prefix}/enabled": 1.0 if threshold_info["enabled"] else 0.0,
                f"{prefix}/active": 1.0 if threshold_info["active"] else 0.0,
                f"{prefix}/threshold": float(threshold_info["threshold"]),
                f"{prefix}/base_threshold": float(threshold_info["base_threshold"]),
                f"{prefix}/adaptive_threshold": float(
                    threshold_info["adaptive_threshold"]
                ),
                f"{prefix}/percentile": float(threshold_info["percentile"]),
                f"{prefix}/min_iteration": float(threshold_info["min_iteration"]),
                f"{prefix}/total_seen": float(total_seen),
                f"{prefix}/mode_is_quantile": 1.0
                if threshold_info["mode"] == "quantile"
                else 0.0,
            },
            step=self._class_count,
        )

    def _log_growth_request(
        self,
        *,
        class_id: Any,
        level: int,
        round_idx: int,
        n_outliers: int,
        total_seen: int,
        request: dict[str, Any],
    ) -> None:
        if not self.logger:
            return
        prefix = f"diagnostics/growth_request/class_{class_id}/level_{level}/round_{round_idx}"
        metrics = {
            f"{prefix}/requested_new_nodes_before_shape": float(
                request["requested_new_nodes_before_shape"]
            ),
            f"{prefix}/requested_new_nodes": float(request["requested_new_nodes"]),
            f"{prefix}/actual_new_nodes": float(request["actual_new_nodes"]),
            f"{prefix}/factor_new_nodes_used": float(request["factor_new_nodes_used"]),
            f"{prefix}/factor_max_new_nodes_used": float(request["factor_max_new_nodes_used"]),
            f"{prefix}/absolute_new_nodes_used": float(request["absolute_new_nodes_used"]),
            f"{prefix}/remaining_new_nodes_before_growth": float(
                request["remaining_new_nodes_before_growth"]
            ),
            f"{prefix}/per_round_cap": float(request["per_round_cap"]),
            f"{prefix}/n_outliers": float(n_outliers),
            f"{prefix}/outlier_fraction": float(n_outliers / max(total_seen, 1)),
            f"{prefix}/shape_target_ratio": float(request["shape_target_ratio"]),
            f"{prefix}/shape_size_ratio": float(request["shape_size_ratio"]),
            f"{prefix}/shape_over_target": float(request["shape_over_target"]),
            f"{prefix}/growth_scale": float(request["growth_scale"]),
            f"{prefix}/gate_multiplier": float(request["gate_multiplier"]),
            f"{prefix}/mode_is_absolute": 1.0
            if request["growth_mode"] == "absolute"
            else 0.0,
        }
        if request.get("class_remaining_before_growth") is not None:
            metrics[f"{prefix}/class_remaining_before_growth"] = float(
                request["class_remaining_before_growth"]
            )
        if request.get("stream_remaining_before_growth") is not None:
            metrics[f"{prefix}/stream_remaining_before_growth"] = float(
                request["stream_remaining_before_growth"]
            )
        self.logger.log_metrics(metrics, step=self._class_count)

    def _log_growth_gate(
        self,
        *,
        class_id: Any,
        level: int,
        round_idx: int,
        n_outliers: int,
        total_seen: int,
        base_allowed: int,
        effective_allowed: int,
        shape_info: dict[str, Any],
        quality_info: dict[str, Any] | None = None,
    ) -> None:
        if not self.logger:
            return
        quality_info = quality_info or {
            "enabled": False,
            "mean_error": float("nan"),
            "required_mean_error": float("nan"),
            "threshold_factor": 1.0,
            "quality_passes": True,
        }
        prefix = f"diagnostics/growth_gate/class_{class_id}/level_{level}/round_{round_idx}"
        self.logger.log_metrics(
            {
                f"{prefix}/n_outliers": float(n_outliers),
                f"{prefix}/outlier_fraction": float(n_outliers / max(total_seen, 1)),
                f"{prefix}/base_allowed_outliers": float(base_allowed),
                f"{prefix}/effective_allowed_outliers": float(effective_allowed),
                f"{prefix}/shape_target_ratio": float(shape_info["shape_target_ratio"]),
                f"{prefix}/shape_size_ratio": float(shape_info["shape_size_ratio"]),
                f"{prefix}/shape_over_target": float(shape_info["shape_over_target"]),
                f"{prefix}/growth_scale": float(shape_info["growth_scale"]),
                f"{prefix}/gate_multiplier": float(shape_info["gate_multiplier"]),
                f"{prefix}/quality_gate_enabled": 1.0
                if bool(quality_info["enabled"])
                else 0.0,
                f"{prefix}/quality_mean_error": float(quality_info["mean_error"]),
                f"{prefix}/quality_required_mean_error": float(
                    quality_info["required_mean_error"]
                ),
                f"{prefix}/quality_threshold_factor": float(
                    quality_info["threshold_factor"]
                ),
                f"{prefix}/quality_passes": 1.0
                if bool(quality_info["quality_passes"])
                else 0.0,
            },
            step=self._class_count,
        )

    def _model_device(self) -> torch.device:
        params = getattr(self.ae, "parameters", None)
        if params is None:
            return torch.device("cpu")
        first = next(params(), None)
        if first is None:
            return torch.device("cpu")
        return first.device

    def _snapshot_replay_counters(self) -> dict[str, Any]:
        return {
            "samples": int(self._replay_counters.get("samples", 0)),
            "by_class": dict(self._replay_counters.get("by_class", {})),
        }

    def _log_replay_delta(
        self,
        *,
        before: dict[str, Any],
        class_id: Any,
        level: int,
        round_idx: int,
        phase: str,
        new_samples: int,
    ) -> None:
        if not self.logger:
            return
        after = self._snapshot_replay_counters()
        replay_samples = int(after["samples"] - before.get("samples", 0))
        metrics = {
            f"diagnostics/replay/class_{class_id}/level_{level}/round_{round_idx}/{phase}_new_samples": float(new_samples),
            f"diagnostics/replay/class_{class_id}/level_{level}/round_{round_idx}/{phase}_replay_samples": float(replay_samples),
        }
        before_by_class = before.get("by_class", {})
        for cls, count in after.get("by_class", {}).items():
            delta = int(count) - int(before_by_class.get(cls, 0))
            if delta:
                metrics[
                    f"diagnostics/replay/class_{class_id}/level_{level}/round_{round_idx}/{phase}_replay_class_{cls}_samples"
                ] = float(delta)
        self.logger.log_metrics(metrics, step=self._class_count)

    def _snapshot_level_params(self, level: int) -> dict[str, list[Tensor]]:
        enc = self.ae._encoder_layer(level)
        dec = self.ae._decoder_layer(level)
        groups = {
            "new_encoder": list(enc.parameters_plastic()),
            "old_encoder": list(enc.parameters_mature()),
            "new_decoder": list(dec.parameters_plastic()),
            "old_decoder": list(dec.parameters_mature()),
        }
        return {
            name: [param.detach().clone() for param in params]
            for name, params in groups.items()
        }

    def _log_param_delta(
        self,
        *,
        before: dict[str, list[Tensor]],
        class_id: Any,
        level: int,
        round_idx: int,
        phase: str,
    ) -> None:
        if not self.logger:
            return
        after = self._snapshot_level_params(level)
        metrics: dict[str, float] = {}
        for group, before_params in before.items():
            after_params = after.get(group, [])
            total_sq = 0.0
            for old, new in zip(before_params, after_params):
                if old.shape != new.shape:
                    continue
                diff = (new.detach().cpu() - old.detach().cpu()).float()
                total_sq += float(torch.sum(diff * diff).item())
            metrics[
                f"diagnostics/param_delta/class_{class_id}/level_{level}/round_{round_idx}/{phase}_{group}_l2"
            ] = math.sqrt(total_sq)
        if metrics:
            self.logger.log_metrics(metrics, step=self._class_count)

    def _snapshot_global_params(self) -> dict[str, list[Tensor]]:
        groups: dict[str, list[Tensor]] = {
            "encoder_mature": [],
            "encoder_plastic": [],
            "decoder_mature": [],
            "decoder_plastic": [],
        }
        for module in self.ae.encoder:
            if hasattr(module, "parameters_mature"):
                groups["encoder_mature"].extend(list(module.parameters_mature()))
            if hasattr(module, "parameters_plastic"):
                groups["encoder_plastic"].extend(list(module.parameters_plastic()))
        for module in self.ae.decoder:
            if hasattr(module, "parameters_mature"):
                groups["decoder_mature"].extend(list(module.parameters_mature()))
            if hasattr(module, "parameters_plastic"):
                groups["decoder_plastic"].extend(list(module.parameters_plastic()))
        return {
            name: [param.detach().clone() for param in params]
            for name, params in groups.items()
        }

    def _snapshot_named_parameters(self) -> dict[str, Tensor]:
        if not hasattr(self.ae, "named_parameters"):
            return {}
        return {
            name: parameter.detach().cpu().clone()
            for name, parameter in self.ae.named_parameters()
        }

    def _parameter_delta_summary(self, before: dict[str, Tensor]) -> dict[str, float]:
        """Measure trained overlap separately from newly introduced parameters."""
        overlap_sq = 0.0
        new_sq = 0.0
        if not hasattr(self.ae, "named_parameters"):
            return {
                "overlap_parameter_delta_l2": 0.0,
                "new_parameter_l2": 0.0,
                "parameter_state_delta_l2": 0.0,
            }
        for name, parameter in self.ae.named_parameters():
            after = parameter.detach().cpu().float()
            old = before.get(name)
            if old is None:
                new_sq += float(torch.sum(after * after).item())
                continue
            old = old.float()
            if old.ndim != after.ndim:
                new_sq += float(torch.sum(after * after).item())
                continue
            common_shape = tuple(min(a, b) for a, b in zip(old.shape, after.shape))
            common = tuple(slice(0, size) for size in common_shape)
            if common_shape:
                diff = after[common] - old[common]
                overlap_sq += float(torch.sum(diff * diff).item())
                if after.shape != old.shape:
                    new_mask = torch.ones(after.shape, dtype=torch.bool)
                    new_mask[common] = False
                    if bool(new_mask.any()):
                        new_values = after[new_mask]
                        new_sq += float(torch.sum(new_values * new_values).item())
            else:
                diff = after - old
                overlap_sq += float(torch.sum(diff * diff).item())
        return {
            "overlap_parameter_delta_l2": math.sqrt(overlap_sq),
            "new_parameter_l2": math.sqrt(new_sq),
            "parameter_state_delta_l2": math.sqrt(overlap_sq + new_sq),
        }

    def _log_global_param_delta(
        self,
        *,
        before: dict[str, list[Tensor]] | None,
        class_id: Any,
        trigger: str,
        level: int | None,
        round_idx: int | None,
    ) -> None:
        if not self.logger or before is None:
            return
        after = self._snapshot_global_params()
        metrics: dict[str, float] = {}
        for group, before_params in before.items():
            after_params = after.get(group, [])
            total_sq = 0.0
            for old, new in zip(before_params, after_params):
                if old.shape != new.shape:
                    continue
                diff = (new.detach().cpu() - old.detach().cpu()).float()
                total_sq += float(torch.sum(diff * diff).item())
            key = (
                f"diagnostics/param_delta/class_{class_id}/coupling/{trigger}"
                f"/level_{level if level is not None else 'none'}"
                f"/round_{round_idx if round_idx is not None else 'none'}"
                f"/{group}_l2"
            )
            metrics[key] = math.sqrt(total_sq)
        if metrics:
            self.logger.log_metrics(metrics, step=self._class_count)

    def _global_coupling_enabled(self, trigger: str) -> bool:
        cfg = self.global_coupling_cfg
        return bool(
            cfg.get("enabled", False)
            and cfg.get("trigger") == trigger
            and int(cfg.get("epochs", 0)) > 0
            and float(cfg.get("lr_ratio", 0.0)) > 0
        )

    def _make_global_coupling_optimizer(self, lr: float) -> torch.optim.Optimizer:
        scope = str(self.global_coupling_cfg.get("scope", "all"))
        for param in self.ae.parameters():
            param.requires_grad_(False)

        params: list[Tensor] = []
        for module in self.ae.encoder:
            if scope == "decoder_only":
                continue
            if scope == "freeze_old_encoder":
                if hasattr(module, "parameters_plastic"):
                    params.extend(list(module.parameters_plastic()))
            else:
                params.extend(list(module.parameters()))
        for module in self.ae.decoder:
            params.extend(list(module.parameters()))

        trainable = [param for param in params if param is not None]
        for param in trainable:
            param.requires_grad_(True)
        if not trainable:
            raise RuntimeError(
                f"No trainable parameters for global coupling scope '{scope}'."
            )
        return torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)

    def _build_coupling_epoch_logger(
        self,
        *,
        class_id: Any,
        trigger: str,
        level: int | None,
        round_idx: int | None,
    ):
        if not self.logger:
            return None
        log_dict_fn = getattr(self.logger, "log_dict", None)
        log_metrics_fn = getattr(self.logger, "log_metrics", None)

        def _callback(epoch_idx: int, summary: dict):
            phase = f"coupling_{trigger}"
            payload = {
                "class_id": class_id,
                "trigger": trigger,
                "level": level,
                "round": round_idx,
                "epoch": epoch_idx + 1,
                **summary,
            }
            if callable(log_dict_fn):
                artifact = (
                    f"coupling/class_{class_id}/{trigger}/"
                    f"level_{level if level is not None else 'none'}/"
                    f"round_{round_idx if round_idx is not None else 'none'}/"
                    f"epoch_{epoch_idx + 1}.json"
                )
                log_dict_fn(payload, artifact)
            if callable(log_metrics_fn) and "loss" in summary:
                metric_base = (
                    f"coupling/class_{class_id}/{trigger}/"
                    f"level_{level if level is not None else 'none'}/"
                    f"round_{round_idx if round_idx is not None else 'none'}"
                )
                log_metrics_fn({f"{metric_base}_loss": float(summary["loss"])}, step=epoch_idx + 1)
                if "eval_loss" in summary:
                    log_metrics_fn(
                        {f"{metric_base}_eval_loss": float(summary["eval_loss"])},
                        step=epoch_idx + 1,
                    )
                key = (class_id, -1 if level is None else level, round_idx or 0, phase)
                self._phase_loss_history.setdefault(key, []).append(float(summary["loss"]))

        return _callback

    def _run_global_coupling(
        self,
        *,
        class_id: Any,
        loader: DataLoader,
        replay_sampler: Callable[[int], Optional[torch.Tensor]] | None,
        replay_only: bool,
        trigger: str,
        level: int | None = None,
        round_idx: int | None = None,
    ) -> None:
        if not self._global_coupling_enabled(trigger):
            return
        cfg = self.global_coupling_cfg
        lr = self.base_lr * float(cfg.get("lr_ratio", 0.01))
        epochs = int(cfg.get("epochs", 0))
        opt = self._make_global_coupling_optimizer(lr)
        early_stop_cfg = cfg.get("early_stop")
        early_stopper = None
        if early_stop_cfg:
            from models.ng_autoencoder import EarlyStopper

            early_stopper = EarlyStopper(**early_stop_cfg)
        before_params = self._snapshot_global_params() if self.logger else None
        before_replay = self._snapshot_replay_counters()
        try:
            hist = self.ae._run_epoch_loop(
                loader,
                opt,
                epochs,
                replay=replay_sampler,
                replay_only=replay_only,
                eval_batch=self._recon_eval_batch,
                early_stop_on_eval=self._recon_eval_batch is not None,
                early_stopper=early_stopper,
                forward_fn=None,
                epoch_logger=self._build_coupling_epoch_logger(
                    class_id=class_id,
                    trigger=trigger,
                    level=level,
                    round_idx=round_idx,
                ),
                loop_label=f"coupling_{trigger}",
                replay_loss_weight=self.stability_replay_loss_weight,
            )
        finally:
            for param in self.ae.parameters():
                param.requires_grad_(True)
        self._log_global_param_delta(
            before=before_params,
            class_id=class_id,
            trigger=trigger,
            level=level,
            round_idx=round_idx,
        )
        epochs_run = len(hist.get("epoch_loss", []))
        self._log_replay_delta(
            before=before_replay,
            class_id=class_id,
            level=-1 if level is None else level,
            round_idx=round_idx or 0,
            phase=f"coupling_{trigger}",
            new_samples=self._phase_new_sample_count(loader, epochs_run),
        )
        if self.logger:
            prefix = (
                f"diagnostics/coupling/class_{class_id}/{trigger}/"
                f"level_{level if level is not None else 'none'}/"
                f"round_{round_idx if round_idx is not None else 'none'}"
            )
            final_loss = hist.get("epoch_loss", [None])[-1]
            metrics = {
                f"{prefix}/epochs": float(epochs_run),
                f"{prefix}/lr": float(lr),
                f"{prefix}/scope_{self.global_coupling_cfg.get('scope')}": 1.0,
            }
            if final_loss is not None:
                metrics[f"{prefix}/final_loss"] = float(final_loss)
            self.logger.log_metrics(metrics, step=self._class_count)

    @staticmethod
    def _phase_new_sample_count(loader: DataLoader, epochs_run: int) -> int:
        sampler = getattr(loader, "sampler", None)
        try:
            n_samples = len(sampler) if sampler is not None else len(loader.dataset)
        except Exception:
            try:
                n_samples = len(loader) * int(getattr(loader, "batch_size", 1) or 1)
            except Exception:
                n_samples = 0
        return int(n_samples) * int(max(epochs_run, 0))

    def _get_recon_errors(self, loader: DataLoader, level: int) -> Tensor:
        """
        Compute reconstruction errors at specified encoder level for all samples in loader.
        Returns a CPU tensor to avoid building gigantic autograd graphs on the GPU.
        """
        device = self._model_device()
        errors: list[Tensor] = []
        with torch.no_grad():
            for batch in loader:
                x = batch[0].to(device, non_blocking=True)
                x_hat = self.ae.forward_partial(x, level)
                err = self.ae.reconstruction_error(x_hat, x).detach().cpu()
                errors.append(err)
        return torch.cat(errors) if errors else torch.empty(0)

    def _should_log_outlier_criterion_diagnostics(self, level: int) -> bool:
        cfg = self.outlier_criterion_diagnostics
        return self._outlier_criterion_diagnostics_enabled(level) and bool(self.logger)

    def _outlier_criterion_diagnostics_enabled(self, level: int) -> bool:
        cfg = self.outlier_criterion_diagnostics
        if not cfg.get("enabled", False):
            return False
        levels = cfg.get("levels", set())
        return not levels or int(level) in levels

    def _log_outlier_criterion_diagnostics(
        self,
        *,
        loader: DataLoader,
        level: int,
        class_id: Any,
        iteration: int,
        pixel_errors: Tensor,
        pixel_mask: Tensor,
    ) -> dict[str, float]:
        if not self._outlier_criterion_diagnostics_enabled(level):
            return {}
        local_errors: list[Tensor] = []
        device = self._model_device()
        with torch.no_grad():
            for batch in loader:
                x = batch[0].to(device, non_blocking=True)
                local_recon, local_target = self.ae.forward_level_ae(
                    x, level, ret_target=True
                )
                err = self.ae.reconstruction_error(local_recon, local_target)
                local_errors.append(err.detach().cpu())
        if not local_errors:
            return {}
        local = torch.cat(local_errors)
        pixel = pixel_errors.detach().cpu()
        pixel_mask = pixel_mask.detach().cpu().bool()
        if local.numel() != pixel.numel():
            return {}

        n_pixel = int(pixel_mask.sum().item())
        local_topk_mask = torch.zeros_like(pixel_mask)
        if n_pixel > 0:
            _, local_idx = torch.topk(local, k=min(n_pixel, local.numel()))
            local_topk_mask[local_idx] = True

        overlap = int((pixel_mask & local_topk_mask).sum().item())
        union = int((pixel_mask | local_topk_mask).sum().item())
        prefix = (
            f"diagnostics/outlier_criterion/class_{class_id}/"
            f"level_{level}/iteration_{iteration}"
        )
        diagnostics = {
            "pixel_mean": float(pixel.mean().item()),
            "pixel_std": float(pixel.std(unbiased=False).item()),
            "pixel_threshold": float(self.thresholds[level]),
            "pixel_outlier_fraction": float(pixel_mask.float().mean().item()),
            "local_mean": float(local.mean().item()),
            "local_std": float(local.std(unbiased=False).item()),
            "local_topk_fraction": float(local_topk_mask.float().mean().item()),
            "overlap_fraction_of_pixel": float(overlap / max(n_pixel, 1)),
            "jaccard": float(overlap / max(union, 1)),
        }
        for percentile in self.outlier_criterion_diagnostics.get("percentiles", []):
            q = min(max(float(percentile), 0.0), 1.0)
            suffix = f"p{int(q * 1000):03d}"
            diagnostics[f"local_{suffix}"] = float(torch.quantile(local, q).item())
            diagnostics[f"pixel_{suffix}"] = float(torch.quantile(pixel, q).item())
        if local.numel() > 1 and float(local.std(unbiased=False).item()) > 0.0 and float(
            pixel.std(unbiased=False).item()
        ) > 0.0:
            corr = torch.corrcoef(torch.stack([pixel, local]))[0, 1]
            diagnostics["pixel_local_corr"] = float(corr.item())

        metrics = {
            f"{prefix}/pixel_mean": float(pixel.mean().item()),
            f"{prefix}/pixel_std": float(pixel.std(unbiased=False).item()),
            f"{prefix}/pixel_threshold": float(self.thresholds[level]),
            f"{prefix}/pixel_outlier_fraction": float(pixel_mask.float().mean().item()),
            f"{prefix}/local_mean": float(local.mean().item()),
            f"{prefix}/local_std": float(local.std(unbiased=False).item()),
            f"{prefix}/local_topk_fraction": float(local_topk_mask.float().mean().item()),
            f"{prefix}/overlap_fraction_of_pixel": float(overlap / max(n_pixel, 1)),
            f"{prefix}/jaccard": float(overlap / max(union, 1)),
        }
        for key, value in diagnostics.items():
            metrics[f"{prefix}/{key}"] = value
        if self._should_log_outlier_criterion_diagnostics(level):
            self.logger.log_metrics(metrics, step=self._class_count)
        return diagnostics

    def _get_outliers(
        self,
        loader: DataLoader,
        level: int,
        class_id: Any | None = None,
        iteration: int = 0,
        *,
        shuffle_outliers: bool = False,
    ):
        device = self._model_device()

        # Evaluate a stable, explicit index domain. Iterating a shuffled loader
        # and then applying its boolean mask to a sampler's static index list can
        # select different samples from the ones whose errors were measured.
        # A deterministic view also keeps the pixel-space and local-SHL-AE
        # diagnostics sample-aligned when they require separate forward passes.
        sampler = getattr(loader, "sampler", None)
        sampler_indices = getattr(sampler, "idxs", None)
        if sampler_indices is None:
            sampler_indices = getattr(sampler, "indices", None)
        if sampler_indices is None:
            candidate_indices = list(range(len(loader.dataset)))
        else:
            candidate_indices = [int(index) for index in sampler_indices]
        evaluation_subset = Subset(loader.dataset, candidate_indices)
        evaluation_loader = DataLoader(
            evaluation_subset,
            batch_size=loader.batch_size,
            shuffle=False,
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
        )

        # 1) Collect all per-sample errors into a single flat Tensor without building autograd graphs
        errors = []
        activations = []
        collect_diagnostics = self._outlier_criterion_diagnostics_enabled(level)
        was_training = bool(getattr(self.ae, "training", False))
        eval_fn = getattr(self.ae, "eval", None)
        if callable(eval_fn):
            eval_fn()
        try:
            with torch.no_grad():
                for batch in evaluation_loader:
                    x, _ = batch
                    x = x.to(device, non_blocking=True)
                    latent = None
                    if collect_diagnostics:
                        try:
                            recon, latent = self.ae.forward_partial(x, level, ret_lat=True)
                        except TypeError:
                            recon = self.ae.forward_partial(x, level)
                    else:
                        recon = self.ae.forward_partial(x, level)
                    err = self.ae.reconstruction_error(recon, x)  # shape: [batch_size]
                    errors.append(err.detach().cpu())
                    if latent is not None:
                        activations.append(latent.detach().float().cpu().reshape(-1))
        finally:
            train_fn = getattr(self.ae, "train", None)
            if callable(train_fn):
                train_fn(was_training)
        errors = torch.cat(errors)  # [N]
        stats_key = (str("unknown" if class_id is None else class_id), int(level), int(iteration))
        stats = {
            "pixel_mean": float(errors.mean().item()) if errors.numel() else float("nan"),
            "pixel_std": float(errors.std(unbiased=False).item()) if errors.numel() else float("nan"),
            "pixel_max": float(errors.max().item()) if errors.numel() else float("nan"),
        }
        # print(f"[DEBUG] Errors[:10] = {errors[:10].tolist()}  mean={errors.mean().item():.4f}")

        # 2) Compare to the configured threshold, optionally calibrated from
        # the post-training error distribution for diagnostic ablations.
        threshold_info = self._effective_outlier_threshold(
            errors=errors, level=level, iteration=iteration
        )
        thr = float(threshold_info["threshold"])
        mask = errors > thr
        stats.update(
            {
                "effective_threshold": thr,
                "base_threshold": float(threshold_info["base_threshold"]),
                "threshold_over_mean": thr / max(float(stats["pixel_mean"]), 1.0e-12),
            }
        )
        for percentile in (0.5, 0.9, 0.95, 0.985, 0.995):
            if errors.numel():
                stats[f"pixel_p{int(percentile * 1000):03d}"] = float(
                    torch.quantile(errors, percentile).item()
                )
        if activations:
            activation = torch.cat(activations)
            stats.update(
                {
                    "activation_mean": float(activation.mean().item()),
                    "activation_std": float(activation.std(unbiased=False).item()),
                    "activation_min": float(activation.min().item()),
                    "activation_max": float(activation.max().item()),
                    "activation_near_zero_fraction": float(
                        (activation.abs() <= 1.0e-6).float().mean().item()
                    ),
                    "activation_nonpositive_fraction": float(
                        (activation <= 0.0).float().mean().item()
                    ),
                    "activation_near_one_fraction": float(
                        (activation >= 0.99).float().mean().item()
                    ),
                }
            )
        self._latest_outlier_stats[stats_key] = stats
        self._log_adaptive_outlier_threshold(
            class_id="unknown" if class_id is None else class_id,
            level=level,
            iteration=iteration,
            total_seen=int(errors.numel()),
            threshold_info=threshold_info,
        )
        criterion_diagnostics = self._log_outlier_criterion_diagnostics(
            loader=evaluation_loader,
            level=level,
            class_id="unknown" if class_id is None else class_id,
            iteration=iteration,
            pixel_errors=errors,
            pixel_mask=mask,
        )
        stats.update(criterion_diagnostics)
        # print(f"[DEBUG] threshold = {thr:.4f}, errors>thr mask[:10] = {mask[:10].tolist()}")
        n_outliers = int(mask.sum().item())
        # print(f"[DEBUG] n_outliers = {n_outliers} / {len(errors)}")

        # 3) Map the aligned mask back into the input loader's dataset domain.
        outlier_indices = [
            candidate_indices[i]
            for i, is_outlier in enumerate(mask)
            if is_outlier
        ]
        subset = Subset(loader.dataset, outlier_indices)
        outlier_loader = DataLoader(
            subset,
            batch_size=loader.batch_size,
            shuffle=bool(shuffle_outliers) and len(outlier_indices) > 0,
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
        )
        total = int(errors.numel())
        return n_outliers, outlier_loader, total

    def _limit_loader(self, loader: DataLoader, n_samples: int) -> DataLoader:
        """
        Returns a DataLoader that yields only the first n_samples from the original loader.
        """
        total = min(n_samples, len(loader.dataset))
        limited_idxs = list(range(total))
        limited_subset = Subset(loader.dataset, limited_idxs)
        return DataLoader(
            limited_subset,
            batch_size=loader.batch_size,
            shuffle=False,
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
        )

    def log_global_sizes(self):
        if self.logger:
            global_metrics = {
                f"global_level_{i}_size": sz for i, sz in enumerate(self.ae.hidden_sizes)
            }
            self.logger.log_metrics(global_metrics, step=self._class_count)

    def _build_epoch_logger(self, class_id: Any, level: int, round_idx: int):
        if not self.logger:
            return None

        metric_prefix = f"class_{class_id}"
        artifact_prefix = f"plasticity/class_{class_id}/level_{level}/round_{round_idx}"
        log_dict_fn = getattr(self.logger, "log_dict", None)
        log_metrics_fn = getattr(self.logger, "log_metrics", None)

        def _callback(epoch_idx: int, summary: dict):
            phase = summary.get("phase", "train")
            if callable(log_dict_fn):
                payload = {
                    "class_id": class_id,
                    "level": level,
                    "round": round_idx,
                    "phase": phase,
                    "epoch": epoch_idx + 1,
                    **summary,
                }
                log_dict_fn(payload, f"{artifact_prefix}/epoch_{epoch_idx + 1}.json")
            if "loss" in summary:
                key = (class_id, level, round_idx, str(phase))
                self._phase_loss_history.setdefault(key, []).append(float(summary["loss"]))
            if callable(log_metrics_fn) and "loss" in summary:
                loss = float(summary["loss"])
                metrics = {
                    f"{phase}/class_{class_id}/level_{level}/round_{round_idx}_loss": loss
                }
                log_metrics_fn(metrics, step=epoch_idx + 1)
            if callable(log_metrics_fn) and "eval_loss" in summary:
                eval_loss = float(summary["eval_loss"])
                metrics = {
                    f"{phase}/class_{class_id}/level_{level}/round_{round_idx}_eval_loss": eval_loss
                }
                log_metrics_fn(metrics, step=epoch_idx + 1)

        return _callback

    def _log_phase_loss_plot(self, class_id: Any, level: int, round_idx: int) -> None:
        if not self.logger:
            return
        try:
            import matplotlib.pyplot as plt
        except Exception:
            return
        plast_key = (class_id, level, round_idx, "plasticity")
        stab_key = (class_id, level, round_idx, "stability")
        plast = self._phase_loss_history.get(plast_key, [])
        stab = self._phase_loss_history.get(stab_key, [])
        if not plast and not stab:
            return
        fig, ax = plt.subplots(figsize=(6, 4))
        if plast:
            ax.plot(range(1, len(plast) + 1), plast, label="plasticity")
        if stab:
            ax.plot(range(1, len(stab) + 1), stab, label="stability")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Class {class_id} Level {level} Round {round_idx}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        artifact = f"figures/phase_losses/class_{class_id}/level_{level}/round_{round_idx}.png"
        try:
            self.logger.log_figure(fig, artifact)
        finally:
            plt.close(fig)

    def set_recon_eval_batch(self, batch: torch.Tensor | None) -> None:
        self._recon_eval_batch = batch

    def learn_class(self, class_id: Any, loader: DataLoader) -> None:
        num_layers = len(self.ae.hidden_sizes)
        sizes_before = list(self.ae.hidden_sizes)
        parameters_before = self._snapshot_named_parameters()
        update_steps_before = int(getattr(self.ae, "update_steps", 0))
        self.history[class_id] = {"layer_errors": [[] for _ in range(num_layers)]}
        outlier_history: dict[int, list[dict]] = {lvl: [] for lvl in range(num_layers)}
        level_reports: list[dict[str, Any]] = []

        # ---- log "class learned" ----
        self._class_count += 1
        if self.logger:
            self.logger.log_metrics({"classes_learned": self._class_count}, step=self._class_count)

        device = self._model_device()
        n_old_classes = len(self.ir.available_classes()) if self.ir is not None else 0
        replay_sampler, replay_only = self._build_replay_sampler(
            device, n_old_classes=n_old_classes
        )

        pbar_levels = tqdm(range(num_layers), desc=f"[Class {class_id}] Layers", unit="lvl")
        for level in pbar_levels:
            added = 0
            level_update_steps_before = int(getattr(self.ae, "update_steps", 0))
            level_plasticity_updates = 0
            level_stability_updates = 0
            level_rounds: list[dict[str, Any]] = []
            self.ae._plastic_to_mature()
            n_plastic_neurons = 0
            requested_nodes_total = 0
            accepted_nodes_total = 0
            stop_reason: str | None = None
            iteration_idx = 0
            n_outliers, outliers_loader, total_seen = self._get_outliers(
                loader, level, class_id=class_id, iteration=iteration_idx, shuffle_outliers=True
            )
            fraction = n_outliers / max(total_seen, 1)
            self._log_outlier_metrics(
                class_id=class_id,
                level=level,
                iteration=iteration_idx,
                n_outliers=n_outliers,
                total_seen=total_seen,
            )
            outlier_history[level].append(
                {
                    "iteration": iteration_idx,
                    "n_outliers": n_outliers,
                    "total_seen": total_seen,
                    "fraction": fraction,
                    "mean_mse": float(
                        self._latest_outlier_stats.get(
                            (str(class_id), int(level), int(iteration_idx)), {}
                        ).get("pixel_mean", float("nan"))
                    ),
                    "diagnostics": dict(
                        self._latest_outlier_stats.get(
                            (str(class_id), int(level), int(iteration_idx)), {}
                        )
                    ),
                }
            )

            if self.logger:
                self.logger.log_metrics(
                    {f"class_{class_id}/growth_level_{level}": self.ae.hidden_sizes[level]},
                    step=added,
                )
            initial_budget = self._growth_budget_state(level)
            max_new_nodes = int(initial_budget["remaining"])
            pbar_growth = tqdm(
                range(max_new_nodes), desc=f"  Level {level} Growth", unit="rnd", leave=False
            )

            step_plasticety = 0
            step_stability = 0

            for _ in pbar_growth:
                shape_info = self._shape_pressure(level)
                base_outliers_allowed = self._max_outliers_allowed(
                    total_seen, level=level
                )
                max_outliers_allowed = self._effective_max_outliers_allowed(
                    level=level, total_seen=total_seen, shape_info=shape_info
                )
                quality_info = self._quality_growth_gate(
                    class_id=class_id, level=level, iteration=iteration_idx
                )
                self._log_growth_gate(
                    class_id=class_id,
                    level=level,
                    round_idx=added + 1,
                    n_outliers=n_outliers,
                    total_seen=total_seen,
                    base_allowed=base_outliers_allowed,
                    effective_allowed=max_outliers_allowed,
                    shape_info=shape_info,
                    quality_info=quality_info,
                )
                outlier_gate_passes = n_outliers > max_outliers_allowed
                quality_gate_passes = bool(quality_info["quality_passes"])
                if not (
                    outlier_gate_passes
                    and quality_gate_passes
                    and n_plastic_neurons < max_new_nodes
                ):
                    if not outlier_gate_passes:
                        stop_reason = "outlier_quota_reached"
                    elif not quality_gate_passes:
                        stop_reason = "quality_gate_failed"
                    else:
                        stop_reason = self._budget_stop_reason(
                            self._growth_budget_state(level, n_plastic_neurons)
                        )
                    break

                nodes_existing = self.ae.encoder[2 * level].n_out_features
                request = self._growth_request(
                    level=level,
                    n_outliers=n_outliers,
                    nodes_existing=nodes_existing,
                    n_plastic_neurons=n_plastic_neurons,
                    shape_info=shape_info,
                )
                num_new = int(request["actual_new_nodes"])
                requested_nodes_total += int(request["requested_new_nodes"])
                self._log_growth_request(
                    class_id=class_id,
                    level=level,
                    round_idx=added + 1,
                    n_outliers=n_outliers,
                    total_seen=total_seen,
                    request=request,
                )
                if num_new <= 0:
                    budget_reason = self._budget_stop_reason(
                        self._growth_budget_state(level, n_plastic_neurons)
                    )
                    stop_reason = (
                        budget_reason
                        if budget_reason != "growth_budget_available"
                        else "zero_growth_request"
                    )
                    break

                prev_n_outliers = int(n_outliers)
                prev_mean_mse = float(outlier_history[level][-1]["mean_mse"])
                prev_threshold = float(
                    outlier_history[level][-1]
                    .get("diagnostics", {})
                    .get("effective_threshold", self.thresholds[level])
                )
                self.ae.add_new_nodes(level, num_new)
                n_plastic_neurons += num_new
                accepted_nodes_total += num_new
                if self.logger:
                    self.logger.log_metrics(
                        {f"class_{class_id}_level_{level}_n_plastic_neurons": n_plastic_neurons},
                        step=added,
                    )
                    current_sizes = {
                        f"class_{class_id}_level_{lvl}_cumulative_size": sz
                        for lvl, sz in enumerate(self.ae.hidden_sizes)
                    }
                    self.logger.log_metrics(current_sizes, step=added)
                if self.logger:
                    self.logger.log_metrics(
                        {f"class_{class_id}/growth_level_{level}": self.ae.hidden_sizes[level]},
                        step=added,
                    )

                last_loss = 1
                round_idx = added + 1
                epoch_logger = self._build_epoch_logger(class_id, level, round_idx)
                phase_es_cfg = self._build_phase_early_stop_cfg(level, phase="plasticity")
                param_before = (
                    self._snapshot_level_params(level) if self.logger else None
                )
                replay_before = self._snapshot_replay_counters()

                t_p0 = time.perf_counter()
                upd_p0 = int(getattr(self.ae, "update_steps", 0))
                hist = self.ae.plasticity_phase(
                    loader=outliers_loader,
                    level=level,
                    epochs=self.plasticity_epochs,
                    lr=self.base_lr,
                    early_stop_cfg=phase_es_cfg,
                    forward_fn=self._phase_forward_fn(level, "plasticity"),
                    epoch_logger=epoch_logger,
                )
                p_upd = int(getattr(self.ae, "update_steps", 0)) - upd_p0
                self.phase_metrics["plasticity_wall_seconds"] = float(self.phase_metrics["plasticity_wall_seconds"]) + (time.perf_counter() - t_p0)
                self.phase_metrics["plasticity_parameter_updates"] = int(self.phase_metrics["plasticity_parameter_updates"]) + p_upd
                level_plasticity_updates += p_upd
                if param_before is not None:
                    self._log_param_delta(
                        before=param_before,
                        class_id=class_id,
                        level=level,
                        round_idx=round_idx,
                        phase="plasticity",
                    )
                self._log_replay_delta(
                    before=replay_before,
                    class_id=class_id,
                    level=level,
                    round_idx=round_idx,
                    phase="plasticity",
                    new_samples=self._phase_new_sample_count(
                        outliers_loader, len(hist.get("epoch_loss", []))
                    ),
                )

                mean_loss = hist["epoch_loss"][-1]
                delta_loss = last_loss - mean_loss if last_loss is not None else float("inf")

                if self.logger:
                    self.logger.log_metrics(
                        {
                            f"class_{class_id}_level_{level}_loss_plasticity": mean_loss,
                            f"class_{class_id}_level_{level}_delta_loss_plasticity": delta_loss,
                        },
                        step_plasticety,
                    )
                    self.logger.log_metrics(
                        {
                            f"class_{class_id}_level_{level}_loss_plasticity_iter": mean_loss,
                            f"class_{class_id}_level_{level}_delta_loss_plasticity_iter": delta_loss,
                        },
                        step=self._class_count,
                    )
                step_plasticety += 1
                last_loss = mean_loss

                last_loss = 1
                phase_es_cfg = self._build_phase_early_stop_cfg(level, phase="stability")
                param_before = (
                    self._snapshot_level_params(level) if self.logger else None
                )
                replay_before = self._snapshot_replay_counters()
                stability_kwargs = {
                    "loader": loader,
                    "level": level,
                    "lr": self.base_lr,
                    "epochs": self.stability_epochs,
                    "old_x": replay_sampler,
                    "replay_only": False,
                    "eval_batch": self._recon_eval_batch,
                    "early_stop_on_eval": self._recon_eval_batch is not None,
                    "early_stop_cfg": phase_es_cfg,
                    "forward_fn": self._phase_forward_fn(level, "stability"),
                    "epoch_logger": epoch_logger,
                    "replay_loss_weight": self.stability_replay_loss_weight,
                }
                t_s0 = time.perf_counter()
                upd_s0 = int(getattr(self.ae, "update_steps", 0))
                hist = self._scheduled_stability_phase(**stability_kwargs)
                s_upd = int(getattr(self.ae, "update_steps", 0)) - upd_s0
                self.phase_metrics["stability_wall_seconds"] = float(self.phase_metrics["stability_wall_seconds"]) + (time.perf_counter() - t_s0)
                self.phase_metrics["stability_parameter_updates"] = int(self.phase_metrics["stability_parameter_updates"]) + s_upd
                level_stability_updates += s_upd
                if param_before is not None:
                    self._log_param_delta(
                        before=param_before,
                        class_id=class_id,
                        level=level,
                        round_idx=round_idx,
                        phase="stability",
                    )
                self._log_replay_delta(
                    before=replay_before,
                    class_id=class_id,
                    level=level,
                    round_idx=round_idx,
                    phase="stability",
                    new_samples=self._phase_new_sample_count(
                        loader, int(hist.get("_new_epochs", len(hist.get("epoch_loss", []))))
                    ),
                )

                self._log_phase_loss_plot(class_id, level, round_idx)

                mean_loss = hist["epoch_loss"][-1]
                delta_loss = last_loss - mean_loss if last_loss is not None else float("inf")

                if self.logger:
                    self.logger.log_metrics(
                        {
                            f"class_{class_id}_level_{level}_loss_stability": mean_loss,
                            f"class_{class_id}_level_{level}_delta_loss_stability": delta_loss,
                        },
                        step_stability,
                    )
                    self.logger.log_metrics(
                        {
                            f"class_{class_id}_level_{level}_loss_stability_iter": mean_loss,
                            f"class_{class_id}_level_{level}_delta_loss_stability_iter": delta_loss,
                        },
                        step=self._class_count,
                    )
                step_stability += 1
                last_loss = mean_loss

                t_gc0 = time.perf_counter()
                upd_gc0 = int(getattr(self.ae, "update_steps", 0))
                self._run_global_coupling(
                    class_id=class_id,
                    loader=loader,
                    replay_sampler=replay_sampler,
                    replay_only=replay_only,
                    trigger="after_growth_round",
                    level=level,
                    round_idx=round_idx,
                )
                self.phase_metrics["global_coupling_wall_seconds"] = float(self.phase_metrics["global_coupling_wall_seconds"]) + (time.perf_counter() - t_gc0)
                self.phase_metrics["global_coupling_parameter_updates"] = int(self.phase_metrics["global_coupling_parameter_updates"]) + (int(getattr(self.ae, "update_steps", 0)) - upd_gc0)

                errs = self._get_recon_errors(loader, level)
                self.history[class_id]["layer_errors"][level].append(errs.clone())
                if self.logger:
                    self.logger.log_metrics(
                        {f"class_{class_id}_level_{level}_avg_loss": errs.mean().item()},
                        step=added,
                    )
                    self.logger.log_metrics(
                        {f"class_{class_id}_level_{level}_avg_loss_iter": errs.mean().item()},
                        step=self._class_count,
                    )

                added += 1
                iteration_idx += 1
                n_outliers, outliers_loader, total_seen = self._get_outliers(
                    loader,
                    level,
                    class_id=class_id,
                    iteration=iteration_idx,
                    shuffle_outliers=True,
                )
                self._log_outlier_metrics(
                    class_id=class_id,
                    level=level,
                    iteration=iteration_idx,
                    n_outliers=n_outliers,
                    total_seen=total_seen,
                )
                fraction = n_outliers / max(total_seen, 1)
                outlier_history[level].append(
                    {
                        "iteration": iteration_idx,
                        "n_outliers": n_outliers,
                        "total_seen": total_seen,
                        "fraction": fraction,
                        "mean_mse": float(
                            self._latest_outlier_stats.get(
                                (str(class_id), int(level), int(iteration_idx)), {}
                            ).get("pixel_mean", float("nan"))
                        ),
                        "diagnostics": dict(
                            self._latest_outlier_stats.get(
                                (str(class_id), int(level), int(iteration_idx)), {}
                            )
                        ),
                    }
                )
                level_rounds.append(
                    {
                        "round": int(round_idx),
                        "size_before": int(nodes_existing),
                        "size_after": int(self.ae.hidden_sizes[level]),
                        "nodes_requested": int(request["requested_new_nodes"]),
                        "nodes_added": int(num_new),
                        "threshold": prev_threshold,
                        "outliers_before": prev_n_outliers,
                        "outliers_after": int(n_outliers),
                        "max_outliers": int(max_outliers_allowed),
                        "loss_before": prev_mean_mse,
                        "loss_after": float(outlier_history[level][-1]["mean_mse"]),
                        "plasticity_updates": int(p_upd),
                        "stability_updates": int(s_upd),
                        "next_layer_updates": 0,
                    }
                )
                if self.logger:
                    self.logger.log_metrics(
                        {
                            f"class_{class_id}_level_{level}_n_outliers": n_outliers,
                            f"class_{class_id}_level_{level}_outlier_fraction": fraction,
                        },
                        step=added,
                    )

            pbar_growth.close()

            final_entry = outlier_history[level][-1]
            final_shape_info = self._shape_pressure(level)
            final_allowed = self._effective_max_outliers_allowed(
                level=level,
                total_seen=int(final_entry["total_seen"]),
                shape_info=final_shape_info,
            )
            final_budget = self._growth_budget_state(level, n_plastic_neurons)
            if stop_reason is None:
                if int(final_entry["n_outliers"]) <= int(final_allowed):
                    stop_reason = "outlier_quota_reached"
                else:
                    stop_reason = self._budget_stop_reason(final_budget)
                    if stop_reason == "growth_budget_available":
                        stop_reason = "growth_loop_exhausted"
            unresolved_outliers = bool(
                int(final_entry["n_outliers"]) > int(final_allowed)
            )
            budget_exhausted = bool(int(final_budget["remaining"]) == 0)
            level_reports.append(
                {
                    "level": int(level),
                    "width_before": int(sizes_before[level]),
                    "width_after": int(self.ae.hidden_sizes[level]),
                    "nodes_added": int(self.ae.hidden_sizes[level] - sizes_before[level]),
                    "growth_rounds": int(added),
                    "nodes_requested": int(requested_nodes_total),
                    "nodes_accepted": int(accepted_nodes_total),
                    "initial_outliers": int(outlier_history[level][0]["n_outliers"]),
                    "initial_outlier_fraction": float(outlier_history[level][0]["fraction"]),
                    "initial_mean_mse": float(outlier_history[level][0]["mean_mse"]),
                    "initial_diagnostics": dict(
                        outlier_history[level][0].get("diagnostics", {})
                    ),
                    "final_outliers": int(final_entry["n_outliers"]),
                    "final_outlier_fraction": float(final_entry["fraction"]),
                    "final_mean_mse": float(final_entry["mean_mse"]),
                    "final_diagnostics": dict(final_entry.get("diagnostics", {})),
                    "allowed_outliers": int(final_allowed),
                    "stop_reason": str(stop_reason),
                    "unresolved_outliers": unresolved_outliers,
                    "budget_exhausted": budget_exhausted,
                    "class_limit": final_budget["class_limit"],
                    "class_consumed": final_budget["class_consumed"],
                    "class_remaining": final_budget["class_remaining"],
                    "stream_limit": final_budget["stream_limit"],
                    "stream_consumed": final_budget["stream_consumed"],
                    "stream_remaining": final_budget["stream_remaining"],
                    "class_cap_utilization": None
                    if final_budget["class_limit"] in {None, 0}
                    else float(final_budget["class_consumed"])
                    / float(final_budget["class_limit"]),
                    "stream_cap_utilization": None
                    if final_budget["stream_limit"] in {None, 0}
                    else float(final_budget["stream_consumed"])
                    / float(final_budget["stream_limit"]),
                    "parameter_update_steps": int(
                        getattr(self.ae, "update_steps", 0) - level_update_steps_before
                    ),
                    "plasticity_updates": int(level_plasticity_updates),
                    "stability_updates": int(level_stability_updates),
                    "next_layer_updates": 0,
                    "rounds": level_rounds,
                }
            )

            # Next-layer plasticity & stability
            if level + 1 < num_layers and step_plasticety > 0:
                t_nl0 = time.perf_counter()
                upd_nl0 = int(getattr(self.ae, "update_steps", 0))
                phase_es_cfg = self._build_phase_early_stop_cfg(level + 1, phase="plasticity")
                self.ae.plasticity_phase(
                    loader,
                    level + 1,
                    epochs=self.next_layer_epochs,
                    lr=self.base_lr * self.next_layer_lr_ratio,
                    early_stop_cfg=phase_es_cfg,
                    forward_fn=self._phase_forward_fn(level + 1, "plasticity"),
                    train_mature_encoder=True,
                )
                phase_es_cfg = self._build_phase_early_stop_cfg(level + 1, phase="stability")
                nl_stab_ratio = (
                    self.stability_lr_ratio
                    if self.next_layer_stability_lr_ratio is None
                    else float(self.next_layer_stability_lr_ratio)
                )
                nl_stab_lr = self.base_lr * nl_stab_ratio
                self._call_stability_phase(
                    loader=loader,
                    level=level + 1,
                    lr=nl_stab_lr,
                    epochs=self.stability_epochs,
                    old_x=replay_sampler,
                    replay_only=False,
                    eval_batch=self._recon_eval_batch,
                    early_stop_on_eval=self._recon_eval_batch is not None,
                    early_stop_cfg=phase_es_cfg,
                    forward_fn=self._phase_forward_fn(level + 1, "stability"),
                    replay_loss_weight=self.stability_replay_loss_weight,
                    apply_lr_ratio=False,
                )
                nl_upd = int(getattr(self.ae, "update_steps", 0)) - upd_nl0
                self.phase_metrics["next_layer_wall_seconds"] = float(self.phase_metrics["next_layer_wall_seconds"]) + (time.perf_counter() - t_nl0)
                self.phase_metrics["next_layer_parameter_updates"] = int(self.phase_metrics["next_layer_parameter_updates"]) + nl_upd
                level_reports[-1]["next_layer_updates"] = int(nl_upd)
                if level_rounds:
                    level_rounds[-1]["next_layer_updates"] = int(nl_upd)

            t_gc_lvl0 = time.perf_counter()
            upd_gc_lvl0 = int(getattr(self.ae, "update_steps", 0))
            self._run_global_coupling(
                class_id=class_id,
                loader=loader,
                replay_sampler=replay_sampler,
                replay_only=replay_only,
                trigger="after_level",
                level=level,
            )
            self.phase_metrics["global_coupling_wall_seconds"] = float(self.phase_metrics["global_coupling_wall_seconds"]) + (time.perf_counter() - t_gc_lvl0)
            self.phase_metrics["global_coupling_parameter_updates"] = int(self.phase_metrics["global_coupling_parameter_updates"]) + (int(getattr(self.ae, "update_steps", 0)) - upd_gc_lvl0)

            if self.logger:
                size = self.ae.hidden_sizes[level]
                self.logger.log_metrics(
                    {f"class_{class_id}_level_{level}_size": size}, step=self._class_count
                )

            pbar_levels.update(1)
        pbar_levels.close()
        t_gc_cls0 = time.perf_counter()
        upd_gc_cls0 = int(getattr(self.ae, "update_steps", 0))
        self._run_global_coupling(
            class_id=class_id,
            loader=loader,
            replay_sampler=replay_sampler,
            replay_only=replay_only,
            trigger="after_class",
        )
        self.phase_metrics["global_coupling_wall_seconds"] = float(self.phase_metrics["global_coupling_wall_seconds"]) + (time.perf_counter() - t_gc_cls0)
        self.phase_metrics["global_coupling_parameter_updates"] = int(self.phase_metrics["global_coupling_parameter_updates"]) + (int(getattr(self.ae, "update_steps", 0)) - upd_gc_cls0)
        update_steps_after = int(getattr(self.ae, "update_steps", 0))
        class_report: dict[str, Any] = {
            "class_id": int(class_id) if str(class_id).lstrip("-").isdigit() else str(class_id),
            "class_index": int(self._class_count),
            "widths_before": [int(size) for size in sizes_before],
            "widths_after": [int(size) for size in self.ae.hidden_sizes],
            "model_update_steps_before": update_steps_before,
            "model_update_steps_after": update_steps_after,
            "model_update_steps": update_steps_after - update_steps_before,
            "levels": level_reports,
            **self._parameter_delta_summary(parameters_before),
        }
        class_report["unresolved_exhausted_levels"] = [
            int(report["level"])
            for report in level_reports
            if bool(report["unresolved_outliers"])
            and bool(report["budget_exhausted"])
        ]
        class_report["has_unresolved_exhausted_levels"] = bool(
            class_report["unresolved_exhausted_levels"]
        )
        self.class_reports[class_id] = class_report
        self.history[class_id]["growth_report"] = class_report

        if self.logger:
            report_metrics: dict[str, float] = {
                f"diagnostics/class_report/class_{class_id}/model_update_steps": float(
                    class_report["model_update_steps"]
                ),
                f"diagnostics/class_report/class_{class_id}/parameter_state_delta_l2": float(
                    class_report["parameter_state_delta_l2"]
                ),
                f"diagnostics/class_report/class_{class_id}/has_unresolved_exhausted_levels": float(
                    class_report["has_unresolved_exhausted_levels"]
                ),
            }
            for report in level_reports:
                prefix = (
                    f"diagnostics/class_report/class_{class_id}/"
                    f"level_{report['level']}"
                )
                report_metrics.update(
                    {
                        f"{prefix}/nodes_requested": float(report["nodes_requested"]),
                        f"{prefix}/nodes_accepted": float(report["nodes_accepted"]),
                        f"{prefix}/growth_rounds": float(report["growth_rounds"]),
                        f"{prefix}/parameter_update_steps": float(
                            report["parameter_update_steps"]
                        ),
                        f"{prefix}/initial_mean_mse": float(report["initial_mean_mse"]),
                        f"{prefix}/final_mean_mse": float(report["final_mean_mse"]),
                        f"{prefix}/unresolved_outliers": float(
                            report["unresolved_outliers"]
                        ),
                        f"{prefix}/budget_exhausted": float(report["budget_exhausted"]),
                    }
                )
            self.logger.log_metrics(report_metrics, step=self._class_count)
            log_dict = getattr(self.logger, "log_dict", None)
            if callable(log_dict):
                log_dict(
                    class_report,
                    f"diagnostics/growth/class_{class_id}_report.json",
                )
        # Fit replay state for the incoming class. Experiment orchestration may
        # refresh this once more after logging, but old classes are deliberately
        # left untouched here.

        if self.logger and outlier_history:
            lines = [f"Outlier progression for class {class_id}"]
            for level_idx in range(num_layers):
                entries = outlier_history.get(level_idx) or []
                if not entries:
                    continue
                lines.append(f"Level {level_idx}:")
                for entry in entries:
                    iteration = entry["iteration"]
                    n_out = entry["n_outliers"]
                    total = entry["total_seen"]
                    frac = entry["fraction"]
                    lines.append(
                        f"  iter {iteration:02d}: {n_out} / {total} ({frac:.4f})"
                    )
            if len(lines) == 1:
                lines.append("No outlier measurements recorded.")
            text = "\n".join(lines)
            self.logger.log_text(text, f"neurogenesis/class_{class_id}_outliers.txt")
            final_metrics: dict[str, float] = {}
            for level_idx in range(num_layers):
                entries = outlier_history.get(level_idx) or []
                if not entries:
                    continue
                final = entries[-1]
                shape_info = self._shape_pressure(level_idx)
                allowed = self._max_outliers_allowed(
                    int(final["total_seen"]), level=level_idx
                )
                effective_allowed = self._effective_max_outliers_allowed(
                    level=level_idx,
                    total_seen=int(final["total_seen"]),
                    shape_info=shape_info,
                )
                report = level_reports[level_idx]
                final_metrics[
                    f"diagnostics/outliers/class_{class_id}/level_{level_idx}_final_count"
                ] = float(final["n_outliers"])
                final_metrics[
                    f"diagnostics/outliers/class_{class_id}/level_{level_idx}_final_fraction"
                ] = float(final["fraction"])
                final_metrics[
                    f"diagnostics/outliers/class_{class_id}/level_{level_idx}_allowed_count"
                ] = float(allowed)
                final_metrics[
                    f"diagnostics/outliers/class_{class_id}/level_{level_idx}_effective_allowed_count"
                ] = float(effective_allowed)
                final_metrics[
                    f"diagnostics/outliers/class_{class_id}/level_{level_idx}_below_threshold"
                ] = 1.0 if int(final["n_outliers"]) <= effective_allowed else 0.0
                final_metrics[
                    f"diagnostics/growth/class_{class_id}/level_{level_idx}_hit_cap"
                ] = 1.0 if bool(report["budget_exhausted"]) else 0.0
            if final_metrics:
                self.logger.log_metrics(final_metrics, step=self._class_count)

        if class_report["has_unresolved_exhausted_levels"]:
            message = (
                f"Class {class_id} retained unresolved outliers after exhausting growth "
                f"capacity at levels {class_report['unresolved_exhausted_levels']}."
            )
            if self.unresolved_outlier_action == "warn":
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            elif self.unresolved_outlier_action == "error":
                raise RuntimeError(message)

        if self.ir is not None and self.fit_replay_after_class:
            fit_loader = tqdm(
                loader,
                desc=f"[Class {class_id}] Fitting IR",
                unit="batch",
                leave=False,
            )
            t_irfit0 = time.perf_counter()
            self.ir.fit(fit_loader)
            self.phase_metrics["replay_fit_wall_seconds"] = float(self.phase_metrics["replay_fit_wall_seconds"]) + (time.perf_counter() - t_irfit0)
        self.log_global_sizes()

        if self.logger and sizes_before:
            summary_metrics = {}
            for idx, (before, after) in enumerate(zip(sizes_before, self.ae.hidden_sizes)):
                summary_metrics[f"summary/layer_{idx}_growth_total"] = after - before
                summary_metrics[f"summary/layer_{idx}_cumulative_size"] = after
            self.logger.log_metrics(summary_metrics, step=self._class_count)

    def test_all_levels(self, loader: DataLoader) -> List[float]:
        """
        Evaluate the autoencoder at each encoder depth and return the mean reconstruction loss per level.
        """
        mean_losses: List[float] = []
        max_losses: List[float] = []
        std_losses: List[float] = []

        # Ensure model is in evaluation mode
        self.ae.eval()
        with torch.no_grad():
            for level in range(len(self.ae.hidden_sizes)):
                # Compute reconstruction errors at this level
                errors = self._get_recon_errors(loader, level)
                # Mean loss for the level
                mean_loss = errors.mean().item()
                max_loss = errors.max().item()
                std_loss = errors.std().item()
                mean_losses.append(mean_loss)
                max_losses.append(max_loss)
                std_losses.append(std_loss)

                # Log metric if logger is available
                if self.logger:
                    self.logger.log_metrics({"test_mean_loss": mean_loss}, level)
                    self.logger.log_metrics({"test_max_loss": max_loss}, level)
                    self.logger.log_metrics({"test_std_loss": std_loss}, level)

        # Restore training mode
        self.ae.train()
        return mean_losses, max_losses, std_losses
