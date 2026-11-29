"""Idempotently merge per-campaign MLflow SQLite databases into one shared database."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_TARGET_DB = (ROOT / "mlflow.db").resolve()
DEFAULT_ARTIFACT_ROOT = (ROOT / "mlartifacts").resolve()
DEFAULT_SOURCE_DBS = [
    ROOT / "outputs/replication/oracle_ablation_w1/mlflow.db",
    ROOT / "outputs/replication/oracle_ablation_w2/mlflow.db",
    ROOT / "outputs/replication/intrinsic_ablation_w3/mlflow.db",
    ROOT / "outputs/replication/optuna_ir_stage2/mlflow.db",
    ROOT / "outputs/replication/ir_phase_b_val/mlflow.db",
]


def _table_columns(con: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in con.execute(f'PRAGMA table_info("{table}")').fetchall()]


def _ensure_target_schema(target_db: Path) -> None:
    from mlflow import MlflowClient

    target_db.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{target_db.resolve().as_posix()}"
    client = MlflowClient(tracking_uri=tracking_uri)
    client.search_experiments()


def _enable_wal(con: sqlite3.Connection) -> None:
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    con.execute("PRAGMA busy_timeout = 30000")


def _alembic_version(con: sqlite3.Connection) -> str | None:
    row = con.execute("SELECT version_num FROM alembic_version LIMIT 1").fetchone()
    return str(row[0]) if row else None


def migrate_mlflow_dbs(
    source_dbs: Sequence[Path],
    target_db: Path,
    default_artifact_root: Path | None = None,
) -> dict[str, int]:
    """Merge non-default experiments and runs from ``source_dbs`` into ``target_db``."""
    target_path = Path(target_db).expanduser().resolve()
    if default_artifact_root is not None:
        Path(default_artifact_root).expanduser().resolve().mkdir(parents=True, exist_ok=True)
    _ensure_target_schema(target_path)

    counts = {
        "sources_processed": 0,
        "experiments_created": 0,
        "experiments_reused": 0,
        "runs_imported": 0,
        "runs_skipped": 0,
        "params_imported": 0,
        "tags_imported": 0,
        "metrics_imported": 0,
        "latest_metrics_imported": 0,
    }

    dst_con = sqlite3.connect(target_path, timeout=30.0)
    try:
        _enable_wal(dst_con)
        dst_alembic = _alembic_version(dst_con)
        exp_cols = _table_columns(dst_con, "experiments")
        run_cols = _table_columns(dst_con, "runs")
        exp_tag_cols = _table_columns(dst_con, "experiment_tags")

        for raw_src in source_dbs:
            src_path = Path(raw_src).expanduser().resolve()
            if src_path == target_path:
                continue
            if not src_path.is_file():
                raise FileNotFoundError(f"Source MLflow database does not exist: {src_path}")

            src_con = sqlite3.connect(f"file:{src_path.as_posix()}?mode=ro", uri=True)
            try:
                src_alembic = _alembic_version(src_con)
                if dst_alembic and src_alembic and src_alembic != dst_alembic:
                    raise ValueError(
                        f"Alembic schema mismatch for {src_path}: {src_alembic} != {dst_alembic}"
                    )

                src_exp_cols = [c for c in exp_cols if c in set(_table_columns(src_con, "experiments"))]
                non_id_exp_cols = [c for c in src_exp_cols if c != "experiment_id"]
                src_exps = src_con.execute(
                    f"SELECT {', '.join(src_exp_cols)} FROM experiments "
                    "WHERE experiment_id != 0 AND name != 'Default' ORDER BY experiment_id"
                ).fetchall()

                exp_id_map: dict[int, int] = {}
                with dst_con:
                    for row in src_exps:
                        row_dict = dict(zip(src_exp_cols, row))
                        src_exp_id = int(row_dict["experiment_id"])
                        exp_name = str(row_dict["name"])
                        existing = dst_con.execute(
                            "SELECT experiment_id FROM experiments WHERE name = ?", (exp_name,)
                        ).fetchone()
                        if existing is not None:
                            dst_exp_id = int(existing[0])
                            counts["experiments_reused"] += 1
                        else:
                            next_id_row = dst_con.execute(
                                "SELECT COALESCE(MAX(experiment_id), 0) + 1 FROM experiments"
                            ).fetchone()
                            dst_exp_id = int(next_id_row[0])
                            insert_cols = ["experiment_id", *non_id_exp_cols]
                            placeholders = ", ".join("?" for _ in insert_cols)
                            values = [dst_exp_id, *(row_dict[c] for c in non_id_exp_cols)]
                            dst_con.execute(
                                f"INSERT INTO experiments ({', '.join(insert_cols)}) VALUES ({placeholders})",
                                values,
                            )
                            counts["experiments_created"] += 1
                        exp_id_map[src_exp_id] = dst_exp_id

                        if exp_tag_cols and set(exp_tag_cols) <= set(_table_columns(src_con, "experiment_tags")):
                            etags = src_con.execute(
                                f"SELECT {', '.join(exp_tag_cols)} FROM experiment_tags WHERE experiment_id = ?",
                                (src_exp_id,),
                            ).fetchall()
                            for etag in etags:
                                et_dict = dict(zip(exp_tag_cols, etag))
                                et_dict["experiment_id"] = dst_exp_id
                                ph = ", ".join("?" for _ in exp_tag_cols)
                                dst_con.execute(
                                    f"INSERT OR IGNORE INTO experiment_tags ({', '.join(exp_tag_cols)}) "
                                    f"VALUES ({ph})",
                                    [et_dict[c] for c in exp_tag_cols],
                                )

                    if not exp_id_map:
                        counts["sources_processed"] += 1
                        continue

                    common_run_cols = [c for c in run_cols if c in set(_table_columns(src_con, "runs"))]
                    src_exp_list = sorted(exp_id_map)
                    exp_ph = ", ".join("?" for _ in src_exp_list)
                    src_runs = src_con.execute(
                        f"SELECT {', '.join(common_run_cols)} FROM runs "
                        f"WHERE experiment_id IN ({exp_ph}) ORDER BY start_time, run_uuid",
                        src_exp_list,
                    ).fetchall()

                    imported_run_ids: list[str] = []
                    run_placeholders = ", ".join("?" for _ in common_run_cols)
                    for rrow in src_runs:
                        rdict = dict(zip(common_run_cols, rrow))
                        run_uuid = str(rdict["run_uuid"])
                        exists = dst_con.execute(
                            "SELECT 1 FROM runs WHERE run_uuid = ?", (run_uuid,)
                        ).fetchone()
                        if exists is not None:
                            counts["runs_skipped"] += 1
                            continue
                        rdict["experiment_id"] = exp_id_map[int(rdict["experiment_id"])]
                        dst_con.execute(
                            f"INSERT INTO runs ({', '.join(common_run_cols)}) VALUES ({run_placeholders})",
                            [rdict[c] for c in common_run_cols],
                        )
                        imported_run_ids.append(run_uuid)
                        counts["runs_imported"] += 1

                    if imported_run_ids:
                        run_id_ph = ", ".join("?" for _ in imported_run_ids)
                        for table, counter_key in (
                            ("params", "params_imported"),
                            ("tags", "tags_imported"),
                            ("metrics", "metrics_imported"),
                            ("latest_metrics", "latest_metrics_imported"),
                        ):
                            dst_cols = _table_columns(dst_con, table)
                            src_cols_set = set(_table_columns(src_con, table))
                            cols = [c for c in dst_cols if c in src_cols_set]
                            rows = src_con.execute(
                                f"SELECT {', '.join(cols)} FROM {table} WHERE run_uuid IN ({run_id_ph})",
                                imported_run_ids,
                            ).fetchall()
                            if rows:
                                ph = ", ".join("?" for _ in cols)
                                dst_con.executemany(
                                    f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({ph})",
                                    rows,
                                )
                                counts[counter_key] += len(rows)

                counts["sources_processed"] += 1
            finally:
                src_con.close()
    finally:
        dst_con.close()

    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-db",
        type=Path,
        default=DEFAULT_TARGET_DB,
        help="Destination unified MLflow SQLite database (defaults to repo mlflow.db)",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
        help="Default artifact root directory to ensure exists (defaults to repo mlartifacts)",
    )
    parser.add_argument(
        "source_dbs",
        nargs="*",
        type=Path,
        default=None,
        help="Source per-campaign mlflow.db files to merge into target-db",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    sources = args.source_dbs or [p for p in DEFAULT_SOURCE_DBS if p.is_file()]
    summary = migrate_mlflow_dbs(
        source_dbs=sources,
        target_db=args.target_db,
        default_artifact_root=args.artifact_root,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
