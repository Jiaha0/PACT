"""Unified CLI for the point-in-time financial knowledge graph and controlled A-F / agentic experiments.

All storage roots are configured through portable environment variables (DATA_ROOT, BULK_ROOT,
BENCHMARK_ROOT, CONFIG_DIR) resolved exclusively in pact.storage.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .storage import (
    agent_configuration,
    benchmark_root,
    bulk_root,
    config_dir,
    connect,
    data_root,
    database_path,
    finish_run,
    load_config_file,
    load_prediction_config,
    load_retrieval_config,
    start_run,
    table_counts,
)


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _verify_configs() -> dict:
    from pact.extraction.planning import load_full_config
    from pact.extraction.schema import load_extract_config
    from pact.graph.config import load_kg_config

    answers, answers_sha = load_config_file("answers_v2")
    extract, extract_sha = load_extract_config("extract_v4_p2_r2")
    full_ext, full_ext_sha = load_full_config()
    kg_cfg, kg_sha = load_kg_config("kg_v2")
    ret_cfg = load_retrieval_config()
    pred_cfg = load_prediction_config()
    agent_cfg = agent_configuration()
    if full_ext["extract_config_sha256"] != extract_sha:
        raise ValueError("extract_v4_p2_full_v1 does not bind extract_v4_p2_r2")
    if ret_cfg["kg_config_sha256"] != kg_sha:
        raise ValueError("retrieval_v5 does not bind kg_v2")
    if pred_cfg["retrieval_config_sha256"] != ret_cfg["config_sha256"]:
        raise ValueError("predict_v4_r5 does not bind retrieval_v5")
    if agent_cfg["retrieval_config_sha256"] != ret_cfg["config_sha256"]:
        raise ValueError("agent_v1_r3 does not bind retrieval_v5")
    return {
        "config_dir": str(config_dir()),
        "configs": {
            "answers_v2": {"version": answers["version"], "sha256": answers_sha},
            "extract_v4_p2_r2": {"version": extract["version"], "sha256": extract_sha},
            "extract_v4_p2_full_v1": {"version": full_ext["version"], "sha256": full_ext_sha},
            "kg_v2": {"version": kg_cfg["version"], "sha256": kg_sha},
            "retrieval_v5": {"version": ret_cfg["version"], "sha256": ret_cfg["config_sha256"]},
            "predict_v4_r5": {"version": pred_cfg["version"], "sha256": pred_cfg["config_sha256"]},
            "agent_v1_r3": {"version": agent_cfg["version"], "sha256": agent_cfg["config_sha256"]},
        },
        "status": "verified",
    }


def _optional_root(resolve):
    """Allow inspection of an explicit database without a configured data tree."""
    try:
        return str(resolve())
    except FileNotFoundError:
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pact",
        description="Point-in-time financial knowledge graph and controlled A-F / agentic evaluation CLI.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    init_cmd = commands.add_parser(
        "init-db", help="Initialize a fresh SQLite WAL/FK database from schema/schema.sql."
    )
    init_cmd.add_argument(
        "--db",
        type=Path,
        help="Optional explicit SQLite file path (default: DATA_ROOT/db/pit_kg.sqlite).",
    )

    status_cmd = commands.add_parser(
        "status", help="Show configured storage roots, database pragmas, and table counts."
    )
    status_cmd.add_argument("--db", type=Path, help="Optional explicit SQLite file path.")
    status_cmd.add_argument(
        "--read-only", action="store_true", help="Open the SQLite database in read-only URI mode."
    )

    commands.add_parser(
        "verify-configs",
        help="Validate all 7 canonical frozen .toml configurations and SHA256 bindings.",
    )

    stats_cmd = commands.add_parser(
        "verify-release-stats",
        help="Independently recompute 10-day moving block bootstrap CIs and Holm p-values from released CSVs.",
    )
    stats_cmd.add_argument(
        "--results-dir",
        type=Path,
        help="Directory containing both contrast exports and the trading calendar.",
    )

    ingest_cmd = commands.add_parser(
        "ingest-index", help="Ingest primary CNINFO and secondary index files."
    )
    ingest_cmd.add_argument("--cninfo-dir", type=Path, required=True)
    ingest_cmd.add_argument("--anns-dir", type=Path, required=True)
    ingest_cmd.add_argument("--stage", default="S01")

    gold_srv = commands.add_parser(
        "annotate-gold", help="Launch local 127.0.0.1 blind human gold annotation workbench."
    )
    gold_srv.add_argument("--port", type=int, default=0)
    gold_srv.add_argument("--sample-id", default="extract_v4")

    exp_gold = commands.add_parser(
        "export-gold", help="Export blind human gold annotations to JSONL."
    )
    exp_gold.add_argument("--output", type=Path, required=True)
    exp_gold.add_argument("--sample-id", default="extract_v4")

    imp_gold = commands.add_parser(
        "import-gold", help="Validate and import human gold annotations from JSONL."
    )
    imp_gold.add_argument("--input", type=Path, required=True)
    imp_gold.add_argument("--sample-id", default="extract_v4")

    score_gold = commands.add_parser(
        "score-extract-gold", help="Score a completed extraction run against human gold."
    )
    score_gold.add_argument("--extraction-run-id", required=True)
    score_gold.add_argument("--sample-id", default="extract_v4")
    score_gold.add_argument("--stage", default="S19")

    kg_cmd = commands.add_parser(
        "build-kg", help="Construct the PIT temporal knowledge graph (kg_v2)."
    )
    kg_cmd.add_argument("--stage", default="S11")

    fts_cmd = commands.add_parser(
        "build-retrieval-base", help="Build the PIT FTS5 + event-family focus-mask index."
    )
    fts_cmd.add_argument("--stage", default="S11")

    prepare = commands.add_parser(
        "prepare-agent-shards", help="Register or verify the agent episode plan offline."
    )
    prepare.add_argument("--stage", default="S18")
    ag_cmd = commands.add_parser(
        "run-agent-shards", help="Execute previously prepared agentic shards."
    )
    ag_cmd.add_argument("--shard", default="all", help="Shard name (e.g. scout_0000) or 'all'.")
    ag_cmd.add_argument("--stage", default="S18")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify-configs":
        print(json.dumps(_verify_configs(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "verify-release-stats":
        from pact.evaluation.archive import verify_release_stats

        print(json.dumps(verify_release_stats(args.results_dir), ensure_ascii=False, indent=2))
        return 0

    if args.command == "init-db":
        target = args.db.resolve() if args.db else database_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        db = connect(target)
        try:
            summary = {
                "database": str(target),
                "journal_mode": db.execute("PRAGMA journal_mode").fetchone()[0],
                "foreign_keys": db.execute("PRAGMA foreign_keys").fetchone()[0],
                "table_count": len(table_counts(db)),
            }
        finally:
            db.close()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "status":
        target = args.db.resolve() if args.db else database_path()
        if not target.is_file():
            raise FileNotFoundError(f"Database does not exist: {target}")
        if args.read_only:
            db = sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True)
            db.row_factory = sqlite3.Row
        else:
            db = connect(target, migrations=False)
        try:
            payload = {
                "data_root": _optional_root(data_root),
                "bulk_root": _optional_root(bulk_root),
                "benchmark_root": _optional_root(benchmark_root),
                "config_dir": str(config_dir()),
                "database": str(target),
                "journal_mode": db.execute("PRAGMA journal_mode").fetchone()[0],
                "foreign_keys": db.execute("PRAGMA foreign_keys").fetchone()[0],
                "tables": table_counts(db),
            }
        finally:
            db.close()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "annotate-gold":
        from pact.extraction.annotation import serve_gold
        from pact.extraction.schema import load_extract_config

        _, sha = load_extract_config(args.sample_id)
        serve_gold(database_path(), args.sample_id, config_sha256=sha, port=args.port)
        return 0

    db = connect(database_path(), migrations=False)
    run_id = None
    counts: dict = {"errors": 0}
    try:
        if args.command == "export-gold":
            from pact.extraction.annotation import export_gold
            from pact.extraction.schema import load_extract_config

            _, sha = load_extract_config(args.sample_id)
            text = export_gold(db, args.sample_id, config_sha256=sha)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8", newline="\n")
            print(
                json.dumps(
                    {"exported_bytes": len(text.encode("utf-8")), "output": str(args.output)},
                    indent=2,
                )
            )
            return 0

        if args.command == "import-gold":
            from pact.extraction.annotation import import_gold
            from pact.extraction.schema import load_extract_config

            _, sha = load_extract_config(args.sample_id)
            result = import_gold(
                db, args.input.read_text(encoding="utf-8"), args.sample_id, config_sha256=sha
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        stage = getattr(args, "stage", "S01")
        params = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        run_id = start_run(db, "python -m pact " + " ".join(argv or sys.argv[1:]), params, stage)

        if args.command == "ingest-index":
            from pact.corpus.ingestion import ingest

            ingest(db, args.cninfo_dir.resolve(), args.anns_dir.resolve(), counts)
        elif args.command == "score-extract-gold":
            from pact.extraction.schema import load_extract_config
            from pact.extraction.scoring import score_extraction

            _, sha = load_extract_config(args.sample_id)
            counts["metrics"] = score_extraction(
                db, args.extraction_run_id, args.sample_id, config_sha256=sha, run_id=run_id
            )
        elif args.command == "build-kg":
            from pact.graph.build import build_kg
            from pact.graph.config import load_kg_config

            cfg, sha = load_kg_config("kg_v2")
            build_kg(db, run_id, counts, cfg, sha, progress=_progress)
        elif args.command == "build-retrieval-base":
            from pact.graph.config import load_kg_config
            from pact.graph.index import build_retrieval_base

            cfg, sha = load_kg_config("kg_v2")
            build_retrieval_base(db, run_id, counts, cfg, sha, progress=_progress)
        elif args.command in ("prepare-agent-shards", "run-agent-shards"):
            from pact.agents.dispatch import execute_shards
            from pact.agents.protocol import SHARDS, bind_plan

            cfg = agent_configuration()
            questions, episodes, counts["plan"] = bind_plan(
                db, run_id, cfg, prepare=args.command == "prepare-agent-shards"
            )
            if args.command == "run-agent-shards":
                targets = list(SHARDS) if args.shard == "all" else [args.shard]
                execute_shards(db, run_id, cfg, questions, episodes, targets, counts, _progress)

        finish_run(db, run_id, "completed", counts)
        print(
            json.dumps(
                {"run_id": run_id, "status": "completed", "counts": counts},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        db.rollback()
        if run_id is not None:
            counts["errors"] = counts.get("errors", 0) + 1
            finish_run(
                db,
                run_id,
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                counts,
                f"{type(exc).__name__}: {exc}",
            )
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()
