"""Storage locations, schema verification, run records and experiment settings."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
# Editable checkout uses the repository root. A wheel embeds its schema and
# configurations beside this module and reads evaluation records separately.
CODE_ROOT = PACKAGE_ROOT
if PACKAGE_ROOT.parent.name == "src" and (PACKAGE_ROOT.parents[1] / "pyproject.toml").is_file():
    CODE_ROOT = PACKAGE_ROOT.parents[1]
SCHEMA_FILE = CODE_ROOT / "schema" / "schema.sql"
BEIJING = timezone(timedelta(hours=8))
STAGE_PATTERN = r"S[0-9]{2}"


def _existing_root(variable: str, default: str | Path) -> Path:
    path = Path(os.environ.get(variable) or default).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{variable} directory does not exist: {path}")
    return path


def data_root() -> Path:
    """Main database, parsed text, derived artifacts and the paid-call cache (default ./data)."""
    return _existing_root("DATA_ROOT", "./data")


def bulk_root() -> Path:
    """Immutable original documents and backups (default ./bulk)."""
    return _existing_root("BULK_ROOT", "./bulk")


def benchmark_root() -> Path:
    """Frozen benchmark package (questions, articles, calendar, evidence)."""
    full = CODE_ROOT / "benchmark"
    calendar = CODE_ROOT / "data_and_results" / "benchmark_public"
    return _existing_root(
        "BENCHMARK_ROOT", calendar if calendar.is_dir() and not full.is_dir() else full
    )


def config_dir() -> Path:
    return Path(os.environ.get("CONFIG_DIR") or CODE_ROOT / "configs").resolve()


def database_path() -> Path:
    return data_root() / "db" / "pit_kg.sqlite"


def load_config_file(name: str):
    """Return (parsed TOML, SHA256 of the exact file bytes) for configs/<name>.toml."""
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError(f"Invalid configuration name: {name!r}")
    raw = (config_dir() / f"{name}.toml").read_bytes()
    return tomllib.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(path: Path, *, migrations: bool = True) -> sqlite3.Connection:
    path = Path(path)
    if not path.parent.is_dir():
        raise FileNotFoundError(f"Database directory does not exist: {path.parent}")
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute(
        "CREATE TABLE IF NOT EXISTS schema_migration (version TEXT PRIMARY KEY, sha256 TEXT NOT NULL, applied_at TEXT NOT NULL)"
    )
    db.commit()
    if migrations:
        try:
            apply_schema(db)
        except BaseException:
            db.close()
            raise
    return db


def apply_schema(db: sqlite3.Connection) -> None:
    """Install the schema once and reject a change to its contents."""
    raw = SCHEMA_FILE.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    prior = db.execute("SELECT sha256 FROM schema_migration WHERE version='schema'").fetchone()
    if prior:
        if prior[0] != digest:
            raise ValueError("Applied schema differs from schema/schema.sql")
        return
    try:
        db.executescript("BEGIN IMMEDIATE;\n" + raw.decode("utf-8") + "\nCOMMIT;")
        db.execute("INSERT INTO schema_migration VALUES ('schema',?,?)", (digest, now()))
        db.commit()
    except BaseException:
        db.rollback()
        raise


def git_state() -> tuple[str, int]:
    """Return (revision, dirty flag); outside a git checkout returns ('unversioned', 0)."""
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=CODE_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=CODE_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unversioned", 0
    return revision, int(bool(status.strip()))


def start_run(db: sqlite3.Connection, command: str, parameters: dict, task_id: str) -> int:
    """Register one batch job; ``task_id`` is a pipeline stage label such as 'S11'."""
    if not isinstance(task_id, str) or re.fullmatch(STAGE_PATTERN, task_id) is None:
        raise ValueError("task_id must be a stage label S followed by two digits")
    revision, dirty = git_state()
    cursor = db.execute(
        "INSERT INTO run(task_id,command,parameters_json,started_at,commit_hash,status,workspace_dirty) "
        "VALUES(?,?,?,?,?,'running',?)",
        (
            task_id,
            command,
            json.dumps(parameters, ensure_ascii=False, sort_keys=True),
            now(),
            revision,
            dirty,
        ),
    )
    db.commit()
    return cursor.lastrowid


def finish_run(
    db: sqlite3.Connection, run_id: int, status: str, counts: dict, error: str | None = None
) -> None:
    db.execute(
        "UPDATE run SET finished_at=?,status=?,counts_json=?,error=? WHERE run_id=?",
        (now(), status, json.dumps(counts, ensure_ascii=False, sort_keys=True), error, run_id),
    )
    db.commit()


def table_counts(db: sqlite3.Connection) -> dict:
    names = [
        r[0]
        for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    return {
        name: db.execute('SELECT count(*) FROM "' + name.replace('"', '""') + '"').fetchone()[0]
        for name in names
    }


DEV_IDS = frozenset(
    """
Q0011 Q0055 Q0086 Q0095 Q0151 Q0199 Q0261 Q0284 Q0308 Q0327
Q0366 Q0389 Q0409 Q0416 Q0449 Q0456 Q0503 Q0539 Q0550 Q0562
Q0656 Q0705 Q0708 Q0755 Q0786 Q0791 Q0796 Q0883 Q0927 Q0992
""".split()
)
PREDICTION_VERSION = "predict_v4_r5"
RETRIEVAL_VERSION = "retrieval_v5"
AGENT_VERSION = "agent_v1_r3"


def load_prediction_config(version: str = PREDICTION_VERSION) -> dict:
    """Single-turn A-F experiment configuration plus the SHA256 of its file."""
    if version != PREDICTION_VERSION:
        raise ValueError(f"Only the final configuration {PREDICTION_VERSION} is released")
    config, digest = load_config_file(version)
    return dict(config, config_sha256=digest)


def load_retrieval_config(path: Path | None = None) -> dict:
    """Read the retrieval settings and bind them to the exact file bytes."""
    if path is not None:
        raw = Path(path).read_bytes()
        config, digest = tomllib.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()
    else:
        config, digest = load_config_file(RETRIEVAL_VERSION)
    if config.get("version") != RETRIEVAL_VERSION or config.get("context_max_chars") != 12000:
        raise ValueError("Unexpected retrieval configuration")
    return {**config, "config_sha256": digest}


def agent_configuration() -> dict:
    """Multi-turn agent configuration; shared settings must equal the single-turn experiment."""
    config, digest = load_config_file(AGENT_VERSION)
    prior = load_prediction_config()
    shared = (
        "model",
        "enable_thinking",
        "thinking_budget",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "questions_sha256",
        "retrieval_config_sha256",
        "bootstrap_seed",
        "block_lengths",
        "n_bootstrap",
        "api_key_env_vars",
        "stream",
        "stream_options",
        "max_retries",
        "concurrency",
        "per_key_concurrency",
        "per_key_min_request_interval_seconds",
        "min_request_interval_seconds",
        "usage_max_completion_tokens",
        "input_cny_per_million",
        "output_cny_per_million",
    )
    if (
        any(k not in config or config[k] != prior[k] for k in shared)
        or config["seed"] != prior["repeat_seeds"][0]
    ):
        raise ValueError("Agent and single-turn experiments differ in a shared setting")
    return dict(config, config_sha256=digest)


def _instant_beijing(value):
    stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("A timezone-aware timestamp is required")
    return stamp.astimezone(BEIJING)


def main_questions() -> list[dict]:
    """The 719 main questions whose text_cutoff is on or after the configured minimum (no reserves)."""
    config = load_retrieval_config()
    raw = (benchmark_root() / "data" / "questions.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != load_prediction_config()["questions_sha256"]:
        raise ValueError("Frozen questions changed")
    minimum = _instant_beijing(config["target_text_cutoff_min"])
    questions = []
    for line in raw.splitlines():
        if not re.match(rb'^\{"question_id": "Q[0-9]{4}", "set": "main",', line):
            continue
        row = json.loads(line)
        cutoff = datetime.fromisoformat(row["publication_interval"]["text_cutoff"])
        attached = cutoff.tzinfo is None or cutoff.utcoffset() is None
        if attached:
            cutoff = cutoff.replace(tzinfo=BEIJING)
        cutoff = _instant_beijing(cutoff)
        if cutoff >= minimum:
            questions.append(
                dict(
                    row,
                    _normalized_text_cutoff=cutoff.isoformat(),
                    _source_timezone_attached=attached,
                )
            )
    ids = {q["question_id"] for q in questions}
    if len(ids) != 719 or len(questions) != 719 or not DEV_IDS < ids:
        raise ValueError("Unexpected main question inventory")
    return sorted(questions, key=lambda item: item["question_id"])


def _file_record(path: Path) -> dict:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return {"size_bytes": size, "sha256": digest.hexdigest()}
