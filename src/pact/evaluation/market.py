"""Build the historical market store and track price adjustments."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pact.corpus.ingestion import asset_path
from pact.serialization import canonical_json
from pact.storage import data_root

MINUTE_MIRROR = "derived/cn_equity_minute_bar_mirror"


HARVEST_DERIVED = "derived/harvest_export_20261130"


def _hash_stream(stream) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(8 * 1024 * 1024):
        size += len(block)
        digest.update(block)
    return size, digest.hexdigest()


def _hash_file(path: Path) -> tuple[int, str]:
    before = path.stat()
    with path.open("rb") as stream:
        result = _hash_stream(stream)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Market asset changed during verification: {path}")
    return result


def _minute_inventory(root: Path, *, expected_manifest_sha256=None) -> tuple[dict, str]:
    """Bind the complete Parquet inventory to one immutable local manifest.

    Enumeration detects unregistered files; it never supplies the input list
    to a reader. Only the manifest's canonical relative paths may be consumed.
    """
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Minute source manifest is missing: {manifest_path}")
    raw = manifest_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_manifest_sha256 is not None and digest != expected_manifest_sha256:
        raise ValueError("Minute source manifest changed after inventory binding")
    files = json.loads(raw)["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError("Minute source manifest has no explicit Parquet inventory")
    for relative in files:
        path = PurePosixPath(relative)
        if (
            path.is_absolute()
            or path.as_posix() != relative
            or "\\" in relative
            or ":" in relative
            or any(part in {".", ".."} for part in path.parts)
            or path.suffix != ".parquet"
        ):
            raise ValueError(f"Unsafe minute manifest entry: {relative}")
    observed = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.suffix.lower() == ".parquet"
    }
    expected = set(files)
    if observed != expected:
        raise ValueError(
            "Minute Parquet inventory differs from manifest: "
            + canonical_json(
                {"missing": sorted(expected - observed), "unexpected": sorted(observed - expected)}
            )
        )
    for relative in files:
        path = root / relative
        if (
            not path.is_file()
            or path.is_symlink()
            or path.is_junction()
            or not path.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError(f"Minute manifest file is not an ordinary contained file: {relative}")
    return files, digest


def _yyyymmdd(value) -> int:
    if isinstance(value, (int, np.integer)):
        value = str(int(value))
    parsed = date.fromisoformat(value) if isinstance(value, str) else value
    return parsed.year * 10000 + parsed.month * 100 + parsed.day


def _ordinals(days) -> np.ndarray:
    return np.array(
        [np.datetime64(date.fromisoformat(str(int(day))), "D").astype(int) for day in days],
        dtype=np.int32,
    )


@dataclass(frozen=True)
class MarketIdentity:
    codes: tuple[str, ...]
    sids: tuple[str, ...]
    sid_int: np.ndarray
    company_keys: tuple[str, ...]
    listing: np.ndarray
    delisting: np.ndarray
    old_codes: dict[str, str]
    change_dates: dict[str, int]
    evidence: tuple[dict, ...] = ()

    def __post_init__(self):
        n = len(self.codes)
        if not n or tuple(sorted(set(self.codes))) != self.codes:
            raise ValueError("Market security IDs must be unique and sorted")
        if (
            len(self.sids) != n
            or self.sid_int.shape != (n,)
            or len(set(self.sids)) != n
            or len(set(map(int, self.sid_int))) != n
            or len(self.company_keys) != n
            or self.listing.shape != (n,)
            or self.delisting.shape != (n,)
            or np.any(self.listing >= self.delisting)
            or np.any(self.sid_int < 0)
        ):
            raise ValueError("Invalid market identity arrays or listing boundary")
        if set(self.old_codes) != set(self.change_dates):
            raise ValueError("Every renamed security requires its exact code-change date")
        if not set(self.old_codes) <= set(self.codes):
            raise ValueError("Code-change mapping contains an unknown stable security")


def resolve_market_identity(
    evidence: list[dict], *, code_changes: dict, boundary_overrides: dict | None = None
) -> MarketIdentity:
    """Resolve with explicit verified boundaries; fail closed on ambiguities.

    code_changes maps current six-digit ID to {old_code, change_date, source}.
    boundary_overrides maps ID to {listing?, delisting?, source}. Sources must
    identify reviewed local evidence. No terminal-date arithmetic is permitted.
    """
    overrides = boundary_overrides or {}
    rows = []
    unresolved = []
    for source in evidence:
        row = dict(source)
        override = overrides.get(row["security_id"], {})
        if override:
            if not override.get("source"):
                raise ValueError("Identity overrides require an evidence source")
            for field in ("listing", "delisting"):
                if field in override:
                    row[field] = int(override[field])
            row["evidence"] = {**row["evidence"], "verified_override": override}
        change = code_changes.get(row["security_id"])
        if row["old_code"]:
            if (
                not change
                or change.get("old_code") != row["old_code"]
                or not change.get("source")
                or not change.get("change_date")
            ):
                unresolved.append(row["security_id"] + ":code_change_date")
            else:
                row["evidence"] = {**row["evidence"], "verified_code_change": change}
        if row["listing"] is None or row["delisting"] is None:
            unresolved.append(row["security_id"] + ":listing_or_delisting")
        rows.append(row)
    if unresolved:
        raise ValueError("Unverified market identity boundaries: " + ", ".join(unresolved))
    return MarketIdentity(
        tuple(r["security_id"] for r in rows),
        tuple(r["sid"] for r in rows),
        np.array([r["sid_int"] for r in rows], dtype=np.int32),
        tuple(r["company_key"] for r in rows),
        np.array([r["listing"] for r in rows], dtype=np.int32),
        np.array([r["delisting"] for r in rows], dtype=np.int32),
        {r["security_id"]: r["old_code"] for r in rows if r["old_code"]},
        {
            r["security_id"]: int(code_changes[r["security_id"]]["change_date"])
            for r in rows
            if r["old_code"]
        },
        tuple(r["evidence"] for r in rows),
    )


@dataclass
class DailyInputs:
    days: np.ndarray
    identity: MarketIdentity
    close: np.ndarray
    volume: np.ndarray
    factor: np.ndarray
    cap: np.ndarray
    pre_close: np.ndarray
    full_day_suspended: np.ndarray
    factor_transition_invalidations: list[dict]


def factor_invalidations(
    days, close, factor, pre_close, *, volume, full_day_suspended, tolerance=1e-3
) -> list[dict]:
    """Adjacent actual trading rows: |P_t F_t/P_prev F_prev - P_t/pre_t|.

    Missing inputs are not filled or turned into detected discontinuities.
    The recorded pair delimits just the unsupported adjustment transition.
    Actual trading requires positive daily volume/close and no full-day S row.
    A trading row with missing factor stays in sequence; it is not skipped to
    make a different pair appear adjacent.
    """
    result = []
    for col in range(close.shape[1]):
        observed = np.flatnonzero(
            np.isfinite(close[:, col])
            & (close[:, col] > 0)
            & np.isfinite(volume[:, col])
            & (volume[:, col] > 0)
            & ~full_day_suspended[:, col]
        )
        before, after = observed[:-1], observed[1:]
        valid = (
            np.isfinite(factor[before, col])
            & (factor[before, col] > 0)
            & np.isfinite(factor[after, col])
            & (factor[after, col] > 0)
            & np.isfinite(pre_close[after, col])
            & (pre_close[after, col] > 0)
        )
        before, after = before[valid], after[valid]
        discrepancy = np.abs(
            close[after, col] * factor[after, col] / (close[before, col] * factor[before, col])
            - close[after, col] / pre_close[after, col]
        )
        for b, a in zip(before[discrepancy > tolerance], after[discrepancy > tolerance]):
            result.append({"column": col, "before_date": int(days[b]), "after_date": int(days[a])})
    return result


def load_daily_inputs(days, identity: MarketIdentity, harvest: Path | None = None) -> DailyInputs:
    harvest = harvest or asset_path("data", HARVEST_DERIVED)
    days = np.asarray(days, dtype=np.int32)
    if days.ndim != 1 or not len(days) or np.any(days[1:] <= days[:-1]):
        raise ValueError("Market days must be nonempty, strictly increasing")
    ordinal = _ordinals(days)
    fields = ("close", "volume_lots", "adj_factor", "circ_mv_cny_10k", "pre_close")
    arrays = {field: np.full((len(days), len(identity.codes)), np.nan) for field in fields}
    seen = np.zeros((len(days), len(identity.codes)), dtype=bool)
    lookup = pa.array(identity.sids)
    for batch in pq.ParquetFile(harvest / "equity_daily.parquet").iter_batches(
        batch_size=262144, columns=["trade_date", "sid", *fields]
    ):
        day = batch["trade_date"].cast(pa.int32()).to_numpy(zero_copy_only=False)
        di = np.searchsorted(ordinal, day)
        col = (
            pc.index_in(batch["sid"], value_set=lookup).fill_null(-1).to_numpy(zero_copy_only=False)
        )
        valid = (di < len(days)) & (col >= 0)
        valid &= ordinal[np.minimum(di, len(days) - 1)] == day
        di, ci = di[valid], col[valid]
        flat = di * len(identity.codes) + ci
        if len(np.unique(flat)) != len(flat) or np.any(seen[di, ci]):
            raise ValueError("Duplicate daily security/date key")
        seen[di, ci] = True
        for field in fields:
            arrays[field][di, ci] = batch[field].to_numpy(zero_copy_only=False)[valid]
    suspended = np.zeros(seen.shape, dtype=bool)
    for batch in pq.ParquetFile(harvest / "equity_suspension_daily.parquet").iter_batches(
        columns=["trade_date", "sid", "suspend_type", "suspend_timing"]
    ):
        day = batch["trade_date"].cast(pa.int32()).to_numpy(zero_copy_only=False)
        di = np.searchsorted(ordinal, day)
        col = (
            pc.index_in(batch["sid"], value_set=lookup).fill_null(-1).to_numpy(zero_copy_only=False)
        )
        is_full = (
            pc.and_(pc.equal(batch["suspend_type"], "S"), pc.is_null(batch["suspend_timing"]))
            .fill_null(False)
            .to_numpy(zero_copy_only=False)
        )
        valid = (di < len(days)) & (col >= 0) & is_full
        valid &= ordinal[np.minimum(di, len(days) - 1)] == day
        suspended[di[valid], col[valid]] = True
    arrays["circ_mv_cny_10k"][~(arrays["volume_lots"] > 0) | suspended] = np.nan
    return DailyInputs(
        days,
        identity,
        arrays["close"],
        arrays["volume_lots"],
        arrays["adj_factor"],
        arrays["circ_mv_cny_10k"],
        arrays["pre_close"],
        suspended,
        factor_invalidations(
            days,
            arrays["close"],
            arrays["adj_factor"],
            arrays["pre_close"],
            volume=arrays["volume_lots"],
            full_day_suspended=suspended,
        ),
    )


def assemble_minute_day(
    table: pa.Table, daily: DailyInputs, di: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build one full grid, preserving no-record NaN and recorded zero volume."""
    n = len(daily.identity.codes)
    grid = np.full((2, 240, n), np.nan, dtype=np.float64)
    sid_column = table["sid_int"]
    if sid_column.null_count or not pa.types.is_integer(sid_column.type):
        raise ValueError("Minute source sid_int must be nonnegative integers")
    sid = sid_column.to_numpy(zero_copy_only=False)
    if np.any(sid < 0):
        raise ValueError("Minute source sid_int must be nonnegative integers")
    lookup = np.full(int(max(daily.identity.sid_int)) + 1, -1, dtype=np.int32)
    lookup[daily.identity.sid_int] = np.arange(n)
    cols = np.full(len(sid), -1, dtype=np.int32)
    mapped = sid < len(lookup)
    cols[mapped] = lookup[sid[mapped]]
    in_scope = cols >= 0
    table = table.filter(pa.array(in_scope))
    cols = cols[in_scope]
    bar_column = table["bar"]
    if bar_column.null_count or not pa.types.is_integer(bar_column.type):
        raise ValueError("Minute source bar must be integers in 0..240")
    raw_bar = bar_column.to_numpy(zero_copy_only=False)
    if np.any((raw_bar < 0) | (raw_bar > 240)):
        raise ValueError("Minute source bar lies outside 0..240")
    valid = raw_bar >= 1
    bars, cols = raw_bar[valid] - 1, cols[valid]
    flat = bars.astype(np.int64) * n + cols
    if len(np.unique(flat)) != len(flat):
        raise ValueError("Duplicate minute security/bar key")
    if "time" in table.column_names:
        epoch_ms = table["time"].cast(pa.int64()).to_numpy(zero_copy_only=False)[valid]
        beijing_minute = ((epoch_ms // 60000 + 480) % 1440).astype(int)
        expected = np.where(bars < 120, 571 + bars, 781 + bars - 120)
        expected_date = int(_ordinals([daily.days[di]])[0])
        if np.any(beijing_minute != expected) or np.any(
            (epoch_ms // 60000 + 480) // 1440 != expected_date
        ):
            raise ValueError("Minute timestamps disagree with raw-bar grid")
    grid[0, bars, cols] = table["close"].to_numpy(zero_copy_only=False)[valid]
    grid[1, bars, cols] = table["volume"].to_numpy(zero_copy_only=False)[valid]
    verified = (
        np.isfinite(grid[0, 239])
        & (daily.volume[di] > 0)
        & (daily.close[di] > 0)
        & ~daily.full_day_suspended[di]
        & (np.abs(grid[0, 239] - daily.close[di]) <= 1e-3)
    )
    grid.flags.writeable = False
    verified.flags.writeable = False
    return grid, verified


class MinuteReader:
    """Read only row groups covering a day; reuse immutable per-day mmap files."""

    def __init__(
        self,
        daily: DailyInputs,
        *,
        minute_root: Path | None = None,
        cache_root: Path | None = None,
        source_fingerprint: str | None = None,
        cache_days: int = 16,
    ):
        self.daily = daily
        self.root = minute_root or asset_path("data", MINUTE_MIRROR)
        self.cache_root = cache_root
        self.cache_days = cache_days
        if cache_days < 1:
            raise ValueError("cache_days must be positive")
        self.cache = OrderedDict()
        self.verified_cache_files = set()
        self.files = {}
        self.groups = {}
        self.ordinals = _ordinals(daily.days)
        manifest_files, self.manifest_digest = _minute_inventory(self.root)
        self.source_relative_paths = tuple(sorted(manifest_files))
        for relative in self.source_relative_paths:
            path = self.root / relative
            file = pq.ParquetFile(path)
            self.files[path] = file
            column = file.schema_arrow.names.index("trade_date")
            for rg in range(file.num_row_groups):
                stats = file.metadata.row_group(rg).column(column).statistics
                if stats is None or not stats.has_min_max:
                    raise ValueError(f"Minute row group lacks date statistics: {path}:{rg}")
                start = np.searchsorted(daily.days, _yyyymmdd(stats.min))
                end = np.searchsorted(daily.days, _yyyymmdd(stats.max), side="right")
                for di in range(start, end):
                    self.groups.setdefault(di, []).append((path, rg))
        if cache_root is not None:
            if not source_fingerprint:
                raise ValueError("Persistent minute caches require verified source fingerprints")
            base = data_root().resolve()
            if not cache_root.resolve().is_relative_to(base / "derived" / "market_inputs"):
                raise ValueError("Minute cache must stay in data derived/market_inputs")
            cache_root.mkdir(parents=True, exist_ok=True)
            manifest = {
                "format": "float64_raw_bar_1_240_v1",
                "source": source_fingerprint,
                "codes": daily.identity.codes,
                "sid_int": daily.identity.sid_int.tolist(),
            }
            manifest_bytes = canonical_json(manifest).encode("utf-8")
            destination = cache_root / "manifest.json"
            if destination.exists():
                if destination.read_bytes() != manifest_bytes:
                    raise ValueError("Immutable minute cache manifest disagrees")
            else:
                with destination.open("xb") as stream:
                    stream.write(manifest_bytes)

    def day(self, di: int) -> tuple[np.ndarray, np.ndarray]:
        di = int(di)
        if di < 0 or di >= len(self.daily.days):
            raise IndexError(di)
        if di in self.cache:
            self.cache.move_to_end(di)
            return self.cache[di]
        _minute_inventory(self.root, expected_manifest_sha256=self.manifest_digest)
        day = int(self.daily.days[di])
        target = self.cache_root / f"{day}.npy" if self.cache_root else None
        if target is not None and target.exists():
            checksum = target.with_suffix(".sha256")
            if target not in self.verified_cache_files:
                if not checksum.is_file():
                    raise ValueError(f"Unfinished minute cache has no checksum: {target}")
                expected_file = json.loads(checksum.read_text(encoding="utf-8"))
                if _hash_file(target) != (expected_file["bytes"], expected_file["sha256"]):
                    raise ValueError(f"Minute cache checksum mismatch: {target}")
                self.verified_cache_files.add(target)
            grid = np.load(target, mmap_mode="r", allow_pickle=False)
            expected = (2, 240, len(self.daily.identity.codes))
            if grid.shape != expected or grid.dtype != np.dtype("float64"):
                raise ValueError(f"Corrupt minute day cache: {target}")
            verified = (
                np.isfinite(grid[0, 239])
                & (self.daily.volume[di] > 0)
                & (self.daily.close[di] > 0)
                & ~self.daily.full_day_suspended[di]
                & (np.abs(grid[0, 239] - self.daily.close[di]) <= 1e-3)
            )
        else:
            slices = []
            for path, group in self.groups.get(di, []):
                table = self.files[path].read_row_group(
                    group, columns=["trade_date", "time", "bar", "sid_int", "close", "volume"]
                )
                mask = pc.equal(table["trade_date"].cast(pa.int32()), int(self.ordinals[di]))
                slices.append(table.filter(mask))
            if slices:
                grid, verified = assemble_minute_day(pa.concat_tables(slices), self.daily, di)
            else:
                grid = np.full((2, 240, len(self.daily.identity.codes)), np.nan)
                verified = np.zeros(len(self.daily.identity.codes), dtype=bool)
            if target is not None:
                with target.open("xb") as stream:
                    np.save(stream, grid, allow_pickle=False)
                size, digest = _hash_file(target)
                with target.with_suffix(".sha256").open("x", encoding="utf-8") as stream:
                    stream.write(canonical_json({"bytes": size, "sha256": digest}))
                self.verified_cache_files.add(target)
                grid = np.load(target, mmap_mode="r", allow_pickle=False)
        grid.flags.writeable = False
        verified.flags.writeable = False
        self.cache[di] = (grid, verified)
        while len(self.cache) > self.cache_days:
            self.cache.popitem(last=False)
        return self.cache[di]


class _MinuteArray:
    def __init__(self, reader: MinuteReader, field: int):
        self.reader, self.field = reader, field
        self.shape = (len(reader.daily.days), 240, len(reader.daily.identity.codes))
        self.dtype = np.dtype("float64")

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return self.reader.day(key)[0][self.field]
        day, *tail = key
        return self.reader.day(day)[0][(self.field, *tail)]


class _VerifiedArray:
    def __init__(self, reader: MinuteReader):
        self.reader = reader
        self.shape = (len(reader.daily.days), len(reader.daily.identity.codes))
        self.dtype = np.dtype("bool")

    def __getitem__(self, key):
        if isinstance(key, tuple):
            day, col = key
            return self.reader.day(day)[1][col]
        return self.reader.day(key)[1]


def build_market_store(
    daily: DailyInputs,
    *,
    minute_root: Path | None = None,
    cache_root: Path | None = None,
    source_fingerprint: str | None = None,
    cache_days=16,
) -> dict:
    """Same contract as newsimpact.make_price_store, with lazy minute arrays."""
    reader = MinuteReader(
        daily,
        minute_root=minute_root,
        cache_root=cache_root,
        source_fingerprint=source_fingerprint,
        cache_days=cache_days,
    )
    identity = daily.identity
    return {
        "days": daily.days,
        "idx": {int(day): i for i, day in enumerate(daily.days)},
        "codes": list(identity.codes),
        "close": _MinuteArray(reader, 0),
        "volume": _MinuteArray(reader, 1),
        "close_verified": _VerifiedArray(reader),
        "factor": daily.factor,
        "cap": daily.cap,
        "listing": identity.listing,
        "delisting": identity.delisting,
        "old_codes": dict(identity.old_codes),
        "change_dates": dict(identity.change_dates),
        "invalid": None,
        "factor_transition_invalidations": daily.factor_transition_invalidations,
        "weight_invalidation_reasons": {},
        "endpoint_price_policy": "recent_5m",
        "require_verified_close": True,
        "market_universe_policy": "ex_ante_verified",
        "minute_reader": reader,
        "company_keys": list(identity.company_keys),
    }
