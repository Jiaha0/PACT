"""Record usage and verify cached responses against request hashes."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path, PurePosixPath

from pact.storage import data_root


@dataclass(frozen=True)
class LLMResponse:
    status_code: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)
    input_tokens: int | None = None
    output_tokens: int | None = None


class CacheIntegrityError(ValueError):
    """An existing file or ledger entry cannot be adopted without alteration."""


class PendingCallError(RuntimeError):
    """A previous call may have reached the provider; do not repeat it."""


class LLMCallFailed(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(f"{result['status']}: {result['error']}")


def _json(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path(relative: str) -> Path:
    parts = PurePosixPath(relative)
    if (
        parts.is_absolute()
        or ".." in parts.parts
        or "\\" in relative
        or parts.parts[:2] != ("cache", "llm")
        or ":" in relative
    ):
        raise CacheIntegrityError("Unsafe LLM cache path")
    root = data_root()
    path = root
    for part in parts.parts:
        path = path / part
        if path.is_symlink() or path.is_junction():
            raise CacheIntegrityError("LLM cache cannot contain links")
    if not path.resolve().is_relative_to(root):
        raise CacheIntegrityError("LLM cache escaped the data root")
    return path


def _write(relative: str, payload: bytes) -> None:
    path = _path(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise CacheIntegrityError(f"Immutable LLM cache differs: {relative}")
        return
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        import os

        os.fsync(stream.fileno())


def _read_json(relative: str):
    payload = _path(relative).read_bytes()
    try:
        value = json.loads(payload)
        if _json(value) != payload:
            raise ValueError("noncanonical JSON")
    except (ValueError, UnicodeError, TypeError) as exc:
        raise CacheIntegrityError(f"Invalid cache JSON: {relative}") from exc
    return value, payload


def _price(value):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Token price must be a nonnegative finite decimal")
    price = Decimal(str(value))
    if not price.is_finite() or price < 0:
        raise ValueError("Token price must be a nonnegative finite decimal")
    return str(price)


def _tokens(value):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("Token usage must be a nonnegative integer or unknown")
    return value


def _parse_response(body):
    def reject_constant(value):
        raise ValueError(f"Non-JSON numeric constant: {value}")

    return json.loads(body.decode("utf-8"), parse_constant=reject_constant)


def _pricing_tiers(value):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("Pricing tiers must be a nonempty ordered list")
    result, previous = [], 0
    for index, tier in enumerate(value):
        if not isinstance(tier, dict) or set(tier) != {
            "max_input_tokens",
            "input_cny_per_million",
            "output_cny_per_million",
        }:
            raise ValueError("Invalid pricing tier fields")
        upper = tier["max_input_tokens"]
        if upper is None:
            if index != len(value) - 1:
                raise ValueError("Only the final pricing tier may be unbounded")
        elif type(upper) is not int or upper <= previous:
            raise ValueError("Pricing tier upper bounds must strictly increase")
        rates = {
            name: _price(tier[name]) for name in ("input_cny_per_million", "output_cny_per_million")
        }
        if any(rate is None for rate in rates.values()):
            raise ValueError("Every pricing tier requires both known prices")
        result.append({"max_input_tokens": upper, **rates})
        previous = upper
    return result


def _pricing_schedule(value):
    required = {"busy_start", "busy_end", "utc_offset_minutes", "busy_tiers", "idle_tiers"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("Invalid time-of-day pricing schedule fields")
    for key in ("busy_start", "busy_end"):
        if not isinstance(value[key], str) or not re.fullmatch(
            r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value[key]
        ):
            raise ValueError("Pricing schedule boundaries must be HH:MM")
    if value["busy_start"] == value["busy_end"]:
        raise ValueError("Pricing busy period must have distinct boundaries")
    offset = value["utc_offset_minutes"]
    if type(offset) is not int or not -840 <= offset <= 840:
        raise ValueError("Invalid pricing schedule UTC offset")
    return {
        **value,
        "busy_tiers": _pricing_tiers(value["busy_tiers"]),
        "idle_tiers": _pricing_tiers(value["idle_tiers"]),
    }


def _response_rates(pricing, response):
    tiers = pricing.get("tiers")
    schedule = pricing.get("schedule")
    if schedule is not None:
        stamp = response.headers.get("x-pitkg-response-completed-at")
        if not isinstance(stamp, str):
            return None, None
        try:
            completed = datetime.fromisoformat(stamp)
            if completed.tzinfo is None:
                return None, None
            local = completed.astimezone(
                timezone(timedelta(minutes=schedule["utc_offset_minutes"]))
            )
        except (ValueError, OverflowError):
            return None, None
        minute = local.strftime("%H:%M")
        start, end = schedule["busy_start"], schedule["busy_end"]
        busy = start <= minute < end if start < end else minute >= start or minute < end
        tiers = schedule["busy_tiers" if busy else "idle_tiers"]
    if tiers is not None:
        if response.input_tokens is None:
            return None, None
        tier = next(
            (
                row
                for row in tiers
                if row["max_input_tokens"] is None
                or response.input_tokens <= row["max_input_tokens"]
            ),
            None,
        )
        if tier is None:
            return None, None
        return tier["input_cny_per_million"], tier["output_cny_per_million"]
    return pricing["input_cny_per_million"], pricing["output_cny_per_million"]


def _cost(pricing, response):
    quantities = (response.input_tokens, response.output_tokens)
    rates = _response_rates(pricing, response)
    if any(value is None for value in (*quantities, *rates)):
        return None
    return float(
        sum(Decimal(n) * Decimal(p) for n, p in zip(quantities, rates)) / Decimal(1_000_000)
    )


def _response_json(response: LLMResponse) -> dict:
    if not isinstance(response, LLMResponse):
        raise TypeError("Transport must return LLMResponse")
    if type(response.status_code) is not int or not 100 <= response.status_code <= 599:
        raise ValueError("Invalid HTTP status")
    if not isinstance(response.body, bytes):
        raise TypeError("Response body must preserve raw bytes")
    if not isinstance(response.headers, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in response.headers.items()
    ):
        raise TypeError("Response headers must be a string mapping")
    return {
        "status_code": response.status_code,
        "headers": response.headers,
        "body_base64": base64.b64encode(response.body).decode("ascii"),
        "body_sha256": _sha(response.body),
        "body_byte_count": len(response.body),
        "input_tokens": _tokens(response.input_tokens),
        "output_tokens": _tokens(response.output_tokens),
    }


def _response_from_json(value) -> LLMResponse:
    try:
        body = base64.b64decode(value["body_base64"], validate=True)
        response = LLMResponse(
            value["status_code"],
            body,
            value["headers"],
            value["input_tokens"],
            value["output_tokens"],
        )
        if _response_json(response) != value:
            raise ValueError("response body/hash metadata differs")
        return response
    except (KeyError, ValueError, TypeError) as exc:
        raise CacheIntegrityError("Invalid raw response envelope") from exc


def _lookup(db, digest):
    cursor = db.execute("SELECT * FROM llm_call WHERE request_sha256=?", (digest,))
    row = cursor.fetchone()
    return dict(zip((column[0] for column in cursor.description), row)) if row else None


def _insert_pending(db, record):
    names = tuple(record)
    db.execute(
        f"INSERT INTO llm_call({','.join(names)}) VALUES({','.join('?' for _ in names)})",
        tuple(record[name] for name in names),
    )
    db.commit()


def _restore_pending(db, start):
    existing = _lookup(db, start["request_sha256"])
    if existing is None:
        _insert_pending(db, start)
        existing = _lookup(db, start["request_sha256"])
    final_fields = {
        "status",
        "http_status",
        "error",
        "response_cache_path",
        "response_sha256",
        "response_byte_count",
        "outcome_sha256",
        "input_tokens",
        "output_tokens",
        "cost_cny",
        "finished_at",
    }
    if any(existing[name] != value for name, value in start.items() if name not in final_fields):
        raise CacheIntegrityError("Call ledger differs from its immutable start record")
    return existing


def _make_outcome(
    start,
    started_sha,
    response,
    response_bytes,
    response_path,
    validator,
    transport_error=None,
    response_parser=None,
):
    record = dict(start)
    record["finished_at"] = _now()
    if transport_error is not None:
        record.update(
            status="timeout" if isinstance(transport_error, TimeoutError) else "transport_error",
            error=f"{type(transport_error).__name__}: {transport_error}",
        )
    else:
        record.update(
            http_status=response.status_code,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            response_cache_path=response_path,
            response_sha256=_sha(response_bytes),
            response_byte_count=len(response_bytes),
        )
        record["cost_cny"] = _cost(json.loads(start["pricing_json"]), response)
        if not 200 <= response.status_code < 300:
            record.update(status="http_error", error=f"HTTP {response.status_code}")
        else:
            try:
                value = (response_parser or _parse_response)(response.body)
            except (ValueError, UnicodeError) as exc:
                record.update(status="json_error", error=f"{type(exc).__name__}: {exc}")
            else:
                try:
                    if validator is not None and validator(value) is False:
                        raise ValueError("Response schema validator rejected the output")
                except Exception as exc:
                    record.update(status="schema_error", error=f"{type(exc).__name__}: {exc}")
                else:
                    record["status"] = "success"
    return {"format_version": 1, "started_sha256": started_sha, "record": record}


def _finish(db, start, started_sha, outcome, response, response_bytes):
    record = outcome.get("record")
    if (
        outcome.get("format_version") != 1
        or outcome.get("started_sha256") != started_sha
        or not isinstance(record, dict)
        or set(record) != set(start)
    ):
        raise CacheIntegrityError("Outcome differs from the immutable start record")
    if record["status"] not in {
        "success",
        "http_error",
        "timeout",
        "transport_error",
        "json_error",
        "schema_error",
    }:
        raise CacheIntegrityError("Invalid terminal call status")
    if not record["finished_at"] or record["request_sha256"] != start["request_sha256"]:
        raise CacheIntegrityError("Incomplete or mismatched call outcome")
    immutable = {
        "request_sha256",
        "task_id",
        "run_id",
        "stage",
        "model",
        "parameters_json",
        "prompt_version",
        "pricing_json",
        "price_version",
        "request_cache_path",
        "request_byte_count",
        "outcome_cache_path",
        "started_at",
    }
    if any(record[name] != start[name] for name in immutable):
        raise CacheIntegrityError("Outcome changed immutable call provenance")
    if response is None:
        if record["status"] not in {"timeout", "transport_error"} or any(
            record[key] is not None
            for key in (
                "response_sha256",
                "response_cache_path",
                "response_byte_count",
                "input_tokens",
                "output_tokens",
                "cost_cny",
                "http_status",
            )
        ):
            raise CacheIntegrityError("Missing recorded response")
    elif (
        record["response_sha256"] != _sha(response_bytes)
        or record["response_byte_count"] != len(response_bytes)
        or record["response_cache_path"]
        != start["request_cache_path"].removesuffix("request.json") + "response.json"
        or record["http_status"] != response.status_code
        or record["input_tokens"] != response.input_tokens
        or record["output_tokens"] != response.output_tokens
        or record["cost_cny"] != _cost(json.loads(start["pricing_json"]), response)
        or (record["status"] == "http_error") != (not 200 <= response.status_code < 300)
    ):
        raise CacheIntegrityError("Saved response differs from its outcome")
    payload = _json(outcome)
    _write(start["outcome_cache_path"], payload)
    final = {**record, "outcome_sha256": _sha(payload)}
    existing = _restore_pending(db, start)
    if existing["status"] == "pending":
        columns = tuple(final)
        db.execute(
            f"UPDATE llm_call SET {','.join(name + '=?' for name in columns)} WHERE call_id=? AND status='pending'",
            (*[final[name] for name in columns], existing["call_id"]),
        )
        db.commit()
    elif any(existing[name] != value for name, value in final.items()):
        raise CacheIntegrityError("Terminal ledger differs from immutable outcome")
    return _lookup(db, start["request_sha256"])


def _result(record, response, cache_hit, response_parser=None):
    result = {
        **record,
        "cache_hit": cache_hit,
        "response": response,
        "value": (response_parser or _parse_response)(response.body)
        if record["status"] == "success"
        else None,
    }
    if record["status"] != "success":
        raise LLMCallFailed(result)
    return result


def execute_cached_call(
    db,
    *,
    run_id,
    task_id,
    stage,
    model,
    parameters,
    prompt_version,
    request,
    transport,
    validator=None,
    price_version=None,
    input_price_per_million_cny=None,
    output_price_per_million_cny=None,
    pricing_tiers=None,
    pricing_schedule=None,
    response_parser=None,
):
    """Execute once or return the first immutable outcome, without any retries.

    ``transport`` receives canonical request bytes. ``validator`` must raise an
    ordinary exception or return False for invalid output.
    Prices are CNY per million tokens. Missing usage or prices yield NULL cost.
    Cached requests retain their original run/stage/prices, even on later runs.
    Optional length tiers select one whole-request rate using actual input
    usage. Optional clock schedules additionally use the retained response
    completion timestamp; missing usage/time leaves the cost unknown.
    A response_parser may decode a provider's raw SSE stream; raw cache bytes
    stay unchanged and the same parser is used on cache recovery and replay.
    """
    if db.in_transaction:
        raise ValueError("Call accounting requires an independent committed transaction")
    if not isinstance(task_id, str) or not re.fullmatch(r"S[0-9]{2}", task_id):
        raise ValueError("Invalid task id")
    if any(
        not isinstance(value, str) or not value.strip() for value in (stage, model, prompt_version)
    ):
        raise ValueError("Stage, selected model and prompt version must be explicit")
    if not isinstance(parameters, dict) or not isinstance(request, dict):
        raise TypeError("Request and parameters must be JSON objects")
    if response_parser is not None and not callable(response_parser):
        raise TypeError("Response parser must be callable")
    owner = db.execute("SELECT task_id FROM run WHERE run_id=?", (run_id,)).fetchone()
    if owner is None or owner[0] != task_id:
        raise ValueError("Call must belong to an existing run of the same task")
    pricing = {
        "input_cny_per_million": _price(input_price_per_million_cny),
        "output_cny_per_million": _price(output_price_per_million_cny),
    }
    if pricing_tiers is not None and pricing_schedule is not None:
        raise ValueError("Choose length tiers or a clock schedule, not both")
    if pricing_tiers is not None:
        pricing["tiers"] = _pricing_tiers(pricing_tiers)
    if pricing_schedule is not None:
        pricing["schedule"] = _pricing_schedule(pricing_schedule)
    if any(value is not None for value in pricing.values()) and (
        not isinstance(price_version, str) or not price_version.strip()
    ):
        raise ValueError("Known token prices require an explicit price version")
    payload = _json(
        {
            "model": model,
            "parameters": parameters,
            "prompt_version": prompt_version,
            "request": request,
        }
    )
    preflight = getattr(transport, "validate_request", None)
    if preflight is not None:
        if not callable(preflight):
            raise ValueError("Transport request validator must be callable")
        preflight(payload)
    digest = _sha(payload)
    directory = f"cache/llm/{digest[:2]}/{digest}"
    started_path, response_path = directory + "/started.json", directory + "/response.json"
    request_path, outcome_path = directory + "/request.json", directory + "/outcome.json"
    existing = _lookup(db, digest)
    if _path(started_path).exists():
        start, started_bytes = _read_json(started_path)
        if (
            start.get("request_sha256") != digest
            or start.get("request_cache_path") != request_path
            or start.get("outcome_cache_path") != outcome_path
            or start.get("request_byte_count") != len(payload)
            or start.get("model") != model
            or start.get("parameters_json") != _json(parameters).decode()
            or start.get("prompt_version") != prompt_version
            or start.get("status") != "pending"
            or any(
                start.get(key) is not None
                for key in (
                    "finished_at",
                    "outcome_sha256",
                    "input_tokens",
                    "output_tokens",
                    "cost_cny",
                    "http_status",
                    "error",
                    "response_cache_path",
                    "response_sha256",
                    "response_byte_count",
                )
            )
            or _path(request_path).read_bytes() != payload
        ):
            raise CacheIntegrityError("Cached request differs from its request hash")
        existing = _restore_pending(db, start)
        response = response_bytes = None
        if _path(response_path).exists():
            envelope, response_bytes = _read_json(response_path)
            response = _response_from_json(envelope)
        if _path(outcome_path).exists():
            outcome, outcome_bytes = _read_json(outcome_path)
            if existing["outcome_sha256"] is not None and existing["outcome_sha256"] != _sha(
                outcome_bytes
            ):
                raise CacheIntegrityError("Recorded outcome hash changed")
        elif existing["status"] != "pending":
            raise CacheIntegrityError("Terminal call lost its outcome cache")
        elif response is not None:
            outcome = _make_outcome(
                start,
                _sha(started_bytes),
                response,
                response_bytes,
                response_path,
                validator,
                response_parser=response_parser,
            )
        else:
            raise PendingCallError(
                f"Unknown outcome for {digest}; automatic retransmission is forbidden"
            )
        final = _finish(db, start, _sha(started_bytes), outcome, response, response_bytes)
        return _result(final, response, True, response_parser)
    if existing is not None or any(
        _path(p).exists() for p in (request_path, response_path, outcome_path)
    ):
        raise CacheIntegrityError("Ledger/cache split has no immutable start record")
    if not callable(transport):
        raise ValueError("An explicit transport is required")
    start = dict(
        request_sha256=digest,
        task_id=task_id,
        run_id=run_id,
        stage=stage,
        model=model,
        parameters_json=_json(parameters).decode(),
        prompt_version=prompt_version,
        pricing_json=_json(pricing).decode(),
        price_version=price_version,
        input_tokens=None,
        output_tokens=None,
        cost_cny=None,
        status="pending",
        http_status=None,
        error=None,
        request_cache_path=request_path,
        request_byte_count=len(payload),
        response_cache_path=None,
        response_sha256=None,
        response_byte_count=None,
        outcome_cache_path=outcome_path,
        outcome_sha256=None,
        started_at=_now(),
        finished_at=None,
    )
    started_bytes = _json(start)
    _write(started_path, started_bytes)
    _write(request_path, payload)
    _insert_pending(db, start)
    response = response_bytes = None
    try:
        response = transport(payload)
        envelope = _response_json(response)
    except Exception as exc:
        outcome = _make_outcome(
            start,
            _sha(started_bytes),
            None,
            None,
            response_path,
            validator,
            exc,
            response_parser=response_parser,
        )
        response = None
    else:
        response_bytes = _json(envelope)
        _write(response_path, response_bytes)
        outcome = _make_outcome(
            start,
            _sha(started_bytes),
            response,
            response_bytes,
            response_path,
            validator,
            response_parser=response_parser,
        )
    final = _finish(db, start, _sha(started_bytes), outcome, response, response_bytes)
    return _result(final, response, False, response_parser)
