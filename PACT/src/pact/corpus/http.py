"""HTTP transport and response checks for primary disclosure sources."""

from __future__ import annotations

import math
import re
import threading
import time as _time_module
import tomllib
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from pact.corpus.normalization import normalize_attachment_url

OFFICIAL_DOMAINS = {"www.cninfo.com.cn", "static.cninfo.com.cn"}


QUERY_PATH = "/new/hisAnnouncement/query"


ORG_LOOKUP_PATH = "/new/information/topSearch/query"


@dataclass(frozen=True)
class HttpRequest:
    method: str
    url: str
    headers: dict[str, str]
    body: bytes | None


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: dict[str, str]
    body: bytes
    url: str
    restricted: bool = False


@dataclass(frozen=True)
class Attempt:
    request: HttpRequest
    response: HttpResponse | None
    started_at: str
    finished_at: str
    attempt_number: int
    retry_index: int
    redirect_index: int
    failed: bool
    restricted: bool
    error: str | None
    stop_reason: str | None
    context: dict
    start_token: object = None


class FetchError(RuntimeError):
    def __init__(self, message, last_response=None):
        super().__init__(message)
        self.last_response = last_response


class FetchStopped(FetchError):
    """The shared batch gate is closed; no further request may be issued."""


class PartialReadError(HTTPException):
    """A failed body read with observed status, headers and bytes preserved."""

    def __init__(self, response, cause):
        self.response = response
        super().__init__(f"{type(cause).__name__}: {cause}")


def _positive_number(value, label):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{label} must be a finite positive number")


def validate_fetch_config(config):
    if config.get("version") != "fetch_v1":
        raise ValueError("Unsupported fetch configuration version")
    http, stop, restriction, domains = (
        config[key] for key in ("http", "stop", "restriction", "domains")
    )
    if set(domains) != OFFICIAL_DOMAINS:
        raise ValueError("Configuration must define exactly the two official domains")
    agent = http["user_agent"]
    if (
        not isinstance(agent, str)
        or not agent.strip()
        or not agent.isascii()
        or any(ord(c) < 32 for c in agent)
    ):
        raise ValueError("user_agent must be a nonempty printable ASCII identifier")
    _positive_number(http["timeout_seconds"], "timeout_seconds")
    for field in ("max_response_bytes",):
        if type(http[field]) is not int or http[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if type(http["max_redirects"]) is not int or http["max_redirects"] < 0:
        raise ValueError("max_redirects must be a nonnegative integer")
    if not isinstance(http["retry_statuses"], list) or any(
        type(code) is not int or code not in {408, 500, 502, 503, 504}
        for code in http["retry_statuses"]
    ):
        raise ValueError("retry_statuses may contain only transient HTTP failures, never 403/429")
    if (
        type(stop["consecutive_failures"]) is not int
        or stop["consecutive_failures"] != 20
        or type(stop["recent_requests"]) is not int
        or stop["recent_requests"] != 200
        or isinstance(stop["restricted_rate"], bool)
        or stop["restricted_rate"] != 0.05
    ):
        raise ValueError(
            "Stop gates must be 20 consecutive failures and over 5% of the latest 200 attempts"
        )
    if (
        type(restriction["sample_bytes"]) is not int
        or not 0 < restriction["sample_bytes"] <= http["max_response_bytes"]
    ):
        raise ValueError("restriction.sample_bytes must fit within max_response_bytes")
    if (
        not isinstance(restriction["markers"], list)
        or not restriction["markers"]
        or any(not isinstance(item, str) or not item for item in restriction["markers"])
    ):
        raise ValueError("restriction.markers must be a nonempty list of nonempty strings")
    for domain, policy in domains.items():
        if type(policy["max_workers"]) is not int or not 1 <= policy["max_workers"] <= 2:
            raise ValueError(f"{domain}: max_workers must be 1 or 2")
        _positive_number(policy["min_interval_seconds"], "min_interval_seconds")
        if policy["min_interval_seconds"] < 1:
            raise ValueError(f"{domain}: request interval must be at least one second")
        if type(policy["max_retries"]) is not int or not 0 <= policy["max_retries"] <= 3:
            raise ValueError(f"{domain}: max_retries must be between 0 and 3")
        for field in ("backoff_initial_seconds", "backoff_multiplier", "backoff_max_seconds"):
            _positive_number(policy[field], field)
        if (
            policy["backoff_multiplier"] <= 1
            or policy["backoff_max_seconds"] < policy["backoff_initial_seconds"]
        ):
            raise ValueError(
                f"{domain}: backoff must increase exponentially up to its configured ceiling"
            )
    return config


def load_fetch_config(path: Path) -> dict:
    with Path(path).open("rb") as stream:
        return validate_fetch_config(tomllib.load(stream))


def validate_target(method: str, url: str) -> str:
    """Return the domain only for an explicitly permitted method and URL shape."""
    if (
        method not in {"GET", "POST"}
        or not isinstance(url, str)
        or url != url.strip()
        or any(ord(c) < 32 for c in url)
    ):
        raise ValueError("Invalid official request method or URL")
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.netloc.lower() not in OFFICIAL_DOMAINS
        or parts.query
        or parts.fragment
        or "?" in url
        or "#" in url
    ):
        raise ValueError(f"URL is outside the permitted HTTPS official endpoints: {url}")
    domain = parts.netloc.lower()
    if domain == "www.cninfo.com.cn":
        if method != "POST" or parts.path not in {QUERY_PATH, ORG_LOOKUP_PATH}:
            raise ValueError(
                "Only POST to the official announcement or securities lookup query is permitted"
            )
    elif method != "GET" or normalize_attachment_url(url) is None:
        raise ValueError("Only GET of a valid official attachment path is permitted")
    return domain


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class UrllibTransport:
    """One network exchange per call, without proxies, cookies or redirects."""

    def __init__(self):
        self.opener = build_opener(ProxyHandler({}), _NoRedirect())

    def __call__(
        self, request: HttpRequest, timeout_seconds: float, max_response_bytes: int
    ) -> HttpResponse:
        outgoing = Request(
            request.url, data=request.body, headers=request.headers, method=request.method
        )
        try:
            response = self.opener.open(outgoing, timeout=timeout_seconds)
        except HTTPError as exc:
            response = exc
        with response:
            status, headers, url = (
                response.status,
                dict(response.headers.items()),
                response.geturl(),
            )
            body = bytearray()
            read_chunk = getattr(response, "read1", response.read)
            length_text = next(
                (value for key, value in headers.items() if key.lower() == "content-length"), None
            )
            content_length = (
                int(length_text)
                if isinstance(length_text, str) and length_text.isascii() and length_text.isdigit()
                else None
            )
            try:
                while len(body) <= max_response_bytes:
                    chunk = read_chunk(min(64 * 1024, max_response_bytes + 1 - len(body)))
                    if not chunk:
                        if content_length is not None and len(body) < content_length:
                            raise IncompleteRead(b"", content_length - len(body))
                        break
                    body.extend(chunk)
            except (URLError, OSError, TimeoutError, HTTPException) as exc:
                if isinstance(exc, IncompleteRead):
                    body.extend(exc.partial)
                partial = HttpResponse(status, headers, bytes(body), url)
                raise PartialReadError(partial, exc) from exc
            return HttpResponse(status, headers, bytes(body), url)


class _DomainState:
    def __init__(self, policy):
        self.slots = threading.BoundedSemaphore(policy["max_workers"])
        self.start_lock = threading.Lock()
        self.last_start = None


class HttpClient:
    """Share one client across workers/domains, and persist every Attempt.

    ``transport(request, timeout_seconds, max_response_bytes)`` is injectable for
    offline tests. ``on_attempt`` is required and runs once per actual exchange,
    including every retry and redirect. Callback failure closes the batch gate.
    Non-retryable HTTP failures return their response; transport failures raise
    FetchError. FetchStopped always means no additional request may be issued.
    """

    def __init__(
        self,
        config,
        on_attempt,
        transport=None,
        clock=_time_module.monotonic,
        sleep=_time_module.sleep,
        on_start=None,
        response_validator=None,
    ):
        self.config = validate_fetch_config(config)
        if not callable(on_attempt):
            raise ValueError("An audit callback is required")
        self.on_attempt = on_attempt
        if on_start is not None and not callable(on_start):
            raise ValueError("on_start must be callable when supplied")
        self.on_start = on_start
        if response_validator is not None and not callable(response_validator):
            raise ValueError("response_validator must be callable when supplied")
        self.response_validator = response_validator
        self.transport = transport if transport is not None else UrllibTransport()
        self.clock, self.sleep = clock, sleep
        self.domains = {
            domain: _DomainState(policy) for domain, policy in config["domains"].items()
        }
        self.lock = threading.RLock()
        self.recent = deque(maxlen=config["stop"]["recent_requests"])
        self.consecutive_failures = 0
        self.requests_total = 0
        self.new_requests = 0
        self.stopped_reason = None

    def _stop_reason(self):
        stop = self.config["stop"]
        if self.consecutive_failures >= stop["consecutive_failures"]:
            return f"consecutive_failures={self.consecutive_failures}"
        if (
            self.recent
            and sum(restricted for _, restricted in self.recent) / len(self.recent)
            > stop["restricted_rate"]
        ):
            return f"restricted_requests={sum(restricted for _, restricted in self.recent)}/{len(self.recent)}"
        return None

    def seed_history(self, history):
        """Restore chronological persisted outcomes before any new request.

        The last 200 attempts include enough history for both configured gates.
        A seed that already exceeds a gate prevents any new network exchange.
        """
        with self.lock:
            if self.new_requests:
                raise ValueError("History cannot be reset after issuing a request")
            history = list(history)
            if any(
                len(item) != 2
                or any(type(value) not in (bool, int) or value not in (0, 1) for value in item)
                or (item[1] and not item[0])
                for item in history
            ):
                raise ValueError("History must contain (failed,restricted) boolean pairs")
            self.recent.clear()
            self.consecutive_failures = 0
            for failed, restricted in history[-self.config["stop"]["recent_requests"] :]:
                self.recent.append((bool(failed), bool(restricted)))
                self.consecutive_failures = self.consecutive_failures + 1 if failed else 0
            self.requests_total = len(self.recent)
            self.stopped_reason = self._stop_reason()

    def statistics(self):
        with self.lock:
            return {
                "requests_total_including_seed": self.requests_total,
                "new_requests": self.new_requests,
                "recent_requests": len(self.recent),
                "recent_restricted": sum(r for _, r in self.recent),
                "consecutive_failures": self.consecutive_failures,
                "stopped_reason": self.stopped_reason,
            }

    def _ensure_running(self):
        with self.lock:
            if self.stopped_reason:
                raise FetchStopped(self.stopped_reason)

    def _exchange(self, request, domain, retry_index, redirect_index, context):
        state, policy = self.domains[domain], self.config["domains"][domain]
        with state.slots:
            with state.start_lock:
                self._ensure_running()
                if state.last_start is not None:
                    delay = state.last_start + policy["min_interval_seconds"] - self.clock()
                    if delay > 0:
                        self.sleep(delay)
                self._ensure_running()
                started = datetime.now(timezone.utc).isoformat()
                with self.lock:
                    self.requests_total += 1
                    self.new_requests += 1
                    ordinal = self.requests_total
                    start_token = None
                    if self.on_start is not None:
                        try:
                            start_token = self.on_start(
                                request,
                                dict(context or {}),
                                {
                                    "started_at": started,
                                    "attempt_number": ordinal,
                                    "retry_index": retry_index,
                                    "redirect_index": redirect_index,
                                },
                            )
                        except BaseException:
                            self.stopped_reason = "attempt_start_audit_callback_failed"
                            raise
                state.last_start = self.clock()
            response, error, network_error = None, None, False
            try:
                response = self.transport(
                    request,
                    self.config["http"]["timeout_seconds"],
                    self.config["http"]["max_response_bytes"],
                )
            except PartialReadError as exc:
                response, error, network_error = exc.response, f"{type(exc).__name__}: {exc}", True
            except (URLError, OSError, TimeoutError, HTTPException) as exc:
                error = f"{type(exc).__name__}: {exc}"
                network_error = True
            finished = datetime.now(timezone.utc).isoformat()
            return response, error, started, finished, ordinal, start_token, network_error

    def _restricted(self, response):
        if response.status in {403, 429}:
            return True
        if response.body.startswith(b"%PDF-"):
            return False
        sample = response.body[: self.config["restriction"]["sample_bytes"]]
        text = sample.decode("utf-8", errors="replace").casefold()
        return any(marker.casefold() in text for marker in self.config["restriction"]["markers"])

    def request(self, method, url, data=None, headers=None, context=None):
        domain = validate_target(method, url)
        if data is not None and not isinstance(data, bytes):
            raise ValueError("Request data must be bytes or None")
        if method == "GET" and data is not None:
            raise ValueError("Attachment GET must not carry a request body")
        if domain == "www.cninfo.com.cn" and urlsplit(url).path == ORG_LOOKUP_PATH:
            try:
                parameters = parse_qsl(
                    (data or b"").decode("ascii"),
                    keep_blank_values=True,
                    strict_parsing=True,
                    errors="strict",
                    max_num_fields=1,
                )
            except (UnicodeError, ValueError) as exc:
                raise ValueError(
                    "Securities lookup requires only keyWord=<six-digit code>"
                ) from exc
            if (
                len(parameters) != 1
                or parameters[0][0] != "keyWord"
                or re.fullmatch(r"[0-9]{6}", parameters[0][1]) is None
            ):
                raise ValueError("Securities lookup requires only keyWord=<six-digit code>")
        request_headers = dict(headers or {})
        for key, value in request_headers.items():
            if (
                not isinstance(key, str)
                or not isinstance(value, str)
                or any(c in key + value for c in "\r\n")
            ):
                raise ValueError("Invalid request header")
            if key.lower() in {
                "authorization",
                "proxy-authorization",
                "cookie",
                "host",
                "user-agent",
            }:
                raise ValueError(
                    f"Caller may not override identity, authentication or routing header: {key}"
                )
        request_headers["User-Agent"] = self.config["http"]["user_agent"]
        original = HttpRequest(method, url, request_headers, data)
        policy = self.config["domains"][domain]
        for retry_index in range(policy["max_retries"] + 1):
            current, redirect_index = original, 0
            while True:
                response, error, started, finished, ordinal, start_token, network_error = (
                    self._exchange(current, domain, retry_index, redirect_index, context)
                )
                transport_error = error
                next_request, restricted = None, False
                if response is not None:
                    if response.url != current.url:
                        error = "transport_changed_url_without_recorded_redirect"
                    if len(response.body) > self.config["http"]["max_response_bytes"]:
                        error = "response_exceeds_configured_byte_limit"
                    restricted = self._restricted(response)
                    response = replace(response, restricted=restricted)
                    if restricted:
                        error = "http_restricted_or_captcha"
                    if 300 <= response.status < 400 and not error:
                        location = next(
                            (v for k, v in response.headers.items() if k.lower() == "location"),
                            None,
                        )
                        if method == "POST":
                            error = "post_redirect_not_followed"
                        elif not location:
                            error = "redirect_missing_location"
                        elif redirect_index >= self.config["http"]["max_redirects"]:
                            error = "redirect_limit_exceeded"
                        else:
                            target = urljoin(current.url, location)
                            try:
                                target_domain = validate_target("GET", target)
                            except ValueError as exc:
                                error = f"redirect_not_allowed: {exc}"
                            else:
                                next_request = replace(current, url=target)
                                domain = target_domain
                    if not error and next_request is None and self.response_validator is not None:
                        validation_error = self.response_validator(
                            current, response, dict(context or {})
                        )
                        if validation_error is not None:
                            if not isinstance(validation_error, str) or not validation_error:
                                raise ValueError(
                                    "response_validator must return a nonempty error string or None"
                                )
                            error = validation_error
                failed = (
                    bool(error)
                    or response is None
                    or not (200 <= response.status < 300 or next_request is not None)
                )
                with self.lock:
                    self.recent.append((failed, restricted))
                    self.consecutive_failures = self.consecutive_failures + 1 if failed else 0
                    self.stopped_reason = self.stopped_reason or self._stop_reason()
                    attempt = Attempt(
                        current,
                        response,
                        started,
                        finished,
                        ordinal,
                        retry_index,
                        redirect_index,
                        failed,
                        restricted,
                        error,
                        self.stopped_reason,
                        dict(context or {}),
                        start_token,
                    )
                    try:
                        self.on_attempt(attempt)
                    except BaseException:
                        self.stopped_reason = "attempt_audit_callback_failed"
                        raise
                    stop_reason = self.stopped_reason
                if stop_reason:
                    raise FetchStopped(stop_reason, response)
                if next_request is not None:
                    current = next_request
                    redirect_index += 1
                    continue
                if not failed:
                    return response
                retryable = not restricted and (
                    (network_error and error == transport_error)
                    or (not error and response.status in self.config["http"]["retry_statuses"])
                )
                if retryable and retry_index < policy["max_retries"]:
                    delay = min(
                        policy["backoff_initial_seconds"]
                        * policy["backoff_multiplier"] ** retry_index,
                        policy["backoff_max_seconds"],
                    )
                    self.sleep(delay)
                    break
                if error and not restricted:
                    raise FetchError(error, response)
                return response
        raise AssertionError("Retry loop must return or raise")
