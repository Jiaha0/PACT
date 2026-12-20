"""Validate model requests and decode synchronous and streaming responses."""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone

from pact.providers.ledger import LLMResponse

BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


DUAL_KEY_ENV_VARS = ("DASHSCOPE_API_KEY", "DASHSCOPE_API_KEY_2")


COMPLETED_HEADER = "x-pitkg-response-completed-at"


SAFE_HEADERS = frozenset(
    ("content-type", "date", "x-request-id", "request-id", "x-dashscope-request-id", "retry-after")
)


PARAMETERS = frozenset(
    (
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "max_completion_tokens",
        "enable_thinking",
        "thinking_budget",
        "thinking",
        "reasoning_effort",
        "reasoning_split",
        "seed",
        "response_format",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "stream",
        "stream_options",
        "modalities",
        "n",
    )
)


class DashScopeTransportError(RuntimeError):
    """Safe error text which never includes remote payloads or credentials."""


class CredentialExposureError(DashScopeTransportError):
    """Unsafe credential-bearing bytes must not be persisted."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise DashScopeTransportError("API redirect refused; no request was followed")


def _dashscope_client_now():
    return datetime.now(timezone.utc).isoformat()


def _base_url(value):
    if value != BASE_URL:
        raise ValueError("Only the configured DashScope compatible endpoint is allowed")
    return value


def _timeout(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("HTTP timeout must be a positive finite number")
    return float(value)


def _key():
    value = os.environ.get("DASHSCOPE_API_KEY")
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or any(c in value for c in "\r\n")
    ):
        raise DashScopeTransportError("DASHSCOPE_API_KEY is missing or malformed")
    return value


def _strict_json(payload):
    def reject_constant(_):
        raise ValueError("Nonfinite JSON constant")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    return json.loads(payload, parse_constant=reject_constant, object_pairs_hook=unique)


def response_access_denied(status_code, body):
    """Recognize explicit access failures without inspecting generated content.

    DashScope reports an unactivated product as HTTP 400 with either of the
    observed InvalidParameter error envelopes. Ordinary parameter failures
    share those codes, so the bounded message must also assert nonactivation.
    """
    if status_code in (401, 403):
        return True
    if status_code != 400 or not isinstance(body, bytes) or len(body) > 65536:
        return False
    try:
        value = _strict_json(body)
    except (ValueError, UnicodeError, RecursionError):
        return False
    if not isinstance(value, dict):
        return False
    error = value.get('error', value)
    if not isinstance(error, dict):
        return False
    code, message = error.get('code'), error.get('message')
    if (
        code not in ('invalid_parameter_error', 'InvalidParameter')
        or not isinstance(message, str)
        or len(message) > 1024
    ):
        return False
    normalized = ' '.join(message.split()).casefold()
    assertion = 'the product is not activated'
    return (
        normalized == assertion
        or normalized.startswith(assertion + ',')
        or normalized.startswith(assertion + '.')
    )


def _sse_data(text):
    parts = []
    for line in text.splitlines():
        if not line:
            if parts:
                yield "\n".join(parts)
                parts = []
        elif line.startswith("data:"):
            value = line[5:]
            parts.append(value[1:] if value.startswith(" ") else value)
        elif line == "data":
            parts.append("")
    if parts:
        yield "\n".join(parts)


def _contains_secret(payload, key):
    keys = key if isinstance(key, tuple) else (key,)
    if any(k.encode("utf-8") in payload for k in keys):
        return True
    try:
        decoded = _strict_json(payload)
    except (ValueError, UnicodeError):
        fragments = defaultdict(list)

        def collect(value, path=()):
            if isinstance(value, str):
                fragments[path].append(value)
            elif isinstance(value, dict):
                for name, child in value.items():
                    collect(name, ("json_keys",))
                    collect(child, (*path, name))
            elif isinstance(value, list):
                for child in value:
                    collect(child, path)

        for event in _sse_data(payload.decode("utf-8", errors="replace")):
            try:
                value = _strict_json(event)
            except (ValueError, UnicodeError):
                continue
            rendered = json.dumps(value, ensure_ascii=False)
            if any(k in rendered for k in keys):
                return True
            collect(value)
        for values in fragments.values():
            joined = "".join(values)
            if any(k in joined for k in keys):
                return True
        return False
    rendered = json.dumps(decoded, ensure_ascii=False)
    return any(k in rendered for k in keys)


def _check_credentials(payload, key):
    if key and _contains_secret(payload, key):
        raise CredentialExposureError("Credential-bearing content refused before persistence")


def _request_body(payload):
    try:
        envelope = _strict_json(payload)
    except (ValueError, UnicodeError, TypeError):
        raise ValueError("Invalid canonical LLM request envelope") from None
    if not isinstance(envelope, dict) or set(envelope) != {
        "model",
        "parameters",
        "prompt_version",
        "request",
    }:
        raise ValueError("Unexpected LLM request envelope fields")
    model, parameters, request = envelope["model"], envelope["parameters"], envelope["request"]
    if not isinstance(model, str) or not model.strip() or not isinstance(parameters, dict):
        raise ValueError("Explicit model and parameters are required")
    if set(parameters) - PARAMETERS:
        raise ValueError("Unexpected or credential-bearing API parameter fields")
    if any(
        type(parameters[name]) is not bool
        for name in ("reasoning_split", "enable_thinking")
        if name in parameters
    ):
        raise ValueError("Reasoning mode switches must be boolean")
    if type(parameters.get("stream", False)) is not bool:
        raise ValueError("Stream mode must be boolean")
    if "stream_options" in parameters and (
        parameters.get("stream") is not True
        or parameters["stream_options"] != {"include_usage": True}
    ):
        raise ValueError("Streaming options must request final token usage only")
    if parameters.get("stream", False) and parameters.get("stream_options") != {
        "include_usage": True
    }:
        raise ValueError("Streaming calls must request final token usage")
    if "modalities" in parameters and parameters["modalities"] != ["text"]:
        raise ValueError("Only text output modality is allowed")
    if parameters.get("n", 1) != 1:
        raise ValueError("Exactly one completion per extraction request is required")
    local_metadata = {"unit_id", "announcement_id", "compare_version"}
    if (
        not isinstance(request, dict)
        or "messages" not in request
        or set(request) - ({"messages"} | local_metadata)
    ):
        raise ValueError("Unexpected extraction request fields")
    if any(
        not isinstance(request[name], str) or not request[name]
        for name in local_metadata & set(request)
    ):
        raise ValueError("Invalid local extraction request metadata")
    messages = request["messages"]
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("The extraction request requires system and user messages")
    for message, role in zip(messages, ("system", "user")):
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] != role
            or not isinstance(message["content"], str)
        ):
            raise ValueError("Invalid frozen system/user message")
    return {"model": model, **parameters, "messages": messages}


def _usage_count(value):
    return value if type(value) is int and value >= 0 else None


def usage_details(value):
    """Return reported counts; completion_tokens already includes reasoning.

    Missing or inconsistent counters remain unknown, never fabricated zero.
    The caller can separately identify models configured without reasoning.
    """
    usage = value.get("usage") if isinstance(value, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    incoming = _usage_count(usage.get("prompt_tokens", usage.get("input_tokens")))
    outgoing = _usage_count(usage.get("completion_tokens", usage.get("output_tokens")))
    details = usage.get("completion_tokens_details")
    details = details if isinstance(details, dict) else {}
    reasoning = _usage_count(details.get("reasoning_tokens", usage.get("reasoning_tokens")))
    if outgoing is not None and reasoning is not None and reasoning > outgoing:
        outgoing = None
    return {"input_tokens": incoming, "output_tokens": outgoing, "reasoning_tokens": reasoning}


def decode_completion(value):
    """Read one completed text answer without stripping fences or repairing it."""
    choices = value.get("choices") if isinstance(value, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Expected one completion choice")
    choice = choices[0]
    message = choice.get("message")
    if (
        choice.get("finish_reason") != "stop"
        or not isinstance(message, dict)
        or message.get("role") != "assistant"
        or not isinstance(message.get("content"), str)
        or message.get("tool_calls")
        or message.get("function_call")
        or message.get("refusal")
    ):
        raise ValueError("Expected a completed assistant text response")
    return message["content"]


def parse_provider_response(body):
    """Decode JSON or one complete text SSE stream, preserving original bytes.

    Usage is the final reported cumulative object, never a sum of chunks.
    Partial streams and mixed identities cannot become accepted completions.
    """
    if not isinstance(body, bytes):
        raise ValueError("Provider response must retain its original bytes")
    try:
        text = body.decode("utf-8-sig")
    except UnicodeError:
        raise ValueError("Provider response contains invalid UTF-8") from None
    if text.lstrip().startswith(("{", "[")):
        try:
            value = _strict_json(text)
        except ValueError:
            raise ValueError("Invalid provider JSON response") from None
        if not isinstance(value, dict):
            raise ValueError("Provider JSON response must be an object")
        return value
    content, reasoning = [], []
    identity, usage, finished = {}, None, None
    done, saw_choice, role = False, False, None
    for data in _sse_data(text):
        if done:
            raise ValueError("Provider stream contains data after completion")
        if data.strip() == "[DONE]":
            done = True
            continue
        try:
            chunk = _strict_json(data)
        except ValueError:
            raise ValueError("Invalid provider SSE JSON chunk") from None
        if not isinstance(chunk, dict) or "error" in chunk:
            raise ValueError("Provider stream contains an invalid/error chunk")
        for field in ("id", "model"):
            value = chunk.get(field)
            if value is not None:
                if field in identity and identity[field] != value:
                    raise ValueError("Provider stream changed completion identity")
                identity[field] = value
        if chunk.get("created") is not None:
            identity.setdefault("created", chunk["created"])
        current_usage = chunk.get("usage")
        if current_usage is not None:
            if not isinstance(current_usage, dict):
                raise ValueError("Invalid provider stream token usage")
            if usage is not None:
                previous = usage_details({"usage": usage})
                current = usage_details({"usage": current_usage})
                for field in ("input_tokens", "output_tokens", "reasoning_tokens"):
                    if (
                        previous[field] is not None
                        and current[field] is not None
                        and current[field] < previous[field]
                    ):
                        raise ValueError("Provider cumulative token usage decreased")
            usage = current_usage
        choices = chunk.get("choices")
        if not isinstance(choices, list) or len(choices) > 1:
            raise ValueError("Provider stream must contain one completion choice")
        if not choices:
            if current_usage is None:
                raise ValueError("Empty stream choice lacks final usage")
            continue
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("index", 0) != 0:
            raise ValueError("Provider stream has an unexpected choice index")
        delta = choice.get("delta")
        if not isinstance(delta, dict) or finished is not None:
            raise ValueError("Invalid or post-finish provider stream delta")
        saw_choice = True
        if delta.get("role") is not None:
            if delta["role"] != "assistant":
                raise ValueError("Provider stream role is not assistant")
            role = "assistant"
        if any(delta.get(field) for field in ("audio", "tool_calls", "function_call", "refusal")):
            raise ValueError("Provider stream returned non-text output")
        for field, target in (("content", content), ("reasoning_content", reasoning)):
            value = delta.get(field)
            if value is not None:
                if not isinstance(value, str):
                    raise ValueError("Provider stream text delta is not a string")
                target.append(value)
        finish = choice.get("finish_reason")
        if finish is not None:
            if not isinstance(finish, str) or not finish:
                raise ValueError("Invalid provider finish reason")
            finished = finish
    if not done or not saw_choice or finished is None:
        raise ValueError("Provider stream is incomplete: final choice and DONE are required")
    message = {"role": role or "assistant", "content": "".join(content)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    return {
        **identity,
        "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": finished, "message": message}],
        "usage": usage,
    }


def _exchange(url, method, body, timeout_seconds, key):
    request = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={
            "Authorization": "Bearer " + key,
            "Accept": "application/json",
            **({"Content-Type": "application/json"} if body is not None else {}),
        },
    )
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        try:
            response = opener.open(request, timeout=timeout_seconds)
        except urllib.error.HTTPError as error:
            response = error
        return _receive(response, key)
    except DashScopeTransportError:
        raise
    except TimeoutError:
        raise TimeoutError("DashScope request timed out; outcome unknown, no retry") from None
    except Exception:
        raise DashScopeTransportError(
            "DashScope transport failed; outcome unknown, no retry"
        ) from None


def _receive(response, key):
    with response:
        status = response.status if response.status is not None else response.code
        chunks, read_error, last_byte_at = [], None, None
        read = getattr(response, "read1", response.read)
        while True:
            try:
                block = read(65536)
            except http.client.IncompleteRead as exc:
                if isinstance(exc.partial, bytes):
                    chunks.append(exc.partial)
                    if exc.partial:
                        last_byte_at = _dashscope_client_now()
                read_error = "incomplete_read"
                break
            except TimeoutError:
                read_error = "timeout"
                break
            except (OSError, urllib.error.URLError):
                read_error = "connection_error"
                break
            except Exception:
                read_error = "read_error"
                break
            if not block:
                break
            chunks.append(block)
            last_byte_at = _dashscope_client_now()
        raw = b"".join(chunks)
        read_finished_at = _dashscope_client_now()
        completed_at = last_byte_at or read_finished_at
        raw_headers = list(response.headers.items())
    _check_credentials(raw, key)
    keys = key if isinstance(key, tuple) else (key,)
    for name, value in raw_headers:
        if any(k in str(name) or k in str(value) for k in keys):
            raise CredentialExposureError(
                "Credential-bearing response headers refused before persistence"
            )
    headers = {name.lower(): value for name, value in raw_headers if name.lower() in SAFE_HEADERS}
    headers[COMPLETED_HEADER] = completed_at
    if read_error is not None:
        headers["x-pitkg-response-read-error"] = read_error
        headers["x-pitkg-response-read-error-at"] = read_finished_at
    try:
        parsed = parse_provider_response(raw)
    except (ValueError, UnicodeError):
        parsed = None
    usage = usage_details(parsed)
    return LLMResponse(status, raw, headers, usage["input_tokens"], usage["output_tokens"])


def _agent_request_body(payload):
    """Validate text-only history separately from the frozen single-turn protocol."""
    envelope = _strict_json(payload)
    if (
        not isinstance(envelope, dict)
        or envelope.get("prompt_version") != "agent_v1_r3"
        or not isinstance(envelope.get("request"), dict)
        or set(envelope["request"]) != {"messages"}
    ):
        raise ValueError("Unexpected agent envelope")
    messages = envelope["request"]["messages"]
    if not isinstance(messages, list) or len(messages) not in (2, 4, 6, 8):
        raise ValueError("Unexpected agent transcript length")
    roles = ("system", "user") + ("assistant", "user") * 3
    for role, item in zip(roles, messages):
        if (
            not isinstance(item, dict)
            or set(item) != {"role", "content"}
            or item["role"] != role
            or not isinstance(item["content"], str)
            or (role != "assistant" and not item["content"].strip())
        ):
            raise ValueError("Agent transcript must alternate plain text only")
    head = dict(envelope, request={"messages": messages[:2]})
    body = _request_body(json.dumps(head, ensure_ascii=False, allow_nan=False).encode("utf8"))
    expected = dict(
        model="qwen-plus-2025-04-28",
        seed=202601,
        enable_thinking=True,
        thinking_budget=2048,
        max_completion_tokens=4096,
        temperature=0.3,
        top_p=0.95,
        stream=True,
        stream_options={"include_usage": True},
    )
    body.pop("messages")
    if json.dumps(body, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Unexpected agent sampling parameters")
    return dict(body, messages=messages)


def make_dual_transport(base_url, timeout_seconds, names, *, agent=False):
    """Each transport is bound to exactly one realtime protocol."""
    _base_url(base_url)
    timeout = _timeout(timeout_seconds)
    if tuple(names) != DUAL_KEY_ENV_VARS or timeout != 240:
        raise ValueError("Unexpected S17 account selection or timeout")
    keys = tuple(os.environ.get(name) for name in names)
    if (
        any(not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", k) for k in keys)
        or keys[0] == keys[1]
    ):
        raise DashScopeTransportError("Two distinct valid S17 credentials are required")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_default_certs(ssl.Purpose.SERVER_AUTH)
    context.set_alpn_protocols(["http/1.1"])

    def transport(payload, slot, sent, halt):
        connection = None
        cancelled = False
        try:
            try:
                if type(slot) is not int or slot not in (0, 1):
                    raise ValueError("Unexpected S17 account slot")
                _check_credentials(payload, keys)
                request = _agent_request_body(payload) if agent else _request_body(payload)
                if (
                    _strict_json(payload)["prompt_version"]
                    != ("agent_v1_r3" if agent else "predict_v4_r5")
                    or request["model"] != "qwen-plus-2025-04-28"
                    or not request["stream"]
                ):
                    raise ValueError("Unexpected S17 request")
                body = json.dumps(
                    request,
                    ensure_ascii=False,
                    allow_nan=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                _check_credentials(body, keys)
                connection = http.client.HTTPSConnection(
                    "dashscope.aliyuncs.com", port=443, timeout=timeout, context=context
                )
                connection.connect()
                connection.auto_open = False
                if halt.is_set():
                    cancelled = True
                    return None
                connection.request(
                    "POST",
                    "/compatible-mode/v1/chat/completions",
                    body=body,
                    headers={
                        "Authorization": "Bearer " + keys[slot],
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                        "Connection": "close",
                    },
                )
            finally:
                if not cancelled:
                    sent()
            response = connection.getresponse()
            if response.status != 200 and not 500 <= response.status < 600:
                halt.set()
            return _receive(response, keys)
        except DashScopeTransportError:
            raise
        except TimeoutError:
            raise TimeoutError("DashScope request timed out; outcome unknown, no retry") from None
        except (OSError, http.client.HTTPException):
            raise DashScopeTransportError(
                "DashScope transport failed; outcome unknown, no retry"
            ) from None
        except Exception:
            raise ValueError(
                "Invalid S17 request or unexpected transport error; no retry"
            ) from None
        finally:
            if connection is not None:
                connection.close()

    return transport, keys


def make_transport(base_url=BASE_URL, timeout_seconds=120):
    """Build a one-shot callable without reading credentials or using network."""
    base_url, timeout_seconds = _base_url(base_url), _timeout(timeout_seconds)

    def validate_request(payload):
        _check_credentials(payload, os.environ.get("DASHSCOPE_API_KEY"))
        _request_body(payload)

    def transport(payload):
        key = _key()
        _check_credentials(payload, key)
        body = json.dumps(
            _request_body(payload),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return _exchange(base_url + "/chat/completions", "POST", body, timeout_seconds, key)

    transport.validate_request = validate_request
    return transport
