"""Validate candidate responses without network access."""

from __future__ import annotations

from contextlib import contextmanager

from pact.extraction.annotation import strict_json
from pact.extraction.evidence import qualified_fact_key
from pact.extraction.schema import load_extract_config
from pact.extraction.validation import validate_fact
from pact.providers.client import decode_completion
from pact.serialization import strict_json_dumps


def validate_response(value):
    facts = strict_json(decode_completion(value))
    if not isinstance(facts, list):
        raise ValueError('Frozen extraction output must be a JSON array')
    return facts


def validate_candidates(raw_facts, request):
    extract, _ = load_extract_config(request.get('extract_version', 'extract_v4_p2_r2'))
    results, groups = [], {}
    for raw in raw_facts:
        fact = validate_fact(
            raw, request['unit'], request['full_text'], request['issuer'], config=extract
        )
        if fact['validation_status'] == 'valid':
            key = qualified_fact_key(fact)
            if key in groups:
                original = groups[key]
                if not any(
                    strict_json_dumps(r['original_fact']) == strict_json_dumps(raw)
                    for r in [original, *original.get('additional_evidence', [])]
                ):
                    original.setdefault('additional_evidence', []).append(fact)
                continue
            groups[key] = fact
        results.append(fact)
    return results


@contextmanager
def offline_network_guard():
    """No DNS, connection or datagram path is available during cache replay."""
    import socket

    def denied(*args, **kwargs):
        raise PermissionError('Offline extraction revalidation forbids all network access')

    targets = (
        (socket, 'create_connection'),
        (socket, 'getaddrinfo'),
        (socket.socket, 'connect'),
        (socket.socket, 'connect_ex'),
        (socket.socket, 'sendto'),
    )
    previous = [(owner, name, getattr(owner, name)) for owner, name in targets]
    try:
        for owner, name, _ in previous:
            setattr(owner, name, denied)
        yield
    finally:
        for owner, name, value in previous:
            setattr(owner, name, value)
