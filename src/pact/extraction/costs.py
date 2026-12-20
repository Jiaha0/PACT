"""Measure prompt size, estimate token usage and identify extraction requests."""

from __future__ import annotations

import hashlib
import json
import math

from pact.extraction.schema import render_prompt


def measure_messages(text, messages, config):
    chars = sum(len(value) for value in messages.values())
    byte_count = sum(len(value.encode('utf-8')) for value in messages.values())
    estimate = config.get('cost_estimation', {})
    lower_overhead = estimate.get('chat_overhead_tokens_lower', 16)
    upper_overhead = estimate.get('chat_overhead_tokens_upper', 128)
    return {
        'text_chars': len(text),
        'input_chars': chars,
        'input_utf8_bytes': byte_count,
        'input_tokens_lower': math.ceil(chars / 4) + lower_overhead,
        'input_tokens_upper': byte_count + upper_overhead,
    }


def prompt_measure(unit, config, issuer=None):
    messages = render_prompt(unit, config, issuer)
    text = unit if isinstance(unit, str) else unit['text']
    return measure_messages(text, messages, config)


def request_sha256(messages):
    """Hash the actual rendered request body, before a model is selected.

    A later fixed model/parameters envelope changes the hash values, not the
    equivalence classes. This is not a fabricated entry in the paid-call cache.
    """
    body = json.dumps(
        messages, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False
    ).encode('utf-8')
    return hashlib.sha256(body).hexdigest()
