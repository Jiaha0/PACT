"""Validate provider usage and classify terminal responses."""

from __future__ import annotations

import re
from decimal import Decimal

from pact.experiments.inputs import parse_predictions
from pact.providers.client import CredentialExposureError
from pact.retrieval.batch import _scan
from pact.serialization import canonical_json

SCOUT = 'scout_0000'


_KEY = re.compile(
    rb'(?i)(?:\bsk[-][a-z0-9_-]{20,}|\bBearer\s+[a-z0-9._-]{16,}|DASHSCOPE_API_KEY(?:_2)?\s*=)'
)


class PredictionGateError(RuntimeError):
    """A failed gate or uncertain POST must not lead to another submission."""


def _check(raw, secret=None):
    _scan(raw, secret)
    if _KEY.search(raw):
        raise CredentialExposureError('Possible credential refused before persistence')


def _cost(prompt, completion, config):
    return (
        prompt * Decimal(config['input_cny_per_million'])
        + completion * Decimal(config['output_cny_per_million'])
    ) / Decimal(1_000_000)


def _usage(body, config):
    usage = body.get('usage')
    usage = usage if isinstance(usage, dict) else {}
    prompt, completion = usage.get('prompt_tokens'), usage.get('completion_tokens')
    details = usage.get('completion_tokens_details', {})
    reasoning = (
        details.get('reasoning_tokens', usage.get('reasoning_tokens'))
        if isinstance(details, dict)
        else None
    )
    ceiling = config.get('usage_max_completion_tokens', config['max_completion_tokens'])
    if (
        type(prompt) is not int
        or not 0 < prompt <= config['price_input_band_max_tokens']
        or type(completion) is not int
        or not 0 <= completion <= ceiling
        or (
            'total_tokens' in usage
            and (
                type(usage['total_tokens']) is not int
                or usage['total_tokens'] != prompt + completion
            )
        )
    ):
        return None, None, None, None
    if (
        type(reasoning) is not int
        or not 0 <= reasoning <= completion
        or type(usage.get('reasoning_tokens', reasoning)) is not int
        or usage.get('reasoning_tokens', reasoning) != reasoning
    ):
        reasoning = None
    if 'usage_max_completion_tokens' in config and (
        not completion or reasoning is None or 'total_tokens' not in usage
    ):
        return None, None, None, None
    return prompt, completion, reasoning, str(_cost(prompt, completion, config))


def _outcome(config, item, relative=None, digest=None):
    response = item.get('response')
    response = response if isinstance(response, dict) else {}
    code = response.get('status_code')
    code = code if type(code) is int and 100 <= code <= 599 else None
    body = response.get('body')
    body = body if isinstance(body, dict) else {}
    prompt, completion, reasoning, cost = _usage(body, config)
    choices = body.get('choices')
    choice = (
        choices[0]
        if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict)
        else {}
    )
    message = choice.get('message')
    content = message.get('content') if isinstance(message, dict) else None
    content = content if isinstance(content, str) else None
    finish = choice.get('finish_reason')
    finish = finish if isinstance(finish, str) else None
    http_ok = code == 200 and not item.get('error') and not body.get('error')
    if not http_ok:
        content = None
    parsed = parse_predictions(content) if content and content.strip() else None
    parse_status = (
        'strict'
        if parsed is not None
        else ('failed' if content and content.strip() else 'no_content')
    )
    if not relative:
        status, error = 'missing', 'No unique response in terminal Batch'
    elif not http_ok:
        status, error = (
            'http_error',
            f'Batch item HTTP {code} or API error; see cached line by custom_id',
        )
    elif cost is None or reasoning is None or not completion:
        status, error = 'invalid', 'Invalid or incomplete token usage'
    elif parsed is None:
        status, error = (
            'invalid',
            'Empty content' if parse_status == 'no_content' else 'Strict JSON parse failed',
        )
    else:
        status, error = 'success', None
    return dict(
        status=status,
        http_status=code,
        finish_reason=finish,
        prompt_tokens=prompt,
        completion_tokens=completion,
        reasoning_tokens=reasoning,
        cost_cny=cost,
        raw_cache_relpath=relative,
        raw_cache_sha256=digest,
        content=content,
        parsed_json=canonical_json({'predictions': parsed}) if parsed is not None else None,
        parse_status=parse_status,
        error=error,
    )


def classify(row):
    """Classify one terminal attempt without forgiving malformed usage or credential echoes."""
    status, error, http = row['status'], row['error'], row['http_status']
    if status == 'missing' and error in (
        'Realtime timeout; charge unknown',
        'Realtime transport failure; charge unknown',
        'Realtime transport read failure; charge unknown',
    ):
        return 'transport'
    if http is not None and 500 <= http < 600:
        return 'transport'
    if (
        http != 200
        or row['cost_cny'] is None
        or not row['completion_tokens']
        or row['reasoning_tokens'] is None
        or not 0 < (row['prompt_tokens'] or 0) <= 20000
        or row['finish_reason'] not in ('stop', 'length')
    ):
        return 'fatal'
    if status == 'invalid' and error in ('Strict JSON parse failed', 'Empty content'):
        return 'invalid'
    return 'success' if status == 'success' else 'fatal'
