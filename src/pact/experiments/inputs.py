"""Render news and no-news prompts and parse ranked ticker predictions."""

from __future__ import annotations

import json
import re

from pact.serialization import canonical_json, sha256_text

BACKGROUND = '【背景资料（截至 text_cutoff 已披露的上市公司年报摘录）】'


NO_BACKGROUND = '无（本条件不提供外部检索资料）'


PARAMETERS = (
    'model',
    'enable_thinking',
    'thinking_budget',
    'max_completion_tokens',
    'temperature',
    'top_p',
)


IDENTITY = (
    'experiment_version',
    'question_id',
    'condition',
    'view_name',
    'retrieval_mode',
    'repeat_idx',
)


def no_news_prompt(text_cutoff, background_context):
    """D and E have no slot for a query, category, news ID or related metadata."""
    return f'text_cutoff（北京时间）{text_cutoff}\n{BACKGROUND}\n{background_context}'


def news_prompt(text_cutoff, news_text, background_context):
    return (
        f'text_cutoff（北京时间）{text_cutoff}\n【焦点新闻】\n{news_text}\n'
        f'{BACKGROUND}\n{background_context or NO_BACKGROUND}'
    )


def request_hash(row):
    """Bind the entire supplier payload and all dimensions of the experiment key."""
    identity = {key: row[key] for key in IDENTITY}
    return sha256_text(canonical_json({**identity, 'body': json.loads(row['body_json'])}))


def repeated_requests(
    config,
    *,
    question_id,
    condition,
    view_name,
    retrieval_mode,
    text_cutoff,
    context,
    user_prompt,
    shard,
):
    """Emit one request per seed. Only messages and generation settings reach the model."""
    if len(config['repeat_seeds']) != config['repeats']:
        raise ValueError('Each repeat must have a predeclared seed')
    messages = [
        {'role': 'system', 'content': config['system_prompt']},
        {'role': 'user', 'content': user_prompt},
    ]
    settings = {key: config[key] for key in PARAMETERS}
    if config.get('stream') is not True or canonical_json(
        config.get('stream_options')
    ) != canonical_json({'include_usage': True}):
        raise ValueError('Streaming predictions require final usage')
    settings.update(stream=True, stream_options={'include_usage': True})
    for index, seed in enumerate(config['repeat_seeds']):
        row = {
            'experiment_version': config['version'],
            'question_id': question_id,
            'condition': condition,
            'view_name': view_name,
            'retrieval_mode': retrieval_mode,
            'repeat_idx': index,
            'seed': seed,
            'text_cutoff': text_cutoff,
            'context_sha256': sha256_text(context),
            'prompt_sha256': sha256_text(canonical_json(messages)),
            'shard': shard,
            'body_json': canonical_json({**settings, 'messages': messages, 'seed': seed}),
        }
        digest = request_hash(row)
        yield {**row, 'request_hash': digest, 'custom_id': digest}


def parse_predictions(content, mode='strict'):
    """Keep positions and raw values, including invalid items. Diagnostics never stack."""
    if mode not in ('strict', 'fence_stripped_diagnostic', 'suffix_stripped_diagnostic'):
        raise ValueError(f'Unknown prediction scoring mode: {mode}')
    if not isinstance(content, str):
        return None
    text = content.strip()
    if mode == 'fence_stripped_diagnostic':
        fenced = re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```', text, re.I | re.S)
        if fenced:
            text = fenced.group(1).strip()
    try:
        root = json.loads(text)
        json.dumps(root, ensure_ascii=False, allow_nan=False).encode('utf8')
    except (ValueError, RecursionError):
        return None
    if not isinstance(root, dict) or not isinstance(root.get('predictions'), list):
        return None
    predictions = root['predictions']
    if mode == 'suffix_stripped_diagnostic':
        for entry in predictions:
            if isinstance(entry, dict) and isinstance(entry.get('security_id'), str):
                entry['security_id'] = re.sub(
                    r'\.(SH|SZ|SS)\Z', '', entry['security_id'], flags=re.I
                )
    return predictions


def parse_reader_predictions(content, reader):
    """Apply each reader's fixed primary parser without repairing individual predictions."""
    if reader == "Qwen":
        return parse_predictions(content)
    if reader == "DeepSeek":
        return parse_predictions(content, mode="fence_stripped_diagnostic")
    raise ValueError("Unknown reader")
