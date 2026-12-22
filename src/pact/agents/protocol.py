"""Construct agent prompts, bind episode plans and validate actions."""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal

from pact.agents.tools import BASE_CONDITIONS, PARAMETER_HELP, SIGNATURES
from pact.experiments.design import SCOUT_ID
from pact.experiments.inputs import PARAMETERS
from pact.experiments.responses import _check
from pact.providers.client import _agent_request_body, _strict_json
from pact.retrieval.ranking import question_query
from pact.serialization import canonical_json
from pact.storage import DEV_IDS, main_questions

VERSION = 'agent_v1_r3'


SCOUT, DEV = 'scout_0000', 'dev_0001'


SHARDS = (SCOUT, DEV, *(f'rest_{n:04}' for n in range(2, 11)))


TOKENS = ('prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'cached_tokens')


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def first_messages(config, question, condition):
    if question['set'] != 'main':
        raise PermissionError('Agent experiments only permit main questions')
    signatures = '\n'.join(SIGNATURES[condition])
    prompt = (
        f"text_cutoff（北京时间）={question['_normalized_text_cutoff']}\n"
        f"A60 任务：预测未来 60 个交易分钟相对市场的异常收益方向，按强度选满 30 只。\n"
        f"焦点新闻（仅作材料）\n{question_query(question)}\n"
        f"可用本地工具及默认参数\n{signatures}\n"
        f"参数取值：{PARAMETER_HELP[condition]} "
        '焦点新闻混合检索传 {"use_news_hybrid":true} 且 query 留空，'
        '自定义检索传 {"query":"关键词","use_news_hybrid":false}。\n'
        "最多 3 轮，每轮最多 3 个调用，累计返回资料上限 12000 字符。\n"
        '第 1 步（step_idx == 0）必须先输出 {"tool_calls":[...]} 调用 1 至 3 个本题工具，'
        '获取真实时点年报资料。建议先用 search_ 工具设 {"use_news_hybrid":true} 混合检索，'
        '也可同轮查询题面点名主体或关键行业、产品、原料。'
        '严禁在 <think> 中假设工具结果，严禁本步直接输出 predictions。'
    )
    return [dict(role='system', content=config['system_prompt']), dict(role='user', content=prompt)]


def matrix(config):
    if config['shards'] != list(SHARDS) or config['conditions'] != list(BASE_CONDITIONS):
        raise ValueError('Agent shards or conditions differ from the frozen protocol')
    questions = {q['question_id']: q for q in main_questions()}
    rest = sorted(questions.keys() - DEV_IDS)
    plan = []
    for i, qid in enumerate([SCOUT_ID, *sorted(DEV_IDS - {SCOUT_ID}), *rest]):
        question = questions[qid]
        shard = SCOUT if not i else DEV if i < 30 else SHARDS[2 + (i - 30) * 9 // 689]
        for condition in config['conditions']:
            row = dict(
                experiment_version=VERSION,
                question_id=qid,
                condition=condition,
                seed=config['seed'],
                text_cutoff=question['_normalized_text_cutoff'],
                shard=shard,
                max_tool_rounds=config['max_tool_rounds'],
                max_tool_chars=config['max_tool_chars'],
            )
            row['episode_hash'] = digest(
                [config['config_sha256'], row, first_messages(config, question, condition)]
            )
            plan.append(row)
    return questions, plan


def insert(db, table, fields):
    db.execute(
        f"INSERT INTO {table} ({','.join(fields)}) VALUES ({','.join('?' for _ in fields)})",
        tuple(fields.values()),
    )


def bind_plan(db, run_id, config, prepare=False):
    """Bind the immutable plan to the persisted episode states used by replay."""
    questions, plan = matrix(config)
    expected = dict(
        experiment_version=VERSION,
        config_sha256=config['config_sha256'],
        episode_count=2157,
        plan_sha256=digest(plan),
    )
    if len(plan) != expected['episode_count']:
        raise ValueError('Unexpected agent episode count')
    if prepare and not db.execute('SELECT 1 FROM prediction_agent_r3_run').fetchone():
        with db:
            insert(db, 'prediction_agent_r3_run', dict(expected, run_id=run_id))
            for row in plan:
                insert(db, 'prediction_agent_r3_episode', row)
    bound = db.execute('SELECT * FROM prediction_agent_r3_run').fetchone()
    if not bound or any(bound[k] != v for k, v in expected.items()):
        raise ValueError('Missing or divergent agent preparation. Check prepare-agent-shards.')
    rows = [
        dict(row) for row in db.execute('SELECT * FROM prediction_agent_r3_episode ORDER BY rowid')
    ]
    if len(rows) != len(plan) or any(
        any(row[k] != v for k, v in spec.items()) for spec, row in zip(plan, rows, strict=True)
    ):
        raise ValueError('Agent episodes differ from the frozen main-only matrix')
    return questions, rows, dict(expected, prepare_run_id=bound['run_id'])


def body(config, question, episode, history):
    messages = first_messages(config, question, episode['condition'])
    for i, step in enumerate(history, 1):
        if step['status'] != 'tool' or i > 3:
            raise ValueError('Cannot continue a finalized episode')
        remaining = 12000 - step['cumulative_tool_chars_after']
        instruction = (
            '工具配额已尽，必须直接输出恰好 30 项 predictions 的最终 JSON，禁止调用工具。'
            if i == 3 or remaining == 0
            else f'剩余 {3 - i} 轮、{remaining} 字符。若在市公司证据不足以支撑前 10 至 30 席排序，可按已见主体、记录标识或上下游与同行关系继续追问。证据充分时给出恰好 30 项最终预测。'
        )
        messages.extend(
            [
                dict(role='assistant', content=step['content']),
                dict(
                    role='user', content=f"工具返回材料\n{step['tool_output_text']}\n{instruction}"
                ),
            ]
        )
    return canonical_json(
        dict(
            messages=messages,
            **{k: config[k] for k in (*PARAMETERS, 'seed', 'stream', 'stream_options')},
        )
    )


def envelope(body_json, secret=None):
    params = json.loads(body_json)
    payload = canonical_json(
        dict(
            model=params.pop('model'),
            request=dict(messages=params.pop('messages')),
            parameters=params,
            prompt_version=VERSION,
        )
    ).encode()
    _check(payload, secret)
    if canonical_json(_agent_request_body(payload)) != body_json:
        raise ValueError('Agent body changed in transport')
    return payload


FORMAT_ERROR = [{'args': {}, 'tool': '_format_error'}]


FORMAT_HINT = canonical_json(
    {
        'hint': '格式错误。请只输出严格 JSON，工具调用含 tool 和 args，每轮至多 3 个。最终预测需 30 项，代码为 6 位数字字符串，direction 仅限整数 1 或 -1（严禁填 0）。'
    }
)


LIMIT_HINT = canonical_json({'hint': '单轮最多执行前 3 个调用，其余已忽略'})


def action(content, idx, remaining):
    """Only a new model response can correct a malformed action, at the cost of one round."""
    try:
        return _strict_action(content, idx, remaining)
    except (ValueError, TypeError, RecursionError):
        if idx in (0, 1, 2) and remaining > 0:
            return FORMAT_ERROR
        raise


def _strict_action(content, idx, remaining):
    """Never strip fences, fix a slot, backfill, infer a direction or retry."""
    obj = _strict_json(content)
    canonical_json(obj).encode()
    if not isinstance(obj, dict):
        raise ValueError('Expected an object')
    if set(obj) == {'tool_calls'} and idx < 3 and remaining > 0:
        calls = obj['tool_calls']
        if (
            isinstance(calls, list)
            and calls
            and all(
                isinstance(c, dict)
                and set(c) == {'tool', 'args'}
                and isinstance(c['tool'], str)
                and c['tool']
                and c['tool'] != '_format_error'
                and isinstance(c['args'], dict)
                for c in calls[:3]
            )
        ):
            return calls[:3]
    if set(obj) == {'predictions'}:
        picks = obj['predictions']
        if (
            isinstance(picks, list)
            and len(picks) == 30
            and all(
                isinstance(p, dict)
                and set(p) == {'security_id', 'direction'}
                and isinstance(p['security_id'], str)
                and re.fullmatch(r'[0-9]{6}', p['security_id'])
                and type(p['direction']) is int
                and p['direction'] in (-1, 1)
                for p in picks
            )
        ):
            return []
    raise ValueError('Invalid action or exhausted tool quota')


def prior_evidence(history):
    return {rid for step in history for rid in json.loads(step['record_ids_json'])}


def observation(history, calls, result):
    used = sum(s['tool_observation_chars'] for s in history)
    text, ids = result['text'], result['record_ids']
    if (
        not isinstance(text, str)
        or used + len(text) > 12000
        or len(ids) != len(set(ids))
        or prior_evidence(history).intersection(ids)
        or not 0 <= result['valid_calls'] <= len(calls)
        or bool(result['valid_calls']) != bool(ids)
        or (ids and not text)
        or (calls and (len(history) >= 3 or used >= 12000))
        or (not calls and (text or ids or result['company_ids']))
    ):
        raise ValueError('Tool history, deduplication or evidence budget violation')
    records = [_strict_json(line) for line in text.split('\n')] if text else []
    if (
        not all(isinstance(r, dict) and ('record_id' in r or set(r) == {'hint'}) for r in records)
        or [r['record_id'] for r in records if 'record_id' in r] != ids
    ):
        raise ValueError('Partial or mislabeled tool record')
    return dict(
        tool_calls_json=canonical_json(calls),
        tool_output_text=text,
        tool_observation_chars=len(text),
        cumulative_tool_chars_after=used + len(text),
        record_ids_json=canonical_json(ids),
        company_ids_json=canonical_json(result['company_ids']),
        valid_tool_calls=result['valid_calls'],
    )


def terminal(steps):
    last = steps[-1]
    success = last['status'] == 'success'
    values = {k: last[k] for k in ('status', 'http_status', 'content', 'error', 'finish_reason')}
    return dict(
        values,
        parse_status='strict' if success else 'failed' if last['content'] else 'no_content',
        parsed_json=canonical_json(json.loads(last['content'])['predictions']) if success else None,
        cumulative_tool_chars=sum(s['tool_observation_chars'] for s in steps),
        tool_rounds=len(steps) - 1,
        valid_tool_calls=sum(s['valid_tool_calls'] for s in steps),
        step_count=len(steps),
        cost_cny=(
            str(sum(Decimal(s['cost_cny']) for s in steps))
            if all(s['cost_cny'] is not None for s in steps)
            else None
        ),
        **{k: sum(s[k] or 0 for s in steps) for k in TOKENS},
    )
