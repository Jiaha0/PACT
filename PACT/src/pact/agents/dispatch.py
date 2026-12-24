"""Dispatch and replay agent sessions under the configured tool and evidence limits."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal
from queue import Empty, SimpleQueue
from threading import Event

from pact.agents.protocol import (
    DEV,
    FORMAT_ERROR,
    FORMAT_HINT,
    LIMIT_HINT,
    SCOUT,
    SHARDS,
    TOKENS,
    action,
    body,
    digest,
    envelope,
    insert,
    observation,
    prior_evidence,
    terminal,
)
from pact.agents.tools import AgentTools
from pact.assets import _safe_path
from pact.experiments.dispatch import _measure
from pact.experiments.realtime import ALLOWED_HEADERS, _parse_stream, _scout_pool
from pact.experiments.responses import PredictionGateError, _check, _cost, _usage
from pact.providers.batch import immutable_write
from pact.providers.client import (
    CredentialExposureError,
    _strict_json,
    decode_completion,
    make_dual_transport,
)
from pact.serialization import canonical_json
from pact.storage import data_root, now

V1_COST = Decimal('0.0897264')


R2_COST = Decimal('2.7978376')


PRIOR_COST = V1_COST + R2_COST


EMPTY = dict(text='', record_ids=[], company_ids=[], valid_calls=0)


PENDING = ('prepared', 'in_flight')


def _feedback(calls, content, remaining):
    if calls == FORMAT_ERROR:
        hint = FORMAT_HINT
    elif len(calls) == 3 and len(_strict_json(content)['tool_calls']) > 3:
        hint = LIMIT_HINT
    else:
        return ''
    return hint if len(hint) <= remaining else ''


def observe_step(tools, question, condition, calls, history, remaining, content):
    """A hint is a whole record. Its separator and characters count against the shared budget."""
    hint = _feedback(calls, content, remaining)
    if calls == FORMAT_ERROR:
        return dict(EMPTY, text=hint)
    size = max(0, remaining - len(hint) - bool(hint))
    result = tools.observe(question, condition, calls, prior_evidence(history), size)
    return dict(result, text='\n'.join(x for x in (result['text'], hint) if x))


def _receipt_path(config, episode, step):
    return f"{config['cache_prefix']}/{episode['shard']}/{step['step_hash']}.http"


def _receipt_binding(step):
    return {
        k: step[k]
        for k in ('step_hash', 'episode_hash', 'step_idx', 'run_id', 'key_slot', 'body_json')
    }


def _decode_receipt(config, step, raw, secret=None):
    line, sep, response = raw.partition(b'\n')
    _check(raw, secret)
    _check(response, secret)
    meta = _strict_json(line)
    if (
        not sep
        or line != canonical_json(meta).encode()
        or _receipt_binding(step) != meta['request']
    ):
        raise PredictionGateError('Receipt does not bind this exact request')
    status, headers = meta['http_status'], meta['headers']
    timing = {
        k: meta[k]
        for k in (
            'started_at',
            'finished_at',
            'post_started_ns',
            'post_wire_sent_ns',
            'post_finished_ns',
        )
    }
    result = dict(
        timing,
        http_status=status,
        provider_request_id=headers.get('x-request-id')
        or headers.get('x-dashscope-request-id')
        or headers.get('request-id'),
        elapsed_ms=(timing['post_finished_ns'] - timing['post_started_ns']) // 1000000,
        status='invalid',
        finish_reason=None,
        content=None,
        reasoning_content=None,
        **dict.fromkeys(TOKENS),
        cost_cny=None,
        error=None,
    )
    calls = []
    if status != 200:
        if meta['transport_error'] == 'Cancelled before POST':
            result['cost_cny'] = '0.00'
        result.update(
            status='missing' if status is None else 'http_error',
            error=meta['transport_error'] or f'HTTP {status}',
        )
        return result, calls
    try:
        parsed = _parse_stream(response)
        _check(canonical_json(parsed).encode(), secret)
        prompt, completion, reasoning, cost = _usage(parsed, config)
        usage = parsed.get('usage') or {}
        details = usage.get('prompt_tokens_details') or {}
        cached = (
            details.get('cached_tokens', usage.get('cached_tokens'))
            if isinstance(details, dict)
            else None
        )
        choice = parsed['choices'][0]
        message = choice['message']
        result.update(
            prompt_tokens=prompt,
            completion_tokens=completion,
            reasoning_tokens=reasoning,
            cost_cny=cost,
            finish_reason=choice['finish_reason'],
            reasoning_content=message.get('reasoning_content'),
            content=message.get('content'),
            provider_request_id=result['provider_request_id'] or parsed.get('id'),
        )
        if parsed.get('model', config['model']) != config['model']:
            result.update(error='Unexpected provider model', cost_cny=None)
            return result, calls
        if (
            cost is None
            or 'x-pitkg-response-read-error' in headers
            or cached is not None
            and (type(cached) is not int or not 0 <= cached <= prompt)
        ):
            raise ValueError('Invalid usage or stream')
        result['cached_tokens'] = cached
        calls = action(decode_completion(parsed), step['step_idx'], step['remaining'])
        result['status'] = 'tool' if calls else 'success'
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        result['error'] = 'Incomplete SSE, invalid usage or strict action parse failed'
    return result, calls


def _post_step(config, episode, step, transport, keys, wire, halt):
    """Capture raw SSE before scheduling retrieval. No DB, redirects or retries in workers."""
    start = time.monotonic_ns()
    stamp = now()
    sent_at = None

    def sent():
        nonlocal sent_at
        if sent_at is not None:
            raise PredictionGateError('Duplicate wire event')
        sent_at = time.monotonic_ns()
        wire.put(sent_at)

    status, headers, raw, error = None, {}, b'', None
    try:
        response = transport(step['payload'], step['key_slot'], sent, halt)
        if response is None or sent_at is None:
            halt.set()
            error = (
                'Cancelled before POST'
                if response is None and sent_at is None
                else 'Missing wire event'
            )
        else:
            status = response.status_code
            if status != 200 and (episode['shard'] == SCOUT or not 500 <= status < 600):
                halt.set()
            _check(response.body, keys)
            _check(canonical_json(response.headers).encode(), keys)
            raw = response.body
            headers = {
                k.lower(): v for k, v in response.headers.items() if k.lower() in ALLOWED_HEADERS
            }
    except CredentialExposureError:
        halt.set()
        status, error = None, 'Credential-bearing response withheld'
    except Exception:
        halt.set()
        status, error = None, 'Transport failure, unknown charge, no retry'
    finally:
        if sent_at is None:
            halt.set()
            sent_at = start
            wire.put(None)
    metadata = dict(
        request=_receipt_binding(step),
        http_status=status,
        headers=headers,
        transport_error=error,
        post_started_ns=start,
        post_wire_sent_ns=sent_at,
        post_finished_ns=time.monotonic_ns(),
        started_at=stamp,
        finished_at=now(),
    )
    receipt = canonical_json(metadata).encode() + b'\n' + raw
    relative = _receipt_path(config, episode, step)
    try:
        result, calls = _decode_receipt(config, step, receipt, keys)
        _check(canonical_json([result, calls]).encode(), keys)
    except CredentialExposureError:
        halt.set()
        metadata.update(
            http_status=None, headers={}, transport_error='Credential-bearing response withheld'
        )
        receipt = canonical_json(metadata).encode() + b'\n'
        result, calls = _decode_receipt(config, step, receipt, keys)
    if result.get('error') == 'Unexpected provider model':
        halt.set()
    path = _safe_path(data_root(), relative)
    sha, _ = immutable_write(path, receipt, secret=keys)
    result.update(raw_cache_relpath=relative, raw_cache_sha256=sha)
    return result, calls


def _update(db, table, fields, identifier):
    key = 'episode_hash' if table == 'episode' else 'step_hash'
    changed = db.execute(
        f"UPDATE prediction_agent_r3_{table} SET "
        + ','.join(k + '=?' for k in fields)
        + f" WHERE {key}=? AND status='in_flight'",
        (*fields.values(), identifier),
    )
    if changed.rowcount != 1:
        raise PredictionGateError('Agent intent lost or already settled')


def _settle(db, episode, history, step, outcome, calls, obs, keys=None):
    fields = dict(outcome, **observation(history, calls, obs))
    _check(canonical_json(fields).encode(), keys)
    saved = dict(_receipt_binding(step), **fields)
    done = None if calls else terminal([*history, saved])
    with db:
        _update(db, 'step', fields, step['step_hash'])
        if done:
            _update(db, 'episode', done, episode['episode_hash'])
    history.append(saved)
    if done:
        episode.update(done)


def _intent(db, config, run_id, episode, history, question, slot, keys):
    request = body(config, question, episode, history)
    payload = envelope(request, keys)
    eid = episode['episode_hash']
    index = len(history)
    step = dict(
        step_hash=digest([eid, index, request]),
        episode_hash=eid,
        step_idx=index,
        run_id=run_id,
        body_json=request,
        key_slot=slot,
    )
    if _safe_path(data_root(), _receipt_path(config, episode, step)).exists():
        raise PredictionGateError('Unbound receipt, refuse duplicate POST')
    with db:
        if not history:
            if (
                db.execute(
                    """UPDATE prediction_agent_r3_episode SET status='in_flight',run_id=?
                WHERE episode_hash=? AND status='prepared'""",
                    (run_id, eid),
                ).rowcount
                != 1
            ):
                raise PredictionGateError('Episode already started')
            episode.update(status='in_flight', run_id=run_id)
        insert(db, 'prediction_agent_r3_step', step)
    return dict(
        step, payload=payload, remaining=12000 - sum(s['tool_observation_chars'] for s in history)
    )


def _verify_step(config, question, episode, step, history):
    request = body(config, question, episode, history)
    index = len(history)
    relative = _receipt_path(config, episode, step)
    if (
        step['step_idx'] != index
        or step['body_json'] != request
        or step['step_hash'] != digest([episode['episode_hash'], index, request])
    ):
        raise PredictionGateError('Broken multi-turn request binding')
    path = _safe_path(data_root(), relative)
    if not path.is_file():
        raise PredictionGateError('Unresolved intent without receipt, no resend')
    raw = path.read_bytes()
    step['remaining'] = 12000 - sum(s['tool_observation_chars'] for s in history)
    result, calls = _decode_receipt(config, step, raw)
    result.update(raw_cache_relpath=relative, raw_cache_sha256=hashlib.sha256(raw).hexdigest())
    return result, calls


def _validate_flow(steps, by_id):
    events = []
    for step in steps:
        if step['error'] == 'Cancelled before POST':
            continue
        e = by_id[step['episode_hash']]
        timing = (
            step['post_started_ns'],
            step['post_finished_ns'],
            datetime.fromisoformat(step['started_at']),
            step['post_wire_sent_ns'],
            step['key_slot'],
        )
        events.append((e['shard'], step['run_id'], timing))
    if [e[0] for e in events] != sorted((e[0] for e in events), key=SHARDS.index):
        raise PredictionGateError('Shard timing out of order')
    by_slot = {str(k): _measure([e for e in events if e[2][4] == k], 16, 2.5) for k in (0, 1)}
    return dict(
        _measure(events, 32, 1.25),
        by_key_slot=by_slot,
        max_retries=0,
        by_shard={
            s: _measure([e for e in events if e[0] == s], 1 if s == SCOUT else 32, 1.25)
            for s in SHARDS
        },
    )


def replay(db, config, questions, episodes, *, recover=False):
    """Replay receipts, prompt history and exact tool ledgers without reissuing any request."""
    by_id = {e['episode_hash']: e for e in episodes}
    histories = defaultdict(list)
    steps = [dict(s) for s in db.execute('SELECT * FROM prediction_agent_r3_step ORDER BY rowid')]
    paths = set()
    tools = None
    try:
        for step in steps:
            episode = by_id[step['episode_hash']]
            question = questions[episode['question_id']]
            history = histories[step['episode_hash']]
            result, calls = _verify_step(config, question, episode, step, history)
            paths.add(result['raw_cache_relpath'])
            if step['status'] == 'in_flight' and recover:
                if calls and calls != FORMAT_ERROR and not tools:
                    tools = AgentTools(db)
                obs = (
                    observe_step(
                        tools,
                        question,
                        episode['condition'],
                        calls,
                        history,
                        step['remaining'],
                        result['content'],
                    )
                    if calls
                    else EMPTY
                )
                _settle(db, episode, history, step, result, calls, obs)
                step.update(history[-1])
            else:
                obs = dict(
                    text=step['tool_output_text'],
                    record_ids=json.loads(step['record_ids_json']),
                    company_ids=json.loads(step['company_ids_json']),
                    valid_calls=step['valid_tool_calls'],
                )
                hint = _feedback(calls, result['content'], step['remaining'])
                if (calls == FORMAT_ERROR and obs != dict(EMPTY, text=hint)) or (
                    hint and obs['text'].split('\n')[-1] != hint
                ):
                    raise PredictionGateError('Tool feedback replay difference')
                expected = dict(result, **observation(history, calls, obs))
                if any(step[k] != v for k, v in expected.items()):
                    raise PredictionGateError('Receipt/observation replay difference')
                history.append(step)
            if not calls and any(episode[k] != v for k, v in terminal(history).items()):
                raise PredictionGateError('Episode totals differ from receipt chain')
    finally:
        if tools:
            tools.close()
    root = _safe_path(data_root(), config['cache_prefix'])
    actual = {p.relative_to(data_root()).as_posix() for p in root.rglob('*') if p.is_file()}
    if paths != actual:
        raise PredictionGateError('Cache inventory mismatch')
    for episode in episodes:
        h = histories[episode['episode_hash']]
        if (
            (not h) != (episode['status'] == 'prepared')
            or h
            and (
                (h[-1]['status'] == 'tool') != (episode['status'] == 'in_flight')
                or episode['run_id'] != h[0]['run_id']
            )
        ):
            raise PredictionGateError('Incoherent episode state')
    return histories, _validate_flow(steps, by_id)


def verify_scout_episode(e, pool):
    picks = json.loads(e['parsed_json'] or '[]')
    hits = sum(p['security_id'] in pool for p in picks)
    if (
        e['question_id'] != 'Q0151'
        or e['http_status'] != 200
        or e['status'] != 'success'
        or e['parse_status'] != 'strict'
        or len(picks) != 30
        or hits < 27
        or not 1 <= e['tool_rounds'] <= 3
        or e['valid_tool_calls'] < 1
        or not 0 < e['cumulative_tool_chars'] <= 12000
    ):
        raise PredictionGateError(
            f"Scout gate failed: {e['condition']} {e['status']} {hits}/30, "
            f"{e['tool_rounds']} rounds, {e['valid_tool_calls']} valid calls"
        )
    return hits


def gates(episodes, pool, billing=None):
    scout = [e for e in episodes if e['shard'] == SCOUT]
    hits = {e['condition']: verify_scout_episode(e, pool) for e in scout}
    if len(scout) != 3 or set(hits) != {'B_agent', 'F_agent', 'C_agent'}:
        raise PredictionGateError('Scout requires all three conditions')
    result = dict(
        scout_eligible_hits=hits,
        scout_tool_rounds={e['condition']: e['tool_rounds'] for e in scout},
        scout_valid_calls={e['condition']: e['valid_tool_calls'] for e in scout},
    )
    if billing is None:
        return result
    dev = [e for e in episodes if e['shard'] in (SCOUT, DEV)]
    successes = sum(e['status'] == 'success' for e in dev)
    tools = sum(e['valid_tool_calls'] > 0 for e in dev)
    r3_cost = Decimal(billing['paid_plus_reserved_cny'])
    extrapolated = PRIOR_COST + r3_cost * 2157 / 90
    return dict(
        result,
        dev_successes=successes,
        dev_episodes=len(dev),
        dev_tool_episodes=tools,
        agent_v1_cost_cny=str(V1_COST),
        agent_v1_r2_cost_cny=str(R2_COST),
        prior_cost_cny=str(PRIOR_COST),
        r3_dev_paid_plus_reserved_cny=str(r3_cost),
        extrapolated_cny=str(extrapolated),
        passed=len(dev) == 90
        and not any(e['status'] in PENDING for e in dev)
        and successes >= 87
        and tools >= 87
        and PRIOR_COST * 90 + r3_cost * 2157 <= 280 * 90,
    )


def reserve(config):
    return _cost(
        config['price_input_band_max_tokens'], config['usage_max_completion_tokens'], config
    )


def charges(config, steps):
    paid = sum(
        (Decimal(s['cost_cny']) for s in steps if s['cost_cny'] is not None), Decimal('0.00')
    )
    unknown = sum(s['cost_cny'] is None for s in steps)
    held = unknown * reserve(config)
    return dict(
        total_calls=len(steps),
        total_cost_cny=str(paid),
        unknown_cost_requests=unknown,
        unknown_reserve_cny=str(held),
        paid_plus_reserved_cny=str(paid + held),
        **{k: sum(s[k] or 0 for s in steps) for k in TOKENS},
    )


def billing(db, config, dev=False):
    suffix = " WHERE shard IN ('scout_0000','dev_0001')" if dev else ''
    rows = db.execute(
        """SELECT s.prompt_tokens,s.completion_tokens,s.reasoning_tokens,s.cached_tokens,
        s.cost_cny,e.shard,e.condition,s.status FROM prediction_agent_r3_step s
        JOIN prediction_agent_r3_episode e USING(episode_hash)"""
        + suffix
    ).fetchall()
    return dict(
        charges(config, rows),
        by_condition={
            c: charges(config, [s for s in rows if s['condition'] == c])
            for c in config['conditions']
        },
        by_shard={n: charges(config, [s for s in rows if s['shard'] == n]) for n in SHARDS},
        status=dict(Counter(s['status'] for s in rows)),
    )


def check_breakers(db, config):
    """Invalid streaks use immutable final-POST order, not arbitrary thread completion order."""
    statuses = [
        r[0]
        for r in db.execute(
            "SELECT status FROM prediction_agent_r3_step WHERE status<>'tool' ORDER BY rowid"
        )
    ]
    if db.execute(
        "SELECT 1 FROM prediction_agent_r3_step WHERE error='Unexpected provider model'"
    ).fetchone():
        raise PredictionGateError('Unexpected provider model')
    if (
        any(s in ('missing', 'in_flight') for s in statuses)
        or db.execute(
            "SELECT 1 FROM prediction_agent_r3_step WHERE http_status<>200 AND http_status NOT BETWEEN 500 AND 599"
        ).fetchone()
    ):
        raise PredictionGateError(
            'Unresolved intent, transport or HTTP refusal, no automatic retry'
        )
    streak = total = 0
    for status in statuses:
        streak = streak + 1 if status == 'invalid' else 0
        total += status == 'invalid'
        if streak >= config['invalid_streak_limit'] or total > config['invalid_total_limit']:
            raise PredictionGateError('Invalid episode circuit opened')
    return total


class Dispatcher:
    """The two slots share one write-completion gate across shards and dialogue turns."""

    def __init__(self, db, run_id, config, questions, histories, counts, progress, transport, keys):
        self.db, self.run_id, self.config = db, run_id, config
        self.questions, self.histories, self.counts, self.progress = (
            questions,
            histories,
            counts,
            progress,
        )
        self.transport, self.keys = transport, keys
        self.halt = Event()
        self.wire, self.results = SimpleQueue(), SimpleQueue()
        self.last = [0, 0]
        self.active = [0, 0]
        self.started = 0
        self.tool_engine = None
        self.path = _safe_path(data_root(), 'db/pit_kg.sqlite')
        self.reservation = reserve(config)
        self.budget = Decimal(config['budget_limit_cny_total'])
        self.occupied = PRIOR_COST + Decimal(billing(db, config)['paid_plus_reserved_cny'])
        self.total_invalid = check_breakers(db, config)
        self.streak_watch = deque()
        self.streak = 0
        for row in db.execute(
            "SELECT status FROM prediction_agent_r3_step WHERE status<>'tool' ORDER BY rowid DESC"
        ):
            if row[0] != 'invalid':
                break
            self.streak += 1
        if db.execute('SELECT 1 FROM prediction_agent_r3_step LIMIT 1').fetchone():
            self.last = [time.monotonic_ns()] * 2

    def _tools(self, episode, calls, step, content):
        if calls != FORMAT_ERROR and self.tool_engine is None:
            self.tool_engine = AgentTools(self.path)
        history = self.histories[episode['episode_hash']]
        return observe_step(
            self.tool_engine,
            self.questions[episode['question_id']],
            episode['condition'],
            calls,
            history,
            step['remaining'],
            content,
        )

    def _start(self, posts, episode, slot):
        step = _intent(
            self.db,
            self.config,
            self.run_id,
            episode,
            self.histories[episode['episode_hash']],
            self.questions[episode['question_id']],
            slot,
            self.keys,
        )
        self.streak_watch.append(step)
        self.active[slot] += 1
        self.occupied += self.reservation
        self.started += 1
        self.counts.update(new_model_calls=self.started, network_calls=self.started)
        job = posts.submit(
            _post_step,
            self.config,
            episode,
            step,
            self.transport,
            self.keys,
            self.wire,
            self.halt,
        )
        job.add_done_callback(lambda f: self.results.put((episode, step, f, None)))
        stamp = self.wire.get()
        if stamp is None:
            self.started -= 1
            self.counts.update(new_model_calls=self.started, network_calls=self.started)
        else:
            self.last[slot] = stamp

    def _complete(self, event, workers, ready, scout):
        episode, step, future, pending = event
        if pending is None:
            self.active[step['key_slot']] -= 1
            outcome, calls = future.result()
            if outcome['cost_cny'] is not None:
                amount = Decimal(outcome['cost_cny'])
                self.occupied += amount - self.reservation
                self.counts['new_cost_cny'] = str(Decimal(self.counts['new_cost_cny']) + amount)
            if calls:
                job = workers.submit(self._tools, episode, calls, step, outcome['content'])
                job.add_done_callback(
                    lambda f: self.results.put((episode, step, f, (outcome, calls)))
                )
                return False
            obs = EMPTY
        else:
            outcome, calls = pending
            obs = future.result()
        _settle(
            self.db,
            episode,
            self.histories[episode['episode_hash']],
            step,
            outcome,
            calls,
            obs,
            self.keys,
        )
        step['status'] = outcome['status']
        while self.streak_watch and 'status' in self.streak_watch[0]:
            status = self.streak_watch.popleft()['status']
            if status != 'tool':
                self.streak = self.streak + 1 if status == 'invalid' else 0
                if self.streak >= self.config['invalid_streak_limit']:
                    self.halt.set()
        if calls:
            ready.appendleft(episode)
        else:
            invalid = episode['status'] == 'invalid'
            self.total_invalid += invalid
            if (
                scout
                and episode['status'] != 'success'
                or self.streak >= 5
                or self.total_invalid > 43
                or episode['status'] == 'missing'
            ):
                self.halt.set()
        return True

    def shard(self, shard, episodes, pool):
        scout = shard == SCOUT
        ready = deque(e for e in episodes if e['shard'] == shard and e['status'] in PENDING)
        n = len(ready)
        if not n:
            return
        waiting = completed = 0
        self.progress(f'S18 {shard} begins: {n} episodes')
        with ThreadPoolExecutor(1 if scout else 32) as posts, ThreadPoolExecutor(1) as workers:
            try:
                while waiting or (ready and not self.halt.is_set()):
                    slot = self.started % 2
                    allowed = max(max(self.last) + 1250000000, self.last[slot] + 2500000000)
                    delay = max(0, (allowed - time.monotonic_ns()) / 1e9)
                    room = self.occupied + self.reservation <= self.budget
                    if not room and not waiting and ready:
                        raise PredictionGateError('280 CNY paid + reserved ceiling reached')
                    can_start = (
                        ready
                        and room
                        and not self.halt.is_set()
                        and self.active[slot] < 16
                        and waiting < (1 if scout else 32)
                    )
                    try:
                        event = self.results.get(timeout=delay if can_start else 0.5)
                    except Empty:
                        if can_start and not self.halt.is_set() and time.monotonic_ns() >= allowed:
                            self._start(posts, ready.popleft(), slot)
                            waiting += 1
                        continue
                    if not self._complete(event, workers, ready, scout):
                        continue
                    waiting -= 1
                    e = event[0]
                    if e['status'] not in PENDING:
                        completed += 1
                        if scout or completed % 10 == 0 or completed == n:
                            self.progress(
                                f"S18 {shard} {completed}/{n} episodes, {self.started} POSTs, "
                                f"{self.total_invalid} invalid, {self.counts['new_cost_cny']} CNY"
                            )
                        if scout:
                            verify_scout_episode(e, pool)
                if self.halt.is_set():
                    raise PredictionGateError(
                        'HTTP, security, invalid streak or Scout circuit opened'
                    )
                check_breakers(self.db, self.config)
            finally:
                if self.tool_engine is not None:
                    workers.submit(self.tool_engine.close).result()
                    self.tool_engine = None


def execute_shards(db, run_id, config, questions, episodes, targets, counts, progress):
    histories, flow = replay(db, config, questions, episodes, recover=True)
    pool, counts['scout_pool_sha256'] = _scout_pool(db)
    check_breakers(db, config)
    for e in episodes:
        if e['shard'] == SCOUT and e['status'] not in PENDING:
            verify_scout_episode(e, pool)
    dispatcher = None
    for shard in targets:
        earlier = SHARDS[: SHARDS.index(shard)]
        if any(e['status'] in PENDING and e['shard'] in earlier for e in episodes):
            raise PredictionGateError('Incomplete earlier shard')
        if shard != SCOUT:
            counts['scout_gate'] = gates(episodes, pool)
        if shard not in (SCOUT, DEV):
            counts['dev_gate'] = gates(episodes, pool, billing(db, config, dev=True))
            if not counts['dev_gate']['passed']:
                raise PredictionGateError('Dev gate failed, no blind requests allowed')
        if any(e['status'] in PENDING and e['shard'] == shard for e in episodes):
            if dispatcher is None:
                transport, keys = make_dual_transport(
                    config['base_url'],
                    config['timeout_seconds'],
                    config['api_key_env_vars'],
                    agent=True,
                )
                dispatcher = Dispatcher(
                    db, run_id, config, questions, histories, counts, progress, transport, keys
                )
            dispatcher.shard(shard, episodes, pool)
        if shard == SCOUT:
            counts['scout_gate'] = gates(episodes, pool)
        if shard == DEV:
            counts['dev_gate'] = gates(episodes, pool, billing(db, config, dev=True))
            if not counts['dev_gate']['passed']:
                raise PredictionGateError('Dev gate failed, no blind requests allowed')
    if dispatcher:
        flow = replay(db, config, questions, episodes)[1]
    counts.update(
        flow=flow,
        billing=billing(db, config),
        episodes=dict(Counter(e['status'] for e in episodes)),
    )
