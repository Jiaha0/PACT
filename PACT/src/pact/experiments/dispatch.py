"""Schedule single-turn calls and enforce budget and failure limits."""

from __future__ import annotations

import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import timedelta
from decimal import Decimal
from queue import SimpleQueue
from threading import Event

from pact.assets import _safe_path
from pact.experiments.archive import group_sources, load_sources
from pact.experiments.design import SHARDS, V4_R5, VARIANTS, shard_map
from pact.experiments.provenance import (
    CACHE_PREFIX,
    R2_COST,
    R2_REUSE_COUNTS,
    R3_COST,
    R3_NETWORK,
    R4_COST,
    R4_INVALID,
    R4_NETWORK,
    REUSED_COST,
    SOURCE_FIELDS,
    V3,
    V4_R2,
    V4_R3,
    V4_R4,
    replay_settings,
    request_identity,
    reuse_key,
)
from pact.experiments.realtime import (
    _client,
    _envelope,
    _inspect,
    _post,
    _reuse_sources,
    _scout_pool,
    _summary,
    _timing,
    _transition,
)
from pact.experiments.responses import SCOUT, PredictionGateError, _check, _cost, classify
from pact.providers.client import BASE_URL, _strict_json
from pact.serialization import canonical_json, sha256_text
from pact.storage import DEV_IDS, data_root, main_questions, now

RESERVE = Decimal('0.048768')


N_REQUESTS = 19413


N_NEW = 17482


PRIOR_RESERVED = R2_COST + RESERVE


UNFINISHED = ('prepared', 'in_flight')


FORMAL_CONCURRENCY = 32


def _matrix():
    """Freeze question, variant and seed order independent of SQLite row order."""
    ids = [q['question_id'] for q in main_questions()]
    if len(ids) != 719 or len(set(ids)) != 719 or not DEV_IDS <= set(ids):
        raise PredictionGateError('The 719 main identities have changed')
    mapping = shard_map(ids)
    for qid in sorted(ids):
        for name, triple in VARIANTS.items():
            main = name in ('A', 'B', 'C', 'D', 'E', 'F')
            shard = mapping[qid][0 if main else 1]
            for idx in range(3 if main else 1):
                yield (qid, *triple, idx), (shard, name)


def _validate_settings(config):
    required = dict(
        version=V4_R5,
        usage_max_completion_tokens=16384,
        scope='main_719',
        primary_c_view='C5',
        transport='realtime_chat_completions',
        model='qwen-plus-2025-04-28',
        base_url=BASE_URL,
        endpoint='/chat/completions',
        stream=True,
        stream_options={'include_usage': True},
        enable_thinking=True,
        thinking_budget=2048,
        temperature=0.3,
        top_p=0.95,
        repeats=3,
        repeat_seeds=[202601, 202602, 202603],
        ablation_repeats=1,
        ablation_seed=202601,
        api_key_env_vars=['DASHSCOPE_API_KEY', 'DASHSCOPE_API_KEY_2'],
        key_slot_count=2,
        per_key_concurrency=16,
        per_key_min_request_interval_seconds=2.5,
        concurrency=FORMAL_CONCURRENCY,
        min_request_interval_seconds=1.25,
        timeout_seconds=240,
        max_retries=0,
        cache_prefix=CACHE_PREFIX[V4_R5],
        input_cny_per_million='0.8',
        output_cny_per_million='8.0',
        price_input_band_max_tokens=128000,
        max_completion_tokens=4096,
        max_body_bytes=48000,
        reserve_input_tokens=20000,
        budget_limit_cny_total_reserve='1000.0',
        budget_limit_cny_new_paid='480.0',
        upper_cost_cny=str(RESERVE),
    )
    if (
        canonical_json({k: config.get(k) for k in required}) != canonical_json(required)
        or sha256_text(config['system_prompt'])
        != 'fa462da9dc341e4ae7c77a91c0e251b6d13f0034bbdce96902d38574e5b81bf1'
        or _cost(config['reserve_input_tokens'], config['max_completion_tokens'], config) != RESERVE
        or N_REQUESTS * RESERVE > Decimal(config['budget_limit_cny_total_reserve'])
    ):
        raise PredictionGateError('Unexpected full experiment configuration, price or budget')


def _index(db, config):
    """Check all bodies before release. Keep only hashes and exact reusable sources."""
    _validate_settings(config)
    _check(canonical_json(config).encode('utf8'))
    entry = db.execute(
        'SELECT config_sha256,request_count,upper_cost_cny FROM prediction_realtime_run '
        'WHERE experiment_version=?',
        (V4_R5,),
    ).fetchone()
    if (
        not entry
        or entry[0] != config['config_sha256']
        or entry[1] != N_REQUESTS
        or Decimal(entry[2]) != N_REQUESTS * RESERVE
    ):
        raise PredictionGateError('Full prediction plan or theoretical reserve mismatch')
    sources, expected = load_sources(db), dict(_matrix())
    index = {}
    nonempty, incomplete = set(), set()
    for item in db.execute(
        'SELECT * FROM prediction_realtime_request WHERE experiment_version=?', (V4_R5,)
    ):
        row = dict(item)
        key = request_identity(row)
        spec = expected.get(key)
        if (
            spec is None
            or key in index
            or spec[0] != row['shard']
            or row['seed'] != 202601 + row['repeat_idx']
            or Decimal(row['upper_cost_cny']) != RESERVE
            or len(row['body_json'].encode('utf8')) > 48000
        ):
            raise PredictionGateError('Full request identity, price, size or seed mismatch')
        _check(_envelope(row, config))
        old, source = sources.pop(key, (None, None))
        if (
            bool(reuse_key(row)) != bool(source and old['experiment_version'] == V3)
            or source
            and any(row[field] != old[field] for field in SOURCE_FIELDS)
        ):
            raise PredictionGateError('Missing or non-identical frozen source. No POST fallback')
        index[key] = row['request_hash'], source
        if row['status'] in UNFINISHED:
            incomplete.add(row['shard'])
        if row['status'] != 'prepared':
            nonempty.add(row['shard'])
    if len(index) != N_REQUESTS or index.keys() != expected.keys() or sources:
        raise PredictionGateError('Incomplete prediction matrix or archive inventory')
    if (
        incomplete
        and nonempty
        and min(map(SHARDS.index, incomplete)) < max(map(SHARDS.index, nonempty))
    ):
        raise PredictionGateError('A later shard already started out of order')
    root = _safe_path(data_root(), config['cache_prefix'])
    if root.exists() and {p.name for p in root.iterdir()} - nonempty:
        raise PredictionGateError('Unexpected full prediction cache shard')
    return group_sources(index, expected)


def _rows(db, group, config):
    """One shard at a time. Lookup by primary key rather than rescanning large payloads."""
    found = {}
    for off in range(0, len(group), 250):
        keys = [item[0] for item in group[off : off + 250]]
        for row in db.execute(
            "SELECT * FROM prediction_realtime_request WHERE request_hash IN ("
            + ','.join('?' for _ in keys)
            + ")",
            keys,
        ):
            found[row['request_hash']] = dict(row)
    rows = []
    for digest, source, name in group:
        row = found[digest]
        row['variant'] = name
        if source:
            row['source'] = source
        elif row['status'] == 'prepared':
            row['payload'] = _envelope(row, config)
        rows.append(row)
    return rows


class _Circuit:
    """Account in Decimal CNY and test streaks in POST order, not worker finish order."""

    def __init__(
        self,
        config,
        prior_cost=Decimal(0),
        prior_requests=0,
        prior_unknown=0,
        prior_invalid=0,
        prior_streak=0,
    ):
        self.prior_requests = prior_requests
        self.prior_unknown = prior_unknown
        self.prior_reserved = PRIOR_RESERVED + prior_cost + prior_unknown * RESERVE
        self.limit = Decimal(config['budget_limit_cny_new_paid'])
        self.known = Decimal(0)
        self.unknown = self.in_flight = 0
        self.counts = Counter(invalid=prior_invalid)
        self.prior_streak = prior_streak
        self.sequence = []
        self.halted = None

    @property
    def reserved(self):
        return self.prior_reserved + self.known + (self.unknown + self.in_flight) * RESERVE

    def can_send(self):
        return self.reserved + RESERVE <= self.limit and not self.halted

    def start(self):
        self.in_flight += 1
        self.sequence.append(None)
        return len(self.sequence) - 1

    def settle(self, pos, row):
        kind = classify(row)
        self.in_flight -= 1
        self.sequence[pos] = kind
        self.counts[kind] += 1
        if row['cost_cny'] is None:
            self.unknown += 1
        else:
            self.known += Decimal(row['cost_cny'])
        if self.halted:
            return
        if kind == 'fatal' or (kind == 'transport' and row['shard'] == SCOUT):
            self.halted = row['error'] or 'Fatal model, transport or token usage error'
        elif self.reserved > self.limit:
            self.halted = 'New known price and unknown/in-flight reserve exceed the hard limit'
        elif kind in ('transport', 'invalid'):
            streak, total = (3, 10) if kind == 'transport' else (5, 193)
            length = 1
            for step in (-1, 1):
                i = pos + step
                while 0 <= i < len(self.sequence) and self.sequence[i] == kind:
                    length += 1
                    i += step
                if i == -1 and kind == 'invalid':
                    length += self.prior_streak
            if length >= streak or self.counts[kind] >= total:
                self.halted = (
                    f'{kind} circuit breaker: consecutive={length}, cumulative={self.counts[kind]}'
                )
        if self.halted:
            self.halted += ' / ' + row['request_hash']

    def check(self):
        if self.halted:
            raise PredictionGateError(self.halted)

    def summary(self):
        return dict(
            new_network_requests=len(self.sequence),
            incremental_billed_cost_cny=str(self.known),
            prior_paid_plus_reserved_cny=str(self.prior_reserved),
            prior_unknown_cost_requests=1 + self.prior_unknown,
            unknown_cost_requests=self.unknown,
            unknown_reserve_cny=str(RESERVE * self.unknown),
            new_paid_plus_reserved_cny=str(self.reserved),
            in_flight=self.in_flight,
            invalid_requests=self.counts['invalid'],
            transport_errors=self.counts['transport'],
        )


def _gate(rows, pool):
    """The 10 individual gates and 810 slots use literal security IDs, no repair."""
    eligible, digest = pool
    hit_sum = strict = fresh_strict = 0
    fresh, individual = [], []
    for row in rows:
        if row['status'] in UNFINISHED:
            continue
        items = (
            _strict_json(row['parsed_json'])['predictions']
            if row['parse_status'] == 'strict'
            else []
        )
        success = row['finish_reason'] == 'stop' and len(items) == 30
        hits = sum(
            isinstance(p, dict)
            and isinstance(p.get('security_id'), str)
            and p['security_id'] in eligible
            for p in items[:30]
        )
        hit_sum += hits
        strict += success
        if (
            'source' not in row
            or row['source'].get('provenance', {}).get('experiment_version') == V4_R2
        ):
            fresh.append(row)
            fresh_strict += success
            if row['variant'] not in ('A', 'B', 'D', 'E', 'F'):
                individual.append(
                    dict(variant=row['variant'], seed=row['seed'], hits=hits, slots=30)
                )
    completed = sum(row['status'] not in UNFINISHED for row in rows)
    projected = sum(
        (Decimal(row['cost_cny']) for row in fresh if row['cost_cny'] is not None), Decimal(0)
    )
    checks = dict(
        complete=completed == 27 and len(fresh) == 20,
        http_200=all(row['http_status'] == 200 for row in fresh),
        valid_usage=all(classify(row) in ('success', 'invalid') for row in fresh),
        strict_stop=strict >= 26 and fresh_strict >= 19,
        pool=hit_sum >= 729,
        individual=len(individual) == 10 and all(r['hits'] >= 27 for r in individual),
        projected_cost=projected * 19203 / 20 < 480,
    )
    impossible = (
        not checks['http_200']
        or not checks['valid_usage']
        or completed - strict > 1
        or len(fresh) - fresh_strict > 1
        or hit_sum + 30 * (27 - completed) < 729
        or any(r['hits'] < 27 for r in individual)
        or not checks['projected_cost']
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        impossible=impossible,
        requests=completed,
        new_requests=0,
        original_r2_requests=len(fresh),
        stop_and_strict_json_30=strict,
        original_r2_stop_and_strict_json_30=fresh_strict,
        eligible_pool_hits=hit_sum,
        eligible_pool_slots=810,
        eligible_pool_hit_rate=hit_sum / 810,
        http_200=sum(r['http_status'] == 200 for r in rows if r['status'] not in UNFINISHED),
        eligible_pool_sha256=digest,
        n_eligible=len(eligible),
        pool_question_id='Q0151',
        pool_window='A60',
        individual_hits=individual,
        original_r2_http_200=sum(r['http_status'] == 200 for r in fresh),
        new_cost_cny='0.00',
        original_r2_cost_cny=str(projected),
        projected_19203_cny=str(projected * 19203 / 20) if len(fresh) == 20 else None,
        credential_matches=0,
    )


def _require_gate(rows, pool, counts, *, partial=False):
    gate = counts['scout_gate'] = _gate(rows, pool)
    if gate['impossible'] or (not partial and not gate['passed']):
        raise PredictionGateError('Full Scout gate failed. See scout_gate counts. No retry')


def _send(db, run_id, config, rows, circuit, counts, transport_factory, clock, sleep, progress):
    """One coordinator releases a new intent only after the preceding TLS write."""
    todo = deque(r for r in rows if r['status'] == 'prepared')
    if not todo:
        return
    if any(
        reuse_key(r) or 'source' in r or r['experiment_version'] != V4_R5 or r['shard'] == SCOUT
        for r in todo
    ):
        raise PredictionGateError('Attempt to retransmit a frozen source')
    workers = config['concurrency']
    interval = config['min_request_interval_seconds']
    per_slot = config['per_key_min_request_interval_seconds']
    earliest = clock() + (per_slot if circuit.sequence else 0)
    slots = range(config['key_slot_count'])
    ready = [earliest for _ in slots]
    active = Counter()
    pending, sent, halt = {}, SimpleQueue(), Event()
    transport, secrets = transport_factory(config)
    for row in todo:
        _check(row['payload'], secrets)

    def commit(future):
        row, position, slot = pending.pop(future)
        active[slot] -= 1
        result = future.result()
        _transition(db, row, 'in_flight', **result)
        if position is not None:
            circuit.settle(position, row)
        if progress:
            progress(
                f"{row['shard']} {row['question_id']} {row['variant']} seed={row['seed']} "
                f"HTTP {row['http_status']} {row['status']} {row['elapsed_ms']} ms, "
                f"new={len(circuit.sequence)}/{N_NEW - circuit.prior_requests}, known CNY={circuit.known}"
            )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        try:
            while todo or pending:
                for future in tuple(pending):
                    if future.done():
                        commit(future)
                circuit.check()
                if not todo:
                    if pending:
                        wait(pending, return_when=FIRST_COMPLETED)
                    continue
                available = [k for k in slots if active[k] < config['per_key_concurrency']]
                if (
                    not available
                    or len(pending) >= workers
                    or halt.is_set()
                    or not circuit.can_send()
                ):
                    if pending:
                        wait(pending, return_when=FIRST_COMPLETED)
                        continue
                    raise PredictionGateError(
                        'Dispatch halted or insufficient S17 paid budget for next intent'
                    )
                turn = len(circuit.sequence) % len(slots)
                slot = min(available, key=lambda k: (ready[k], (k - turn) % len(slots)))
                delay = max(earliest, ready[slot]) - clock()
                if delay > 0:
                    sleep(delay)
                    continue
                row = todo.popleft()
                _transition(
                    db, row, 'prepared', status='in_flight', run_id=run_id, started_at=now()
                )
                future = executor.submit(
                    _post, config, row, transport, secrets, clock, sent, halt, slot
                )
                pending[future] = row, None, slot
                active[slot] += 1
                wire = sent.get()
                if wire is None:
                    for dispatched in tuple(pending):
                        commit(dispatched)
                    circuit.check()
                    raise PredictionGateError(
                        'Intent cancelled before POST due to another worker stopping'
                    )
                pending[future] = row, circuit.start(), slot
                earliest, ready[slot] = wire + interval, wire + per_slot
                counts['new_model_calls'] += 1
                counts['network_calls'] += 1
        finally:
            halt.set()
            for future in tuple(pending):
                commit(future)


def _timings(rows):
    return [dict(timing=r['timing'], run_id=r['run_id']) for r in rows if 'timing' in r]


def _measure(events, limit, interval):
    """Check POST starts, completed writes and write-to-next-start quiet periods."""
    active, peak, runs, gaps = [], 0, set(), []
    previous = None
    latest_end = None
    for shard, run, timing in events:
        start, end, stamp, wire, slot = timing
        if (
            type(slot) is not int
            or slot not in (0, 1)
            or type(wire) is not int
            or not 0 <= start <= wire <= end
        ):
            raise PredictionGateError('Invalid slot or TLS timing')
        if previous:
            prev_shard, prev_run, (a, _, utc, sent, _) = previous
            if run < prev_run:
                raise PredictionGateError('POST order does not match the frozen run sequence')
            if run == prev_run:
                delta = start - a
                if shard != prev_shard and active and max(active) > start:
                    raise PredictionGateError('Overlapping prediction shards')
            else:
                if stamp < latest_end:
                    raise PredictionGateError('Overlapping prediction jobs')
                delta = round((stamp - utc).total_seconds() * 1e9)
                active = []
                latest_end = None
            quiet = delta - (sent - a)
            gaps.append((delta, quiet + wire - start, quiet))
            if min(gaps[-1]) < round(interval * 1e9):
                raise PredictionGateError('POST starts or TLS writes too close together')
        previous = shard, run, timing
        runs.add(run)
        active = [finish for finish in active if finish > start]
        active.append(end)
        peak = max(peak, len(active))
        if peak > limit:
            raise PredictionGateError('Too many simultaneous realtime requests')
        finish = stamp + timedelta(seconds=(end - start) / 1e9)
        latest_end = max(latest_end, finish) if latest_end else finish
    minima = [min(values) / 1e9 for values in zip(*gaps)] if gaps else [None] * 3
    return dict(
        measured_requests=len(events),
        measured_gaps=len(gaps),
        run_count=len(runs),
        peak_in_flight=peak,
        min_interval_seconds=minima[0],
        min_wire_interval_seconds=minima[1],
        min_wire_to_start_seconds=minima[2],
    )


def _flow(timings, config):
    """Measure the independently frozen network segments against their own limits."""
    limit = {V4_R3: 20, V4_R4: 32, V4_R5: 32}.get(config.get("version"))
    if (
        list(timings) != list(SHARDS[: len(timings)])
        or timings.get(SCOUT)
        or config['min_request_interval_seconds'] != 1.25
        or config['per_key_min_request_interval_seconds'] != 2.5
        or config['max_retries'] != 0
        or not limit
        or config['concurrency'] != limit
        or config['per_key_concurrency'] != limit // 2
        or config['key_slot_count'] != 2
    ):
        raise PredictionGateError('Unexpected full shard sequence or dispatch limits')
    grouped = {s: [(s, r['run_id'], r['timing']) for r in rows] for s, rows in timings.items()}
    events = [event for rows in grouped.values() for event in rows]
    result = _measure(events, limit, 1.25)
    by_slot = {
        str(k): _measure([e for e in events if e[2][4] == k], limit // 2, 2.5) for k in (0, 1)
    }
    result.update(
        concurrency=limit,
        per_key_concurrency=limit // 2,
        key_slot_count=2,
        max_retries=0,
        min_request_interval_seconds=1.25,
        per_key_min_request_interval_seconds=2.5,
        by_key_slot=by_slot,
        by_shard={s: _measure(rows, limit, 1.25) for s, rows in grouped.items()},
        clock='monotonic_ns',
        cross_run_clock='UTC',
        gap_scope=config['version']
        + ' POSTs, including shard and run boundaries, excluding offline reuse',
    )
    return result


def _credits(charges):
    """Use repriced R5 ledger rows. Original R4 provenance may legitimately have NULL cost."""
    result = {}
    for version, name in ((V3, 'v3'), (V4_R2, 'v4_r2'), (V4_R3, 'v4_r3'), (V4_R4, 'v4_r4')):
        paid = [Decimal(cost) for origin, cost in charges if origin == version]
        result['reused_from_' + name + '_requests'] = len(paid)
        result['reused_from_' + name + '_cost_cny'] = str(sum(paid, Decimal(0)))
    return result


def _inherited(index, config, counts):
    events = {v: {s: [] for s in SHARDS} for v in (V4_R3, V4_R4)}
    paid = {v: Decimal(0) for v in events}
    invalid = streak = 0
    for shard, entries in index.items():
        for _, source, _ in entries:
            if not source:
                continue
            prior = source['provenance']
            version = prior['experiment_version']
            if version not in events:
                continue
            timing = _timing(source['meta'], source['meta'], version)
            events[version][shard].append(dict(timing=timing, run_id=prior['run_id']))
            paid[version] += Decimal(source.get('replay_cost_cny', prior['cost_cny']))
            if source.get('replay_status') == 'invalid':
                invalid += 1
                streak += 1
            else:
                streak = 0
            if streak >= 5 or invalid >= 193:
                raise PredictionGateError(
                    'Frozen prefix already crossed the invalid response limit'
                )
    counts['v4_r3_flow_control'] = _flow(events[V4_R3], replay_settings(V4_R3))
    counts['v4_r4_flow_control'] = _flow(events[V4_R4], replay_settings(V4_R4))
    if paid[V4_R3] != R3_COST or paid[V4_R4] != R4_COST or invalid != R4_INVALID:
        raise PredictionGateError('R3/R4 charge or invalid inventory mismatch')
    counts['inherited_invalid_requests'] = invalid
    return _Circuit(
        config,
        sum(paid.values()),
        sum(R3_NETWORK) + sum(R4_NETWORK),
        prior_invalid=invalid,
        prior_streak=streak,
    )


def _check_rebound(rows):
    for row in rows:
        source = row.get('source')
        if not source:
            continue
        old = source['provenance']
        if (
            row['status'] != source.get('replay_status', 'success')
            or row['provider_request_id'] != old['provider_request_id']
            or row['cost_cny'] != source.get('replay_cost_cny', old['cost_cny'])
        ):
            raise PredictionGateError(
                'Rebound response differs from frozen source or approved charge'
            )


def _process(
    db,
    run_id,
    config,
    chosen,
    counts,
    *,
    auditing,
    progress=None,
    transport_factory=_client,
    clock=time.monotonic,
    sleep=time.sleep,
):
    """Replay the durable prefix once, then complete only consecutive authorized shards."""
    index = _index(db, config)
    circuit = _inherited(index, config, counts)
    charges = []
    pool = _scout_pool(db)
    files, timings, reused = {}, {}, {}
    billed_before = Decimal(0)
    chosen = tuple(chosen)
    through = SHARDS.index(chosen[-1])
    secrets = None
    if not auditing and counts.get('offline') is False:
        client = transport_factory(config)
        secrets = client[1]
        transport_factory = lambda _: client
        counts['credential_slots_checked'] = len(secrets)
        counts['dual_checked_receipts'] = 0
    for shard in SHARDS[: through + 1]:
        rows = _rows(db, index[shard], config)
        should_send = not auditing and (
            shard in chosen or chosen == tuple(SHARDS[1:]) and shard == SCOUT
        )
        replayed = _inspect(db, rows, config, recover=should_send, secret=secrets)
        timings[shard] = _timings(rows)
        _flow(timings, config)
        pending_prefix = False
        for row in rows:
            if 'source' in row:
                continue
            if row['status'] == 'in_flight':
                raise PredictionGateError(
                    'Unresolved intent without a receipt. Retransmission forbidden'
                )
            if row['status'] == 'prepared':
                pending_prefix = True
            elif pending_prefix:
                raise PredictionGateError('Out-of-order POST within an unfinished shard')
            else:
                circuit.settle(circuit.start(), row)
        circuit.check()
        if shard == SCOUT:
            _require_gate(rows, pool, counts, partial=should_send)
        current = counts['shards'][shard] = dict(
            new_reused_receipts=0,
            new_model_calls=0,
            network_calls=0,
            retries=0,
            new_cost_cny='0.00',
        )
        before = circuit.known
        previous = counts['new_model_calls']
        current['skipped_requests'] = len(replayed)
        try:
            if should_send and len(replayed) != len(rows):
                _reuse_sources(db, run_id, config, rows, current, secret=secrets)
                if shard == SCOUT:
                    _require_gate(rows, pool, counts, partial=True)
                _check_rebound(rows)
                _send(
                    db,
                    run_id,
                    config,
                    rows,
                    circuit,
                    counts,
                    transport_factory,
                    clock,
                    sleep,
                    progress,
                )
                replayed = _inspect(db, rows, config, recover=False)
                timings[shard] = _timings(rows)
            if len(replayed) != len(rows):
                raise PredictionGateError('A prior shard remains incomplete')
            _check_rebound(rows)
            files.update(replayed)
            if secrets:
                counts['dual_checked_receipts'] = len(files)
            counts['flow_control'] = _flow(timings, config)
            if shard == SCOUT:
                _require_gate(rows, pool, counts)
                current['scout_gate'] = counts['scout_gate']
        finally:
            new = circuit.known - before
            billed_before += new
            calls = counts['new_model_calls'] - previous
            hits = [r for r in rows if 'source' in r and r['status'] in ('success', 'invalid')]
            shard_charges = [
                (r['source']['provenance']['experiment_version'], r['cost_cny']) for r in hits
            ]
            charges.extend(shard_charges)
            reused.update({r['request_hash']: r['source']['provenance'] for r in hits})
            current.update(
                **_summary(rows),
                new_model_calls=calls,
                network_calls=calls,
                new_cost_cny=str(new) if new else '0.00',
                **_credits(shard_charges),
            )
            counts.update(
                **circuit.summary(),
                new_cost_cny=str(billed_before) if billed_before else '0.00',
                **_credits(charges),
            )
    if counts['flow_control']['measured_requests'] != len(circuit.sequence) or len(files) != len(
        reused
    ) + len(circuit.sequence):
        raise PredictionGateError('Realtime replay denominators diverged')
    if through == len(SHARDS) - 1 and (
        len(files) != N_REQUESTS
        or len(reused) != 210 + sum(R2_REUSE_COUNTS) + circuit.prior_requests
        or Decimal(counts['reused_from_v4_r2_cost_cny']) != R2_COST
        or Decimal(counts['reused_from_v3_cost_cny']) != REUSED_COST
        or Decimal(counts['reused_from_v4_r3_cost_cny']) != R3_COST
        or Decimal(counts['reused_from_v4_r4_cost_cny']) != R4_COST
        or counts['reused_from_v4_r4_requests'] != sum(R4_NETWORK)
        or len(circuit.sequence) + circuit.prior_requests != N_NEW
    ):
        raise PredictionGateError('Full experiment denominator mismatch')
    counts.update(
        verified_files=len(files),
        requests_verified=len(files),
        decimal_cost_mismatches=0,
        credential_matches=0,
        cost_cny=str(
            circuit.known
            + Decimal(counts['reused_from_v3_cost_cny'])
            + Decimal(counts['reused_from_v4_r2_cost_cny'])
            + Decimal(counts['reused_from_v4_r3_cost_cny'])
            + Decimal(counts['reused_from_v4_r4_cost_cny'])
        ),
    )
    if auditing:
        counts.update(
            files=files,
            reuse_provenance=reused,
            raw_cache_sha256_scope='One complete bound HTTP receipt for each request hash',
        )


def run_full_realtime(
    db,
    run_id,
    config,
    shards,
    counts,
    *,
    progress=print,
    transport_factory=_client,
    clock=time.monotonic,
    sleep=time.sleep,
):
    """Process authorized shards. With counts["offline"], only audit saved receipts."""
    shards = tuple(shards)
    if not ((len(shards) == 1 and shards[0] in SHARDS) or shards == tuple(SHARDS[1:])):
        raise PredictionGateError('Unknown, combined or reordered full prediction shards')
    counts.update(shards={}, retries=0, network_calls=0, new_model_calls=0, new_cost_cny='0.00')
    _process(
        db,
        run_id,
        config,
        shards,
        counts,
        auditing=bool(counts.get("offline")),
        progress=progress,
        transport_factory=transport_factory,
        clock=clock,
        sleep=sleep,
    )
