"""Agent trajectories, score decomposition and comparisons with single-turn runs."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

from pact.agents.tools import SIGNATURES
from pact.benchmark import windows as benchmark_windows
from pact.benchmark.scoring import date_block_bootstrap, pair_selection_scores, score_selection
from pact.evaluation.prediction import (
    METRICS,
    MODES,
    SCORE_COLUMNS,
    _calendar,
    _count_positions,
    _diagnose,
    _distribution,
    _inputs,
    _invalid_reason,
    _position_summary,
    _quality_counts,
    _rate,
    prediction_label_access,
)
from pact.evaluation.single_turn import (
    CATEGORIES,
    KS,
    MAIN,
    SEEDS,
    SETS,
    SUPPORT,
    VARIANTS,
    WINDOWS,
    _mean,
    _mean_score,
    _prefix,
    _raw_counts,
    _summarize_pairs,
)
from pact.experiments.design import V4_R5
from pact.experiments.design import VARIANTS as DESIGN_VARIANTS
from pact.experiments.inputs import parse_predictions
from pact.serialization import strict_json_dumps
from pact.storage import DEV_IDS, main_questions

AGENTS = ('B_agent', 'F_agent', 'C_agent')


STATIC = ('B', 'F', 'C')


EXPERIMENT = STATIC + AGENTS


INTERNAL = (('C_agent', 'B_agent'), ('C_agent', 'F_agent'), ('F_agent', 'B_agent'))


EXPLORATION = tuple((name + '_agent', name) for name in STATIC)


INTERACTION = '(C_agent-C)-(B_agent-B)'


THRESHOLDS = (1.5, 2.0)


SHOCK = ('ShockHitRate/1.5', 'ShockHitRate/2.0', 'ShockRecall/1.5', 'ShockRecall/2.0', 'MeanAbsZ')


SHOCK_PAIRS = (('C', 'B'), ('C', 'F'), *INTERNAL[:2], ('C_agent', 'C'))


BANDS = ('0<|Z|<0.5', '0.5<=|Z|<1.5', '1.5<=|Z|<2.0', '|Z|>=1.5', '|Z|>=2.0')


ROLE = 'mechanistic_diagnostic_only_never_replaces_frozen_primary_score'


def _archived(db, qid, cutoff):
    """Read exactly one S17 question, ordered by repeat, with no reserve or pilot rows."""
    names = {value: key for key, value in DESIGN_VARIANTS.items()}
    predictions, native = {}, defaultdict(lambda: defaultdict(list))
    for row in db.execute(
        """
        SELECT request_hash,condition,view_name,retrieval_mode,repeat_idx,seed,text_cutoff,status,content
        FROM prediction_realtime_request WHERE experiment_version=? AND question_id=?
        ORDER BY condition,view_name,retrieval_mode,repeat_idx""",
        (V4_R5, qid),
    ):
        variant = names[row['condition'], row['view_name'], row['retrieval_mode']]
        i = row['repeat_idx']
        if row['text_cutoff'] != cutoff or row['seed'] != SEEDS[i]:
            raise ValueError('S17 question cutoff or seed mismatch')
        if variant in STATIC:
            predictions[variant, i] = (
                parse_predictions(row['content']) if row['status'] == 'success' else None
            )
        for window, k, raw in db.execute(
            """
                SELECT window_code,k,result_json FROM prediction_realtime_score
                WHERE request_hash=? AND scoring_mode='strict'""",
            (row['request_hash'],),
        ):
            result = json.loads(raw)
            runs = native[window, k][variant]
            if len(runs) != i or (result['qid'], result['window'], result['k']) != (qid, window, k):
                raise ValueError('S17 score key mismatch')
            runs.append(result)
    expected = {name: 3 if name in MAIN else 1 for name in VARIANTS}
    if (
        len(predictions) != 9
        or len(native) != 4
        or any(
            {name: len(runs) for name, runs in cell.items()} != expected for cell in native.values()
        )
    ):
        raise ValueError('S17 strict baseline is incomplete')
    return native, predictions


def _case_slots(score, labels, intervals, cutoff_day):
    """Only the selected A60 slots are needed later. Invalid slots keep their original rank."""
    result = []
    for p in score['positions']:
        sid = p['security_id']
        row = labels.get(sid, {}) if isinstance(sid, str) else {}
        reason = (
            _invalid_reason(sid, intervals, cutoff_day)
            if p['status'] == 'invalid_security_id'
            else p['status']
        )
        result.append(
            dict(
                rank=p['position'],
                security_id=sid,
                direction=p['direction'],
                status=p['status'],
                reason=reason,
                contribution=p['contribution'],
                eligible=row.get('eligible', False),
                **{field: row.get(field) for field in ('Z', 'AR', 'MAR')},
            )
        )
    return result


def _mechanism(runs, labels, pool_size):
    """Compute on strict native positions only. All k slots remain in the hit-rate denominator."""
    hits, correct, count, abs_z, repeat_means = Counter(), Counter(), Counter(), [], []
    for score in runs:
        values = []
        for p in score['positions']:
            if p['status'] != 'ok':
                continue
            z = labels[p['security_id']]['Z']
            magnitude = abs(z)
            values.append(magnitude)
            for threshold in THRESHOLDS:
                hits[threshold] += magnitude >= threshold
            if magnitude == 0:
                continue
            for band, inside in zip(
                BANDS,
                (
                    magnitude < 0.5,
                    0.5 <= magnitude < 1.5,
                    1.5 <= magnitude < 2,
                    magnitude >= 1.5,
                    magnitude >= 2,
                ),
                strict=True,
            ):
                if inside:
                    count[band] += 1
                    correct[band] += p['direction'] * z > 0
        abs_z.extend(values)
        if values:
            repeat_means.append(_mean(values))
    entry = {
        'MeanAbsZ': _mean(abs_z),
        'known': len(abs_z),
        'sum_abs_z': math.fsum(abs_z),
        'repeat_mean_abs_z': _mean(repeat_means),
        'correct': correct,
        'count': count,
    }
    for threshold in THRESHOLDS:
        entry[f'ShockHitRate/{threshold}'] = hits[threshold] / (len(runs) * runs[0]['k'])
        entry[f'ShockRecall/{threshold}'] = (
            hits[threshold] / (len(runs) * pool_size[threshold]) if pool_size[threshold] else None
        )
    return entry


def _shock_table(cells, ids, dates, config):
    """Conditioned directions are slot counts. All five paired tests are news-equal."""
    summary, contrasts = {}, {}
    for name in (*VARIANTS, *AGENTS):
        group = [cells[q]['mechanism'][name] for q in ids]
        item = summary[name] = {}
        for metric in SHOCK:
            values = [r[metric] for r in group if r[metric] is not None]
            item[metric] = {'value': _mean(values), 'n_questions': len(values)}
        known = sum(r['known'] for r in group)
        item['MeanAbsZ'].update(
            n_known_slots=known,
            slot_weighted_mean=math.fsum(r['sum_abs_z'] for r in group) / known if known else None,
            repeat_then_question_mean=_mean(
                r['repeat_mean_abs_z'] for r in group if r['repeat_mean_abs_z'] is not None
            ),
        )
        item['directional_accuracy'] = {
            band: _rate(
                sum(r['correct'][band] for r in group), sum(r['count'][band] for r in group)
            )
            for band in BANDS
        }
    for metric in SHOCK:
        pairs = contrasts[metric] = {}
        for left, right in SHOCK_PAIRS:
            records = []
            for q in ids:
                group = cells[q]['mechanism']
                a, b = group[left][metric], group[right][metric]
                if a is not None and b is not None:
                    records.append(dict(qid=q, D=cells[q]['day'], value=a - b))
            trial = date_block_bootstrap(
                records,
                dates,
                block_length=10,
                n_bootstrap=config['n_bootstrap'],
                seed=config['bootstrap_seed'],
            )
            pairs[left + '-' + right] = dict(
                value=_mean(row['value'] for row in records),
                n_questions=len(records),
                questions=records,
                bootstrap={'10': {'value': trial}},
            )
    return dict(
        diagnostic_role=ROLE,
        table_note={'diagnostic_role': ROLE},
        n_supported=len(ids),
        conditions=summary,
        contrasts=contrasts,
    )


def _paired(samples, dates, config, *, baseline=None):
    """Pair nested differences with shared unknown-stock coefficients, just as for S17 H2."""
    pairs = EXPLORATION if baseline else INTERNAL
    output = {left + '-' + right: [] for left, right in pairs}
    if baseline:
        output[INTERACTION] = []
    for q, cell in samples.items():
        strict = cell['strict']
        right_hand = cell['seed_202601'] if baseline == 'same_seed_202601' else strict
        gains = {}
        for left, right in pairs:
            pair = pair_selection_scores(strict[left], right_hand[right])
            output[left + '-' + right].append(dict(pair, D=cell['day']))
            if baseline:
                gains[right] = dict(
                    strict[left],
                    score=pair['value'],
                    unknown_coefficients=pair['unknown_coefficients'],
                )
        if baseline:
            interaction = pair_selection_scores(gains['C'], gains['B'])
            output[INTERACTION].append(dict(interaction, D=cell['day']))
    return _summarize_pairs(output, dates, config)


def _agent_means(samples, mode, names):
    return {
        name: dict(
            n_questions=len(samples),
            n_runs=3 if name in STATIC else 1,
            **{key: _mean(d[mode][name][key] for d in samples.values()) for key in METRICS},
        )
        for name in names
    }


def _summary(cells, ids, dates, config, questions):
    samples = {q: cells[q] for q in ids if q in cells}
    result = dict(
        n_total=len(ids),
        n_supported=len(samples),
        supported_qids=list(samples),
        unsupported_qids=[q for q in ids if q not in cells],
        strict_means=_agent_means(samples, 'strict', EXPERIMENT),
        diagnostic_means={m: _agent_means(samples, m, AGENTS) for m in MODES[1:]},
        strict_contrasts=_paired(samples, dates, config),
        categories={},
    )
    for baseline in ('same_seed_202601', 'three_seed_mean'):
        result[baseline] = _paired(samples, dates, config, baseline=baseline)
    for category in CATEGORIES:
        selected = [q for q in ids if questions[q]['category'] == category]
        group = {q: samples[q] for q in selected if q in samples}
        result['categories'][category] = dict(
            n_total=len(selected),
            n_supported=len(group),
            strict_means=_agent_means(group, 'strict', EXPERIMENT),
            strict_contrasts=_paired(group, dates, config),
        )
    return result


def _curve(cells, ids, window, names):
    curves = {}
    for n in range(1, 31):
        native = cells[window, 10 if n <= 10 else 30]
        group = [native[q]['prefix'][n] for q in ids if q in native]
        curves[str(n)] = {
            name: dict(
                n_questions=len(group),
                **{
                    f: _mean(entry[name][f] for entry in group) for f in ('score', 'lower', 'upper')
                },
            )
            for name in names
        }
    return curves


def _position_metrics(group, n_total, k):
    counts, raw = Counter(), Counter()
    for item in group:
        counts.update(item['positions'])
        raw.update(item['raw'])
    result = dict(
        _position_summary(counts), n_supported=len(group), n_total=n_total, raw_metrics={}
    )
    for field in ('Z', 'AR', 'MAR'):
        n = raw[field + '_known']
        result['raw_metrics'][field] = dict(
            n_known=n,
            mean_raw_known_slot=raw[field + '_sum'] / n if n else None,
            mean_signed_known_sum_over_k=raw[field] / len(group) if group else None,
            mean_signed_known_slot=raw[field] * k / n if n else None,
        )
    return result


def _agent_diagnostics(cells, ids, episodes):
    result = {'conditions': {}}
    for name in AGENTS:
        group = [episodes[q][name] for q in ids]
        positions, windows = {}, {}
        for window in WINDOWS:
            windows[window] = {}
            for k in KS:
                subset = [
                    cells[window, k][q]['quality'][name] for q in ids if q in cells[window, k]
                ]
                windows[window]['top' + str(k)] = _position_metrics(subset, len(ids), k)
                if window == 'A60':
                    positions[k] = Counter()
                    for item in subset:
                        positions[k].update(item['positions'])
        tools = Counter({signature.split('(')[0]: 0 for signature in SIGNATURES[name]})
        for row in group:
            tools.update(row['telemetry']['tool_calls'])
        result['conditions'][name] = dict(
            _diagnose(group, positions),
            windows=windows,
            episodes={q: episodes[q][name]['telemetry'] for q in ids},
            tool_calls=dict(tools),
            zero_tool_episodes=sum(r['telemetry']['tool_rounds'] == 0 for r in group),
            zero_valid_tool_episodes=sum(r['telemetry']['valid_tool_calls'] == 0 for r in group),
            format_error_steps=sum(r['telemetry']['format_error_steps'] for r in group),
            truncated_tool_call_steps=sum(
                r['telemetry']['truncated_tool_call_steps'] for r in group
            ),
            **{
                field: _distribution([r['telemetry'][field] for r in group])
                for field in (
                    'tool_rounds',
                    'cumulative_tool_chars',
                    'unique_companies',
                    'valid_tool_calls',
                    'step_count',
                )
            },
        )
    return result


def _table(day, strict, diagnostics, k, curve_names):
    return dict(
        day=day,
        strict={name: _mean_score(strict[name]) for name in EXPERIMENT},
        seed_202601={name: _mean_score(strict[name][:1]) for name in STATIC},
        prefix={
            n: {name: _prefix(strict[name], n) for name in curve_names}
            for n in range(1 if k == 10 else 11, k + 1)
        },
        **diagnostics,
    )


def _agent_runs(qid, group, labels, window, k, *, records=None):
    """Call the frozen scorer. Reuse results across modes only for identical parsed inputs."""
    runs, diagnostic = {}, {mode: {} for mode in MODES[1:]}
    for name in AGENTS:
        episode = group[name]
        for mode in MODES:
            if mode != 'strict' and episode[mode] == episode['strict']:
                result = runs[name][0]
            else:
                result = score_selection(episode[mode], labels, qid=qid, window=window, k=k, clip=3)
            if mode == 'strict':
                runs[name] = [result]
            elif result['status'] == 'scored':
                diagnostic[mode][name] = _mean_score([result])
            if records is not None:
                records.append(
                    (
                        episode['episode_hash'],
                        window,
                        k,
                        mode,
                        *(result.get(key) for key in METRICS),
                        result['label_fingerprint'],
                        strict_json_dumps(result),
                    )
                )
    return runs, diagnostic


def _question(qid, group, archived, inputs, intervals, cutoff_day, records, native, common):
    base, predictions = archived
    overlap = inputs['A60'][1].keys() & inputs['A5d'][1].keys()
    if inputs['A60'][0] != inputs['A5d'][0]:
        raise ValueError('Inconsistent reaction date')
    cases = {}
    for window, (day, eligible, labels) in inputs.items():
        index = {item['security_id']: item for item in labels}
        shared = [dict(item, eligible=item['security_id'] in overlap) for item in labels]
        pool_size = {
            t: sum(index[sid]['Z'] is not None and abs(index[sid]['Z']) >= t for sid in eligible)
            for t in THRESHOLDS
        }
        for k in KS:
            agents, diagnostic = _agent_runs(qid, group, labels, window, k, records=records)
            runs = {**base[window, k], **agents}
            fingerprint = agents['C_agent'][0]['label_fingerprint']
            if any(
                row['label_fingerprint'] != fingerprint
                or row['n_eligible'] != len(eligible)
                or (row['status'] == 'scored') != (len(eligible) >= k)
                for scores in runs.values()
                for row in scores
            ):
                raise ValueError('S17/S18 label support or fingerprint mismatch')
            if window == 'A60' and k == 30 and qid not in DEV_IDS:
                cases = {
                    name: _case_slots(runs[name][0], index, intervals, cutoff_day)
                    for name in EXPERIMENT
                }
            if len(eligible) < k:
                continue
            cell = native[window, k][qid] = _table(day, runs, diagnostic, k, (*MAIN, *AGENTS))
            cell['mechanism'] = {
                name: _mechanism(scores, index, pool_size) for name, scores in runs.items()
            }
            cell['quality'] = {}
            for name, scores in agents.items():
                counts = _quality_counts(scores[0])
                _count_positions(counts, scores[0], eligible, intervals, cutoff_day)
                raw = _raw_counts(scores)
                for p in scores[0]['positions']:
                    if p['status'] in ('ok', 'future_label_missing'):
                        stock = index[p['security_id']]
                        for field in ('Z', 'AR', 'MAR'):
                            if stock[field] is not None:
                                raw[field + '_sum'] += stock[field]
                cell['quality'][name] = {'positions': counts, 'raw': raw}
            if len(overlap) < k:
                continue
            if len(overlap) == len(eligible):
                common[window, k][qid] = cell
            else:
                shared_runs, shared_diag = _agent_runs(qid, group, shared, window, k)
                for name in STATIC:
                    shared_runs[name] = [
                        score_selection(
                            predictions[name, i], shared, qid=qid, window=window, k=k, clip=3
                        )
                        for i in range(3)
                    ]
                common[window, k][qid] = _table(day, shared_runs, shared_diag, k, AGENTS)
    return cases


def _telemetry(db, row):
    tools, companies = Counter(), set()
    chars = steps = valid = format_errors = truncated = 0
    for step in db.execute(
        """
        SELECT step_idx,content,tool_calls_json,company_ids_json,tool_output_text,
               tool_observation_chars,cumulative_tool_chars_after,valid_tool_calls
        FROM prediction_agent_r3_step WHERE episode_hash=? ORDER BY step_idx""",
        (row['episode_hash'],),
    ):
        if (
            step['step_idx'] != steps
            or len(step['tool_output_text'] or '') != step['tool_observation_chars']
        ):
            raise ValueError('Missing agent step or incorrect observation length')
        steps += 1
        chars += step['tool_observation_chars']
        if chars != step['cumulative_tool_chars_after'] or chars > 12000:
            raise ValueError('Agent tool observation budget mismatch')
        calls = json.loads(step['tool_calls_json'] or '[]')
        if calls == [{'tool': '_format_error', 'args': {}}]:
            if step['valid_tool_calls']:
                raise ValueError('Format feedback cannot be a valid tool call')
            format_errors += 1
        else:
            if len(calls) == 3:
                requested = json.loads(step['content'])['tool_calls']
                if requested[:3] != calls:
                    raise ValueError('Recorded tool calls differ from the first three requested')
                truncated += len(requested) > 3
            tools.update(call['tool'] for call in calls)
        companies.update(json.loads(step['company_ids_json'] or '[]'))
        valid += step['valid_tool_calls']
    if (
        not 1 <= steps <= 4
        or (steps, valid, chars)
        != (row['step_count'], row['valid_tool_calls'], row['cumulative_tool_chars'])
        or row['tool_rounds'] != steps - 1
    ):
        raise ValueError('Agent episode telemetry does not match its steps')
    return dict(
        step_count=steps,
        tool_rounds=row['tool_rounds'],
        valid_tool_calls=valid,
        format_error_steps=format_errors,
        truncated_tool_call_steps=truncated,
        tool_calls=dict(tools),
        cumulative_tool_chars=chars,
        unique_companies=len(companies),
        company_ids=sorted(companies),
        status=row['status'],
        cost_cny=row['cost_cny'],
    )


def _agent_matrix(db, config):
    """Validate all episodes and inclusion masks before granting any outcome access."""
    if (
        config['version'] != 'agent_v1_r3'
        or config['scope'] != 'main_719'
        or config['answers_version'] != 'answers_v2'
        or config['primary_evaluation_set'] != 'rest_689'
        or tuple(config['evaluation_sets']) != SETS
        or tuple(config['conditions']) != AGENTS
        or config['repeats'] != 1
        or config['seed'] != 202601
        or config['max_tool_rounds'] != 3
        or config['max_tool_chars'] != 12000
        or tuple(config['window_codes']) != WINDOWS
        or config['primary_window'] != 'A60'
        or (config['primary_k'], config['supplementary_k']) != KS
        or config['clip'] != 3
        or config['gamma'] != 0
        or tuple(config['block_lengths']) != (10, 5, 20)
        or config['n_bootstrap'] != 5000
        or config['bootstrap_seed'] != 20261213
    ):
        raise PermissionError('Unexpected agent scoring configuration')
    questions = {q['question_id']: q for q in main_questions() if q['set'] == 'main'}
    if (
        len(questions) != 719
        or len(DEV_IDS) != 30
        or not DEV_IDS < questions.keys()
        or any(q['category'] not in CATEGORIES for q in questions.values())
    ):
        raise PermissionError('Missing frozen main questions')
    episodes = {q: {} for q in questions}
    for row in db.execute(
        """SELECT * FROM prediction_agent_r3_episode WHERE experiment_version=?
                          ORDER BY question_id,condition""",
        (config['version'],),
    ):
        q, name = row['question_id'], row['condition']
        if (
            q not in questions
            or name not in AGENTS
            or name in episodes[q]
            or row['seed'] != 202601
            or row['text_cutoff'] != questions[q]['_normalized_text_cutoff']
            or (row['max_tool_rounds'], row['max_tool_chars']) != (3, 12000)
        ):
            raise PermissionError('Unexpected agent episode identity, cutoff or budget')
        if row['status'] not in ('success', 'invalid', 'missing', 'http_error'):
            raise ValueError('All agent episodes must be terminal before scoring')
        content = row['content'] if row['http_status'] == 200 else None
        item = episodes[q][name] = {
            key: row[key]
            for key in (
                'episode_hash',
                'status',
                'http_status',
                'finish_reason',
                'cost_cny',
                'prompt_tokens',
                'completion_tokens',
                'reasoning_tokens',
                'cached_tokens',
            )
        }
        item['telemetry'] = _telemetry(db, row)
        for mode in MODES:
            item[mode] = parse_predictions(content, mode)
        if row['status'] == 'success':
            if (
                row['parse_status'] != 'strict'
                or len(item['strict'] or []) != 30
                or item['strict'] != json.loads(row['parsed_json'])
            ):
                raise ValueError('Agent final JSON differs from recorded successful action')
        else:
            item['strict'] = None
    if any(set(group) != set(AGENTS) for group in episodes.values()):
        raise ValueError('Incomplete agent matrix')
    return questions, episodes


def _persist(db, run_id, records):
    """Only new rows may be written. Append after all computation to minimize the SQLite write lock."""
    columns = ('episode_hash', *SCORE_COLUMNS[1:])
    fields = ','.join(columns)
    expected = {
        (r[0], w, k, m)
        for r in db.execute("""SELECT episode_hash FROM prediction_agent_r3_episode
        WHERE experiment_version='agent_v1_r3'""")
        for w in WINDOWS
        for k in KS
        for m in MODES
    }
    if len(records) != len(expected) or {r[:4] for r in records} != expected:
        raise ValueError('Incomplete agent score bindings')
    existing = {
        tuple(r)[:4]: tuple(r)
        for r in db.execute(f"""SELECT {fields} FROM prediction_agent_r3_score
        WHERE episode_hash IN (SELECT episode_hash FROM prediction_agent_r3_episode WHERE experiment_version='agent_v1_r3')""")
    }
    pending = []
    for row in records:
        previous = existing.get(row[:4])
        if previous is None:
            pending.append((*row, run_id))
        elif previous != row:
            raise ValueError('Recomputed result differs from immutable agent score')
    if pending:
        placeholders = ','.join('?' for _ in pending[0])
        db.executemany(
            f'INSERT INTO prediction_agent_r3_score({fields},run_id) VALUES ({placeholders})',
            pending,
        )


def _agent_reports(questions, episodes, native, common, cases, sets, dates, config, progress):
    info = dict(
        version=config['version'],
        config_sha256=config['config_sha256'],
        scope=config['scope'],
        primary_evaluation_set='rest_689',
        evaluation_sets=list(sets),
        request_count=len(questions) * 3,
        baseline_version=V4_R5,
        seed=202601,
    )
    bootstrap = dict(
        block_lengths=config['block_lengths'],
        n_bootstrap=config['n_bootstrap'],
        seed=config['bootstrap_seed'],
        n_trading_days=len(dates),
        primary_block_length=10,
        first_trading_day=dates[0],
        last_trading_day=dates[-1],
        method='新闻等权，非循环交易日移动块含无题日，按日期重数重复计算逐题配对均值。'
        '百分位区间、中心化双侧检验，空抽样失败且不重抽，未作多重校正。',
    )
    scores = dict(
        info,
        sets={},
        bootstrap=bootstrap,
        primary_window='A60',
        primary_k=10,
        scope_note='rest_689 为本实验校准以外的主分析，all_719 含开发集，dev_30 单列。'
        '同一条新闻的三次基线预测先求均值，另列同种子配对。'
        '跨范式增益为自主条件减同资料单轮条件，交互项为图谱增益减文本增益。',
        support_note='按事前合法池确定每题支持，无效与缺位计 −1。公共池取 A60 与 A5d 合法证券交集，'
        '重新评分但不补位。前缀曲线 1–10 用 k=10 支持，其余用 k=30 支持。'
        '诊断分别只去外层围栏或后缀。缺失未来收益按同题同股票共享未知量配对。',
    )
    diagnostics = dict(
        info,
        sets={},
        case_slots=cases,
        tool_note='各条件以该集合全部终态会话为分母。zero_tool_episodes 为零轮工具会话，'
        'zero_valid_tool_episodes 还包括已发起工具轮但无有效调用的会话。首步合法作答仍照常计分。'
        'format_error_steps 为中间格式错误反馈步数，占用轮次但不计工具调用。'
        'truncated_tool_call_steps 为请求超过三项且仅执行前三项的步数，工具频次仅计实际执行项。',
        case_slots_note='仅 rest_689，A60，种子 202601 原始前 30 槽。不支持题为空列表。'
        '重复与非法槽即使能匹配原值也仅作案例展示，不计作有效选择。',
        position_note='合法池命中按原始代码计。有效选择还需无重复且方向合法。方向准确率分母为已知有效槽，'
        '另报剔除零变动后的准确率。Z、AR、MAR 不截尾，分报已知槽原值均值和乘预测方向后的均值，'
        '后者分别以所有 k 槽与已知槽为分母。工具指标包括全部终态会话，检视公司按会话去重。',
    )
    mechanism = dict(
        info,
        sets={},
        diagnostic_role=ROLE,
        table_note={'diagnostic_role': ROLE, 'description': '不替代冻结主分的机制诊断。'},
        bootstrap=dict(bootstrap, block_lengths=[10]),
        method='严格原生窗口。ShockHitRate 的分母为全部 k 槽，缺位、非法、重复和未知不命中。'
        'ShockRecall 的分母为当题池内已知 |Z| 达到阈值的合法股数，为零时不纳入。'
        '先按题内固定种子平均再新闻等权。MeanAbsZ 合并题内有效已知槽求均值，无已知槽则为空，'
        '另报全槽加权与先平均种子的敏感性。各幅度档方向准确率为 d×Z>0 的有效已知槽比例。'
        '配对只用两侧均有该指标的题，C_agent-C 对照 C 三次重复均值。',
    )
    for label, ids in sets.items():
        result = scores['sets'][label] = dict(
            question_ids=ids, windows={}, common_pool={}, prefix_curves={}, common_prefix_curves={}
        )
        diagnostics['sets'][label] = _agent_diagnostics(native, ids, episodes)
        shock = mechanism['sets'][label] = dict(windows={}, diagnostic_role=ROLE)
        for window in WINDOWS:
            native_result = result['windows'][window] = {}
            shared_result = result['common_pool'][window] = {}
            shock_result = shock['windows'][window] = {}
            for k in KS:
                key = str(k)
                current, shared = native[window, k], common[window, k]
                native_result[key] = _summary(current, ids, dates, config, questions)
                shared_result[key] = _summary(shared, ids, dates, config, questions)
                shared_result[key]['native_pool_same_questions'] = _agent_means(
                    {q: current[q] for q in ids if q in shared}, 'strict', EXPERIMENT
                )
                supported = native_result[key]['supported_qids']
                shock_result[key] = _shock_table(current, supported, dates, config)
                if progress:
                    progress(
                        f'{label} {window} k={k} paired agent and mechanism bootstrap completed'
                    )
            result['prefix_curves'][window] = _curve(native, ids, window, (*MAIN, *AGENTS))
            result['common_prefix_curves'][window] = _curve(common, ids, window, AGENTS)
    return scores, diagnostics, mechanism


def score_agents(db, run_id, config, progress=None):
    """Stage results in memory until all checks pass. Caller owns the transaction and publication."""
    questions, episodes = _agent_matrix(db, config)
    sets = dict(
        zip(
            SETS,
            (sorted(questions.keys() - DEV_IDS), sorted(questions), sorted(DEV_IDS)),
            strict=True,
        )
    )
    dates = _calendar(config)
    intervals = {
        sid: (start, end)
        for sid, start, end in db.execute(
            "SELECT security_id,listing,delisting FROM security_market_map WHERE version='answers_v2'"
        )
    }
    records, cases = [], {}
    native, common = defaultdict(dict), defaultdict(dict)
    with prediction_label_access(sets['all_719'], scope='main_719'):
        for i, qid in enumerate(sets['all_719'], 1):
            text_cutoff = questions[qid]['_normalized_text_cutoff']
            cutoff = benchmark_windows.local_time(text_cutoff)
            archived = _archived(db, qid, text_cutoff)
            inputs = {w: _inputs(db, qid, w, cutoff, scope='main_719') for w in WINDOWS}
            case = _question(
                qid,
                episodes[qid],
                archived,
                inputs,
                intervals,
                int(cutoff.strftime('%Y%m%d')),
                records,
                native,
                common,
            )
            if qid not in DEV_IDS:
                cases[qid] = case
            if progress and (i % 25 == 0 or i == 719):
                progress(f'{i}/719 paired agent questions scored, {len(records)} rows staged')
    for label, ids in sets.items():
        for window, expected in zip(WINDOWS, SUPPORT[label], strict=True):
            for k in KS:
                if (
                    len(native[window, k].keys() & set(ids)) != expected
                    or len(common[window, k].keys() & set(ids)) != SUPPORT[label][1]
                ):
                    raise ValueError('Agent and frozen S17 support disagree')
    if len(records) != 25884 or set(cases) != set(sets['rest_689']):
        raise ValueError('Missing agent scores or case slots')
    scores, diagnostics, mechanism = _agent_reports(
        questions, episodes, native, common, cases, sets, dates, config, progress
    )
    _persist(db, run_id, records)
    scores.update(score_rows=len(records), score_differences=0)
    return scores, diagnostics, mechanism
