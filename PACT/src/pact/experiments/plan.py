"""Expand a question into repeated conditions and single-seed ablations."""

from __future__ import annotations

from pact.experiments.design import VARIANTS
from pact.experiments.inputs import news_prompt, no_news_prompt, repeated_requests
from pact.retrieval.ranking import question_query


def question_requests(config, q, record, pair):
    """Expand six repeated and nine single-seed treatments. No retrieval mode text is sent."""
    qid, cutoff = q['question_id'], q['_normalized_text_cutoff']
    if q['set'] != 'main' or qid != record['question_id'] or cutoff != record['text_cutoff']:
        raise PermissionError('Out-of-scope or unbound full prediction')
    ablation = dict(
        config, repeats=config['ablation_repeats'], repeat_seeds=[config['ablation_seed']]
    )
    for name, (condition, view, mode) in VARIANTS.items():
        main = name in config['conditions']
        text = '' if condition == 'A' else record['contexts'][name]['context']
        if condition in ('D', 'E'):
            prompt = no_news_prompt(cutoff, text)
            if '【焦点新闻】' in prompt:
                raise ValueError('Unexpected news marker in no-news condition')
        else:
            prompt = news_prompt(cutoff, question_query(q), text)
        yield from repeated_requests(
            config if main else ablation,
            question_id=qid,
            condition=condition,
            view_name=view,
            retrieval_mode=mode,
            text_cutoff=cutoff,
            context=text,
            user_prompt=prompt,
            shard=pair[0 if main else 1],
        )
