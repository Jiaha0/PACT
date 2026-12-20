"""Exclude source overlaps from the focal event family."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from datetime import datetime
from pathlib import Path

from pact.corpus.normalization import BEIJING
from pact.corpus.versions import _instant as parse_instant
from pact.graph.config import load_kg_config
from pact.serialization import sha256_text
from pact.storage import benchmark_root

BENCHMARK_FILES = ('questions.jsonl', 'articles.jsonl', 'evidence.jsonl', 'evidence_articles.jsonl')


def compact(text):
    """NFKC followed by removal of every Unicode character with isspace()."""
    return ''.join(
        character for character in unicodedata.normalize('NFKC', text) if not character.isspace()
    )


def _source_instant(value):
    """Frozen benchmark timestamps without an offset denote Beijing time."""
    stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(stamp, datetime):
        raise ValueError('Frozen family source requires a publication timestamp')
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        stamp = stamp.replace(tzinfo=BEIJING)
    return parse_instant(stamp)


class FocusMask:
    """Compact exact overlap with a static family publication-time gate.

    Index one compact minimum-length gram per source offset. A dictionary hit
    includes Python's full string equality check, so hash collisions cannot
    mask unrelated text. Long articles do not create substring tries. Every
    source offset is indexed, including sentence and former chunk boundaries.
    """

    def __init__(
        self,
        patterns,
        article_families=None,
        source_hashes=None,
        *,
        minimum_chars=None,
        family_earliest_at=None,
    ):
        if minimum_chars is None:
            minimum_chars = load_kg_config()[0]['focus_mask_minimum_overlap_chars']
        if type(minimum_chars) is not int or minimum_chars < 40:
            raise ValueError('Minimum compact-overlap length must be an integer of at least 40')
        self.minimum_chars = minimum_chars
        self.patterns = {
            text: tuple(sorted(families)) for text, families in sorted(patterns.items()) if text
        }
        self.article_families = article_families or {}
        self.source_hashes = source_hashes or {}
        self.family_earliest_at = {
            family: _source_instant(value)
            for family, value in sorted((family_earliest_at or {}).items())
        }
        families = {family for values in self.patterns.values() for family in values}
        families.update(family for values in self.article_families.values() for family in values)
        if families - self.family_earliest_at.keys():
            raise ValueError('Every event family requires its static earliest publication time')
        self.pattern_keys = list(self.patterns)
        self.pattern_hashes = [sha256_text(pattern) for pattern in self.pattern_keys]
        self.pattern_compacts = [compact(pattern) for pattern in self.pattern_keys]
        self._gram_sources = {}
        for index, pattern in enumerate(self.pattern_compacts):
            for start in range(len(pattern) - minimum_chars + 1):
                gram = pattern[start : start + minimum_chars]
                prior = self._gram_sources.get(gram)
                if prior is None:
                    self._gram_sources[gram] = index
                elif isinstance(prior, int):
                    if prior != index:
                        self._gram_sources[gram] = [prior, index]
                elif prior[-1] != index:
                    prior.append(index)
        for gram, sources in self._gram_sources.items():
            if isinstance(sources, list):
                self._gram_sources[gram] = tuple(sources)

    @classmethod
    def from_benchmark(cls, directory=None):
        directory = directory or benchmark_root() / 'data'
        loaded, hashes = {}, {}
        for filename in BENCHMARK_FILES:
            raw = (Path(directory) / filename).read_bytes()
            hashes[filename] = hashlib.sha256(raw).hexdigest()
            loaded[filename] = [
                json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()
            ]
        questions = {row['question_id']: row for row in loaded['questions.jsonl']}
        article_families = {}
        patterns = {}
        family_times = {}

        def add(text, family):
            if text:
                patterns.setdefault(text, set()).add(family)

        def add_time(value, family):
            instant = _source_instant(value)
            prior = family_times.get(family)
            family_times[family] = min(prior, instant) if prior is not None else instant

        for row in questions.values():
            family = row['event_family_id']
            for field in ('t_L', 'text_cutoff'):
                add_time(row['publication_interval'][field], family)
            article_families.setdefault(row['article_id'], set()).add(family)
            add(row['focus']['quote'], family)
            for context in row.get('context', []):
                add(context.get('quote', ''), family)
        for evidence in loaded['evidence.jsonl']:
            question = questions.get(evidence['question_id'])
            if question is None:
                raise ValueError('Evidence question missing from frozen question set')
            family = question['event_family_id']
            for article_id in evidence.get('related_article_ids', []):
                article_families.setdefault(article_id, set()).add(family)
        articles = loaded['articles.jsonl'] + loaded['evidence_articles.jsonl']
        found = set()
        for article in articles:
            families = article_families.get(article['article_id'], ())
            if families:
                found.add(article['article_id'])
                source_text = article.get('title', '') + '\n' + article.get('body', '')
                for family in families:
                    add_time(article['published_at'], family)
                    add(source_text, family)
        missing = set(article_families) - found
        if missing:
            raise ValueError(f'Frozen related article bodies missing: {sorted(missing)[:5]}')
        return cls(
            patterns,
            {key: tuple(sorted(value)) for key, value in article_families.items()},
            hashes,
            family_earliest_at=family_times,
        )

    def match_evidence(self, text, unit_disclosed_at):
        """One deterministic 40-character witness per eligible family/source.

        Offsets are in compact text, never presented as raw-document offsets.
        The original source digest and compact witness digest allow independent
        reconstruction without storing rewritten source evidence as a fact.
        """
        disclosed = parse_instant(unit_disclosed_at)
        normalized = compact(text)
        matched = {}
        for start in range(len(normalized) - self.minimum_chars + 1):
            gram = normalized[start : start + self.minimum_chars]
            sources = self._gram_sources.get(gram)
            if isinstance(sources, int):
                matched.setdefault(sources, (start, gram))
            elif sources is not None:
                for index in sources:
                    matched.setdefault(index, (start, gram))
        result = []
        for index, (unit_start, gram) in matched.items():
            for family in self.patterns[self.pattern_keys[index]]:
                earliest = self.family_earliest_at[family]
                if disclosed >= earliest:
                    result.append(
                        {
                            'event_family_id': family,
                            'pattern_sha256': self.pattern_hashes[index],
                            'unit_disclosed_at': disclosed.isoformat(),
                            'family_earliest_at': earliest.isoformat(),
                            'unit_compact_start': unit_start,
                            'pattern_compact_start': self.pattern_compacts[index].find(gram),
                            'overlap_chars': self.minimum_chars,
                            'matched_compact_sha256': sha256_text(gram),
                        }
                    )
        return sorted(result, key=lambda row: (row['event_family_id'], row['pattern_sha256']))

    def matches(self, text, unit_disclosed_at):
        return [
            (row['event_family_id'], row['pattern_sha256'])
            for row in self.match_evidence(text, unit_disclosed_at)
        ]

    def metadata(self):
        digest = hashlib.sha256()
        for text, families in self.patterns.items():
            digest.update(
                json.dumps([text, families], ensure_ascii=False, separators=(',', ':')).encode(
                    'utf-8'
                )
            )
            digest.update(b'\n')
        return {
            'policy': 'static_all_frozen_event_families_shared_by_B_F_C_D_E',
            'matching': 'NFKC, remove all Unicode isspace characters, then at least minimum_overlap_chars contiguous exact characters',
            'minimum_overlap_chars': self.minimum_chars,
            'algorithm': 'compact_gram_dictionary_with_full_string_equality_and_static_causal_gate',
            'causal_gate': 'unit_disclosed_at >= family_earliest_at; source unit time must be timezone-aware',
            'family_time_rule': 'min(all same-family question t_L and text_cutoff, all linked article/evidence_article published_at)',
            'naive_source_timezone': 'Beijing +08:00; query/unit timestamps remain strict timezone-aware',
            'family_earliest_at': {
                family: value.isoformat() for family, value in self.family_earliest_at.items()
            },
            'witness_offsets': 'compact source/unit text; one earliest unit gram and earliest source occurrence per family/source',
            'source_boundaries': 'focus/context and full title-newline-body; no concatenation of different sources',
            'pattern_digest': 'SHA256 of the original matched source, not the short matching gram',
            'article_id_to_announcement_id_mapping': 'unavailable; no cross-namespace ID matching; masking uses exact text overlap and propagates by source unit',
            'paraphrase_detection': False,
            'gram_count': len(self._gram_sources),
            'pattern_count': len(self.patterns),
            'pattern_manifest_sha256': digest.hexdigest(),
            'source_hashes': self.source_hashes,
        }
