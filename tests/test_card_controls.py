"""Small deterministic fixtures for passage cards, omitted scores and matched quotas."""

import re
import sqlite3
from datetime import datetime
from types import SimpleNamespace

import pytest

from pact.agents import protocol, tools
from pact.experiments.inputs import parse_reader_predictions
from pact.retrieval import cards
from pact.serialization import sha256_text
from pact.storage import agent_configuration

CUTOFF = datetime.fromisoformat("2026-01-20T09:00:00+08:00")


def chunk(name, text, rank=1, start=0):
    return dict(
        chunk_id=name,
        unit_id="u",
        announcement_id="doc",
        blocked=0,
        is_core_topic=1,
        char_start=start,
        char_end=start + len(text),
        text=text,
        chunk_sha256=sha256_text(text),
        source_ranks={"dense": rank},
        score=1 / (60 + rank),
    )


def test_excerpt_boundaries_and_overlaps():
    line = "." * 230 + "ABC"
    terms = cards._terms("abc")
    score, offset, excerpt = cards.best_window(line, terms)
    assert (score, offset, excerpt) == (3, 33, line[33:])
    repeated = chunk("second", "ABC", rank=2, start=230)
    evidence = cards.excerpts([chunk("first", line), repeated], terms, 2)
    assert len(evidence) == 1
    assert evidence[0]["doc_char_start"] == 33 and evidence[0]["doc_char_end"] == 233
    assert cards.best_window("a" * 220, cards._terms("aa"))[:2] == (199, 0)


def test_issuer_ranking_requires_an_eligible_unmasked_source():
    item = chunk("01", "Product")
    resolver = SimpleNamespace(for_announcement=lambda *_: dict(company_key="x", listed_as_of=True))

    def group(rows, eligible=("doc",), blocked=()):
        return cards.issuer_groups(rows, resolver, CUTOFF, eligible, blocked, "text_chunks")

    ranked = group([item, item, chunk("02", "Supplier", rank=2)])
    assert len(ranked) == 1 and ranked[0][0] == pytest.approx(1 / 61 + 0.45 / 62)
    assert len(ranked[0][3]) == 2
    for kwargs in [dict(eligible=()), dict(blocked=("u",))]:
        with pytest.raises(ValueError, match="PIT"):
            group([item], **kwargs)
    for change in [dict(text="changed"), dict(is_core_topic=0), dict(blocked=1), dict(score=1)]:
        with pytest.raises(ValueError):
            group([dict(item, **change)])
    resolver.for_announcement = lambda *_: dict(listed_as_of=False)
    assert group([item]) == []


def test_passage_session_denies_fact_and_graph_inputs():
    with sqlite3.connect(":memory:", cached_statements=0) as db:
        db.execute("CREATE TABLE text_chunks (value INTEGER)")
        db.execute("CREATE TABLE fact_texts (value INTEGER)")
        db.execute("CREATE TABLE graph_edges (value INTEGER)")
        reads = cards.isolate(db, "text_chunks", fts=True)
        db.execute("SELECT * FROM text_chunks")
        assert "text_chunks" in reads
        for query in ("SELECT * FROM fact_texts", "SELECT * FROM graph_edges"):
            with pytest.raises(sqlite3.DatabaseError):
                db.execute(query)


def test_no_score_preserves_evidence_and_header_order():
    security = dict(pit_name="Firm", pit_code="000002", listed_as_of=True)
    resolver = SimpleNamespace(resolve=lambda *_: security)
    suffix = " | 证据1(FY2024): reported 10 tonnes"
    line = "[C5-1] 000002 Firm (score=0.3567)" + suffix
    record = dict(
        company=dict(company_key="firm", score=0.3567, supporting_edge_ids=["id"]),
        rendered_text=line,
        rendered_evidence=[
            dict(
                edge_id="id", unit_id="u", announcement_id="a", evidence_quote="reported 10 tonnes"
            )
        ],
    )
    args = dict(
        resolver=resolver, cutoff=CUTOFF, expected_sha256=sha256_text(line), expected_count=1
    )
    original = dict(context=line, packed_records=[record])
    updated = cards.hide_graph_scores(original, **args)
    assert updated["context"] == "[C5N-1] 000002 Firm" + suffix
    assert original["context"] == line
    with pytest.raises(ValueError, match="replay"):
        cards.hide_graph_scores(dict(original, context=line + " changed"), **args)
    record["rendered_evidence"][0]["evidence_quote"] = "other"
    with pytest.raises(ValueError, match="support"):
        cards.hide_graph_scores(original, **args)


def test_equal_quotas_only_change_counts():
    q = dict(
        set="main", _normalized_text_cutoff=CUTOFF.isoformat(), focus={"quote": "Synthetic news"}
    )
    config = agent_configuration()
    base = protocol.first_messages(config, q, "B_agent")
    sym = protocol.first_messages(config, q, "B_agent_sym")
    assert base[0] == sym[0]
    assert re.sub(r"top_k=\d+", "", base[1]["content"]) == re.sub(
        r"top_k=\d+", "", sym[1]["content"]
    )
    assert tools.source_arm("B_agent_sym") == "B_agent"
    for i, params in enumerate(({"query": "news"}, {"company": "issuer"}, {"chunk_id": "id"})):
        call = {"tool": tools.SIGNATURES["B_agent"][i].split("(")[0], "args": params}
        for name, expected, cap in (("B_agent", (8, 4, 6), 15), ("B_agent_sym", (12, 10, 12), 20)):
            assert tools._parse(name, call)[1]["top_k"] == expected[i]
            assert tools._parse(name, dict(call, args=dict(params, top_k=99)))[1]["top_k"] == cap


def test_reader_protocol_preserves_invalid_slots_and_transport_losses():
    bare = '{"predictions":[{"security_id":"000001.SZ","direction":1},null]}'
    wrapped = "```json\n" + bare + "\n```"
    assert parse_reader_predictions(wrapped, "Qwen") is None
    assert parse_reader_predictions(wrapped, "DeepSeek") == parse_reader_predictions(bare, "Qwen")
    assert parse_reader_predictions(wrapped, "DeepSeek")[0]["security_id"] == "000001.SZ"
    for reader in ("DeepSeek", "Qwen"):
        assert parse_reader_predictions(None, reader) is None
        assert parse_reader_predictions("answer: " + wrapped, reader) is None
        assert parse_reader_predictions(bare, reader)[1] is None
    with pytest.raises(ValueError):
        parse_reader_predictions(bare, "unknown")


def test_consecutive_sentences_preserve_offsets_and_punctuation():
    text = "  Alpha。  Beta！\nGamma。 " + "x" * 201
    item = chunk("first", text, start=20)
    terms = cards._terms("Alpha Beta Gamma")
    selected = cards.excerpts([item], terms, 1, consecutive=True)[0]
    assert selected["excerpt"] == "Alpha。  Beta！\nGamma。"
    assert selected["doc_char_start"] == 22
    assert selected["doc_char_end"] == 22 + len(selected["excerpt"])
    assert cards.excerpts([item], terms, 1)[0]["excerpt"] == "Alpha。"
    prefix = "A" * 197 + "。"
    assert next(cards._spans(prefix + "B。C。", True)) == (0, prefix + "B。")
    assert (
        cards.excerpts(
            [chunk("long", "z" * 205 + "ABC")], cards._terms("abc"), 1, consecutive=True
        )[0]["excerpt"]
        == "z" * 197 + "ABC"
    )


def test_only_accepted_long_cards_reserve_text(monkeypatch):
    resolver = SimpleNamespace(
        document=lambda *_: dict(effective_from=CUTOFF.isoformat(), report_year=2025)
    )

    def group(i, text, name="Firm"):
        security = dict(pit_name=name, pit_code=f"{i:06}")
        item = dict(chunk(str(i), text), announcement_id=f"doc{i}")
        return (1 / i, str(i), security, [item])

    items = [group(1, "ABC"), group(2, "ABC"), group(3, "DEF")]
    result = cards.pack_cards(items, "B_card_long", "ABC", resolver, CUTOFF)
    assert result["skipped_company_keys"] == ["2"]
    assert result["exhausted_sources"][0]["company_rank"] == 2
    assert [r["company_rank"] for r in result["packed_records"]] == [1, 3]
    assert "[BC-2] 000003" in result["context"]
    short = cards.pack_cards(items, "B_card", "ABC", resolver, CUTOFF)
    assert len(short["packed_records"]) == 3
    monkeypatch.setattr(cards, "BUDGET", 120)
    result = cards.pack_cards(
        [group(1, "ABC", "x" * 120), group(2, "ABC")], "B_card_long", "ABC", resolver, CUTOFF
    )
    assert result["skipped_company_keys"] == ["1"]
    assert "exhausted_sources" not in result and "[BC-1] 000002" in result["context"]
