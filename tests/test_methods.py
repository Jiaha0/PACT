"""Deterministic method checks using synthetic inputs and the original experiment settings."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from types import SimpleNamespace

import pytest

import pact.agents.protocol as agents_protocol
import pact.experiments.design as experiments_design
import pact.experiments.plan as experiments_plan
import pact.graph.config as graph_config
import pact.graph.index as graph_index
import pact.retrieval.facts as retrieval_facts
import pact.retrieval.graph as retrieval_graph
import pact.storage as storage
from pact.benchmark import scoring

CUTOFF = "2025-05-12T09:00:00+08:00"
LATER = "2025-05-12T09:00:01+08:00"


@pytest.mark.parametrize("table, key", [("text_chunks", "chunk_id"), ("fact_texts", "edge_id")])
def test_passage_and_fact_candidates(tmp_path, table, key):
    """Excluded records have the most keyword matches and no cached vectors."""
    path = tmp_path / "index.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(graph_index.SCHEMA)
        db.execute("INSERT INTO metadata VALUES ('status', 'complete')")
        for name, text in [
            ("B", "ore"),
            ("A", "ore ore"),
            ("C", "ore ore ore"),
            ("D", "ore ore ore"),
            ("E", "ore ore ore"),
        ]:
            # Noncore passage or future fact C, masked unit D, inactive report E.
            if table == "text_chunks":
                db.execute(
                    "INSERT INTO text_chunks VALUES (NULL, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?)",
                    (
                        name,
                        name,
                        name,
                        name != "C",
                        len(text),
                        name,
                        text,
                        text,
                        len(text.split()),
                        name == "D",
                    ),
                )
            else:
                db.execute(
                    "INSERT INTO fact_texts VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        name,
                        name,
                        name,
                        name,
                        LATER if name == "C" else CUTOFF,
                        name,
                        text,
                        text,
                        len(text.split()),
                        name == "D",
                    ),
                )
        db.execute(f"INSERT INTO {table}_fts({table}_fts) VALUES ('rebuild')")
        db.commit()

        def score_many(query, keys):
            assert keys == ["B", "A"]
            return [0.9, 0.1]

        dense = SimpleNamespace(score_many=score_many)
        with closing(graph_index.RetrievalIndex(db, path)) as index:
            engine = retrieval_graph.HybridRetrieval(
                db, storage.load_retrieval_config(), dense, index=index
            )
            ranked = engine._rank(
                table, "ore", set("ABCD"), datetime.fromisoformat(CUTOFF), "hybrid_rrf"
            )
        # Opposite order in the two branches yields an exact tie, broken by ID.
        assert [row[key] for row in ranked] == ["A", "B"]
        assert [row["source_ranks"] for row in ranked] == [
            {"bm25": 1, "dense": 2},
            {"bm25": 2, "dense": 1},
        ]
        assert [row["score"] for row in ranked] == [1 / 61 + 1 / 62] * 2


def build_graph(db):
    db.execute("""CREATE TABLE kg_edge (
        build_id, edge_id, announcement_id, unit_id, disclosed_at, issuer_company_key,
        subject_node_id, object_node_id, qualifier_product_node_id, qualifier_region_node_id,
        relation_type, fact_status, exposure_share_01, exposure_amount_yuan
    )""")
    nodes = {}
    for key in "ABCDE":
        issuer = "company:" + key
        nodes[issuer] = ("company", True, key)
        db.execute(
            "INSERT INTO kg_edge VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 'produces', 'active', NULL, NULL)",
            (
                graph_config.BUILD_ID,
                "edge" + key,
                "doc" + key,
                "unit" + key,
                LATER if key == "C" else CUTOFF,
                key,
                issuer,
                "product",
            ),
        )
    resolver = SimpleNamespace(resolve=lambda key, date: {"listed_as_of": True})
    return retrieval_facts.FactGraphIndex(db, {"unitD"}, set(), nodes, resolver)


def test_cutoff_and_graph_propagation():
    """A and B share a product. C discloses one second later. D is masked and E is outside the pool."""
    cfg = storage.load_retrieval_config()
    eligible = {"docA", "docB", "docC", "docD"}
    facts = [{"edge_id": "edgeA", "announcement_id": "docA", "score": 0.025}]

    with closing(sqlite3.connect(":memory:")) as db:
        index = build_graph(db)
        snapshot = index.snapshot(eligible, CUTOFF)
        first = snapshot.rank(seeds=[], facts=facts, config=cfg, max_hops=1)
        second = snapshot.rank(seeds=[], facts=facts, config=cfg, max_hops=2)
        future = [{"edge_id": "edgeC", "announcement_id": "docC", "score": 0.025}]
        with pytest.raises(ValueError, match="PIT graph disagree"):
            snapshot.rank(seeds=[], facts=future, config=cfg)
        later = index.snapshot(eligible, LATER).rank(seeds=[], facts=facts, config=cfg)

    assert [row["company_key"] for row in first["companies"]] == ["A"]
    assert [row["company_key"] for row in second["companies"]] == ["A", "B"]
    assert [row["company_key"] for row in later["companies"]] == ["A", "B", "C"]
    assert [row["edge_id"] for row in second["evidence"]] == ["edgeA", "edgeB"]
    assert [row["score"] for row in second["companies"]] == pytest.approx(
        [0.029081823528077883, 0.0005433619896163414], rel=1e-14, abs=1e-16
    )


def test_single_turn_and_agent_request_contents():
    """Check all request bytes indirectly using the pre-refactor synthetic request digests."""
    question = dict(
        question_id="Q0002",
        set="main",
        _normalized_text_cutoff=CUTOFF,
        focus={"quote": "Synthetic announcement about a plant closure."},
    )
    contexts = {
        name: {"context": "Synthetic report " + name} for name in experiments_design.VARIANTS
    }
    record = dict(question_id=question["question_id"], text_cutoff=CUTOFF, contexts=contexts)
    requests = list(
        experiments_plan.question_requests(
            storage.load_prediction_config(), question, record, ("main", "ablation")
        )
    )
    agent = storage.agent_configuration()
    bodies = {
        arm: agents_protocol.body(agent, question, {"condition": arm}, [])
        for arm in agent["conditions"]
    }
    assert len(requests) == 6 * 3 + 9
    for row in requests:
        prompt = json.loads(row["body_json"])["messages"][1]["content"]
        assert (question["focus"]["quote"] in prompt) == (row["condition"] not in ("D", "E"))
    assert agents_protocol.digest([r["request_hash"] for r in requests]) == (
        "a4b087faf6559bd8103f24feee9a18cf9c51b8aaefb657634e881f121d64964a"
    )
    assert (
        agents_protocol.digest(bodies)
        == "46a0194ac2da2e246c688197d6f7091eab8e849cb7ab740ed1aa769fbcb50eed"
    )


def test_fixed_positions_and_shared_missing_labels():
    labels = [{"security_id": f"{i:06d}", "eligible": True, "Z": 4} for i in range(30)]
    labels[0]["Z"] = None
    picks = [{"security_id": row["security_id"], "direction": 1} for row in labels]

    def score(items, k):
        return scoring.score_selection(items, labels, qid="fixture", window="A60", k=k)

    # An unknown at rank 1 scores zero. The repeat at rank 11 receives its own penalty.
    repeated = picks[:10] + [picks[0]] + picks[11:]
    assert score(repeated, 10)["score"] == 9 / 10
    left, right = score(repeated, 30), score(picks, 30)
    assert left["score"] == 27 / 30
    assert left["positions"][10]["status"] == "duplicate_security_id"
    assert left["n_unknown"] == 1
    paired = scoring.pair_selection_scores(left, right)
    assert paired["lower"] == paired["upper"] == paired["value"]
    assert paired["value"] == pytest.approx(-2 / 30)
    opposite = [dict(picks[0], direction=-1)] + picks[1:]
    bounds = scoring.pair_selection_scores(left, score(opposite, 30))
    assert (bounds["lower"], bounds["upper"]) == pytest.approx((-4 / 30, 0))


def test_moving_blocks_keep_same_day_events_together():
    """Include empty trading dates and three observations on the second trading day."""
    dates = [20250505, 20250506, 20250507, 20250508, 20250509, 20250512, 20250513]
    points = [(0, 1), (1, -1), (1, 0.75), (1, 0.5), (3, -0.25), (4, 0), (6, 0.5)]
    rows = [{"qid": str(i), "D": dates[d], "value": value} for i, (d, value) in enumerate(points)]
    result = scoring.date_block_bootstrap(
        rows, dates, block_length=3, n_bootstrap=256, seed=20261213, include_draws=True
    )
    assert result["n_dates_with_questions"] == 5
    assert result["point"] == 3 / 14
    assert result["draws"][:8] == [5 / 36, 5 / 36, 1 / 14, 2 / 7, 3 / 22, 5 / 36, 0, 1 / 7]
    assert (result["lower"], result["upper"]) == (-0.15, 0.3046875)
    assert result["p_value"] == 79 / 257
