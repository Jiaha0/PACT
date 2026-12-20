"""Offline unit and smoke tests for the pact and pact.benchmark packages."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

import pact.agents.dispatch as agents_dispatch
import pact.agents.protocol as agents_protocol
import pact.agents.tools as agents_tools
import pact.cli as cli
import pact.corpus.issuers as corpus_issuers
import pact.corpus.listings as corpus_listings
import pact.corpus.normalization as corpus_normalization
import pact.corpus.sections as corpus_sections
import pact.corpus.securities as corpus_securities
import pact.corpus.storage as corpus_storage
import pact.corpus.versions as corpus_versions
import pact.evaluation.prediction as evaluation_prediction
import pact.experiments.dispatch as experiments_dispatch
import pact.experiments.inputs as experiments_inputs
import pact.experiments.realtime as experiments_realtime
import pact.experiments.responses as experiments_responses
import pact.extraction.annotation as extraction_annotation
import pact.extraction.responses as extraction_responses
import pact.extraction.schema as extraction_schema
import pact.extraction.scoring as extraction_scoring
import pact.extraction.validation as extraction_validation
import pact.graph.build as graph_build
import pact.graph.config as graph_config
import pact.graph.index as graph_index
import pact.graph.masking as graph_masking
import pact.graph.propagation as graph_propagation
import pact.providers.client as providers_client
import pact.retrieval.context as retrieval_context
import pact.retrieval.facts as retrieval_facts
import pact.retrieval.ranking as retrieval_ranking
import pact.storage as storage
from pact.benchmark.calendar import Calendar
from pact.benchmark.scoring import date_block_bootstrap, pair_selection_scores, score_selection
from pact.benchmark.windows import (
    build_windows,
    compile_calendar_evidence,
    parse_publication_interval,
)
from pact.experiments import provenance

ROOT = Path(__file__).resolve().parents[1]


def test_paths_db_schema_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    data_dir = tmp_path / "data"
    bulk_dir = tmp_path / "bulk"
    data_dir.mkdir()
    bulk_dir.mkdir()
    monkeypatch.setenv("DATA_ROOT", str(data_dir))
    monkeypatch.setenv("BULK_ROOT", str(bulk_dir))

    assert storage.data_root() == data_dir.resolve()
    assert storage.bulk_root() == bulk_dir.resolve()

    assert cli.main(["init-db"]) == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["journal_mode"] == "wal"
    assert init_out["foreign_keys"] == 1
    assert init_out["table_count"] >= 96

    db = storage.connect(storage.database_path(), migrations=False)
    try:
        tables = set(storage.table_counts(db))
        assert {
            "run",
            "filing",
            "text_unit",
            "extracted_fact",
            "gold_fact",
            "kg_node",
            "kg_edge",
            "kg_fact_text",
            "embedding_segment",
            "prediction_realtime_request",
            "prediction_agent_r3_episode",
        }.issubset(tables)
        assert not any(name.endswith("_rejected") for name in tables)
        rid = storage.start_run(db, "pytest-smoke", {"ok": True}, "S01")
        storage.finish_run(db, rid, "completed", {"rows": 1})
        row = db.execute("SELECT status, task_id FROM run WHERE run_id=?", (rid,)).fetchone()
        assert (row["status"], row["task_id"]) == ("completed", "S01")
    finally:
        db.close()

    assert cli.main(["status", "--read-only"]) == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["tables"]["run"] == 1


def test_canonical_configs_and_bindings(capsys: pytest.CaptureFixture):
    expected = {
        "answers_v2.toml",
        "extract_v4_p2_r2.toml",
        "extract_v4_p2_full_v1.toml",
        "kg_v2.toml",
        "retrieval_v5.toml",
        "predict_v4_r5.toml",
        "agent_v1_r3.toml",
    }
    actual = {p.name for p in storage.config_dir().glob("*.toml")}
    assert actual == expected

    assert cli.main(["verify-configs"]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["status"] == "verified"
    assert set(verified["configs"]) == {name[:-5] for name in expected}


def test_corpus_and_pit_rules(tmp_path: Path):
    assert corpus_normalization.earliest_available_at("2025-04-29") == "2025-04-30T00:00:00+08:00"
    assert corpus_normalization.normalize_security_code("000001.SZ", "tushare_anns_d") == "000001"
    assert corpus_issuers.classify_code("600519")["in_scope"] == 1
    assert corpus_issuers.classify_code("688001")["board"] == "star"
    assert corpus_issuers.classify_code("300750")["board"] == "chinext"
    assert corpus_issuers.classify_code("830799")["in_scope"] == 0
    assert corpus_issuers.classify_code("900901")["in_scope"] == 0

    cat, year, _ = corpus_listings.classify_title("2024年年度报告（更新后）")
    assert (cat, year) == ("revised_full", 2024)
    cat_sum, _, _ = corpus_listings.classify_title("2024年年度报告摘要")
    assert cat_sum == "summary"

    intervals = list(
        corpus_issuers.compress_names(
            [
                ("2025-01-02", "示例科技", 1),
                ("2025-01-03", "示例科技", 1),
                ("2025-01-06", "*ST示例", 1),
            ]
        )
    )
    assert intervals == [
        ("示例科技", "2025-01-02", "2025-01-06", 2),
        ("*ST示例", "2025-01-06", "2025-01-07", 1),
    ]

    pit = corpus_versions.build_pit_versions(
        [
            {
                "announcement_id": "A1",
                "company_key": "org:1",
                "code": "600000",
                "report_year": 2024,
                "category": "full",
                "admitted": 1,
                "time_eligible": 1,
                "in_scope": 1,
                "official_present": 1,
                "earliest_available_at": "2025-03-20T00:00:00+08:00",
                "disclosure_date": "2025-03-19",
            },
            {
                "announcement_id": "A2",
                "company_key": "org:1",
                "code": "600000",
                "report_year": 2024,
                "category": "revised_full",
                "admitted": 1,
                "time_eligible": 1,
                "in_scope": 1,
                "official_present": 1,
                "earliest_available_at": "2025-04-10T00:00:00+08:00",
                "disclosure_date": "2025-04-09",
            },
        ],
        [],
    )
    versions, aliases = pit["versions"], pit["aliases"]
    assert len(versions) == 2 and not aliases
    assert versions[0]["effective_to"] == "2025-04-10T00:00:00+08:00"
    assert versions[1]["effective_to"] is None


def test_mda_section_segmentation():
    cfg, _ = corpus_storage.load_parse_config("parse_v4")
    p1 = "第一节 释义\n本公司指示例股份有限公司。\n"
    p2 = (
        "第三节 管理层讨论与分析\n"
        "一、报告期内公司所处行业情况\n公司所处行业为光伏设备制造业。\n"
        "二、报告期内公司从事的主要业务\n公司主要产品包括单晶硅生长炉，主要原材料为特种石墨。\n"
        "三、主要销售客户及主要供应商情况\n前五名客户销售额占年度销售总额35.20%。\n"
    )
    p3 = "第十节 财务报告\n合并资产负债表\n"
    full = p1 + "\n" + p2 + "\n" + p3
    o1 = 0
    o2 = len(p1) + 1
    o3 = o2 + len(p2) + 1
    parsed = {
        "full_text": full,
        "page_count": 3,
        "pages": [
            {"page_number": 1, "char_start": o1, "char_end": len(p1), "non_whitespace_chars": 18},
            {
                "page_number": 2,
                "char_start": o2,
                "char_end": o2 + len(p2),
                "non_whitespace_chars": 90,
            },
            {"page_number": 3, "char_start": o3, "char_end": len(full), "non_whitespace_chars": 14},
        ],
        "outline": [],
    }
    segmented = corpus_sections.build_sections_and_units(parsed, cfg)
    units = segmented["units"]
    topics = {t for u in units for t in u["topics"]}
    assert {"industry", "main_business_and_products", "major_customers_and_suppliers"}.issubset(
        topics
    )
    assert segmented["sections"] and segmented["diagnostics"] is not None


def test_verbatim_extraction_validator_and_gold_scorer():
    cfg, _ = extraction_schema.load_extract_config("extract_v4_p2_r2")
    quote1 = "公司主营业务为生产锂电池隔膜。"
    quote2 = "公司向宁德时代新能源科技股份有限公司销售锂电池隔膜，占年度销售总额的28.50%。"
    quote3 = "公司与华为技术有限公司签署战略合作框架协议。"
    text = f"{quote1}{quote2}{quote3}"
    unit = {
        "unit_id": "U1",
        "announcement_id": "ANN1",
        "char_start": 0,
        "char_end": len(text),
        "text": text,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "section_path": "第三节 管理层讨论与分析 / 主要业务",
        "core_topics_json": '["main_business_and_products","major_customers_and_suppliers"]',
    }
    issuer = {
        "company_key": "org:1001",
        "names": ["示例新材料股份有限公司"],
        "report_year": 2024,
        "disclosed_at": "2025-04-20T00:00:00+08:00",
    }

    prompts = extraction_schema.render_prompt(unit, cfg, issuer)
    assert "示例新材料股份有限公司" in prompts["user"] and quote1 in prompts["user"]

    valid_prod = extraction_validation.validate_fact(
        {
            "subject_text": "公司",
            "subject_type": "company",
            "subject_role": "issuer",
            "relation_type": "produces",
            "object_text": "锂电池隔膜",
            "object_type": "product_or_service",
            "fact_status": "active",
            "fact_valid_from": None,
            "fact_valid_to": None,
            "evidence_quote": quote1,
            "unit_char_start": 0,
            "unit_char_end": len(quote1),
            "exposure_metric": None,
            "exposure_value": None,
            "exposure_unit": None,
            "exposure_quote": None,
            "qualifier_product": None,
            "qualifier_region": None,
        },
        unit,
        text,
        issuer,
        config=cfg,
    )
    assert valid_prod["validation_status"] == "valid"

    s2 = len(quote1)
    valid_supply = extraction_validation.validate_fact(
        {
            "subject_text": "公司",
            "subject_type": "company",
            "subject_role": "issuer",
            "relation_type": "supplies_to",
            "object_text": "宁德时代新能源科技股份有限公司",
            "object_type": "company",
            "fact_status": "active",
            "fact_valid_from": None,
            "fact_valid_to": None,
            "evidence_quote": quote2,
            "unit_char_start": s2,
            "unit_char_end": s2 + len(quote2),
            "exposure_metric": "revenue_share_pct",
            "exposure_value": 28.5,
            "exposure_unit": "%",
            "exposure_quote": "占年度销售总额的28.50%",
            "qualifier_product": "锂电池隔膜",
            "qualifier_region": None,
        },
        unit,
        text,
        issuer,
        config=cfg,
    )
    assert valid_supply["validation_status"] == "valid"

    s3 = len(quote1) + len(quote2)
    cooccur_rejected = extraction_validation.validate_fact(
        {
            "subject_text": "公司",
            "subject_type": "company",
            "subject_role": "issuer",
            "relation_type": "supplies_to",
            "object_text": "华为技术有限公司",
            "object_type": "company",
            "fact_status": "active",
            "fact_valid_from": None,
            "fact_valid_to": None,
            "evidence_quote": quote3,
            "unit_char_start": s3,
            "unit_char_end": s3 + len(quote3),
            "exposure_metric": None,
            "exposure_value": None,
            "exposure_unit": None,
            "exposure_quote": None,
            "qualifier_product": None,
            "qualifier_region": None,
        },
        unit,
        text,
        issuer,
        config=cfg,
    )
    assert cooccur_rejected["validation_status"] != "valid"

    scored = extraction_scoring.score_facts(
        [{**valid_prod, "unit_id": "U1"}, {**valid_supply, "unit_id": "U1"}],
        [{**valid_prod, "unit_id": "U1"}, {**valid_supply, "unit_id": "U1"}],
        {"U1"},
        version="extract_v4",
    )
    assert (
        scored["v4_extended"]["modes"]["strict_evidence_overlap"]["qualified_all_micro"]["f1"][
            "value"
        ]
        == 1.0
    )


def test_temporal_kg_focus_mask_and_ppr():
    overlap_42 = (
        "根据国家发展改革委与工业和信息化部联合发布的半导体关键材料出口管制最新实施细则规定执行"
    )
    assert len(graph_masking.compact(overlap_42)) >= 40
    mask = graph_masking.FocusMask(
        {overlap_42: ("FAM_01",)},
        minimum_chars=40,
        family_earliest_at={"FAM_01": "2025-06-15T09:00:00+08:00"},
    )
    assert mask.matches(f"报告期内，{overlap_42}。", unit_disclosed_at="2025-06-16T00:00:00+08:00")
    assert not mask.matches(
        f"报告期内，{overlap_42}。", unit_disclosed_at="2025-04-20T00:00:00+08:00"
    )
    assert not mask.matches(
        "公司主营业务保持稳定增长，产品结构持续优化升级。",
        unit_disclosed_at="2025-06-16T00:00:00+08:00",
    )

    toks = graph_index.lexical_tokens("锂电池A60")
    assert "锂" in toks and "锂电" in toks and "a60" in toks

    graph = graph_propagation.CSRGraph(
        indptr=np.array([0, 2, 3, 3], dtype=np.int64),
        indices=np.array([1, 2, 2], dtype=np.int64),
        data=np.array([0.5, 0.5, 1.0], dtype=np.float64),
    )
    rank, info = graph_propagation.personalized_pagerank(graph, {0: 1.0}, damping=0.5)
    assert info["converged"] and pytest.approx(float(rank.sum()), rel=1e-9) == 1.0
    assert rank[2] > rank[1] > 0


def test_hybrid_retrieval_rrf_budget_and_derangement(monkeypatch):
    bm25 = [{"unit_id": "U1", "score": 12.0}, {"unit_id": "U2", "score": 9.0}]
    dense = [{"unit_id": "U2", "score": 0.91}, {"unit_id": "U3", "score": 0.85}]
    fused = retrieval_ranking.fuse_rankings(bm25, dense, key="unit_id", mode="hybrid_rrf", rrf_k=60)
    assert fused[0]["unit_id"] == "U2"
    assert pytest.approx(fused[0]["score"]) == 1.0 / 62 + 1.0 / 61

    r1 = {"record_id": "R1", "text": "甲" * 40}
    r2 = {"record_id": "R2", "text": "乙" * 500}
    r3 = {"record_id": "R3", "text": "丙" * 30}
    renderer = retrieval_context.CompactContextRenderer(None, resolver=object())
    monkeypatch.setattr(
        renderer,
        "render_record",
        lambda record, **kwargs: dict(record, rendered_text=record["text"]),
    )
    packed = renderer.pack([r1, r2, r3], text_cutoff="2025-05-12T09:00:00+08:00", max_chars=200)
    assert packed["used_chars"] == len(packed["context"]) <= 200
    assert [r["record_id"] for r in packed["packed_records"]] == ["R1", "R3"]
    assert packed["skipped_records"][0]["record_id"] == "R2"

    for n in (2, 3, 5, 16):
        perm = retrieval_facts._derangement(n, 202601)
        assert sorted(perm) == list(range(n))
        assert all(i != j for i, j in enumerate(perm))


def test_market_windows_scoring_and_bootstrap():
    start_day = date(2025, 5, 6)
    days = [
        int((start_day + timedelta(days=offset)).strftime("%Y%m%d"))
        for offset in range(45)
        if (start_day + timedelta(days=offset)).weekday() < 5
    ]
    cal = Calendar(days)
    ev = compile_calendar_evidence(
        cal, {"verified_years": [2025], "holiday_periods": [], "sources": {}}
    )
    lower, upper, _ = parse_publication_interval("2025-05-08T10:15:00")
    win = build_windows(cal, lower, upper, ev)
    assert win["A60"]["status"] == "ok" and win["A5d"]["status"] == "ok"

    labels = [
        {"security_id": f"CN.EQ.SSE.6000{i:02d}", "eligible": True, "Z": (2.4 if i < 5 else -1.5)}
        for i in range(12)
    ]
    labels.append({"security_id": "CN.EQ.SSE.600099", "eligible": True, "Z": None})
    preds = [
        {"security_id": f"CN.EQ.SSE.6000{i:02d}", "direction": (1 if i < 5 else -1)}
        for i in range(9)
    ]
    preds.append({"security_id": "CN.EQ.SSE.600099", "direction": 1})
    scored = score_selection(preds, labels, qid="Q0001", window="A60", k=10, clip=3.0)
    assert scored["status"] == "scored" and len(scored["positions"]) == 10
    assert scored["lower"] < scored["score"] < scored["upper"]

    bad_preds = [{"security_id": "999999", "direction": 1}] * 10
    bad_scored = score_selection(bad_preds, labels, qid="Q0001", window="A60", k=10, clip=3.0)
    assert bad_scored["score"] == -1.0

    paired = pair_selection_scores(scored, bad_scored)
    assert paired["value"] > 1.0

    adj = evaluation_prediction._holm({"a": 0.01, "b": 0.02, "c": 0.20})
    assert adj == {"a": 0.03, "b": 0.04, "c": 0.20}

    boot_rows = [{"qid": f"Q{i:04d}", "D": days[i % 20], "value": 0.02} for i in range(20)]
    boot = date_block_bootstrap(boot_rows, days, block_length=5, n_bootstrap=200, seed=20261213)
    assert boot["status"] == "ok" and pytest.approx(boot["point"]) == 0.02


def test_single_turn_and_agent_protocols():
    no_news = experiments_inputs.no_news_prompt("2025-06-01T09:00:00+08:00", "BG_ONLY")
    with_news = experiments_inputs.news_prompt(
        "2025-06-01T09:00:00+08:00", "HEADLINE_SECRET", "BG_ONLY"
    )
    assert "HEADLINE_SECRET" not in no_news and "HEADLINE_SECRET" in with_news

    valid_30 = json.dumps(
        {
            "predictions": [
                {"security_id": f"{600000 + i:06d}", "direction": (1 if i % 2 == 0 else -1)}
                for i in range(30)
            ]
        }
    )
    assert len(experiments_inputs.parse_predictions(valid_30, mode="strict")) == 30
    assert (
        experiments_inputs.parse_predictions("```json\n" + valid_30 + "\n```", mode="strict")
        is None
    )

    # Malformed non-terminal output converts to FORMAT_ERROR (costing one round without aborting).
    assert agents_protocol.action("```json\n{}\n```", 0, 12000)[0]["tool"] == "_format_error"
    calls = agents_protocol.action(
        '{"tool_calls":[{"tool":"search_kg","args":{"use_news_hybrid":true}}]}', 0, 12000
    )
    assert len(calls) == 1 and calls[0]["tool"] == "search_kg"
    assert agents_protocol.action(valid_30, 1, 8000) == []


@pytest.fixture
def populated_db(tmp_path, monkeypatch):
    """One synthetic disclosure with real source hashes, foreign keys and validation triggers."""
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    text = "公司主营业务为生产锂电池隔膜。"
    raw = text.encode()
    digest = hashlib.sha256(raw).hexdigest()
    (tmp_path / "source.txt").write_bytes(raw)
    day = "2025-04-19"
    start = corpus_normalization.earliest_available_at(day)
    pages = json.dumps(
        [dict(page_number=1, char_start=0, char_end=len(text), non_whitespace_chars=len(text))]
    )
    _, sha = extraction_schema.load_extract_config("extract_v4")
    with closing(storage.connect(tmp_path / "sample.sqlite")) as db:
        rid = storage.start_run(db, "fixture", {}, "S04")
        db.execute(
            "INSERT INTO asset VALUES(1,'data','source.txt',?,?,1,'fixture',?)",
            (len(raw), digest, rid),
        )
        db.execute(
            "INSERT INTO security(code,exchange,board,security_type,in_scope) "
            "VALUES('600000','SSE','main','A_share',1)"
        )
        db.execute(
            "INSERT INTO security_market_map VALUES('answers_v2','600000','example',1,NULL,NULL,"
            "'org:1',20200101,99999999,'{}',?)",
            (rid,),
        )
        db.executemany(
            "INSERT INTO security_name_interval VALUES('600000',?,?,?,1,1)",
            [("示例材料", "2020-01-01", "2025-05-01"), ("示例科技", "2025-05-01", "2026-01-01")],
        )
        db.execute(
            """INSERT INTO fetch_attempt(attempt_id,run_id,request_hash,purpose,context_json,
                   method,url,request_asset_id,started_at,retry_index,redirect_index)
                   VALUES(1,?,?,'document','{}','GET','fixture',1,?,0,0)""",
            (rid, digest, start),
        )
        db.execute(
            "INSERT INTO document_file VALUES(1,'A1','fixture','source.pdf',?,200,?,?,'application/pdf',"
            "1,1,1,NULL,?)",
            (start, len(raw), digest, rid),
        )
        db.execute(
            "INSERT INTO parsed_document VALUES('A1',1,?,'fixture','1',?,1,?,?,1,0,'source.txt',"
            "?,?,?,'[]','success','[]',?)",
            (digest, sha, len(text), len(text), digest, len(raw), pages, rid),
        )
        db.execute(
            "INSERT INTO document_admission VALUES('A1','org:1','600000',2024,1,1,?,'[]','{}',?)",
            (start, json.dumps(dict(eligible=True, observed_dates=[day]))),
        )
        db.execute(
            "INSERT INTO document_pit_version VALUES('A1','org:1','600000',2024,1,?,NULL,1,1,?)",
            (start, json.dumps(dict(byte_members=["A1"]))),
        )
        db.execute(
            "INSERT INTO document_section VALUES('sec','A1',1,'主营业务',1,1,0,?,'heading_regex',0,0)",
            (len(text),),
        )
        db.execute(
            "INSERT INTO text_unit VALUES('U1','A1','sec',1,'主营业务',?,1,1,0,?,?,?)",
            (json.dumps(["main_business_and_products"]), len(text), text, digest),
        )
        db.execute(
            "INSERT INTO extract_split_company VALUES('extract_v4','org:1','k0_eval',?,?)",
            (sha, rid),
        )
        db.execute(
            "INSERT INTO gold_sample_report VALUES('extract_v4','k0_eval','A1','org:1',1,2024,"
            "'SSE_main','C','制造业',NULL,NULL,0,'{}')"
        )
        db.execute(
            "INSERT INTO gold_sample_unit VALUES('extract_v4','U1','A1',1,'main_business_and_products',?)",
            (digest,),
        )
        db.commit()
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        yield db, rid, sha, start, text


def test_pit_selection_and_compact_rendering(populated_db):
    db, _, _, start, text = populated_db
    before = "2025-04-19T15:59:59.999999+00:00"
    assert corpus_versions.select_documents_as_of(db, before) == []
    selected = corpus_versions.select_documents_as_of(db, "2025-04-19T16:00:00+00:00")
    assert [doc["announcement_id"] for doc in selected] == ["A1"]
    resolver = corpus_securities.PITSecurityResolver(db)
    assert resolver.resolve("org:1", "2025-05-01T00:00:00+08:00")["pit_name"] == "示例科技"
    renderer = retrieval_context.CompactContextRenderer(db, resolver=resolver)
    record = dict(record_id="U1", record_type="B", source=dict(announcement_id="A1", text=text))
    with pytest.raises(ValueError, match="Future document"):
        renderer.render_record(record, text_cutoff=before, index=1)
    result = renderer.render_record(record, text_cutoff=start, index=1)
    assert "600000 示例材料" in result["rendered_text"] and result["rendered_text"].endswith(text)
    assert result["rendered_sha256"] == hashlib.sha256(result["rendered_text"].encode()).hexdigest()


def test_blind_gold_roundtrip_scoring_and_graph(populated_db, tmp_path):
    db, rid, sha, start, text = populated_db
    store = extraction_annotation.AnnotationStore(db, config_sha256=sha, run_id=rid)
    assert store.list_units()[0]["issuer_name"] == "示例材料"
    assert store.get_unit("U1")["annotation"]["review_status"] == "unreviewed"
    raw = dict.fromkeys(extraction_schema.FACT_FIELDS_V4)
    raw.update(
        subject_text="公司",
        subject_type="company",
        subject_role="issuer",
        relation_type="produces",
        object_text="锂电池隔膜",
        object_type="product_or_service",
        fact_status="active",
        evidence_quote=text,
        unit_char_start=0,
        unit_char_end=len(text),
    )
    with closing(storage.connect(tmp_path / "replica.sqlite")) as replica:
        db.backup(replica)
        saved = store.save("U1", [raw], "reviewed", "reader", 0)
        assert saved["facts"][0]["validation_status"] == "valid"
        with pytest.raises(extraction_annotation.RevisionConflict):
            store.save("U1", [], "reviewed_empty", "reader", 0)
        exported = extraction_annotation.export_gold(db, config_sha256=sha)
        with pytest.raises(ValueError, match="source hash"):
            extraction_annotation.import_gold(
                replica,
                json.dumps(dict(json.loads(exported), unit_text_sha256="0" * 64)),
                config_sha256=sha,
            )
        assert extraction_annotation.import_gold(replica, exported, config_sha256=sha) == {
            "imported": 1,
            "existing": 0,
        }
        assert extraction_annotation.import_gold(replica, exported, config_sha256=sha) == {
            "imported": 0,
            "existing": 1,
        }
        assert extraction_annotation.export_gold(replica, config_sha256=sha) == exported

    unit, full_text, issuer = extraction_annotation.load_unit_context(db, "U1")
    (fact,) = extraction_responses.validate_candidates(
        [raw], dict(unit=unit, full_text=full_text, issuer=issuer)
    )
    cfg, _ = graph_config.load_kg_config()
    cfg = dict(cfg, expected_valid_facts=1)
    cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    extraction_id = cfg["extraction_run_id"]
    db.execute(
        "INSERT INTO parse_build VALUES('S04_parse_v4',?,'fixture','1','{}','{}',?)", (sha, rid)
    )
    db.execute(
        "INSERT INTO extraction_run VALUES(?,?,NULL,'extract_v4_p2_r2',?,'S04_parse_v4','mock',"
        "NULL,'completed','{}',?,?)",
        (extraction_id, rid, sha, start, start),
    )
    db.execute(
        "INSERT INTO extracted_fact VALUES('F1',?,NULL,'U1',1,?,?,'valid','[]')",
        (extraction_id, json.dumps(fact), json.dumps(raw)),
    )
    db.commit()
    metrics = extraction_scoring.score_extraction(db, extraction_id, config_sha256=sha, run_id=rid)
    assert metrics["reviewed_units"] == metrics["sample_units"] == 1
    assert metrics["modes"]["strict_evidence_overlap"]["dense_micro"]["f1"]["value"] == 1
    summary = graph_build.build_kg(db, rid, {}, cfg, cfg_sha)
    assert summary["kg_edge"] == summary["kg_fact_text"] == summary["human_gold"]["completed"] == 1
    counts = {}
    assert (
        graph_build.build_kg(db, rid, counts, cfg, cfg_sha) == summary
        and counts["inserted_edges"] == 0
    )
    rendered = retrieval_context.CompactContextRenderer(db).render_record(
        dict(record_id="F1", record_type="F", source=dict(edge_id="edge:F1")),
        text_cutoff=start,
        index=1,
    )
    assert text in rendered["rendered_text"] and rendered["rendered_edge_ids"] == ["edge:F1"]
    assert not db.execute("PRAGMA foreign_key_check").fetchall()

    graph_index.build_retrieval_base(db, rid, {}, cfg, cfg_sha, mask=graph_masking.FocusMask({}))
    question = dict(set="main", _normalized_text_cutoff=start, focus={"quote": "锂电池隔膜"})
    assert graph_index.load_static_mask() == (frozenset(), frozenset())
    for condition, tool in (
        ("B_agent", "get_company_text_chunks"),
        ("F_agent", "get_company_fact_texts"),
        ("C_agent", "get_company_kg_edges"),
    ):
        with closing(agents_tools.AgentTools(db)) as agent:
            calls = [{"tool": tool, "args": {"company": "示例材料"}}]
            result = agent.observe(question, condition, calls, [], 12000)
            assert result["valid_calls"] == 1 and result["company_ids"] == ["600000"]
            assert "锂电池隔膜" in result["text"] and len(result["text"]) <= 12000
            repeated = agent.observe(question, condition, calls, result["record_ids"], 12000)
            assert not repeated["record_ids"] and repeated["valid_calls"] == 0


def test_prediction_settings_and_transport():
    config = storage.load_prediction_config()
    experiments_dispatch._validate_settings(config)
    with pytest.raises(experiments_responses.PredictionGateError):
        experiments_dispatch._validate_settings(dict(config, system_prompt="changed"))
    for version in (provenance.V3, provenance.V4_R2, provenance.V4_R3, provenance.V4_R4):
        prior = provenance.replay_settings(version)
        assert prior["version"] == version and "usage_max_completion_tokens" not in prior
    rows = list(
        experiments_inputs.repeated_requests(
            config,
            question_id="Q0001",
            condition="A",
            view_name="none",
            retrieval_mode=config["retrieval_modes"]["A"],
            text_cutoff="2025-05-01T00:00:00+08:00",
            context="",
            user_prompt="示例",
            shard=experiments_responses.SCOUT,
        )
    )
    assert [row["seed"] for row in rows] == config["repeat_seeds"]
    for row in rows:
        assert providers_client._request_body(
            experiments_realtime._envelope(row, config)
        ) == json.loads(row["body_json"])


def test_agent_plan_binding_and_offline_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    config = storage.agent_configuration()
    ids = sorted(storage.DEV_IDS) + [f"X{i:04d}" for i in range(689)]
    fake_questions = [
        dict(
            question_id=qid,
            set="main",
            _normalized_text_cutoff="2025-05-01T00:00:00+08:00",
            focus={"quote": "示例新闻"},
        )
        for qid in ids
    ]
    monkeypatch.setattr(agents_protocol, "main_questions", lambda: fake_questions)
    with closing(storage.connect(tmp_path / "episodes.sqlite")) as db:
        rid = storage.start_run(db, "fixture", {}, "S18")
        with pytest.raises(ValueError, match="preparation"):
            agents_protocol.bind_plan(db, rid, config)
        _, _, plan = agents_protocol.bind_plan(db, rid, config, prepare=True)
        questions, episodes, rebound = agents_protocol.bind_plan(db, rid, config)
        assert rebound == plan and len(episodes) == plan["episode_count"] == 2157
        assert {row["status"] for row in episodes} == {"prepared"}
        histories, _ = agents_dispatch.replay(db, config, questions, episodes)
        assert len(histories) == 2157 and not any(histories.values())
        first = episodes[0]
        question = questions[first["question_id"]]
        payload = agents_protocol.envelope(agents_protocol.body(config, question, first, []))
        step = agents_dispatch._intent(db, config, rid, first, [], question, 0, None)
        assert step["payload"] == payload and step["remaining"] == 12000
        assert (
            db.execute("SELECT status FROM prediction_agent_r3_step").fetchone()[0] == "in_flight"
        )


def test_portable_source_tree():
    """Identify workstation paths and common credential formats without embedding an identity."""
    patterns = (
        re.compile(r"(?<![A-Za-z0-9\\])[A-Za-z]:[/\\](?:Users|Documents|Desktop|data)[/\\]", re.I),
        re.compile(r"/(?:home|Users)/[\w.-]+/"),
        re.compile(r"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"),
        re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b"),
    )
    files = [ROOT / "README.md", ROOT / "pyproject.toml", ROOT / "uv.lock"]
    for folder in (
        "src",
        "audit",
        "data_and_results",
        "configs",
        "schema",
        "scripts",
        "tests",
        "docs",
        "code",
    ):
        files.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and p.suffix in {".py", ".toml", ".sql", ".html", ".md", ".csv", ".json", ".txt"}
        )
    for path in files:
        text = path.read_text(encoding="utf-8")
        if any(pat.search(text) for pat in patterns):
            pytest.fail(f"Inspect potential path or credential in {path.relative_to(ROOT)}")
