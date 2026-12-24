-- Consolidated canonical schema of the point-in-time disclosure / temporal-KG database.
-- Generated from the final production schema; superseded and archived tables are omitted.
-- Integrity is enforced with primary/foreign keys, unique/check constraints and append-only triggers.
-- Stage labels in run.task_id use the form S01..S19 (see README).

-- ==== Tables (96)
CREATE TABLE annual_report_title (
    source TEXT NOT NULL,
    filename TEXT NOT NULL,
    line_number INTEGER NOT NULL,
    announcement_id TEXT NOT NULL REFERENCES filing(announcement_id),
    category TEXT NOT NULL CHECK(category IN ('full','revised_full','summary','english','semiannual','cancelled','about','other')),
    report_year INTEGER CHECK(report_year BETWEEN 1900 AND 2099),
    rule_id TEXT NOT NULL REFERENCES annual_title_rule(rule_id),
    PRIMARY KEY(source,filename,line_number),
    FOREIGN KEY(source,filename,line_number) REFERENCES filing_index_row(source,filename,line_number)
) WITHOUT ROWID;

CREATE TABLE annual_title_rule (
    rule_id TEXT PRIMARY KEY,
    priority INTEGER NOT NULL UNIQUE,
    category TEXT NOT NULL CHECK(category IN ('full','revised_full','summary','english','semiannual','cancelled','about','other')),
    pattern TEXT NOT NULL,
    description TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE answer_build (
    build_key TEXT PRIMARY KEY NOT NULL,
    version TEXT NOT NULL UNIQUE,
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    benchmark_sha256 TEXT NOT NULL CHECK(length(benchmark_sha256)=64),
    source_signature TEXT NOT NULL CHECK(length(source_signature)=64),
    protected_baseline_json TEXT NOT NULL CHECK(json_valid(protected_baseline_json)),
    protocol_json TEXT NOT NULL CHECK(json_valid(protocol_json)),
    created_run_id INTEGER NOT NULL REFERENCES run(run_id)
);

CREATE TABLE answer_independent_audit (
    build_key TEXT NOT NULL REFERENCES answer_build(build_key),
    audit_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('stock','market','boundary')),
    question_id TEXT,
    question_set TEXT CHECK(question_set IN ('main','reserve')),
    window_code TEXT CHECK(window_code IN ('A60','A5d')),
    security_id TEXT,
    case_name TEXT NOT NULL,
    identity_match INTEGER NOT NULL CHECK(identity_match IN (0,1)),
    status_match INTEGER NOT NULL CHECK(status_match IN (0,1)),
    time_match INTEGER NOT NULL CHECK(time_match IN (0,1)),
    return_abs_error REAL CHECK(return_abs_error>=0),
    scale_abs_error REAL CHECK(scale_abs_error>=0),
    passed INTEGER NOT NULL CHECK(passed IN (0,1)),
    evidence_json TEXT NOT NULL CHECK(json_valid(evidence_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    PRIMARY KEY(build_key,audit_id),
    CHECK(kind<>'stock' OR security_id IS NOT NULL),
    CHECK(passed=0 OR (identity_match=1 AND status_match=1 AND time_match=1
        AND coalesce(return_abs_error,0)<=1e-8 AND coalesce(scale_abs_error,0)<=1e-6))
) WITHOUT ROWID;

CREATE TABLE answer_question_manifest (
    build_key TEXT NOT NULL REFERENCES answer_build(build_key),
    question_id TEXT NOT NULL,
    question_set TEXT NOT NULL CHECK(question_set IN ('main','reserve')),
    window_code TEXT NOT NULL CHECK(window_code IN ('A60','A5d')),
    plan_status TEXT NOT NULL,
    calc_status TEXT NOT NULL CHECK(calc_status IN ('completed','not_supported','failed_plan','deferred_missing_pre2020_minute_bars')),
    reaction_date INTEGER NOT NULL,
    calendar_type INTEGER CHECK(calendar_type BETWEEN 0 AND 3),
    n_reference INTEGER CHECK(n_reference>=0),
    n_eligible INTEGER CHECK(n_eligible>=0),
    market_cap_coverage REAL CHECK(market_cap_coverage BETWEEN 0 AND 1.000000000001),
    pool_relpath TEXT,
    pool_sha256 TEXT CHECK(pool_sha256 IS NULL OR length(pool_sha256)=64),
    label_relpath TEXT,
    label_sha256 TEXT CHECK(label_sha256 IS NULL OR length(label_sha256)=64),
    market_relpath TEXT,
    market_sha256 TEXT CHECK(market_sha256 IS NULL OR length(market_sha256)=64),
    diagnostics_json TEXT NOT NULL CHECK(json_valid(diagnostics_json)),
    created_run_id INTEGER NOT NULL REFERENCES run(run_id),
    PRIMARY KEY(build_key,question_id,window_code),
    CHECK((pool_relpath IS NULL)=(pool_sha256 IS NULL)),
    CHECK((label_relpath IS NULL)=(label_sha256 IS NULL)),
    CHECK((market_relpath IS NULL)=(market_sha256 IS NULL)),
    CHECK(calc_status<>'deferred_missing_pre2020_minute_bars' OR
          (pool_relpath IS NULL AND label_relpath IS NULL AND market_relpath IS NULL)),
    CHECK(pool_relpath IS NULL OR (pool_relpath LIKE 'derived/answers/%/eligible_pools/%' AND pool_relpath NOT LIKE '%..%')),
    CHECK(label_relpath IS NULL OR (label_relpath LIKE 'derived/answers/%/labels/%' AND label_relpath NOT LIKE '%..%')),
    CHECK(market_relpath IS NULL OR (market_relpath LIKE 'derived/answers/%/market_windows/%' AND market_relpath NOT LIKE '%..%'))
) WITHOUT ROWID;

CREATE TABLE asset (
    asset_id INTEGER PRIMARY KEY,
    root TEXT NOT NULL CHECK(root IN ('data','bulk')),
    relative_path TEXT NOT NULL CHECK(relative_path NOT LIKE '/%' AND relative_path NOT LIKE '%\\%' AND relative_path NOT LIKE '%..%'),
    byte_count INTEGER NOT NULL CHECK(byte_count>=0),
    sha256 TEXT NOT NULL CHECK(length(sha256)=64),
    source_level INTEGER NOT NULL CHECK(source_level IN (1,2)),
    description TEXT NOT NULL,
    registered_run_id INTEGER NOT NULL REFERENCES run(run_id),
    UNIQUE(root,relative_path)
);

CREATE TABLE bad_index_row (
    source TEXT NOT NULL,
    filename TEXT NOT NULL,
    line_number INTEGER NOT NULL CHECK(line_number > 0),
    raw_bytes BLOB NOT NULL,
    reason TEXT NOT NULL,
    PRIMARY KEY(source, filename, line_number),
    FOREIGN KEY(source, filename) REFERENCES source_file(source, filename)
) WITHOUT ROWID;

CREATE TABLE company (
    org_id TEXT PRIMARY KEY CHECK(length(org_id)>0),
    index_first_date TEXT,
    index_last_date TEXT
) WITHOUT ROWID;

CREATE TABLE company_industry_interval (
    source_asset_id INTEGER NOT NULL REFERENCES asset(asset_id),
    archive_asset_id INTEGER NOT NULL REFERENCES asset(asset_id),
    source_row_number INTEGER NOT NULL CHECK(source_row_number>0),
    member_sid TEXT NOT NULL,
    code TEXT NOT NULL CHECK(length(code)=6 AND code NOT GLOB '*[^0-9]*'),
    taxonomy_revision TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_to_exclusive TEXT,
    l1_code TEXT NOT NULL, l1_name TEXT NOT NULL,
    l2_code TEXT, l2_name TEXT, l3_code TEXT, l3_name TEXT,
    l1_sid TEXT, l2_sid TEXT, l3_sid TEXT,
    source_level INTEGER NOT NULL DEFAULT 2 CHECK(source_level=2),
    PRIMARY KEY(source_asset_id,source_row_number),
    UNIQUE(member_sid,valid_from,taxonomy_revision),
    CHECK(valid_to_exclusive IS NULL OR valid_from<valid_to_exclusive)
) WITHOUT ROWID;

CREATE TABLE disclosure_schedule (
    asset_id INTEGER NOT NULL REFERENCES asset(asset_id),
    row_number INTEGER NOT NULL CHECK(row_number>0),
    sid TEXT NOT NULL,
    code TEXT NOT NULL REFERENCES security(code),
    org_id TEXT REFERENCES company(org_id),
    company_key TEXT NOT NULL,
    report_year INTEGER NOT NULL CHECK(report_year IN (2024,2025)),
    pre_date TEXT,
    actual_date TEXT NOT NULL,
    PRIMARY KEY(asset_id,row_number),
    CHECK(company_key=CASE WHEN org_id IS NULL THEN 'code:'||code ELSE 'org:'||org_id END)
) WITHOUT ROWID;

CREATE TABLE document_admission (
    announcement_id TEXT PRIMARY KEY REFERENCES parsed_document(announcement_id),
    company_key TEXT NOT NULL,
    code TEXT NOT NULL REFERENCES security(code),
    report_year INTEGER NOT NULL CHECK(report_year IN (2024,2025)),
    admitted INTEGER NOT NULL CHECK(admitted IN (0,1)),
    time_eligible INTEGER NOT NULL CHECK(time_eligible IN (0,1)),
    earliest_available_at TEXT,
    exclusion_reasons_json TEXT NOT NULL CHECK(json_valid(exclusion_reasons_json)),
    evidence_json TEXT NOT NULL CHECK(json_valid(evidence_json)),
    time_evidence_json TEXT NOT NULL CHECK(json_valid(time_evidence_json)),
    CHECK(admitted=0 OR (time_eligible=1 AND earliest_available_at IS NOT NULL AND json_array_length(exclusion_reasons_json)=0))
) WITHOUT ROWID;

CREATE TABLE document_file (
    attempt_id INTEGER PRIMARY KEY REFERENCES fetch_attempt(attempt_id),
    announcement_id TEXT NOT NULL,
    url TEXT NOT NULL,
    relative_path TEXT,
    fetched_at TEXT NOT NULL,
    http_status INTEGER,
    byte_count INTEGER CHECK(byte_count IS NULL OR byte_count>=0),
    sha256 TEXT CHECK(sha256 IS NULL OR length(sha256)=64),
    content_type TEXT,
    pdf_header INTEGER NOT NULL CHECK(pdf_header IN (0,1)),
    pdf_eof INTEGER NOT NULL CHECK(pdf_eof IN (0,1)),
    success INTEGER NOT NULL CHECK(success IN (0,1)),
    failure_reason TEXT,
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    CHECK(success=0 OR (http_status=200 AND pdf_header=1 AND pdf_eof=1 AND relative_path IS NOT NULL AND sha256 IS NOT NULL AND byte_count>0 AND failure_reason IS NULL))
);

CREATE TABLE document_pit_version (
    announcement_id TEXT PRIMARY KEY REFERENCES document_admission(announcement_id),
    company_key TEXT NOT NULL,
    code TEXT NOT NULL REFERENCES security(code),
    report_year INTEGER NOT NULL CHECK(report_year IN (2024,2025)),
    in_scope INTEGER NOT NULL CHECK(in_scope IN (0,1)),
    effective_from TEXT NOT NULL,
    effective_to TEXT,
    is_initial_primary INTEGER NOT NULL CHECK(is_initial_primary IN (0,1)),
    is_latest_primary INTEGER NOT NULL CHECK(is_latest_primary IN (0,1)),
    evidence_json TEXT NOT NULL CHECK(json_valid(evidence_json)),
    UNIQUE(company_key,report_year,effective_from),
    CHECK(effective_to IS NULL OR effective_from<effective_to),
    CHECK(is_latest_primary=(effective_to IS NULL))
) WITHOUT ROWID;

CREATE TABLE document_section (
    section_id TEXT PRIMARY KEY,
    announcement_id TEXT NOT NULL REFERENCES document_pit_version(announcement_id),
    section_order INTEGER NOT NULL CHECK(section_order>0),
    title TEXT NOT NULL,
    page_start INTEGER NOT NULL CHECK(page_start>0),
    page_end INTEGER NOT NULL CHECK(page_end>=page_start),
    char_start INTEGER NOT NULL CHECK(char_start>=0),
    char_end INTEGER NOT NULL CHECK(char_end>char_start),
    method TEXT NOT NULL CHECK(method IN ('outline','heading_regex')),
    evidence_char_start INTEGER NOT NULL CHECK(evidence_char_start>=0),
    evidence_char_end INTEGER NOT NULL CHECK(evidence_char_end>=evidence_char_start),
    UNIQUE(announcement_id,section_order),
    UNIQUE(section_id,announcement_id)
) WITHOUT ROWID;

CREATE TABLE document_version_alias (
    announcement_id TEXT PRIMARY KEY REFERENCES document_admission(announcement_id),
    representative_announcement_id TEXT NOT NULL REFERENCES parsed_document(announcement_id),
    reason TEXT NOT NULL CHECK(reason IN ('same_bytes','same_effective_from')),
    evidence_json TEXT NOT NULL CHECK(json_valid(evidence_json)),
    CHECK(announcement_id<>representative_announcement_id)
) WITHOUT ROWID;

CREATE TABLE document_version_flag (
    announcement_id TEXT NOT NULL,
    flag TEXT NOT NULL CHECK(flag IN ('h_share_or_overseas','derivative','name_mismatch','disclosed_before_period_end','multiple_full','identical_bytes')),
    evidence_json TEXT NOT NULL CHECK(json_valid(evidence_json)),
    PRIMARY KEY(announcement_id,flag)
) WITHOUT ROWID;

CREATE TABLE embedding_batch_item (
    batch_job_id TEXT NOT NULL REFERENCES embedding_batch_job(batch_job_id),
    version TEXT NOT NULL,
    segment_sha256 TEXT NOT NULL,
    custom_id TEXT NOT NULL,
    request_sha256 TEXT NOT NULL UNIQUE CHECK(length(request_sha256)=64),
    input_line_no INTEGER NOT NULL CHECK(input_line_no>0),
    input_byte_offset INTEGER NOT NULL CHECK(input_byte_offset>=0),
    input_byte_length INTEGER NOT NULL CHECK(input_byte_length>0),
    output_file_kind TEXT CHECK(output_file_kind IS NULL OR output_file_kind IN ('output','error','missing')),
    output_line_no INTEGER CHECK(output_line_no IS NULL OR output_line_no>0),
    output_byte_offset INTEGER CHECK(output_byte_offset IS NULL OR output_byte_offset>=0),
    output_byte_length INTEGER CHECK(output_byte_length IS NULL OR output_byte_length>0),
    output_line_sha256 TEXT CHECK(output_line_sha256 IS NULL OR length(output_line_sha256)=64),
    PRIMARY KEY(batch_job_id,custom_id),
    UNIQUE(version,segment_sha256),
    UNIQUE(batch_job_id,input_line_no),
    UNIQUE(batch_job_id,input_byte_offset),
    FOREIGN KEY(version,segment_sha256) REFERENCES embedding_segment(version,segment_sha256),
    CHECK(custom_id='seg_'||segment_sha256)
);

CREATE TABLE embedding_batch_job (
    batch_job_id TEXT PRIMARY KEY NOT NULL,
    version TEXT NOT NULL REFERENCES embedding_run(version),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    phase TEXT NOT NULL CHECK(phase IN ('scout','full')),
    shard_no INTEGER NOT NULL CHECK(shard_no>=0),
    request_count INTEGER NOT NULL CHECK(request_count>0 AND request_count<=45000),
    input_cache_path TEXT NOT NULL UNIQUE,
    input_sha256 TEXT NOT NULL CHECK(length(input_sha256)=64),
    input_byte_count INTEGER NOT NULL CHECK(input_byte_count>0 AND input_byte_count<=104857600),
    input_tokens_upper INTEGER NOT NULL CHECK(input_tokens_upper>0),
    reserve_cost_cny TEXT NOT NULL CHECK(CAST(reserve_cost_cny AS REAL)>0),
    remote_input_file_id TEXT,
    remote_batch_id TEXT UNIQUE,
    remote_status TEXT NOT NULL DEFAULT 'planned',
    remote_output_file_id TEXT,
    remote_error_file_id TEXT,
    output_cache_path TEXT,
    output_raw_sha256 TEXT,
    output_gz_sha256 TEXT,
    output_raw_bytes INTEGER,
    output_gz_bytes INTEGER,
    error_cache_path TEXT,
    error_raw_sha256 TEXT,
    error_gz_sha256 TEXT,
    error_raw_bytes INTEGER,
    error_gz_bytes INTEGER,
    status_cache_path TEXT,
    status_sha256 TEXT,
    completed_requests INTEGER NOT NULL DEFAULT 0 CHECK(completed_requests>=0),
    failed_requests INTEGER NOT NULL DEFAULT 0 CHECK(failed_requests>=0),
    created_at TEXT NOT NULL,
    submitted_at TEXT,
    finished_at TEXT,
    error TEXT,
    UNIQUE(version,phase,shard_no),
    CHECK(completed_requests+failed_requests<=request_count)
);

CREATE TABLE embedding_run (
    version TEXT PRIMARY KEY NOT NULL,
    prepare_run_id INTEGER NOT NULL REFERENCES run(run_id),
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    model TEXT NOT NULL CHECK(model='text-embedding-v4'),
    dimensions INTEGER NOT NULL CHECK(dimensions=1024),
    expected_segments INTEGER NOT NULL CHECK(expected_segments>0),
    expected_originals INTEGER NOT NULL CHECK(expected_originals>0),
    expected_utf8_bytes INTEGER NOT NULL CHECK(expected_utf8_bytes>0),
    price_cny_per_million TEXT NOT NULL CHECK(CAST(price_cny_per_million AS REAL)>0),
    status TEXT NOT NULL DEFAULT 'prepared' CHECK(status IN ('prepared','running','scout_passed','completed')),
    scout_passed INTEGER NOT NULL DEFAULT 0 CHECK(scout_passed IN (0,1)),
    scout_tokens INTEGER CHECK(scout_tokens IS NULL OR scout_tokens>0),
    scout_utf8_bytes INTEGER CHECK(scout_utf8_bytes IS NULL OR scout_utf8_bytes>0),
    scout_cost_cny TEXT,
    projected_cost_cny TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE embedding_run_amendment (
    version TEXT PRIMARY KEY NOT NULL REFERENCES embedding_run(version) CHECK(version='embed_v1'),
    parent_config_sha256 TEXT NOT NULL CHECK(length(parent_config_sha256)=64),
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64 AND config_sha256<>parent_config_sha256),
    usage_token_overhead INTEGER NOT NULL CHECK(typeof(usage_token_overhead)='integer' AND usage_token_overhead BETWEEN 1 AND 64),
    reason TEXT NOT NULL CHECK(length(trim(reason))>0),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    created_at TEXT NOT NULL
);

CREATE TABLE embedding_segment (
    version TEXT NOT NULL REFERENCES embedding_run(version),
    segment_sha256 TEXT NOT NULL CHECK(length(segment_sha256)=64),
    text TEXT NOT NULL CHECK(length(text)>0),
    utf8_bytes INTEGER NOT NULL CHECK(utf8_bytes>0 AND utf8_bytes<=8191),
    characters INTEGER NOT NULL CHECK(characters>0),
    categories_json TEXT NOT NULL CHECK(json_valid(categories_json) AND json_type(categories_json)='array'),
    request_sha256 TEXT NOT NULL UNIQUE CHECK(length(request_sha256)=64),
    model TEXT NOT NULL CHECK(model='text-embedding-v4'),
    dimensions INTEGER NOT NULL CHECK(dimensions=1024),
    status TEXT NOT NULL DEFAULT 'planned' CHECK(status IN ('planned','pending','success','http_error','schema_error','missing')),
    prompt_tokens INTEGER CHECK(prompt_tokens IS NULL OR prompt_tokens>0),
    total_tokens INTEGER CHECK(total_tokens IS NULL OR total_tokens>0),
    cost_cny TEXT CHECK(cost_cny IS NULL OR CAST(cost_cny AS REAL)>=0),
    http_status INTEGER CHECK(http_status IS NULL OR http_status BETWEEN 100 AND 599),
    cache_relpath TEXT,
    raw_sha256 TEXT CHECK(raw_sha256 IS NULL OR length(raw_sha256)=64),
    gz_sha256 TEXT CHECK(gz_sha256 IS NULL OR length(gz_sha256)=64),
    raw_byte_count INTEGER CHECK(raw_byte_count IS NULL OR raw_byte_count>=0),
    gz_byte_count INTEGER CHECK(gz_byte_count IS NULL OR gz_byte_count>0),
    output_byte_offset INTEGER CHECK(output_byte_offset IS NULL OR output_byte_offset>=0),
    output_byte_length INTEGER CHECK(output_byte_length IS NULL OR output_byte_length>0),
    output_line_sha256 TEXT CHECK(output_line_sha256 IS NULL OR length(output_line_sha256)=64),
    vector_norm REAL CHECK(vector_norm IS NULL OR vector_norm>0),
    error TEXT,
    PRIMARY KEY(version,segment_sha256),
    CHECK(prompt_tokens IS total_tokens),
    CHECK(status<>'success' OR (prompt_tokens IS NOT NULL AND cost_cny IS NOT NULL AND http_status=200
        AND cache_relpath IS NOT NULL AND raw_sha256 IS NOT NULL AND gz_sha256 IS NOT NULL
        AND output_byte_offset IS NOT NULL AND output_byte_length IS NOT NULL
        AND output_line_sha256 IS NOT NULL AND vector_norm IS NOT NULL AND error IS NULL))
);

CREATE TABLE embedding_segment_revalidation (
    version TEXT NOT NULL REFERENCES embedding_run_amendment(version),
    segment_sha256 TEXT NOT NULL CHECK(length(segment_sha256)=64),
    revalidated_status TEXT NOT NULL CHECK(revalidated_status='success'),
    prompt_tokens INTEGER NOT NULL CHECK(typeof(prompt_tokens)='integer' AND prompt_tokens BETWEEN 1 AND 8192),
    total_tokens INTEGER NOT NULL CHECK(typeof(total_tokens)='integer' AND total_tokens=prompt_tokens),
    cost_cny TEXT NOT NULL CHECK(CAST(cost_cny AS REAL)>0),
    http_status INTEGER NOT NULL CHECK(http_status=200),
    cache_relpath TEXT NOT NULL,
    raw_sha256 TEXT NOT NULL CHECK(length(raw_sha256)=64),
    gz_sha256 TEXT NOT NULL CHECK(length(gz_sha256)=64),
    raw_byte_count INTEGER NOT NULL CHECK(raw_byte_count>0),
    gz_byte_count INTEGER NOT NULL CHECK(gz_byte_count>0),
    output_byte_offset INTEGER NOT NULL CHECK(output_byte_offset>=0),
    output_byte_length INTEGER NOT NULL CHECK(output_byte_length>0),
    output_line_sha256 TEXT NOT NULL CHECK(length(output_line_sha256)=64),
    vector_norm REAL NOT NULL CHECK(vector_norm>0 AND vector_norm<=1.7976931348623157e308),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    created_at TEXT NOT NULL,
    PRIMARY KEY(version,segment_sha256),
    FOREIGN KEY(version,segment_sha256) REFERENCES embedding_segment(version,segment_sha256)
);

CREATE TABLE expected_document (
    announcement_id TEXT PRIMARY KEY REFERENCES filing(announcement_id),
    document_type TEXT NOT NULL CHECK(document_type='annual_report_full'),
    code TEXT NOT NULL REFERENCES security(code),
    org_id TEXT REFERENCES company(org_id),
    company_key TEXT NOT NULL,
    report_year INTEGER NOT NULL CHECK(report_year BETWEEN 1900 AND 2099),
    category TEXT NOT NULL CHECK(category IN ('full','revised_full')),
    disclosure_date TEXT,
    earliest_available_at TEXT,
    attachment_relative TEXT,
    attachment_path_date TEXT,
    source TEXT NOT NULL,
    sources_json TEXT NOT NULL CHECK(json_valid(sources_json)),
    flags_json TEXT NOT NULL CHECK(json_valid(flags_json)),
    time_eligible INTEGER NOT NULL CHECK(time_eligible IN (0,1)),
    source_filename TEXT NOT NULL,
    source_line_number INTEGER NOT NULL,
    FOREIGN KEY(source,source_filename,source_line_number) REFERENCES annual_report_title(source,filename,line_number),
    CHECK(company_key=CASE WHEN org_id IS NULL THEN 'code:'||code ELSE 'org:'||org_id END),
    CHECK((disclosure_date IS NULL)=(earliest_available_at IS NULL)),
    CHECK(time_eligible=0 OR disclosure_date IS NOT NULL),
    CHECK(earliest_available_at IS NULL OR earliest_available_at=date(disclosure_date,'+1 day')||'T00:00:00+08:00')
) WITHOUT ROWID;

CREATE TABLE expected_gap (
    company_key TEXT NOT NULL,
    report_year INTEGER NOT NULL CHECK(report_year IN (2024,2025)),
    gap_type TEXT NOT NULL CHECK(gap_type IN ('schedule_only','expected_only','date_mismatch')),
    clues_json TEXT NOT NULL CHECK(json_valid(clues_json)),
    PRIMARY KEY(company_key,report_year,gap_type)
) WITHOUT ROWID;

CREATE TABLE expected_supplement (
    announcement_id TEXT PRIMARY KEY,
    code TEXT NOT NULL CHECK(length(code)=6 AND code NOT GLOB '*[^0-9]*'),
    org_id TEXT,
    company_key TEXT NOT NULL,
    report_year INTEGER NOT NULL CHECK(report_year IN (2024,2025)),
    category TEXT NOT NULL CHECK(category IN ('full','revised_full')),
    title TEXT,
    disclosure_ms INTEGER,
    disclosure_date TEXT,
    earliest_available_at TEXT,
    attachment_relative TEXT,
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    CHECK(company_key=CASE WHEN org_id IS NULL THEN 'code:'||code ELSE 'org:'||org_id END)
) WITHOUT ROWID;

CREATE TABLE extract_split_company (
    sample_id TEXT NOT NULL,
    company_key TEXT NOT NULL,
    pool TEXT NOT NULL CHECK(pool IN ('dev','k0_eval','train_or_full_rest')),
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    PRIMARY KEY(sample_id,company_key),
    UNIQUE(sample_id,company_key,pool)
) WITHOUT ROWID;

CREATE TABLE "extracted_fact" (
    fact_id TEXT PRIMARY KEY NOT NULL,
    extraction_run_id TEXT NOT NULL REFERENCES extraction_run(extraction_run_id),
    llm_call_id INTEGER REFERENCES llm_call(call_id),
    unit_id TEXT NOT NULL REFERENCES text_unit(unit_id),
    fact_order INTEGER NOT NULL CHECK(fact_order>0),

    fact_json TEXT NOT NULL CHECK(json_valid(fact_json) AND json_type(fact_json)='object'),
    original_fact_json TEXT NOT NULL CHECK(json_valid(original_fact_json)),
    validation_status TEXT NOT NULL CHECK(validation_status IN ('valid','rejected_schema','rejected_ungrounded')),
    validation_reasons_json TEXT NOT NULL CHECK(json_valid(validation_reasons_json) AND json_type(validation_reasons_json)='array'),
    CHECK(json_extract(fact_json,'$.validation_status') IS validation_status),
    CHECK(validation_status<>'valid' OR coalesce(
        json_extract(fact_json,'$.subject_type')='company'
        AND json_extract(fact_json,'$.subject_role') IN ('issuer','named_subsidiary_or_affiliate','named_counterparty')
        AND json_extract(fact_json,'$.fact_status') IN ('active','uncertain','historical_or_terminated')
        AND json_type(fact_json,'$.subject_text')='text'
        AND json_type(fact_json,'$.object_text')='text'
        AND json_type(fact_json,'$.evidence_quote')='text'
        AND json_type(fact_json,'$.normalized_subject')='text'
        AND json_type(fact_json,'$.normalized_object')='text'
        AND json_type(fact_json,'$.subject_key')='text'
        AND json_type(fact_json,'$.unit_char_start')='integer'
        AND json_type(fact_json,'$.unit_char_end')='integer'
        AND json_type(fact_json,'$.doc_char_start')='integer'
        AND json_type(fact_json,'$.doc_char_end')='integer'
        AND json_extract(fact_json,'$.unit_char_start')>=0
        AND json_extract(fact_json,'$.unit_char_end')>json_extract(fact_json,'$.unit_char_start')
        AND length(json_extract(fact_json,'$.evidence_sha256'))=64
        AND length(json_extract(fact_json,'$.unit_text_sha256'))=64
        AND ((json_extract(fact_json,'$.relation_type')='operates_in_industry' AND json_extract(fact_json,'$.object_type')='industry')
          OR (json_extract(fact_json,'$.relation_type')='produces' AND json_extract(fact_json,'$.object_type')='product_or_service')
          OR (json_extract(fact_json,'$.relation_type')='uses_material' AND json_extract(fact_json,'$.object_type')='raw_material')
          OR (json_extract(fact_json,'$.relation_type') IN ('supplies_to','purchases_from','holds_equity_in') AND json_extract(fact_json,'$.object_type')='company')
          OR (json_extract(fact_json,'$.relation_type')='operates_in_region' AND json_extract(fact_json,'$.object_type')='region'))

        AND ((json_extract(fact_json,'$.exposure_metric') IS NULL
          AND json_extract(fact_json,'$.exposure_value') IS NULL
          AND json_extract(fact_json,'$.exposure_unit') IS NULL
          AND json_extract(fact_json,'$.exposure_quote') IS NULL)
          OR (json_extract(fact_json,'$.exposure_metric') IN ('revenue_share_pct','cost_or_purchase_share_pct','profit_share_pct','amount_cny','equity_share_pct','other_share_pct')
          AND json_type(fact_json,'$.exposure_value') IN ('integer','real')
          AND json_extract(fact_json,'$.exposure_value') BETWEEN -1.7976931348623157e308 AND 1.7976931348623157e308
          AND json_type(fact_json,'$.exposure_quote')='text' AND trim(json_extract(fact_json,'$.exposure_quote'),char(9,10,11,12,13,28,29,30,31,32,133,160,5760,8192,8193,8194,8195,8196,8197,8198,8199,8200,8201,8202,8232,8233,8239,8287,12288))<>''
          AND ((json_extract(fact_json,'$.exposure_metric')='amount_cny'
            AND json_extract(fact_json,'$.exposure_unit') IN ('yuan','10k_yuan','100m_yuan')
            AND json_extract(fact_json,'$.exposure_value')>=0)
            OR (json_extract(fact_json,'$.exposure_metric')<>'amount_cny' AND json_extract(fact_json,'$.exposure_unit')='%'))
          AND (json_extract(fact_json,'$.exposure_metric') NOT IN ('revenue_share_pct','cost_or_purchase_share_pct','equity_share_pct')
            OR json_extract(fact_json,'$.exposure_value') BETWEEN 0 AND 100)
          AND (json_extract(fact_json,'$.exposure_metric')<>'equity_share_pct' OR json_extract(fact_json,'$.relation_type')='holds_equity_in')))
        AND (json_extract(fact_json,'$.qualifier_product') IS NULL OR (json_type(fact_json,'$.qualifier_product')='text' AND trim(json_extract(fact_json,'$.qualifier_product'),char(9,10,11,12,13,28,29,30,31,32,133,160,5760,8192,8193,8194,8195,8196,8197,8198,8199,8200,8201,8202,8232,8233,8239,8287,12288))<>''))
        AND (json_extract(fact_json,'$.qualifier_region') IS NULL OR (json_type(fact_json,'$.qualifier_region')='text' AND trim(json_extract(fact_json,'$.qualifier_region'),char(9,10,11,12,13,28,29,30,31,32,133,160,5760,8192,8193,8194,8195,8196,8197,8198,8199,8200,8201,8202,8232,8233,8239,8287,12288))<>''))
        AND (json_extract(fact_json,'$.fact_valid_to') IS NULL OR json_extract(fact_json,'$.fact_valid_from') IS NULL
          OR json_extract(fact_json,'$.fact_valid_from')<=json_extract(fact_json,'$.fact_valid_to')),0))
,
    UNIQUE(extraction_run_id,unit_id,fact_order)
);

CREATE TABLE extraction_eval_run (
    eval_id TEXT PRIMARY KEY NOT NULL,
    extraction_run_id TEXT NOT NULL REFERENCES extraction_run(extraction_run_id),
    sample_id TEXT NOT NULL,
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    gold_revision_sha256 TEXT NOT NULL CHECK(length(gold_revision_sha256)=64),
    metrics_json TEXT NOT NULL CHECK(json_valid(metrics_json)),
    created_at TEXT NOT NULL,
    run_id INTEGER REFERENCES run(run_id),
    UNIQUE(extraction_run_id,sample_id,config_sha256,gold_revision_sha256)
);

CREATE TABLE extraction_run (
    extraction_run_id TEXT PRIMARY KEY NOT NULL,
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    sample_id TEXT,
    config_version TEXT NOT NULL,
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    parse_build_key TEXT NOT NULL REFERENCES parse_build(build_key),
    stage TEXT NOT NULL CHECK(stage IN ('dev','k0_eval','full','mock')),
    model TEXT,
    status TEXT NOT NULL CHECK(status IN ('planned','running','completed','failed','interrupted')),
    parameters_json TEXT NOT NULL CHECK(json_valid(parameters_json)),
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE extraction_unit_status (
    extraction_run_id TEXT NOT NULL REFERENCES extraction_run(extraction_run_id),
    unit_id TEXT NOT NULL REFERENCES text_unit(unit_id),
    announcement_id TEXT NOT NULL REFERENCES document_pit_version(announcement_id),
    request_key TEXT NOT NULL CHECK(length(request_key)=64),
    llm_call_id INTEGER REFERENCES llm_call(call_id),
    reused_from_dev INTEGER NOT NULL CHECK(reused_from_dev IN (0,1)),
    call_status TEXT NOT NULL CHECK(call_status IN ('planned','pending','success','http_error','timeout','transport_error','json_error','schema_error','interrupted')),
    valid_fact_count INTEGER NOT NULL DEFAULT 0 CHECK(valid_fact_count>=0),
    rejected_fact_count INTEGER NOT NULL DEFAULT 0 CHECK(rejected_fact_count>=0),
    PRIMARY KEY(extraction_run_id,unit_id),
    CHECK(call_status='planned' OR llm_call_id IS NOT NULL)
);

CREATE TABLE factor_transition_invalidation (
    version TEXT NOT NULL,
    security_id TEXT NOT NULL,
    before_date INTEGER NOT NULL,
    after_date INTEGER NOT NULL CHECK(after_date>before_date),
    reason TEXT NOT NULL,
    registered_run_id INTEGER NOT NULL REFERENCES run(run_id),
    PRIMARY KEY(version,security_id,before_date,after_date),
    FOREIGN KEY(version,security_id) REFERENCES security_market_map(version,security_id)
) WITHOUT ROWID;

CREATE TABLE fetch_attempt (
    attempt_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    request_hash TEXT NOT NULL CHECK(length(request_hash)=64),
    purpose TEXT NOT NULL CHECK(purpose IN ('listing','company','document')),
    context_json TEXT NOT NULL CHECK(json_valid(context_json)),
    method TEXT NOT NULL CHECK(method IN ('GET','POST')),
    url TEXT NOT NULL,
    request_asset_id INTEGER NOT NULL REFERENCES asset(asset_id),
    response_asset_id INTEGER REFERENCES asset(asset_id),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    retry_index INTEGER NOT NULL CHECK(retry_index BETWEEN 0 AND 3),
    redirect_index INTEGER NOT NULL CHECK(redirect_index>=0),
    http_status INTEGER,
    response_headers_json TEXT CHECK(response_headers_json IS NULL OR json_valid(response_headers_json)),
    byte_count INTEGER CHECK(byte_count IS NULL OR byte_count>=0),
    sha256 TEXT CHECK(sha256 IS NULL OR length(sha256)=64),
    failed INTEGER CHECK(failed IN (0,1)),
    restricted INTEGER CHECK(restricted IN (0,1)),
    error TEXT,
    stop_reason TEXT,
    CHECK((finished_at IS NULL)=(failed IS NULL)),
    CHECK((finished_at IS NULL)=(restricted IS NULL))
);

CREATE TABLE filing (
    announcement_id TEXT PRIMARY KEY,
    title TEXT,
    first_disclosure_date TEXT,
    earliest_available_at TEXT,
    attachment_relative TEXT,
    cninfo_rows INTEGER NOT NULL CHECK(cninfo_rows >= 0),
    tushare_rows INTEGER NOT NULL CHECK(tushare_rows >= 0),
    title_conflict INTEGER NOT NULL CHECK(title_conflict IN (0,1)),
    date_conflict INTEGER NOT NULL CHECK(date_conflict IN (0,1)),
    attachment_conflict INTEGER NOT NULL CHECK(attachment_conflict IN (0,1)),
    time_eligible INTEGER NOT NULL CHECK(time_eligible IN (0,1)),
    CHECK(cninfo_rows + tushare_rows > 0),
    CHECK((first_disclosure_date IS NULL) = (earliest_available_at IS NULL)),
    CHECK(time_eligible = 0 OR (date_conflict = 0 AND first_disclosure_date IS NOT NULL))
) WITHOUT ROWID;

CREATE TABLE filing_conflict (
    announcement_id TEXT NOT NULL REFERENCES filing(announcement_id),
    field TEXT NOT NULL CHECK(field IN ('title','disclosure_date','attachment_relative')),
    value TEXT NOT NULL,
    source_rows INTEGER NOT NULL CHECK(source_rows > 0),
    PRIMARY KEY(announcement_id, field, value)
) WITHOUT ROWID;

CREATE TABLE filing_index_row (
    source TEXT NOT NULL,
    filename TEXT NOT NULL,
    line_number INTEGER NOT NULL CHECK(line_number > 0),
    announcement_id TEXT NOT NULL CHECK(length(announcement_id)>0),
    security_code TEXT CHECK(security_code IS NULL OR (length(security_code)=6 AND security_code NOT GLOB '*[^0-9]*')),
    security_code_raw TEXT NOT NULL,
    security_name TEXT,
    org_id TEXT,
    title TEXT,
    disclosure_ms INTEGER,
    disclosure_date TEXT CHECK(disclosure_date IS NULL OR (length(disclosure_date)=10 AND disclosure_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]')),
    attachment_url TEXT,
    attachment_relative TEXT,
    attachment_size_kb REAL CHECK(attachment_size_kb IS NULL OR attachment_size_kb >= 0),
    raw_json TEXT NOT NULL CHECK(json_valid(raw_json)),
    PRIMARY KEY(source, filename, line_number),
    FOREIGN KEY(source, filename) REFERENCES source_file(source, filename)
) WITHOUT ROWID;

CREATE TABLE filing_security (
    announcement_id TEXT NOT NULL REFERENCES filing(announcement_id),
    security_code TEXT NOT NULL CHECK(length(security_code)=6 AND security_code NOT GLOB '*[^0-9]*'),
    PRIMARY KEY(announcement_id, security_code)
) WITHOUT ROWID;

CREATE TABLE gap_review (
    company_key TEXT NOT NULL,
    report_year INTEGER NOT NULL CHECK(report_year IN (2024,2025)),
    gap_type TEXT NOT NULL CHECK(gap_type='schedule_only'),
    review_json TEXT NOT NULL CHECK(json_valid(review_json)),
    PRIMARY KEY(company_key,report_year),
    FOREIGN KEY(company_key,report_year,gap_type) REFERENCES expected_gap(company_key,report_year,gap_type)
) WITHOUT ROWID;

CREATE TABLE gold_annotation_snapshot (
    snapshot_id TEXT PRIMARY KEY NOT NULL,
    annotation_id TEXT NOT NULL REFERENCES gold_unit_annotation(annotation_id),
    relative_path TEXT NOT NULL UNIQUE CHECK(relative_path NOT LIKE '/%' AND relative_path NOT LIKE '%..%' AND instr(relative_path,':')=0),
    sha256 TEXT NOT NULL CHECK(length(sha256)=64),
    byte_count INTEGER NOT NULL CHECK(byte_count>=0),
    created_at TEXT NOT NULL,
    run_id INTEGER REFERENCES run(run_id)
);

CREATE TABLE "gold_fact" (
    gold_fact_id TEXT PRIMARY KEY NOT NULL,
    annotation_id TEXT NOT NULL REFERENCES gold_unit_annotation(annotation_id),
    fact_order INTEGER NOT NULL CHECK(fact_order>0),

    fact_json TEXT NOT NULL CHECK(json_valid(fact_json) AND json_type(fact_json)='object'),
    original_fact_json TEXT NOT NULL CHECK(json_valid(original_fact_json)),
    validation_status TEXT NOT NULL CHECK(validation_status IN ('valid','rejected_schema','rejected_ungrounded')),
    validation_reasons_json TEXT NOT NULL CHECK(json_valid(validation_reasons_json) AND json_type(validation_reasons_json)='array'),
    CHECK(json_extract(fact_json,'$.validation_status') IS validation_status),
    CHECK(validation_status<>'valid' OR coalesce(
        json_extract(fact_json,'$.subject_type')='company'
        AND json_extract(fact_json,'$.subject_role') IN ('issuer','named_subsidiary_or_affiliate','named_counterparty')
        AND json_extract(fact_json,'$.fact_status') IN ('active','uncertain','historical_or_terminated')
        AND json_type(fact_json,'$.subject_text')='text'
        AND json_type(fact_json,'$.object_text')='text'
        AND json_type(fact_json,'$.evidence_quote')='text'
        AND json_type(fact_json,'$.normalized_subject')='text'
        AND json_type(fact_json,'$.normalized_object')='text'
        AND json_type(fact_json,'$.subject_key')='text'
        AND json_type(fact_json,'$.unit_char_start')='integer'
        AND json_type(fact_json,'$.unit_char_end')='integer'
        AND json_type(fact_json,'$.doc_char_start')='integer'
        AND json_type(fact_json,'$.doc_char_end')='integer'
        AND json_extract(fact_json,'$.unit_char_start')>=0
        AND json_extract(fact_json,'$.unit_char_end')>json_extract(fact_json,'$.unit_char_start')
        AND length(json_extract(fact_json,'$.evidence_sha256'))=64
        AND length(json_extract(fact_json,'$.unit_text_sha256'))=64
        AND ((json_extract(fact_json,'$.relation_type')='operates_in_industry' AND json_extract(fact_json,'$.object_type')='industry')
          OR (json_extract(fact_json,'$.relation_type')='produces' AND json_extract(fact_json,'$.object_type')='product_or_service')
          OR (json_extract(fact_json,'$.relation_type')='uses_material' AND json_extract(fact_json,'$.object_type')='raw_material')
          OR (json_extract(fact_json,'$.relation_type') IN ('supplies_to','purchases_from','holds_equity_in') AND json_extract(fact_json,'$.object_type')='company')
          OR (json_extract(fact_json,'$.relation_type')='operates_in_region' AND json_extract(fact_json,'$.object_type')='region'))

        AND ((json_extract(fact_json,'$.exposure_metric') IS NULL
          AND json_extract(fact_json,'$.exposure_value') IS NULL
          AND json_extract(fact_json,'$.exposure_unit') IS NULL
          AND json_extract(fact_json,'$.exposure_quote') IS NULL)
          OR (json_extract(fact_json,'$.exposure_metric') IN ('revenue_share_pct','cost_or_purchase_share_pct','profit_share_pct','amount_cny','equity_share_pct','other_share_pct')
          AND json_type(fact_json,'$.exposure_value') IN ('integer','real')
          AND json_extract(fact_json,'$.exposure_value') BETWEEN -1.7976931348623157e308 AND 1.7976931348623157e308
          AND json_type(fact_json,'$.exposure_quote')='text' AND trim(json_extract(fact_json,'$.exposure_quote'),char(9,10,11,12,13,28,29,30,31,32,133,160,5760,8192,8193,8194,8195,8196,8197,8198,8199,8200,8201,8202,8232,8233,8239,8287,12288))<>''
          AND ((json_extract(fact_json,'$.exposure_metric')='amount_cny'
            AND json_extract(fact_json,'$.exposure_unit') IN ('yuan','10k_yuan','100m_yuan')
            AND json_extract(fact_json,'$.exposure_value')>=0)
            OR (json_extract(fact_json,'$.exposure_metric')<>'amount_cny' AND json_extract(fact_json,'$.exposure_unit')='%'))
          AND (json_extract(fact_json,'$.exposure_metric') NOT IN ('revenue_share_pct','cost_or_purchase_share_pct','equity_share_pct')
            OR json_extract(fact_json,'$.exposure_value') BETWEEN 0 AND 100)
          AND (json_extract(fact_json,'$.exposure_metric')<>'equity_share_pct' OR json_extract(fact_json,'$.relation_type')='holds_equity_in')))
        AND (json_extract(fact_json,'$.qualifier_product') IS NULL OR (json_type(fact_json,'$.qualifier_product')='text' AND trim(json_extract(fact_json,'$.qualifier_product'),char(9,10,11,12,13,28,29,30,31,32,133,160,5760,8192,8193,8194,8195,8196,8197,8198,8199,8200,8201,8202,8232,8233,8239,8287,12288))<>''))
        AND (json_extract(fact_json,'$.qualifier_region') IS NULL OR (json_type(fact_json,'$.qualifier_region')='text' AND trim(json_extract(fact_json,'$.qualifier_region'),char(9,10,11,12,13,28,29,30,31,32,133,160,5760,8192,8193,8194,8195,8196,8197,8198,8199,8200,8201,8202,8232,8233,8239,8287,12288))<>''))
        AND (json_extract(fact_json,'$.fact_valid_to') IS NULL OR json_extract(fact_json,'$.fact_valid_from') IS NULL
          OR json_extract(fact_json,'$.fact_valid_from')<=json_extract(fact_json,'$.fact_valid_to')),0))
,
    UNIQUE(annotation_id,fact_order)
);

CREATE TABLE gold_precision_audit (
    audit_id TEXT PRIMARY KEY NOT NULL,
    fact_id TEXT NOT NULL REFERENCES extracted_fact(fact_id),
    verdict TEXT NOT NULL CHECK(verdict IN ('supported','rejected','uncertain')),
    error_category TEXT CHECK(error_category IS NULL OR error_category IN ('ungrounded','anonymous_counterparty','cooccurrence','type_mismatch','unmatched','other')),
    annotator TEXT NOT NULL CHECK(length(trim(annotator))>0),
    audited_at TEXT NOT NULL,
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    run_id INTEGER REFERENCES run(run_id)
);

CREATE TABLE gold_sample_report (
    sample_id TEXT NOT NULL,
    pool TEXT NOT NULL CHECK(pool IN ('dev','k0_eval')),
    announcement_id TEXT NOT NULL REFERENCES document_pit_version(announcement_id),
    company_key TEXT NOT NULL,
    sample_order INTEGER NOT NULL CHECK(sample_order>0),
    report_year INTEGER NOT NULL CHECK(report_year IN (2024,2025)),
    board TEXT NOT NULL CHECK(board IN ('SSE_main','SZSE_main','chinext','star')),
    industry_code TEXT NOT NULL,
    industry_name TEXT NOT NULL,
    industry_source_asset_id INTEGER,
    industry_source_row INTEGER,
    multi_version INTEGER NOT NULL CHECK(multi_version IN (0,1)),
    selection_json TEXT NOT NULL CHECK(json_valid(selection_json)),
    PRIMARY KEY(sample_id,announcement_id),
    UNIQUE(sample_id,company_key),
    UNIQUE(sample_id,pool,sample_order),
    FOREIGN KEY(sample_id,company_key,pool) REFERENCES extract_split_company(sample_id,company_key,pool),
    FOREIGN KEY(industry_source_asset_id,industry_source_row) REFERENCES company_industry_interval(source_asset_id,source_row_number),
    CHECK((industry_source_asset_id IS NULL)=(industry_source_row IS NULL))
) WITHOUT ROWID;

CREATE TABLE gold_sample_unit (
    sample_id TEXT NOT NULL,
    unit_id TEXT NOT NULL REFERENCES text_unit(unit_id),
    announcement_id TEXT NOT NULL,
    sample_order INTEGER NOT NULL CHECK(sample_order>0),
    assigned_topic TEXT NOT NULL CHECK(assigned_topic IN ('main_business_and_products','industry','operating_regions','major_customers_and_suppliers','major_subsidiaries')),
    text_sha256 TEXT NOT NULL CHECK(length(text_sha256)=64),
    PRIMARY KEY(sample_id,unit_id),
    UNIQUE(sample_id,sample_order),
    FOREIGN KEY(sample_id,announcement_id) REFERENCES gold_sample_report(sample_id,announcement_id)
) WITHOUT ROWID;

CREATE TABLE gold_unit_annotation (
    annotation_id TEXT PRIMARY KEY NOT NULL,
    sample_id TEXT NOT NULL,
    unit_id TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK(revision>0),
    review_status TEXT NOT NULL CHECK(review_status IN ('draft','reviewed','reviewed_empty')),
    fact_count INTEGER NOT NULL CHECK(fact_count>=0),
    annotator TEXT NOT NULL CHECK(length(trim(annotator))>0),
    annotated_at TEXT NOT NULL,
    previous_annotation_id TEXT REFERENCES gold_unit_annotation(annotation_id),
    run_id INTEGER REFERENCES run(run_id),
    UNIQUE(sample_id,unit_id,revision),
    FOREIGN KEY(sample_id,unit_id) REFERENCES gold_sample_unit(sample_id,unit_id),
    CHECK(review_status<>'reviewed_empty' OR fact_count=0),
    CHECK(review_status<>'reviewed' OR fact_count>0)
);

CREATE TABLE identity_issue (
    code TEXT NOT NULL REFERENCES security(code),
    kind TEXT NOT NULL,
    detail_json TEXT NOT NULL CHECK(json_valid(detail_json)),
    PRIMARY KEY(code,kind,detail_json)
) WITHOUT ROWID;

CREATE TABLE index_issue (
    source TEXT NOT NULL,
    filename TEXT NOT NULL,
    line_number INTEGER NOT NULL,
    field TEXT NOT NULL,
    reason TEXT NOT NULL,
    PRIMARY KEY(source, filename, line_number, field),
    FOREIGN KEY(source, filename, line_number) REFERENCES filing_index_row(source, filename, line_number)
) WITHOUT ROWID;

CREATE TABLE kg_alignment_audit (
    audit_id TEXT PRIMARY KEY NOT NULL,
    build_id TEXT NOT NULL REFERENCES kg_build(build_id),
    edge_id TEXT NOT NULL REFERENCES kg_edge(edge_id),
    fact_id TEXT NOT NULL REFERENCES extracted_fact(fact_id),
    mention_role TEXT NOT NULL CHECK(mention_role IN ('subject','object')),
    surface_text TEXT NOT NULL,
    normalized_surface TEXT NOT NULL,
    disclosed_at TEXT NOT NULL,
    decision TEXT NOT NULL CHECK(decision IN ('matched_report_legal_name','matched_security_name_interval','ambiguous','group_entity','parent_company','unlisted')),
    node_id TEXT NOT NULL REFERENCES kg_node(node_id),
    candidate_company_keys_json TEXT NOT NULL CHECK(json_valid(candidate_company_keys_json)),
    matched_alias_id TEXT REFERENCES kg_node_alias(alias_id),
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    UNIQUE(edge_id,mention_role),
    CHECK((decision IN ('matched_report_legal_name','matched_security_name_interval'))=(matched_alias_id IS NOT NULL))
);

CREATE TABLE kg_build (
    build_id TEXT PRIMARY KEY NOT NULL,
    version TEXT NOT NULL UNIQUE,
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    extraction_run_id TEXT NOT NULL REFERENCES extraction_run(extraction_run_id),
    created_run_id INTEGER NOT NULL REFERENCES run(run_id),
    status TEXT NOT NULL CHECK(status IN ('building','completed')),
    statistics_json TEXT NOT NULL CHECK(json_valid(statistics_json))
);

CREATE TABLE kg_edge (
    edge_id TEXT PRIMARY KEY NOT NULL,
    build_id TEXT NOT NULL REFERENCES kg_build(build_id),
    fact_id TEXT NOT NULL UNIQUE REFERENCES extracted_fact(fact_id),
    unit_id TEXT NOT NULL REFERENCES text_unit(unit_id),
    announcement_id TEXT NOT NULL REFERENCES document_pit_version(announcement_id),
    issuer_company_key TEXT NOT NULL,
    subject_node_id TEXT NOT NULL REFERENCES kg_node(node_id),
    subject_role TEXT NOT NULL CHECK(subject_role IN ('issuer','named_subsidiary_or_affiliate','named_counterparty')),
    relation_type TEXT NOT NULL CHECK(relation_type IN ('produces','uses_material','operates_in_industry','operates_in_region','holds_equity_in','supplies_to','purchases_from')),
    object_node_id TEXT NOT NULL REFERENCES kg_node(node_id),
    disclosed_at TEXT NOT NULL,
    report_year INTEGER NOT NULL CHECK(report_year IN (2024,2025)),
    fact_status TEXT NOT NULL CHECK(fact_status IN ('active','uncertain','historical_or_terminated')),
    fact_valid_from TEXT,
    fact_valid_to TEXT,
    exposure_metric TEXT,
    exposure_value TEXT,
    exposure_unit TEXT,
    exposure_quote TEXT,
    exposure_share_01 TEXT,
    exposure_amount_yuan TEXT,
    qualifier_product_node_id TEXT REFERENCES kg_node(node_id),
    qualifier_region_node_id TEXT REFERENCES kg_node(node_id),
    evidence_quote TEXT NOT NULL,
    doc_char_start INTEGER NOT NULL CHECK(doc_char_start>=0),
    doc_char_end INTEGER NOT NULL CHECK(doc_char_end>doc_char_start),
    CHECK(fact_valid_to IS NULL OR fact_valid_from IS NULL OR fact_valid_from<=fact_valid_to),
    CHECK((exposure_metric IS NULL AND exposure_value IS NULL AND exposure_unit IS NULL AND exposure_quote IS NULL
       AND exposure_share_01 IS NULL AND exposure_amount_yuan IS NULL)
       OR (exposure_metric IS NOT NULL AND exposure_value IS NOT NULL AND exposure_unit IS NOT NULL AND exposure_quote IS NOT NULL
       AND ((exposure_unit='%' AND exposure_share_01 IS NOT NULL AND exposure_amount_yuan IS NULL)
        OR (exposure_metric='amount_cny' AND exposure_unit IN ('yuan','10k_yuan','100m_yuan') AND exposure_amount_yuan IS NOT NULL AND exposure_share_01 IS NULL))))
);

CREATE TABLE kg_fact_text (
    edge_id TEXT PRIMARY KEY NOT NULL REFERENCES kg_edge(edge_id),
    fact_id TEXT NOT NULL UNIQUE REFERENCES extracted_fact(fact_id),
    announcement_id TEXT NOT NULL REFERENCES document_pit_version(announcement_id),
    disclosed_at TEXT NOT NULL,
    text TEXT NOT NULL CHECK(length(text)>0),
    text_sha256 TEXT NOT NULL CHECK(length(text_sha256)=64)
);

CREATE TABLE kg_node (
    node_id TEXT PRIMARY KEY NOT NULL,
    build_id TEXT NOT NULL REFERENCES kg_build(build_id),
    entity_type TEXT NOT NULL CHECK(entity_type IN ('company','product_or_service','raw_material','industry','region')),
    canonical_name TEXT NOT NULL CHECK(length(canonical_name)>0),
    normalized_key TEXT NOT NULL CHECK(length(normalized_key)>0),
    is_listed INTEGER NOT NULL CHECK(is_listed IN (0,1)),
    company_key TEXT,
    earliest_disclosed_at TEXT NOT NULL,
    UNIQUE(build_id,entity_type,normalized_key),
    UNIQUE(build_id,company_key),
    CHECK((is_listed=1 AND entity_type='company' AND company_key IS NOT NULL AND node_id='company:'||company_key)
       OR (is_listed=0 AND company_key IS NULL))
);

CREATE TABLE kg_node_alias (
    alias_id TEXT PRIMARY KEY NOT NULL,
    build_id TEXT NOT NULL REFERENCES kg_build(build_id),
    node_id TEXT NOT NULL REFERENCES kg_node(node_id),
    alias_text TEXT NOT NULL CHECK(length(alias_text)>0),
    normalized_alias TEXT NOT NULL CHECK(length(normalized_alias)>0),
    alias_source TEXT NOT NULL CHECK(alias_source IN ('security_name_interval','report_legal_name','fact_surface','split_component')),
    effective_from TEXT NOT NULL,
    effective_to TEXT,
    source_reference_json TEXT NOT NULL CHECK(json_valid(source_reference_json)),
    CHECK(effective_to IS NULL OR effective_from<effective_to)
);

CREATE TABLE llm_batch_item (
    batch_job_id TEXT NOT NULL REFERENCES llm_batch_job(batch_job_id),
    custom_id TEXT NOT NULL,
    request_key TEXT NOT NULL CHECK(length(request_key)=64),
    request_sha256 TEXT NOT NULL UNIQUE CHECK(length(request_sha256)=64),
    input_line_no INTEGER NOT NULL CHECK(input_line_no>0),
    input_byte_offset INTEGER NOT NULL CHECK(input_byte_offset>=0),
    input_byte_length INTEGER NOT NULL CHECK(input_byte_length>0 AND input_byte_length<1000000),
    input_tokens_upper INTEGER NOT NULL CHECK(input_tokens_upper>0 AND input_tokens_upper<256000),
    output_file_kind TEXT CHECK(output_file_kind IS NULL OR output_file_kind IN ('output','error','missing')),
    output_line_no INTEGER CHECK(output_line_no IS NULL OR output_line_no>0),
    output_byte_offset INTEGER CHECK(output_byte_offset IS NULL OR output_byte_offset>=0),
    output_byte_length INTEGER CHECK(output_byte_length IS NULL OR output_byte_length>0),
    llm_call_id INTEGER UNIQUE REFERENCES llm_call(call_id),
    PRIMARY KEY(batch_job_id,custom_id),
    UNIQUE(batch_job_id,input_line_no),
    UNIQUE(batch_job_id,input_byte_offset),
    UNIQUE(request_key),
    CHECK(custom_id='req_'||request_key),
    CHECK((output_file_kind IN ('output','error') AND output_line_no IS NOT NULL
             AND output_byte_offset IS NOT NULL AND output_byte_length IS NOT NULL)
       OR (output_file_kind IS NULL AND output_line_no IS NULL
             AND output_byte_offset IS NULL AND output_byte_length IS NULL)
       OR (output_file_kind='missing' AND output_line_no IS NULL
             AND output_byte_offset IS NULL AND output_byte_length IS NULL))
);

CREATE TABLE llm_batch_job (
    batch_job_id TEXT PRIMARY KEY NOT NULL,
    extraction_run_id TEXT NOT NULL REFERENCES extraction_run(extraction_run_id),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    phase TEXT NOT NULL CHECK(phase IN ('scout','full')),
    model TEXT NOT NULL,
    parameters_json TEXT NOT NULL CHECK(json_valid(parameters_json)),
    prompt_version TEXT NOT NULL,
    pricing_json TEXT NOT NULL CHECK(json_valid(pricing_json)),
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    request_count INTEGER NOT NULL CHECK(request_count>0 AND request_count<=15000),
    input_cache_path TEXT NOT NULL UNIQUE,
    input_sha256 TEXT NOT NULL CHECK(length(input_sha256)=64),
    input_byte_count INTEGER NOT NULL CHECK(input_byte_count>0 AND input_byte_count<=200000000),
    input_tokens_upper INTEGER NOT NULL CHECK(input_tokens_upper>0),
    reserve_cost_cny TEXT NOT NULL CHECK(CAST(reserve_cost_cny AS REAL)>=0),
    remote_input_file_id TEXT,
    remote_batch_id TEXT UNIQUE,
    remote_status TEXT NOT NULL DEFAULT 'planned',
    remote_output_file_id TEXT,
    remote_error_file_id TEXT,
    output_cache_path TEXT,
    output_sha256 TEXT CHECK(output_sha256 IS NULL OR length(output_sha256)=64),
    output_byte_count INTEGER CHECK(output_byte_count IS NULL OR output_byte_count>=0),
    error_cache_path TEXT,
    error_sha256 TEXT CHECK(error_sha256 IS NULL OR length(error_sha256)=64),
    error_byte_count INTEGER CHECK(error_byte_count IS NULL OR error_byte_count>=0),
    status_cache_path TEXT,
    status_sha256 TEXT CHECK(status_sha256 IS NULL OR length(status_sha256)=64),
    completed_requests INTEGER NOT NULL DEFAULT 0 CHECK(completed_requests>=0),
    failed_requests INTEGER NOT NULL DEFAULT 0 CHECK(failed_requests>=0),
    started_at TEXT NOT NULL,
    submitted_at TEXT,
    finished_at TEXT,
    error TEXT,
    CHECK(completed_requests+failed_requests<=request_count)
);

CREATE TABLE llm_call (
    call_id INTEGER PRIMARY KEY,
    request_sha256 TEXT NOT NULL UNIQUE CHECK(length(request_sha256)=64),
    task_id TEXT NOT NULL CHECK(task_id GLOB 'S[0-9][0-9]' AND length(task_id)=3),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    stage TEXT NOT NULL,
    model TEXT NOT NULL CHECK(length(trim(model))>0),
    parameters_json TEXT NOT NULL CHECK(json_valid(parameters_json)),
    prompt_version TEXT NOT NULL,
    pricing_json TEXT NOT NULL CHECK(json_valid(pricing_json)),
    price_version TEXT,
    input_tokens INTEGER CHECK(input_tokens IS NULL OR input_tokens>=0),
    output_tokens INTEGER CHECK(output_tokens IS NULL OR output_tokens>=0),
    cost_cny REAL CHECK(cost_cny IS NULL OR cost_cny>=0),
    status TEXT NOT NULL CHECK(status IN ('pending','success','http_error','timeout','transport_error','json_error','schema_error','interrupted')),
    http_status INTEGER CHECK(http_status IS NULL OR http_status BETWEEN 100 AND 599),
    error TEXT,
    request_cache_path TEXT NOT NULL,
    request_byte_count INTEGER NOT NULL CHECK(request_byte_count>=0),
    response_cache_path TEXT,
    response_sha256 TEXT CHECK(response_sha256 IS NULL OR length(response_sha256)=64),
    response_byte_count INTEGER CHECK(response_byte_count IS NULL OR response_byte_count>=0),
    outcome_cache_path TEXT NOT NULL,
    outcome_sha256 TEXT CHECK(outcome_sha256 IS NULL OR length(outcome_sha256)=64),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    CHECK((status='pending')=(finished_at IS NULL))
);

CREATE TABLE official_annual_listing (
    response_asset_id INTEGER NOT NULL REFERENCES asset(asset_id),
    line_number INTEGER NOT NULL CHECK(line_number>0),
    announcement_id TEXT NOT NULL CHECK(length(announcement_id)>0),
    security_code TEXT CHECK(security_code IS NULL OR (length(security_code)=6 AND security_code NOT GLOB '*[^0-9]*')),
    security_code_raw TEXT NOT NULL,
    security_name TEXT,
    org_id TEXT,
    title TEXT,
    disclosure_ms INTEGER,
    disclosure_date TEXT,
    attachment_url TEXT,
    attachment_relative TEXT,
    attachment_size_kb REAL CHECK(attachment_size_kb IS NULL OR attachment_size_kb>=0),
    raw_json TEXT NOT NULL CHECK(json_valid(raw_json)),
    PRIMARY KEY(response_asset_id,line_number)
) WITHOUT ROWID;

CREATE TABLE official_company_plan (
    code TEXT PRIMARY KEY CHECK(length(code)=6 AND code NOT GLOB '*[^0-9]*'),
    org_id TEXT,
    origin TEXT NOT NULL CHECK(origin IN ('security','official_page')),
    details_json TEXT NOT NULL CHECK(json_valid(details_json))
) WITHOUT ROWID;

CREATE TABLE official_company_query (
    series_key TEXT PRIMARY KEY CHECK(length(series_key)=64),
    code TEXT NOT NULL CHECK(length(code)=6 AND code NOT GLOB '*[^0-9]*'),
    org_id TEXT NOT NULL CHECK(length(org_id)>0),
    date_from TEXT NOT NULL,
    date_to TEXT NOT NULL CHECK(date_to>=date_from),
    complete INTEGER NOT NULL CHECK(complete IN (0,1)),
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id)
) WITHOUT ROWID;

CREATE TABLE official_company_record (
    response_asset_id INTEGER NOT NULL,
    line_number INTEGER NOT NULL,
    PRIMARY KEY(response_asset_id,line_number),
    FOREIGN KEY(response_asset_id,line_number) REFERENCES official_annual_listing(response_asset_id,line_number)
) WITHOUT ROWID;

CREATE TABLE official_company_status (
    code TEXT PRIMARY KEY REFERENCES official_company_plan(code),
    org_id TEXT,
    status TEXT NOT NULL CHECK(status IN ('complete','discrepant','unresolved','failed')),
    root_series_key TEXT REFERENCES official_company_query(series_key),
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id)
) WITHOUT ROWID;

CREATE TABLE official_listing_balance (
    period_kind TEXT NOT NULL,
    date_from TEXT NOT NULL,
    date_to TEXT NOT NULL,
    official_total INTEGER CHECK(official_total IS NULL OR official_total>=0),
    retrieved INTEGER NOT NULL CHECK(retrieved>=0),
    difference INTEGER,
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    PRIMARY KEY(period_kind,date_from,date_to),
    FOREIGN KEY(period_kind,date_from,date_to) REFERENCES official_listing_total(period_kind,date_from,date_to),
    CHECK((official_total IS NULL AND difference IS NULL) OR
          (official_total IS NOT NULL AND difference=official_total-retrieved))
) WITHOUT ROWID;

CREATE TABLE official_listing_build (
    build_key TEXT PRIMARY KEY,
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id)
) WITHOUT ROWID;

CREATE TABLE official_listing_issue (
    response_asset_id INTEGER NOT NULL REFERENCES asset(asset_id),
    line_number INTEGER NOT NULL CHECK(line_number>0),
    field TEXT NOT NULL,
    reason TEXT NOT NULL,
    raw_json TEXT CHECK(raw_json IS NULL OR json_valid(raw_json)),
    PRIMARY KEY(response_asset_id,line_number,field)
) WITHOUT ROWID;

CREATE TABLE official_listing_total (
    period_kind TEXT NOT NULL CHECK(period_kind IN ('month','all','day')),
    date_from TEXT NOT NULL,
    date_to TEXT NOT NULL CHECK(date_to>=date_from),
    official_total INTEGER CHECK(official_total IS NULL OR official_total>=0),
    response_asset_id INTEGER REFERENCES asset(asset_id),
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    PRIMARY KEY(period_kind,date_from,date_to)
) WITHOUT ROWID;

CREATE TABLE official_org_lookup (
    code TEXT PRIMARY KEY CHECK(length(code)=6 AND code NOT GLOB '*[^0-9]*'),
    org_id TEXT,
    status TEXT NOT NULL,
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    attempt_id INTEGER REFERENCES fetch_attempt(attempt_id)
) WITHOUT ROWID;

CREATE TABLE official_query_page (
    request_hash TEXT PRIMARY KEY CHECK(length(request_hash)=64),
    series_key TEXT NOT NULL,
    parameters_json TEXT NOT NULL CHECK(json_valid(parameters_json)),
    purpose TEXT NOT NULL CHECK(purpose IN ('listing','company')),
    page_number INTEGER NOT NULL CHECK(page_number>0),
    page_size INTEGER NOT NULL CHECK(page_size>0),
    response_asset_id INTEGER NOT NULL UNIQUE REFERENCES asset(asset_id),
    attempt_id INTEGER NOT NULL REFERENCES fetch_attempt(attempt_id),
    total_announcements INTEGER NOT NULL CHECK(total_announcements>=0),
    reported_total_pages INTEGER CHECK(reported_total_pages>=0),
    has_more INTEGER CHECK(has_more IN (0,1)),
    raw_count INTEGER NOT NULL CHECK(raw_count>=0),
    record_count INTEGER NOT NULL CHECK(record_count>=0),
    bad_count INTEGER NOT NULL CHECK(bad_count>=0),
    CHECK(raw_count=record_count+bad_count),
    UNIQUE(series_key,page_number)
) WITHOUT ROWID;

CREATE TABLE official_query_reconciliation (
    series_key TEXT PRIMARY KEY,
    complete INTEGER NOT NULL CHECK(complete IN (0,1)),
    details_json TEXT NOT NULL CHECK(json_valid(details_json))
) WITHOUT ROWID;

CREATE TABLE official_sample_check (
    announcement_id TEXT NOT NULL,
    response_asset_id INTEGER NOT NULL,
    line_number INTEGER NOT NULL,
    matched INTEGER NOT NULL CHECK(matched IN (0,1)),
    comparison_json TEXT NOT NULL CHECK(json_valid(comparison_json)),
    PRIMARY KEY(response_asset_id,line_number),
    FOREIGN KEY(response_asset_id,line_number) REFERENCES official_annual_listing(response_asset_id,line_number)
) WITHOUT ROWID;

CREATE TABLE official_sample_gate (
    gate_id TEXT PRIMARY KEY,
    passed INTEGER NOT NULL CHECK(passed IN (0,1)),
    compared_announcement_ids INTEGER NOT NULL CHECK(compared_announcement_ids>=0),
    compared_rows INTEGER NOT NULL CHECK(compared_rows>=0),
    mismatched_rows INTEGER NOT NULL CHECK(mismatched_rows>=0),
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    CHECK(passed=0 OR (compared_announcement_ids>=50 AND mismatched_rows=0))
) WITHOUT ROWID;

CREATE TABLE official_time_check (
    announcement_id TEXT PRIMARY KEY REFERENCES expected_document(announcement_id),
    official_present INTEGER NOT NULL CHECK(official_present IN (0,1)),
    official_disclosure_ms INTEGER,
    official_disclosure_date TEXT,
    index_disclosure_date TEXT,
    date_status TEXT NOT NULL CHECK(date_status IN ('absent','missing_time','conflicting_time','index_time_missing','matched','mismatch')),
    details_json TEXT NOT NULL CHECK(json_valid(details_json))
) WITHOUT ROWID;

CREATE TABLE official_time_supplement (
    announcement_id TEXT PRIMARY KEY REFERENCES expected_document(announcement_id),
    code TEXT NOT NULL REFERENCES security(code),
    org_id TEXT NOT NULL,
    request_hash TEXT NOT NULL CHECK(length(request_hash)=64),
    attempt_id INTEGER NOT NULL REFERENCES fetch_attempt(attempt_id),
    response_asset_id INTEGER REFERENCES asset(asset_id),
    status TEXT NOT NULL CHECK(status IN ('matched','not_found','missing_time','conflicting','invalid_response','failed')),
    disclosure_ms INTEGER,
    disclosure_date TEXT,
    earliest_available_at TEXT,
    evidence_json TEXT NOT NULL CHECK(json_valid(evidence_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    CHECK(status<>'matched' OR (disclosure_ms IS NOT NULL AND disclosure_date IS NOT NULL AND earliest_available_at IS NOT NULL))
) WITHOUT ROWID;

CREATE TABLE parse_build (
    build_key TEXT PRIMARY KEY,
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    parser_name TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    input_snapshot_json TEXT NOT NULL CHECK(json_valid(input_snapshot_json)),
    protected_baseline_json TEXT NOT NULL CHECK(json_valid(protected_baseline_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id)
) WITHOUT ROWID;

CREATE TABLE parse_coverage (
    cohort TEXT NOT NULL CHECK(cohort IN ('target','s02','schedule')),
    report_year INTEGER NOT NULL CHECK(report_year IN (2024,2025)),
    metric TEXT NOT NULL,
    numerator INTEGER NOT NULL CHECK(numerator>=0),
    denominator INTEGER NOT NULL CHECK(denominator>=numerator),
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    PRIMARY KEY(cohort,report_year,metric)
) WITHOUT ROWID;

CREATE TABLE parse_gap (
    cohort TEXT NOT NULL CHECK(cohort IN ('target','s02','schedule')),
    company_key TEXT NOT NULL,
    report_year INTEGER NOT NULL CHECK(report_year IN (2024,2025)),
    kind TEXT NOT NULL CHECK(kind IN ('no_admitted_full','no_business_units')),
    details_json TEXT NOT NULL CHECK(json_valid(details_json)),
    PRIMARY KEY(cohort,company_key,report_year,kind)
) WITHOUT ROWID;

CREATE TABLE parsed_document (
    announcement_id TEXT PRIMARY KEY,
    document_attempt_id INTEGER NOT NULL UNIQUE REFERENCES document_file(attempt_id),
    pdf_sha256 TEXT NOT NULL CHECK(length(pdf_sha256)=64),
    parser_name TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    page_count INTEGER NOT NULL CHECK(page_count>=0),
    char_count INTEGER NOT NULL CHECK(char_count>=0),
    non_whitespace_chars INTEGER NOT NULL CHECK(non_whitespace_chars>=0 AND non_whitespace_chars<=char_count),
    text_page_count INTEGER NOT NULL CHECK(text_page_count>=0 AND text_page_count<=page_count),
    outline_count INTEGER NOT NULL CHECK(outline_count>=0),
    text_path TEXT UNIQUE,
    text_sha256 TEXT CHECK(text_sha256 IS NULL OR length(text_sha256)=64),
    text_bytes INTEGER CHECK(text_bytes IS NULL OR text_bytes>=0),
    pages_json TEXT NOT NULL CHECK(json_valid(pages_json)),
    outline_json TEXT NOT NULL CHECK(json_valid(outline_json)),
    status TEXT NOT NULL CHECK(status IN ('success','low_text','failed')),
    reasons_json TEXT NOT NULL CHECK(json_valid(reasons_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    CHECK(status='failed' OR (text_path IS NOT NULL AND text_sha256 IS NOT NULL AND text_bytes IS NOT NULL AND json_array_length(pages_json)=page_count)),
    CHECK((text_path IS NULL)=(text_sha256 IS NULL)),
    CHECK(outline_count=json_array_length(outline_json))
) WITHOUT ROWID;

CREATE TABLE parsed_document_diagnostic (
    announcement_id TEXT PRIMARY KEY REFERENCES parsed_document(announcement_id),
    diagnostic_version TEXT NOT NULL CHECK(diagnostic_version='native_v1'),
    document_attempt_id INTEGER NOT NULL UNIQUE REFERENCES document_file(attempt_id),
    pdf_sha256 TEXT NOT NULL CHECK(length(pdf_sha256)=64),
    pdf_bytes INTEGER NOT NULL CHECK(pdf_bytes>0),
    parser_name TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    native_messages TEXT NOT NULL,
    native_messages_sha256 TEXT NOT NULL CHECK(length(native_messages_sha256)=64),
    prior_messages TEXT NOT NULL,
    prior_messages_sha256 TEXT NOT NULL CHECK(length(prior_messages_sha256)=64),
    baseline_json TEXT NOT NULL CHECK(json_valid(baseline_json) AND json_type(baseline_json)='object'),
    replay_json TEXT CHECK(replay_json IS NULL OR (json_valid(replay_json) AND json_type(replay_json)='object')),
    differences_json TEXT NOT NULL CHECK(json_valid(differences_json) AND json_type(differences_json)='array'),
    replay_error_json TEXT CHECK(replay_error_json IS NULL OR (json_valid(replay_error_json) AND json_type(replay_error_json)='object')),
    status TEXT NOT NULL CHECK(status IN ('matched','mismatch','replay_error')),
    reparse_equal INTEGER NOT NULL CHECK(reparse_equal IN (0,1)),
    diagnostic_sha256 TEXT NOT NULL CHECK(length(diagnostic_sha256)=64),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    CHECK((status='matched' AND reparse_equal=1 AND json_array_length(differences_json)=0 AND replay_json IS NOT NULL AND replay_error_json IS NULL)
       OR (status='mismatch' AND reparse_equal=0 AND json_array_length(differences_json)>0 AND replay_json IS NOT NULL AND replay_error_json IS NULL)
       OR (status='replay_error' AND reparse_equal=0 AND json_array_length(differences_json)=0 AND replay_json IS NULL AND replay_error_json IS NOT NULL))
) WITHOUT ROWID;

CREATE TABLE prediction_agent_r3_episode (
    episode_hash TEXT PRIMARY KEY CHECK(length(episode_hash)=64),
    experiment_version TEXT NOT NULL CHECK(experiment_version='agent_v1_r3') REFERENCES prediction_agent_r3_run(experiment_version),
    question_id TEXT NOT NULL,
    condition TEXT NOT NULL CHECK(condition IN ('B_agent','F_agent','C_agent')),
    seed INTEGER NOT NULL CHECK(seed=202601),
    text_cutoff TEXT NOT NULL,
    shard TEXT NOT NULL,
    max_tool_rounds INTEGER NOT NULL CHECK(max_tool_rounds = 3),
    max_tool_chars INTEGER NOT NULL CHECK(max_tool_chars = 12000),
    status TEXT NOT NULL DEFAULT 'prepared' CHECK(status IN ('prepared','in_flight','success','invalid','missing','http_error')),
    content TEXT, parsed_json TEXT CHECK(parsed_json IS NULL OR json_valid(parsed_json)), parse_status TEXT,
    error TEXT, http_status INTEGER, finish_reason TEXT,
    prompt_tokens INTEGER, completion_tokens INTEGER, reasoning_tokens INTEGER, cached_tokens INTEGER, cost_cny TEXT,
    cumulative_tool_chars INTEGER NOT NULL DEFAULT 0 CHECK(cumulative_tool_chars BETWEEN 0 AND 12000),
    tool_rounds INTEGER NOT NULL DEFAULT 0 CHECK(tool_rounds BETWEEN 0 AND 3),
    valid_tool_calls INTEGER NOT NULL DEFAULT 0 CHECK(valid_tool_calls BETWEEN 0 AND tool_rounds*3),
    step_count INTEGER NOT NULL DEFAULT 0 CHECK(step_count BETWEEN 0 AND 4),
    run_id INTEGER REFERENCES run(run_id),
    UNIQUE(experiment_version,question_id,condition),
    CHECK((status='prepared')=(run_id IS NULL)),
    CHECK((status IN ('prepared','in_flight'))=(step_count=0)),
    CHECK(status<>'success' OR (http_status IS 200 AND parse_status IS 'strict'
        AND json_array_length(parsed_json) IS 30 AND cost_cny IS NOT NULL AND error IS NULL))
) STRICT;

CREATE TABLE prediction_agent_r3_run (
    experiment_version TEXT PRIMARY KEY CHECK(experiment_version='agent_v1_r3'),
    run_id INTEGER NOT NULL UNIQUE REFERENCES run(run_id),
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    episode_count INTEGER NOT NULL CHECK(episode_count=2157),
    plan_sha256 TEXT NOT NULL CHECK(length(plan_sha256)=64)
) STRICT;

CREATE TABLE prediction_agent_r3_score (
    episode_hash TEXT NOT NULL REFERENCES prediction_agent_r3_episode(episode_hash),
    window_code TEXT NOT NULL CHECK(window_code IN ('A60','A5d')),
    k INTEGER NOT NULL CHECK(k IN (10,30)),
    scoring_mode TEXT NOT NULL CHECK(scoring_mode IN
        ('strict','fence_stripped_diagnostic','suffix_stripped_diagnostic')),
    score REAL CHECK(score BETWEEN -1.000000001 AND 1.000000001),
    lower REAL, upper REAL,
    coverage REAL CHECK(coverage BETWEEN 0 AND 1),
    invalid_rate REAL CHECK(invalid_rate BETWEEN 0 AND 1),
    n_unknown INTEGER CHECK(n_unknown BETWEEN 0 AND k),
    n_invalid INTEGER CHECK(n_invalid BETWEEN 0 AND k),
    label_fingerprint TEXT NOT NULL,
    result_json TEXT NOT NULL CHECK(json_valid(result_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    PRIMARY KEY(episode_hash,window_code,k,scoring_mode),
    CHECK(lower<=score AND score<=upper AND n_unknown+n_invalid<=k),
    CHECK((score IS NULL AND lower IS NULL AND upper IS NULL AND coverage IS NULL
        AND invalid_rate IS NULL AND n_unknown IS NULL AND n_invalid IS NULL)
        OR (score IS NOT NULL AND lower IS NOT NULL AND upper IS NOT NULL AND coverage IS NOT NULL
        AND invalid_rate IS NOT NULL AND n_unknown IS NOT NULL AND n_invalid IS NOT NULL))
) STRICT, WITHOUT ROWID;

CREATE TABLE prediction_agent_r3_step (
    step_hash TEXT PRIMARY KEY CHECK(length(step_hash)=64),
    episode_hash TEXT NOT NULL REFERENCES prediction_agent_r3_episode(episode_hash),
    step_idx INTEGER NOT NULL CHECK(step_idx BETWEEN 0 AND 3),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    body_json TEXT NOT NULL UNIQUE CHECK(json_valid(body_json) AND json_array_length(body_json,'$.messages') IS (2+2*step_idx)),
    status TEXT NOT NULL DEFAULT 'in_flight' CHECK(status IN ('in_flight','tool','success','invalid','missing','http_error')),
    http_status INTEGER, provider_request_id TEXT, finish_reason TEXT, content TEXT, reasoning_content TEXT,
    tool_calls_json TEXT NOT NULL DEFAULT '[]' CHECK(json_type(tool_calls_json)='array' AND json_array_length(tool_calls_json)<=3),
    tool_output_text TEXT NOT NULL DEFAULT '',
    tool_observation_chars INTEGER NOT NULL DEFAULT 0 CHECK(tool_observation_chars BETWEEN 0 AND 12000),
    cumulative_tool_chars_after INTEGER NOT NULL DEFAULT 0 CHECK(cumulative_tool_chars_after BETWEEN 0 AND 12000),
    record_ids_json TEXT NOT NULL DEFAULT '[]' CHECK(json_type(record_ids_json)='array'),
    company_ids_json TEXT NOT NULL DEFAULT '[]' CHECK(json_type(company_ids_json)='array'),
    valid_tool_calls INTEGER NOT NULL DEFAULT 0 CHECK(valid_tool_calls BETWEEN 0 AND json_array_length(tool_calls_json)),
    prompt_tokens INTEGER, completion_tokens INTEGER, reasoning_tokens INTEGER, cached_tokens INTEGER, cost_cny TEXT,
    raw_cache_relpath TEXT UNIQUE, raw_cache_sha256 TEXT, elapsed_ms INTEGER, started_at TEXT, finished_at TEXT, error TEXT,
    key_slot INTEGER NOT NULL CHECK(key_slot IN (0,1)),
    post_started_ns INTEGER, post_finished_ns INTEGER, post_wire_sent_ns INTEGER,
    UNIQUE(episode_hash,step_idx),
    CHECK(tool_observation_chars=length(tool_output_text) AND cumulative_tool_chars_after>=tool_observation_chars),
    CHECK((status='tool')=(json_array_length(tool_calls_json)>0)),
    CHECK(status='tool' OR tool_observation_chars=0),
    CHECK(status<>'tool' OR step_idx<3),
    CHECK(status NOT IN ('tool','success') OR (http_status IS 200 AND cost_cny IS NOT NULL AND error IS NULL)),
    CHECK(status='in_flight' OR (raw_cache_relpath IS NOT NULL AND length(raw_cache_sha256) IS 64
        AND started_at IS NOT NULL AND finished_at IS NOT NULL AND post_started_ns IS NOT NULL
        AND post_wire_sent_ns IS NOT NULL AND post_finished_ns IS NOT NULL
        AND post_started_ns<=post_wire_sent_ns AND post_wire_sent_ns<=post_finished_ns))
) STRICT;

CREATE TABLE prediction_batch_job (
    experiment_version TEXT NOT NULL REFERENCES prediction_run(experiment_version),
    shard TEXT NOT NULL,
    request_count INTEGER NOT NULL CHECK(request_count>0),
    status TEXT NOT NULL DEFAULT 'prepared' CHECK(status IN
        ('prepared','uploading','uploaded','creating','submitted','completed','failed')),
    run_id INTEGER REFERENCES run(run_id),
    input_file_id TEXT UNIQUE,
    batch_id TEXT UNIQUE,
    remote_status TEXT,
    cache_json TEXT CHECK(cache_json IS NULL OR json_valid(cache_json)),
    error TEXT,
    PRIMARY KEY(experiment_version,shard),
    CHECK(status='prepared' OR run_id IS NOT NULL),
    CHECK(status NOT IN ('uploaded','creating','submitted','completed') OR input_file_id IS NOT NULL),
    CHECK(status NOT IN ('submitted','completed') OR batch_id IS NOT NULL),
    CHECK(status<>'completed' OR cache_json IS NOT NULL)
) STRICT;

CREATE TABLE prediction_realtime_request (
    request_hash TEXT PRIMARY KEY NOT NULL CHECK(length(request_hash)=64),
    experiment_version TEXT NOT NULL REFERENCES prediction_realtime_run(experiment_version),
    question_id TEXT NOT NULL,
    condition TEXT NOT NULL CHECK(condition IN ('A','B','C','D','E','F')),
    view_name TEXT NOT NULL,
    retrieval_mode TEXT NOT NULL,
    repeat_idx INTEGER NOT NULL CHECK(repeat_idx>=0),
    seed INTEGER NOT NULL,
    text_cutoff TEXT NOT NULL,
    context_sha256 TEXT NOT NULL CHECK(length(context_sha256)=64),
    prompt_sha256 TEXT NOT NULL CHECK(length(prompt_sha256)=64),
    custom_id TEXT NOT NULL UNIQUE,
    shard TEXT NOT NULL,
    body_json TEXT NOT NULL CHECK(json_valid(body_json)),
    upper_cost_cny TEXT NOT NULL CHECK(CAST(upper_cost_cny AS REAL)>0),
    status TEXT NOT NULL DEFAULT 'prepared' CHECK(status IN ('prepared','in_flight','success','http_error','invalid','missing')),
    run_id INTEGER REFERENCES run(run_id),
    started_at TEXT,
    finished_at TEXT,
    elapsed_ms INTEGER CHECK(elapsed_ms>=0),
    provider_request_id TEXT,
    cached_tokens INTEGER CHECK(cached_tokens>=0),
    reasoning_content TEXT,
    http_status INTEGER CHECK(http_status BETWEEN 100 AND 599),
    finish_reason TEXT,
    prompt_tokens INTEGER CHECK(prompt_tokens>=0),
    completion_tokens INTEGER CHECK(completion_tokens>=0),
    reasoning_tokens INTEGER CHECK(reasoning_tokens>=0),
    cost_cny TEXT CHECK(cost_cny IS NULL OR CAST(cost_cny AS REAL)>=0),
    raw_cache_relpath TEXT,
    raw_cache_sha256 TEXT CHECK(length(raw_cache_sha256)=64),
    content TEXT,
    parsed_json TEXT CHECK(parsed_json IS NULL OR json_valid(parsed_json)),
    parse_status TEXT CHECK(parse_status IN ('strict','failed','no_content')),
    error TEXT,
    UNIQUE(experiment_version,question_id,condition,view_name,retrieval_mode,repeat_idx),
    CHECK((status='prepared')=(run_id IS NULL)),
    CHECK((status='prepared')=(started_at IS NULL)),
    CHECK((status IN ('prepared','in_flight'))=(finished_at IS NULL)),
    CHECK(status NOT IN ('prepared','in_flight') OR (
        elapsed_ms IS NULL AND provider_request_id IS NULL AND cached_tokens IS NULL
        AND reasoning_content IS NULL AND http_status IS NULL AND finish_reason IS NULL
        AND prompt_tokens IS NULL AND completion_tokens IS NULL AND reasoning_tokens IS NULL
        AND cost_cny IS NULL AND raw_cache_relpath IS NULL AND content IS NULL
        AND parsed_json IS NULL AND error IS NULL)),
    CHECK((raw_cache_relpath IS NULL)=(raw_cache_sha256 IS NULL)),
    CHECK((status IN ('prepared','in_flight'))=(parse_status IS NULL)),
    CHECK(status<>'success' OR (http_status IS 200 AND parse_status='strict'
        AND prompt_tokens IS NOT NULL AND completion_tokens IS NOT NULL
        AND reasoning_tokens IS NOT NULL AND reasoning_tokens<=completion_tokens
        AND (cached_tokens IS NULL OR cached_tokens<=prompt_tokens)
        AND cost_cny IS NOT NULL AND elapsed_ms IS NOT NULL AND content IS NOT NULL AND parsed_json IS NOT NULL AND raw_cache_relpath IS NOT NULL))
) STRICT, WITHOUT ROWID;

CREATE TABLE prediction_realtime_run (
    experiment_version TEXT PRIMARY KEY NOT NULL,
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    request_count INTEGER NOT NULL CHECK(request_count>0),
    plan_sha256 TEXT NOT NULL CHECK(length(plan_sha256)=64),
    upper_cost_cny TEXT NOT NULL CHECK(CAST(upper_cost_cny AS REAL)>0)
) STRICT, WITHOUT ROWID;

CREATE TABLE prediction_realtime_score (
    request_hash TEXT NOT NULL REFERENCES prediction_realtime_request(request_hash),
    window_code TEXT NOT NULL CHECK(window_code IN ('A60','A5d')),
    k INTEGER NOT NULL CHECK(k IN (10,30)),
    scoring_mode TEXT NOT NULL CHECK(scoring_mode IN
        ('strict','fence_stripped_diagnostic','suffix_stripped_diagnostic')),
    score REAL CHECK(score BETWEEN -1.000000001 AND 1.000000001),
    lower REAL, upper REAL,
    coverage REAL CHECK(coverage BETWEEN 0 AND 1),
    invalid_rate REAL CHECK(invalid_rate BETWEEN 0 AND 1),
    n_unknown INTEGER CHECK(n_unknown BETWEEN 0 AND k),
    n_invalid INTEGER CHECK(n_invalid BETWEEN 0 AND k),
    label_fingerprint TEXT NOT NULL,
    result_json TEXT NOT NULL CHECK(json_valid(result_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    PRIMARY KEY(request_hash,window_code,k,scoring_mode),
    CHECK(lower<=score AND score<=upper AND n_unknown+n_invalid<=k),
    CHECK((score IS NULL AND lower IS NULL AND upper IS NULL AND coverage IS NULL
        AND invalid_rate IS NULL AND n_unknown IS NULL AND n_invalid IS NULL)
        OR (score IS NOT NULL AND lower IS NOT NULL AND upper IS NOT NULL AND coverage IS NOT NULL
        AND invalid_rate IS NOT NULL AND n_unknown IS NOT NULL AND n_invalid IS NOT NULL))
) STRICT, WITHOUT ROWID;

CREATE TABLE prediction_request (
    request_hash TEXT PRIMARY KEY NOT NULL CHECK(length(request_hash)=64),
    experiment_version TEXT NOT NULL,
    question_id TEXT NOT NULL,
    condition TEXT NOT NULL CHECK(condition IN ('A','B','C','D','E','F')),
    view_name TEXT NOT NULL,
    retrieval_mode TEXT NOT NULL,
    repeat_idx INTEGER NOT NULL CHECK(repeat_idx>=0),
    seed INTEGER NOT NULL,
    text_cutoff TEXT NOT NULL,
    context_sha256 TEXT NOT NULL CHECK(length(context_sha256)=64),
    prompt_sha256 TEXT NOT NULL CHECK(length(prompt_sha256)=64),
    custom_id TEXT NOT NULL UNIQUE,
    shard TEXT NOT NULL,
    body_json TEXT NOT NULL CHECK(json_valid(body_json)),
    upper_cost_cny TEXT NOT NULL CHECK(CAST(upper_cost_cny AS REAL)>0),
    status TEXT NOT NULL DEFAULT 'prepared' CHECK(status IN ('prepared','success','http_error','invalid','missing')),
    http_status INTEGER CHECK(http_status BETWEEN 100 AND 599),
    finish_reason TEXT,
    prompt_tokens INTEGER CHECK(prompt_tokens>=0),
    completion_tokens INTEGER CHECK(completion_tokens>=0),
    reasoning_tokens INTEGER CHECK(reasoning_tokens>=0),
    cost_cny TEXT CHECK(cost_cny IS NULL OR CAST(cost_cny AS REAL)>=0),
    raw_cache_relpath TEXT,
    raw_cache_sha256 TEXT CHECK(length(raw_cache_sha256)=64),
    content TEXT,
    parsed_json TEXT CHECK(parsed_json IS NULL OR json_valid(parsed_json)),
    parse_status TEXT CHECK(parse_status IN ('strict','failed','no_content')),
    error TEXT,
    UNIQUE(experiment_version,question_id,condition,view_name,retrieval_mode,repeat_idx),
    FOREIGN KEY(experiment_version,shard) REFERENCES prediction_batch_job(experiment_version,shard),
    CHECK((raw_cache_relpath IS NULL)=(raw_cache_sha256 IS NULL)),
    CHECK((status='prepared')=(parse_status IS NULL)),
    CHECK(status<>'success' OR (http_status IS 200 AND parse_status='strict'
        AND content IS NOT NULL AND parsed_json IS NOT NULL AND raw_cache_relpath IS NOT NULL))
) STRICT;

CREATE TABLE prediction_run (
    experiment_version TEXT PRIMARY KEY NOT NULL,
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    request_count INTEGER NOT NULL CHECK(request_count>0),
    plan_sha256 TEXT NOT NULL CHECK(length(plan_sha256)=64),
    upper_cost_cny TEXT NOT NULL CHECK(CAST(upper_cost_cny AS REAL)>0)
) STRICT;

CREATE TABLE prediction_score (
    request_hash TEXT NOT NULL REFERENCES prediction_request(request_hash),
    window_code TEXT NOT NULL CHECK(window_code IN ('A60','A5d')),
    k INTEGER NOT NULL CHECK(k IN (10,30)),
    scoring_mode TEXT NOT NULL CHECK(scoring_mode IN
        ('strict','fence_stripped_diagnostic','suffix_stripped_diagnostic')),
    score REAL CHECK(score BETWEEN -1.000000001 AND 1.000000001),
    lower REAL, upper REAL,
    coverage REAL CHECK(coverage BETWEEN 0 AND 1),
    invalid_rate REAL CHECK(invalid_rate BETWEEN 0 AND 1),
    n_unknown INTEGER CHECK(n_unknown BETWEEN 0 AND k),
    n_invalid INTEGER CHECK(n_invalid BETWEEN 0 AND k),
    label_fingerprint TEXT NOT NULL,
    result_json TEXT NOT NULL CHECK(json_valid(result_json)),
    run_id INTEGER NOT NULL REFERENCES run(run_id),
    PRIMARY KEY(request_hash,window_code,k,scoring_mode),
    CHECK(lower<=score AND score<=upper AND n_unknown+n_invalid<=k),
    CHECK((score IS NULL AND lower IS NULL AND upper IS NULL AND coverage IS NULL
        AND invalid_rate IS NULL AND n_unknown IS NULL AND n_invalid IS NULL)
        OR (score IS NOT NULL AND lower IS NOT NULL AND upper IS NOT NULL AND coverage IS NOT NULL
        AND invalid_rate IS NOT NULL AND n_unknown IS NOT NULL AND n_invalid IS NOT NULL))
) STRICT;

CREATE TABLE "run" (
    run_id INTEGER PRIMARY KEY,
    task_id TEXT NOT NULL CHECK(task_id GLOB 'S[0-9][0-9]' AND length(task_id)=3),
    command TEXT NOT NULL,
    parameters_json TEXT NOT NULL CHECK(json_valid(parameters_json)),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    commit_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('running','completed','failed','interrupted')),
    counts_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(counts_json)),
    error TEXT,
    workspace_dirty INTEGER CHECK(workspace_dirty IN (0,1))
);

CREATE TABLE section_build (
    announcement_id TEXT PRIMARY KEY REFERENCES document_pit_version(announcement_id),
    config_sha256 TEXT NOT NULL CHECK(length(config_sha256)=64),
    text_sha256 TEXT NOT NULL CHECK(length(text_sha256)=64),
    section_count INTEGER NOT NULL CHECK(section_count>=0),
    unit_count INTEGER NOT NULL CHECK(unit_count>=0),
    diagnostics_json TEXT NOT NULL CHECK(json_valid(diagnostics_json))
) WITHOUT ROWID;

CREATE TABLE security (
    code TEXT PRIMARY KEY CHECK(length(code)=6 AND code NOT GLOB '*[^0-9]*'),
    org_id TEXT REFERENCES company(org_id),
    exchange TEXT CHECK(exchange IN ('SSE','SZSE','BSE') OR exchange IS NULL),
    board TEXT CHECK(board IN ('main','star','chinext','bse') OR board IS NULL),
    security_type TEXT NOT NULL CHECK(security_type IN ('A_share','B_share','depositary_receipt','unknown')),
    in_scope INTEGER NOT NULL CHECK(in_scope IN (0,1)),
    list_date TEXT,
    index_first_date TEXT,
    index_last_date TEXT,
    snapshot_first_date TEXT,
    snapshot_last_date TEXT,
    CHECK(in_scope=0 OR (exchange IN ('SSE','SZSE') AND security_type IN ('A_share','depositary_receipt')))
) WITHOUT ROWID;

CREATE TABLE security_list_date (
    code TEXT NOT NULL REFERENCES security(code),
    list_date TEXT NOT NULL,
    first_date TEXT NOT NULL,
    last_date TEXT NOT NULL,
    row_count INTEGER NOT NULL CHECK(row_count>0),
    asset_id INTEGER NOT NULL REFERENCES asset(asset_id),
    PRIMARY KEY(code,list_date)
) WITHOUT ROWID;

CREATE TABLE security_market_map (
    version TEXT NOT NULL,
    security_id TEXT NOT NULL REFERENCES security(code),
    sid TEXT NOT NULL,
    sid_int INTEGER NOT NULL CHECK(sid_int>=0),
    old_code TEXT REFERENCES security(code),
    change_date INTEGER,
    company_key TEXT NOT NULL,
    listing INTEGER NOT NULL CHECK(listing>=19000101),
    delisting INTEGER NOT NULL CHECK(delisting>listing),
    evidence_json TEXT NOT NULL CHECK(json_valid(evidence_json)),
    registered_run_id INTEGER NOT NULL REFERENCES run(run_id),
    PRIMARY KEY(version,security_id),
    UNIQUE(version,sid), UNIQUE(version,sid_int),
    CHECK(length(security_id)=6 AND security_id NOT GLOB '*[^0-9]*'),
    CHECK((old_code IS NULL)=(change_date IS NULL)),
    CHECK(old_code IS NULL OR old_code<>security_id)
) WITHOUT ROWID;

CREATE TABLE security_name_comparison (
    code TEXT NOT NULL,
    index_name TEXT NOT NULL,
    snapshot_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('matched','mismatch','missing_code','missing_disclosure_date','missing_index_name','no_interval')),
    row_count INTEGER NOT NULL CHECK(row_count>0),
    PRIMARY KEY(code,index_name,snapshot_name,status)
) WITHOUT ROWID;

CREATE TABLE security_name_interval (
    code TEXT NOT NULL REFERENCES security(code),
    name TEXT NOT NULL CHECK(length(name)>0),
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    snapshot_rows INTEGER NOT NULL CHECK(snapshot_rows>0),
    asset_id INTEGER NOT NULL REFERENCES asset(asset_id),
    PRIMARY KEY(code,start_date),
    CHECK(start_date<end_date)
) WITHOUT ROWID;

CREATE TABLE security_snapshot_exchange (
    code TEXT NOT NULL REFERENCES security(code),
    exchange TEXT NOT NULL CHECK(exchange IN ('SSE','SZSE','BSE')),
    first_date TEXT NOT NULL,
    last_date TEXT NOT NULL,
    row_count INTEGER NOT NULL CHECK(row_count>0),
    asset_id INTEGER NOT NULL REFERENCES asset(asset_id),
    PRIMARY KEY(code,exchange)
) WITHOUT ROWID;

CREATE TABLE source_file (
    source TEXT NOT NULL CHECK(source IN ('cninfo_index','tushare_anns_d')),
    filename TEXT NOT NULL CHECK(filename NOT LIKE '%/%' AND filename NOT LIKE '%\%'),
    sha256 TEXT NOT NULL CHECK(length(sha256)=64),
    byte_count INTEGER NOT NULL CHECK(byte_count >= 0),
    line_count INTEGER NOT NULL CHECK(line_count >= 0),
    good_count INTEGER NOT NULL CHECK(good_count >= 0),
    bad_count INTEGER NOT NULL CHECK(bad_count >= 0),
    PRIMARY KEY(source, filename),
    CHECK(line_count = good_count + bad_count)
) WITHOUT ROWID;

CREATE TABLE text_unit (
    unit_id TEXT PRIMARY KEY,
    announcement_id TEXT NOT NULL REFERENCES document_pit_version(announcement_id),
    section_id TEXT NOT NULL,
    unit_order INTEGER NOT NULL CHECK(unit_order>0),
    section_path TEXT NOT NULL,
    topics_json TEXT NOT NULL CHECK(json_valid(topics_json) AND json_array_length(topics_json)>0),
    page_start INTEGER NOT NULL CHECK(page_start>0),
    page_end INTEGER NOT NULL CHECK(page_end>=page_start),
    char_start INTEGER NOT NULL CHECK(char_start>=0),
    char_end INTEGER NOT NULL CHECK(char_end>char_start),
    text TEXT NOT NULL,
    text_sha256 TEXT NOT NULL CHECK(length(text_sha256)=64),
    UNIQUE(announcement_id,unit_order),
    FOREIGN KEY(section_id,announcement_id) REFERENCES document_section(section_id,announcement_id)
) WITHOUT ROWID;


-- ==== Indexes (27)
CREATE INDEX annual_title_announcement ON annual_report_title(announcement_id);

CREATE INDEX document_digest ON document_file(sha256,byte_count) WHERE success=1;

CREATE INDEX embedding_batch_job_phase ON embedding_batch_job(version,phase,shard_no);

CREATE INDEX embedding_segment_cache ON embedding_segment(version,cache_relpath);

CREATE INDEX embedding_segment_status ON embedding_segment(version,status);

CREATE INDEX expected_company_year ON expected_document(company_key,report_year);

CREATE INDEX extraction_unit_status_call ON extraction_unit_status(llm_call_id);

CREATE INDEX extraction_unit_status_request ON extraction_unit_status(extraction_run_id,request_key);

CREATE INDEX fetch_request_hash ON fetch_attempt(request_hash);

CREATE INDEX index_row_announcement ON filing_index_row(announcement_id);

CREATE INDEX industry_code_date ON company_industry_interval(code,valid_from,valid_to_exclusive);

CREATE INDEX kg_alias_node ON kg_node_alias(node_id,effective_from,effective_to);

CREATE INDEX kg_alias_pit ON kg_node_alias(normalized_alias,effective_from,effective_to);

CREATE UNIQUE INDEX kg_alias_unique ON kg_node_alias(build_id,node_id,alias_text,alias_source,effective_from,coalesce(effective_to,''));

CREATE INDEX kg_alignment_decision ON kg_alignment_audit(build_id,decision);

CREATE INDEX kg_edge_announcement ON kg_edge(announcement_id,fact_status);

CREATE INDEX kg_edge_issuer ON kg_edge(issuer_company_key,announcement_id);

CREATE INDEX kg_edge_object ON kg_edge(object_node_id,announcement_id);

CREATE INDEX kg_edge_subject ON kg_edge(subject_node_id,announcement_id);

CREATE INDEX kg_fact_text_announcement ON kg_fact_text(announcement_id);

CREATE INDEX official_announcement ON official_annual_listing(announcement_id);

CREATE INDEX official_company_query_code ON official_company_query(code,date_from,date_to);

CREATE UNIQUE INDEX one_initial_annual_version ON document_pit_version(company_key,report_year) WHERE is_initial_primary=1;

CREATE UNIQUE INDEX one_latest_annual_version ON document_pit_version(company_key,report_year) WHERE is_latest_primary=1;

CREATE UNIQUE INDEX one_successful_document ON document_file(announcement_id) WHERE success=1;

CREATE INDEX schedule_company_year ON disclosure_schedule(company_key,report_year);

CREATE INDEX text_unit_source_range ON text_unit(announcement_id,char_start,char_end);


-- ==== Views (7)
CREATE VIEW annual_title_conflict AS
SELECT announcement_id,count(*) AS source_rows,
       count(DISTINCT category) AS category_variants,
       count(DISTINCT coalesce(report_year,-1)) AS year_variants
FROM annual_report_title GROUP BY announcement_id
HAVING category_variants>1 OR year_variants>1;

CREATE VIEW annual_title_counts AS
SELECT source,category,report_year,count(*) AS row_count
FROM annual_report_title GROUP BY source,category,report_year;

CREATE VIEW company_security_period AS
SELECT org_id,code,index_first_date,index_last_date,
       row_number() OVER(PARTITION BY org_id ORDER BY index_first_date,code) AS observed_order
FROM security
WHERE org_id IN (SELECT org_id FROM security WHERE org_id IS NOT NULL GROUP BY org_id HAVING count(*)>1);

CREATE VIEW duplicate_full_report AS
SELECT company_key,report_year,count(*) AS announcement_count,
       json_group_array(announcement_id) AS announcement_ids_json
FROM expected_document WHERE category='full'
GROUP BY company_key,report_year HAVING count(*)>1;

CREATE VIEW file_reconciliation AS
SELECT f.source, f.filename, f.sha256, f.byte_count, f.line_count,
       f.good_count AS expected_good, f.bad_count AS expected_bad,
       coalesce(g.n,0) AS ingested_rows, coalesce(b.n,0) AS bad_rows,
       (f.line_count = coalesce(g.n,0) + coalesce(b.n,0)
        AND f.good_count = coalesce(g.n,0) AND f.bad_count = coalesce(b.n,0)) AS reconciled
FROM source_file f
LEFT JOIN (SELECT source, filename, count(*) n FROM filing_index_row GROUP BY source, filename) g
    ON f.source=g.source AND f.filename=g.filename
LEFT JOIN (SELECT source, filename, count(*) n FROM bad_index_row GROUP BY source, filename) b
    ON f.source=b.source AND f.filename=b.filename;

CREATE VIEW gold_completed_annotation AS
    SELECT a.* FROM gold_current_annotation a WHERE a.review_status IN ('reviewed','reviewed_empty')
        AND a.fact_count=(SELECT count(*) FROM gold_fact f WHERE f.annotation_id=a.annotation_id)
        AND NOT EXISTS(SELECT 1 FROM gold_fact f WHERE f.annotation_id=a.annotation_id AND f.validation_status<>'valid');

CREATE VIEW gold_current_annotation AS
    SELECT a.* FROM gold_unit_annotation a
    WHERE NOT EXISTS(SELECT 1 FROM gold_unit_annotation later WHERE later.sample_id=a.sample_id
        AND later.unit_id=a.unit_id AND later.revision>a.revision);


-- ==== Triggers (114)
CREATE TRIGGER answer_audit_no_delete BEFORE DELETE ON answer_independent_audit BEGIN SELECT RAISE(ABORT,'immutable answer audit'); END;

CREATE TRIGGER answer_audit_no_update BEFORE UPDATE ON answer_independent_audit BEGIN SELECT RAISE(ABORT,'immutable answer audit'); END;

CREATE TRIGGER answer_build_no_delete BEFORE DELETE ON answer_build BEGIN SELECT RAISE(ABORT,'immutable answer build'); END;

CREATE TRIGGER answer_build_no_update BEFORE UPDATE ON answer_build BEGIN SELECT RAISE(ABORT,'immutable answer build'); END;

CREATE TRIGGER answer_manifest_no_delete BEFORE DELETE ON answer_question_manifest BEGIN SELECT RAISE(ABORT,'immutable answer manifest'); END;

CREATE TRIGGER answer_manifest_no_update BEFORE UPDATE ON answer_question_manifest BEGIN SELECT RAISE(ABORT,'immutable answer manifest'); END;

CREATE TRIGGER company_industry_interval_no_delete BEFORE DELETE ON company_industry_interval
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER company_industry_interval_no_update BEFORE UPDATE ON company_industry_interval
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER diagnostic_source_identity BEFORE INSERT ON parsed_document_diagnostic
BEGIN
    SELECT CASE WHEN NOT EXISTS(
        SELECT 1 FROM parsed_document p JOIN document_file d ON d.attempt_id=p.document_attempt_id
        WHERE p.announcement_id=NEW.announcement_id AND p.document_attempt_id=NEW.document_attempt_id
          AND d.announcement_id=NEW.announcement_id AND d.success=1
          AND p.pdf_sha256=NEW.pdf_sha256 AND d.sha256=NEW.pdf_sha256 AND d.byte_count=NEW.pdf_bytes
          AND p.parser_name=NEW.parser_name AND p.parser_version=NEW.parser_version
          AND p.config_sha256=NEW.config_sha256)
        THEN RAISE(ABORT,'Diagnostic must bind the existing parsed document and successful original') END;
END;

CREATE TRIGGER embedding_batch_item_binding BEFORE INSERT ON embedding_batch_item
WHEN NOT EXISTS(SELECT 1 FROM embedding_batch_job j JOIN embedding_segment s ON s.version=j.version
 WHERE j.batch_job_id=NEW.batch_job_id AND j.version=NEW.version AND s.segment_sha256=NEW.segment_sha256
 AND s.request_sha256=NEW.request_sha256)
BEGIN SELECT RAISE(ABORT,'Embedding item must retain its prepared version and request'); END;

CREATE TRIGGER embedding_batch_item_fixed BEFORE UPDATE ON embedding_batch_item
WHEN NEW.batch_job_id IS NOT OLD.batch_job_id OR NEW.version IS NOT OLD.version
 OR NEW.segment_sha256 IS NOT OLD.segment_sha256 OR NEW.custom_id IS NOT OLD.custom_id
 OR NEW.request_sha256 IS NOT OLD.request_sha256 OR NEW.input_line_no IS NOT OLD.input_line_no
 OR NEW.input_byte_offset IS NOT OLD.input_byte_offset OR NEW.input_byte_length IS NOT OLD.input_byte_length
 OR OLD.output_file_kind IS NOT NULL
BEGIN SELECT RAISE(ABORT,'Embedding item bindings and terminal location are immutable'); END;

CREATE TRIGGER embedding_batch_item_no_delete BEFORE DELETE ON embedding_batch_item
BEGIN SELECT RAISE(ABORT,'Embedding request history is append-only'); END;

CREATE TRIGGER embedding_batch_job_fixed BEFORE UPDATE ON embedding_batch_job
WHEN NEW.batch_job_id IS NOT OLD.batch_job_id OR NEW.version IS NOT OLD.version
 OR NEW.run_id IS NOT OLD.run_id OR NEW.phase IS NOT OLD.phase OR NEW.shard_no IS NOT OLD.shard_no
 OR NEW.request_count IS NOT OLD.request_count OR NEW.input_cache_path IS NOT OLD.input_cache_path
 OR NEW.input_sha256 IS NOT OLD.input_sha256 OR NEW.input_byte_count IS NOT OLD.input_byte_count
 OR NEW.input_tokens_upper IS NOT OLD.input_tokens_upper OR NEW.reserve_cost_cny IS NOT OLD.reserve_cost_cny
 OR NEW.created_at IS NOT OLD.created_at OR OLD.finished_at IS NOT NULL
 OR (OLD.remote_input_file_id IS NOT NULL AND NEW.remote_input_file_id IS NOT OLD.remote_input_file_id)
 OR (OLD.remote_batch_id IS NOT NULL AND NEW.remote_batch_id IS NOT OLD.remote_batch_id)
 OR (OLD.remote_output_file_id IS NOT NULL AND NEW.remote_output_file_id IS NOT OLD.remote_output_file_id)
 OR (OLD.remote_error_file_id IS NOT NULL AND NEW.remote_error_file_id IS NOT OLD.remote_error_file_id)
 OR (OLD.output_cache_path IS NOT NULL AND (NEW.output_cache_path IS NOT OLD.output_cache_path
   OR NEW.output_raw_sha256 IS NOT OLD.output_raw_sha256 OR NEW.output_gz_sha256 IS NOT OLD.output_gz_sha256
   OR NEW.output_raw_bytes IS NOT OLD.output_raw_bytes OR NEW.output_gz_bytes IS NOT OLD.output_gz_bytes))
 OR (OLD.error_cache_path IS NOT NULL AND (NEW.error_cache_path IS NOT OLD.error_cache_path
   OR NEW.error_raw_sha256 IS NOT OLD.error_raw_sha256 OR NEW.error_gz_sha256 IS NOT OLD.error_gz_sha256
   OR NEW.error_raw_bytes IS NOT OLD.error_raw_bytes OR NEW.error_gz_bytes IS NOT OLD.error_gz_bytes))
BEGIN SELECT RAISE(ABORT,'Embedding Batch bindings and terminal outcome are immutable'); END;

CREATE TRIGGER embedding_batch_job_no_delete BEFORE DELETE ON embedding_batch_job
BEGIN SELECT RAISE(ABORT,'Embedding Batch history is append-only'); END;

CREATE TRIGGER embedding_run_amendment_no_delete BEFORE DELETE ON embedding_run_amendment
BEGIN SELECT RAISE(ABORT,'Embedding amendment history is append-only'); END;

CREATE TRIGGER embedding_run_amendment_no_replace BEFORE INSERT ON embedding_run_amendment
WHEN EXISTS(SELECT 1 FROM embedding_run_amendment WHERE version=NEW.version)
BEGIN SELECT RAISE(ABORT,'Embedding amendment history cannot be replaced'); END;

CREATE TRIGGER embedding_run_amendment_no_update BEFORE UPDATE ON embedding_run_amendment
BEGIN SELECT RAISE(ABORT,'Embedding amendment history is immutable'); END;

CREATE TRIGGER embedding_run_amendment_parent BEFORE INSERT ON embedding_run_amendment
WHEN NOT EXISTS(SELECT 1 FROM embedding_run e WHERE e.version=NEW.version
                AND e.config_sha256=NEW.parent_config_sha256)
BEGIN SELECT RAISE(ABORT,'Embedding amendment must bind the original configuration'); END;

CREATE TRIGGER embedding_run_fixed BEFORE UPDATE ON embedding_run
WHEN NEW.version IS NOT OLD.version OR NEW.prepare_run_id IS NOT OLD.prepare_run_id
 OR NEW.config_sha256 IS NOT OLD.config_sha256 OR NEW.model IS NOT OLD.model
 OR NEW.dimensions IS NOT OLD.dimensions OR NEW.expected_segments IS NOT OLD.expected_segments
 OR NEW.expected_originals IS NOT OLD.expected_originals OR NEW.expected_utf8_bytes IS NOT OLD.expected_utf8_bytes
 OR NEW.price_cny_per_million IS NOT OLD.price_cny_per_million OR NEW.created_at IS NOT OLD.created_at
 OR OLD.status='completed' OR (OLD.scout_passed=1 AND (NEW.scout_passed<>1
   OR NEW.scout_tokens IS NOT OLD.scout_tokens OR NEW.scout_utf8_bytes IS NOT OLD.scout_utf8_bytes
   OR NEW.scout_cost_cny IS NOT OLD.scout_cost_cny OR NEW.projected_cost_cny IS NOT OLD.projected_cost_cny))
BEGIN SELECT RAISE(ABORT,'Embedding run bindings are immutable'); END;

CREATE TRIGGER embedding_run_no_delete BEFORE DELETE ON embedding_run
BEGIN SELECT RAISE(ABORT,'Embedding run history is append-only'); END;

CREATE TRIGGER embedding_segment_fixed BEFORE UPDATE ON embedding_segment
WHEN NEW.version IS NOT OLD.version OR NEW.segment_sha256 IS NOT OLD.segment_sha256
 OR NEW.text IS NOT OLD.text OR NEW.utf8_bytes IS NOT OLD.utf8_bytes OR NEW.characters IS NOT OLD.characters
 OR NEW.categories_json IS NOT OLD.categories_json OR NEW.request_sha256 IS NOT OLD.request_sha256
 OR NEW.model IS NOT OLD.model OR NEW.dimensions IS NOT OLD.dimensions
 OR OLD.status NOT IN ('planned','pending')
 OR (OLD.status='pending' AND NEW.status='planned')
BEGIN SELECT RAISE(ABORT,'Embedding input and terminal outcome are immutable'); END;

CREATE TRIGGER embedding_segment_no_delete BEFORE DELETE ON embedding_segment
BEGIN SELECT RAISE(ABORT,'Embedding segment history is append-only'); END;

CREATE TRIGGER embedding_segment_revalidation_binding BEFORE INSERT ON embedding_segment_revalidation
WHEN NOT EXISTS(
    SELECT 1 FROM embedding_segment s JOIN embedding_run_amendment a ON a.version=s.version
    WHERE s.version=NEW.version AND s.segment_sha256=NEW.segment_sha256
      AND s.status='schema_error'
      AND s.error='Embedding usage exceeds its conservative UTF-8 byte bound'
      AND s.http_status=200 AND NEW.http_status IS s.http_status
      AND NEW.prompt_tokens IS s.prompt_tokens AND NEW.total_tokens IS s.total_tokens
      AND NEW.cost_cny IS s.cost_cny AND NEW.cache_relpath IS s.cache_relpath
      AND NEW.raw_sha256 IS s.raw_sha256 AND NEW.gz_sha256 IS s.gz_sha256
      AND NEW.raw_byte_count IS s.raw_byte_count AND NEW.gz_byte_count IS s.gz_byte_count
      AND NEW.output_byte_offset IS s.output_byte_offset AND NEW.output_byte_length IS s.output_byte_length
      AND NEW.output_line_sha256 IS s.output_line_sha256
      AND s.prompt_tokens>s.utf8_bytes AND NEW.prompt_tokens<=min(8192,s.utf8_bytes+a.usage_token_overhead)
      AND NEW.revalidated_status='success' AND NEW.vector_norm>0
)
BEGIN SELECT RAISE(ABORT,'Only the exact retained UTF-8-bound error can be revalidated'); END;

CREATE TRIGGER embedding_segment_revalidation_no_delete BEFORE DELETE ON embedding_segment_revalidation
BEGIN SELECT RAISE(ABORT,'Embedding revalidation history is append-only'); END;

CREATE TRIGGER embedding_segment_revalidation_no_replace BEFORE INSERT ON embedding_segment_revalidation
WHEN EXISTS(SELECT 1 FROM embedding_segment_revalidation WHERE version=NEW.version AND segment_sha256=NEW.segment_sha256)
BEGIN SELECT RAISE(ABORT,'Embedding revalidation history cannot be replaced'); END;

CREATE TRIGGER embedding_segment_revalidation_no_update BEFORE UPDATE ON embedding_segment_revalidation
BEGIN SELECT RAISE(ABORT,'Embedding revalidation history is immutable'); END;

CREATE TRIGGER extract_split_company_no_delete BEFORE DELETE ON extract_split_company
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER extract_split_company_no_update BEFORE UPDATE ON extract_split_company
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER extracted_fact_no_delete BEFORE DELETE ON extracted_fact
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER extracted_fact_no_update BEFORE UPDATE ON extracted_fact
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER extracted_fact_source_binding BEFORE INSERT ON extracted_fact
WHEN NEW.validation_status='valid'
BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM text_unit u JOIN document_pit_version v USING(announcement_id)
        WHERE u.unit_id=(SELECT NEW.unit_id)
        AND json_extract(NEW.fact_json,'$.unit_id')=u.unit_id
        AND json_extract(NEW.fact_json,'$.announcement_id')=u.announcement_id
        AND json_extract(NEW.fact_json,'$.unit_text_sha256')=u.text_sha256
        AND json_extract(NEW.fact_json,'$.issuer_company_key')=v.company_key
        AND json_extract(NEW.fact_json,'$.report_year')=v.report_year
        AND json_extract(NEW.fact_json,'$.disclosed_at')=v.effective_from
        AND json_extract(NEW.fact_json,'$.doc_char_start')=u.char_start+json_extract(NEW.fact_json,'$.unit_char_start')
        AND json_extract(NEW.fact_json,'$.doc_char_end')=u.char_start+json_extract(NEW.fact_json,'$.unit_char_end')
        AND json_extract(NEW.fact_json,'$.doc_char_end')<=u.char_end)
        THEN RAISE(ABORT,'Validated fact must retain its exact unit and PIT occurrence') END;
END;

CREATE TRIGGER extraction_eval_run_no_delete BEFORE DELETE ON extraction_eval_run
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER extraction_eval_run_no_update BEFORE UPDATE ON extraction_eval_run
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER extraction_unit_status_binding BEFORE INSERT ON extraction_unit_status
BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM text_unit u WHERE u.unit_id=NEW.unit_id
        AND u.announcement_id=NEW.announcement_id)
        THEN RAISE(ABORT,'Full extraction unit must retain its own PIT occurrence') END;
END;

CREATE TRIGGER extraction_unit_status_no_delete BEFORE DELETE ON extraction_unit_status
BEGIN SELECT RAISE(ABORT,'Full extraction coverage is append-only'); END;

CREATE TRIGGER factor_boundary_no_delete BEFORE DELETE ON factor_transition_invalidation BEGIN SELECT RAISE(ABORT,'immutable factor boundary'); END;

CREATE TRIGGER factor_boundary_no_update BEFORE UPDATE ON factor_transition_invalidation BEGIN SELECT RAISE(ABORT,'immutable factor boundary'); END;

CREATE TRIGGER gold_annotation_snapshot_no_delete BEFORE DELETE ON gold_annotation_snapshot
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_annotation_snapshot_no_update BEFORE UPDATE ON gold_annotation_snapshot
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_fact_no_delete BEFORE DELETE ON gold_fact
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_fact_no_update BEFORE UPDATE ON gold_fact
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_fact_parent_state BEFORE INSERT ON gold_fact
BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM gold_unit_annotation a WHERE a.annotation_id=NEW.annotation_id
        AND a.review_status<>'reviewed_empty' AND NEW.fact_order<=a.fact_count
        AND (a.review_status='draft' OR NEW.validation_status='valid'))
        THEN RAISE(ABORT,'Gold fact differs from annotation status or declared fact count') END;
END;

CREATE TRIGGER gold_fact_source_binding BEFORE INSERT ON gold_fact
WHEN NEW.validation_status='valid'
BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM text_unit u JOIN document_pit_version v USING(announcement_id)
        WHERE u.unit_id=(SELECT a.unit_id FROM gold_unit_annotation a WHERE a.annotation_id=NEW.annotation_id)
        AND json_extract(NEW.fact_json,'$.unit_id')=u.unit_id
        AND json_extract(NEW.fact_json,'$.announcement_id')=u.announcement_id
        AND json_extract(NEW.fact_json,'$.unit_text_sha256')=u.text_sha256
        AND json_extract(NEW.fact_json,'$.issuer_company_key')=v.company_key
        AND json_extract(NEW.fact_json,'$.report_year')=v.report_year
        AND json_extract(NEW.fact_json,'$.disclosed_at')=v.effective_from
        AND json_extract(NEW.fact_json,'$.doc_char_start')=u.char_start+json_extract(NEW.fact_json,'$.unit_char_start')
        AND json_extract(NEW.fact_json,'$.doc_char_end')=u.char_start+json_extract(NEW.fact_json,'$.unit_char_end')
        AND json_extract(NEW.fact_json,'$.doc_char_end')<=u.char_end)
        THEN RAISE(ABORT,'Validated fact must retain its exact unit and PIT occurrence') END;
END;

CREATE TRIGGER gold_precision_audit_no_delete BEFORE DELETE ON gold_precision_audit
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_precision_audit_no_update BEFORE UPDATE ON gold_precision_audit
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_revision_chain BEFORE INSERT ON gold_unit_annotation
BEGIN
    SELECT CASE WHEN NEW.revision<>coalesce((SELECT max(revision)+1 FROM gold_unit_annotation
        WHERE sample_id=NEW.sample_id AND unit_id=NEW.unit_id),1)
        THEN RAISE(ABORT,'Annotation revision must extend the current unit revision') END;
    SELECT CASE WHEN NEW.revision=1 AND NEW.previous_annotation_id IS NOT NULL
        OR NEW.revision>1 AND NOT EXISTS(SELECT 1 FROM gold_unit_annotation p WHERE
            p.annotation_id=NEW.previous_annotation_id AND p.sample_id=NEW.sample_id
            AND p.unit_id=NEW.unit_id AND p.revision=NEW.revision-1)
        THEN RAISE(ABORT,'Annotation previous revision differs') END;
END;

CREATE TRIGGER gold_sample_report_no_delete BEFORE DELETE ON gold_sample_report
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_sample_report_no_update BEFORE UPDATE ON gold_sample_report
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_sample_unit_no_delete BEFORE DELETE ON gold_sample_unit
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_sample_unit_no_update BEFORE UPDATE ON gold_sample_unit
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_unit_annotation_no_delete BEFORE DELETE ON gold_unit_annotation
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_unit_annotation_no_update BEFORE UPDATE ON gold_unit_annotation
BEGIN SELECT RAISE(ABORT,'S05 record is append-only; create a new revision'); END;

CREATE TRIGGER gold_unit_requires_eval_report BEFORE INSERT ON gold_sample_unit
BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM gold_sample_report WHERE sample_id=NEW.sample_id
        AND announcement_id=NEW.announcement_id AND pool='k0_eval')
        THEN RAISE(ABORT,'Gold units must belong to k0_eval reports') END;
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM text_unit u WHERE u.unit_id=NEW.unit_id
        AND u.announcement_id=NEW.announcement_id AND u.text_sha256=NEW.text_sha256
        AND EXISTS(SELECT 1 FROM json_each(u.topics_json) t WHERE t.value=NEW.assigned_topic))
        THEN RAISE(ABORT,'Gold unit source, hash or assigned topic differs') END;
END;

CREATE TRIGGER industry_requires_secondary_assets BEFORE INSERT ON company_industry_interval
BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM asset WHERE asset_id=NEW.source_asset_id AND source_level=2)
        OR NOT EXISTS(SELECT 1 FROM asset WHERE asset_id=NEW.archive_asset_id AND source_level=2)
        THEN RAISE(ABORT,'Industry references must be secondary assets') END;
END;

CREATE TRIGGER kg_alias_listed_source BEFORE INSERT ON kg_node_alias
WHEN (SELECT is_listed FROM kg_node WHERE node_id=NEW.node_id)=1
BEGIN
    SELECT CASE WHEN NEW.alias_source NOT IN ('security_name_interval','report_legal_name')
       THEN RAISE(ABORT,'Listed aliases require verified identity intervals') END;
END;

CREATE TRIGGER kg_alias_no_delete BEFORE DELETE ON kg_node_alias BEGIN SELECT RAISE(ABORT,'KG is append-only'); END;

CREATE TRIGGER kg_alias_no_update BEFORE UPDATE ON kg_node_alias BEGIN SELECT RAISE(ABORT,'KG is append-only'); END;

CREATE TRIGGER kg_alignment_no_delete BEFORE DELETE ON kg_alignment_audit BEGIN SELECT RAISE(ABORT,'KG is append-only'); END;

CREATE TRIGGER kg_alignment_no_update BEFORE UPDATE ON kg_alignment_audit BEGIN SELECT RAISE(ABORT,'KG is append-only'); END;

CREATE TRIGGER kg_alignment_pit_binding BEFORE INSERT ON kg_alignment_audit BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM kg_edge e WHERE e.edge_id=NEW.edge_id AND e.fact_id=NEW.fact_id
       AND e.disclosed_at=NEW.disclosed_at AND (CASE NEW.mention_role WHEN 'subject' THEN e.subject_node_id ELSE e.object_node_id END)=NEW.node_id)
       THEN RAISE(ABORT,'KG alignment must bind its source mention') END;
    SELECT CASE WHEN NEW.matched_alias_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM kg_node_alias a
       JOIN kg_node n USING(node_id) WHERE a.alias_id=NEW.matched_alias_id AND a.node_id=NEW.node_id AND n.is_listed=1
       AND a.normalized_alias=NEW.normalized_surface AND a.effective_from<=NEW.disclosed_at
       AND (a.effective_to IS NULL OR NEW.disclosed_at<a.effective_to))
       THEN RAISE(ABORT,'KG alias matching cannot look ahead or outlive its interval') END;
END;

CREATE TRIGGER kg_build_completed_no_update BEFORE UPDATE ON kg_build WHEN OLD.status='completed'
BEGIN SELECT RAISE(ABORT,'Completed KG build is immutable'); END;

CREATE TRIGGER kg_build_no_delete BEFORE DELETE ON kg_build BEGIN SELECT RAISE(ABORT,'KG is append-only'); END;

CREATE TRIGGER kg_edge_no_delete BEFORE DELETE ON kg_edge BEGIN SELECT RAISE(ABORT,'KG is append-only'); END;

CREATE TRIGGER kg_edge_no_update BEFORE UPDATE ON kg_edge BEGIN SELECT RAISE(ABORT,'KG is append-only'); END;

CREATE TRIGGER kg_edge_source_binding BEFORE INSERT ON kg_edge BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM extracted_fact f JOIN kg_build b ON b.build_id=NEW.build_id
       JOIN text_unit u ON u.unit_id=f.unit_id
       WHERE f.fact_id=NEW.fact_id AND f.validation_status='valid' AND f.extraction_run_id=b.extraction_run_id
       AND f.unit_id=NEW.unit_id AND u.announcement_id=NEW.announcement_id
       AND json_extract(f.fact_json,'$.issuer_company_key')=NEW.issuer_company_key
       AND json_extract(f.fact_json,'$.disclosed_at')=NEW.disclosed_at
       AND json_extract(f.fact_json,'$.report_year')=NEW.report_year
       AND json_extract(f.fact_json,'$.relation_type')=NEW.relation_type
       AND json_extract(f.fact_json,'$.subject_role')=NEW.subject_role
       AND json_extract(f.fact_json,'$.fact_status')=NEW.fact_status
       AND json_extract(f.fact_json,'$.fact_valid_from') IS NEW.fact_valid_from
       AND json_extract(f.fact_json,'$.fact_valid_to') IS NEW.fact_valid_to
       AND json_extract(f.fact_json,'$.exposure_metric') IS NEW.exposure_metric
       AND json_extract(f.fact_json,'$.exposure_unit') IS NEW.exposure_unit
       AND json_extract(f.fact_json,'$.exposure_quote') IS NEW.exposure_quote
       AND (json_extract(f.fact_json,'$.exposure_value') IS NULL AND NEW.exposure_value IS NULL
            OR json_extract(f.fact_json,'$.exposure_value')=CAST(NEW.exposure_value AS NUMERIC))
       AND json_extract(f.fact_json,'$.evidence_quote')=NEW.evidence_quote
       AND json_extract(f.fact_json,'$.doc_char_start')=NEW.doc_char_start
       AND json_extract(f.fact_json,'$.doc_char_end')=NEW.doc_char_end)
       THEN RAISE(ABORT,'KG edge must preserve valid source fact and exact evidence') END;
    -- SQLite length/substr stop at U+0000. The accepted source binding above
    -- retains quote and offsets exactly; build/audit verify Python codepoints.
    SELECT CASE WHEN NEW.subject_role='issuer' AND NEW.subject_node_id<>'company:'||NEW.issuer_company_key
       THEN RAISE(ABORT,'KG issuer must bind its stable company identity') END;
    SELECT CASE WHEN (SELECT entity_type FROM kg_node WHERE node_id=NEW.subject_node_id)<>'company'
       OR (SELECT entity_type FROM kg_node WHERE node_id=NEW.object_node_id)<>
          (CASE NEW.relation_type WHEN 'produces' THEN 'product_or_service' WHEN 'uses_material' THEN 'raw_material'
           WHEN 'operates_in_industry' THEN 'industry' WHEN 'operates_in_region' THEN 'region' ELSE 'company' END)
       OR (NEW.qualifier_product_node_id IS NOT NULL AND (SELECT entity_type FROM kg_node WHERE node_id=NEW.qualifier_product_node_id)<>'product_or_service')
       OR (NEW.qualifier_region_node_id IS NOT NULL AND (SELECT entity_type FROM kg_node WHERE node_id=NEW.qualifier_region_node_id)<>'region')
       THEN RAISE(ABORT,'KG entity types must match their relation and qualifiers') END;
END;

CREATE TRIGGER kg_fact_text_no_delete BEFORE DELETE ON kg_fact_text BEGIN SELECT RAISE(ABORT,'KG is append-only'); END;

CREATE TRIGGER kg_fact_text_no_update BEFORE UPDATE ON kg_fact_text BEGIN SELECT RAISE(ABORT,'KG is append-only'); END;

CREATE TRIGGER kg_fact_text_source_binding BEFORE INSERT ON kg_fact_text BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM kg_edge e WHERE e.edge_id=NEW.edge_id AND e.fact_id=NEW.fact_id
       AND e.announcement_id=NEW.announcement_id AND e.disclosed_at=NEW.disclosed_at)
       THEN RAISE(ABORT,'KG fact text must bind exactly one edge') END;
END;

CREATE TRIGGER kg_node_no_delete BEFORE DELETE ON kg_node BEGIN SELECT RAISE(ABORT,'KG is append-only'); END;

CREATE TRIGGER kg_node_no_update BEFORE UPDATE ON kg_node BEGIN SELECT RAISE(ABORT,'KG is append-only'); END;

CREATE TRIGGER llm_batch_item_no_delete BEFORE DELETE ON llm_batch_item
BEGIN SELECT RAISE(ABORT,'Batch request history is append-only'); END;

CREATE TRIGGER llm_batch_job_no_delete BEFORE DELETE ON llm_batch_job
BEGIN SELECT RAISE(ABORT,'Batch job history is append-only'); END;

CREATE TRIGGER llm_call_no_delete BEFORE DELETE ON llm_call
BEGIN SELECT RAISE(ABORT,'Paid call history is append-only'); END;

CREATE TRIGGER llm_call_once BEFORE UPDATE ON llm_call
BEGIN
    SELECT CASE WHEN OLD.status<>'pending' OR NEW.status='pending'
        OR NEW.call_id<>OLD.call_id OR NEW.request_sha256<>OLD.request_sha256
        OR NEW.task_id<>OLD.task_id OR NEW.run_id<>OLD.run_id OR NEW.stage<>OLD.stage
        OR NEW.model<>OLD.model OR NEW.parameters_json<>OLD.parameters_json
        OR NEW.prompt_version<>OLD.prompt_version OR NEW.pricing_json<>OLD.pricing_json
        OR NEW.price_version IS NOT OLD.price_version OR NEW.request_cache_path<>OLD.request_cache_path
        OR NEW.request_byte_count<>OLD.request_byte_count OR NEW.outcome_cache_path<>OLD.outcome_cache_path
        OR NEW.started_at<>OLD.started_at
        THEN RAISE(ABORT,'A paid call may finalize once; its request is immutable') END;
END;

CREATE TRIGGER market_map_no_delete BEFORE DELETE ON security_market_map BEGIN SELECT RAISE(ABORT,'immutable market identity'); END;

CREATE TRIGGER market_map_no_update BEFORE UPDATE ON security_market_map BEGIN SELECT RAISE(ABORT,'immutable market identity'); END;

CREATE TRIGGER parsed_source_identity BEFORE INSERT ON parsed_document
BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM document_file d WHERE d.attempt_id=NEW.document_attempt_id AND d.announcement_id=NEW.announcement_id AND d.success=1 AND d.sha256=NEW.pdf_sha256)
        THEN RAISE(ABORT,'Parsed source must be the registered successful original') END;
END;

CREATE TRIGGER pit_requires_admission BEFORE INSERT ON document_pit_version
BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM document_admission a WHERE a.announcement_id=NEW.announcement_id AND a.admitted=1 AND a.time_eligible=1 AND a.company_key=NEW.company_key AND a.report_year=NEW.report_year)
        THEN RAISE(ABORT,'PIT version must have matching eligible admission') END;
    SELECT CASE WHEN json_type(NEW.evidence_json,'$.byte_members') IS NOT 'array'
        OR json_array_length(NEW.evidence_json,'$.byte_members')<1
        OR NOT EXISTS(SELECT 1 FROM json_each(NEW.evidence_json,'$.byte_members') m WHERE m.value=NEW.announcement_id)
        THEN RAISE(ABORT,'PIT byte member provenance is required') END;
    SELECT CASE WHEN EXISTS(SELECT 1 FROM json_each(NEW.evidence_json,'$.byte_members') m
        LEFT JOIN document_admission a ON a.announcement_id=m.value
        LEFT JOIN parsed_document p ON p.announcement_id=m.value
        WHERE a.admitted IS NOT 1 OR a.time_eligible IS NOT 1 OR a.company_key<>NEW.company_key
        OR a.report_year<>NEW.report_year OR p.pdf_sha256<>(SELECT pdf_sha256 FROM parsed_document WHERE announcement_id=NEW.announcement_id))
        THEN RAISE(ABORT,'PIT byte members must be eligible matching originals') END;
    SELECT CASE WHEN NEW.effective_from<>(SELECT min(a.earliest_available_at)
        FROM json_each(NEW.evidence_json,'$.byte_members') m JOIN document_admission a ON a.announcement_id=m.value)
        THEN RAISE(ABORT,'PIT must start at earliest eligible identical content') END;
END;

CREATE TRIGGER prediction_agent_r3_episode_delete BEFORE DELETE ON prediction_agent_r3_episode
BEGIN SELECT RAISE(ABORT,'agent episode is append only'); END;

CREATE TRIGGER prediction_agent_r3_episode_insert BEFORE INSERT ON prediction_agent_r3_episode
WHEN EXISTS(SELECT 1 FROM prediction_agent_r3_episode WHERE rowid=NEW.rowid OR episode_hash=NEW.episode_hash OR (question_id=NEW.question_id AND condition=NEW.condition)) OR NEW.status<>'prepared'
BEGIN SELECT RAISE(ABORT,'invalid agent episode insertion'); END;

CREATE TRIGGER prediction_agent_r3_episode_update BEFORE UPDATE ON prediction_agent_r3_episode
WHEN NEW.rowid IS NOT OLD.rowid OR NEW.episode_hash IS NOT OLD.episode_hash
 OR NEW.experiment_version IS NOT OLD.experiment_version
 OR NEW.question_id IS NOT OLD.question_id
 OR NEW.condition IS NOT OLD.condition
 OR NEW.seed IS NOT OLD.seed
 OR NEW.text_cutoff IS NOT OLD.text_cutoff
 OR NEW.shard IS NOT OLD.shard
 OR NEW.max_tool_rounds IS NOT OLD.max_tool_rounds
 OR NEW.max_tool_chars IS NOT OLD.max_tool_chars
 OR NOT ((OLD.status='prepared' AND NEW.status='in_flight') OR
         (OLD.status='in_flight' AND NEW.step_count>0 AND NEW.run_id IS OLD.run_id
         AND NEW.step_count=(SELECT count(*) FROM prediction_agent_r3_step WHERE episode_hash=NEW.episode_hash)
         AND EXISTS(SELECT 1 FROM prediction_agent_r3_step WHERE episode_hash=NEW.episode_hash
            AND step_idx=NEW.step_count-1 AND status=NEW.status AND cumulative_tool_chars_after=NEW.cumulative_tool_chars)))
BEGIN SELECT RAISE(ABORT,'agent episode is frozen'); END;

CREATE TRIGGER prediction_agent_r3_run_delete BEFORE DELETE ON prediction_agent_r3_run
BEGIN SELECT RAISE(ABORT,'agent run is append only'); END;

CREATE TRIGGER prediction_agent_r3_run_insert BEFORE INSERT ON prediction_agent_r3_run
WHEN EXISTS(SELECT 1 FROM prediction_agent_r3_run)
BEGIN SELECT RAISE(ABORT,'invalid agent run insertion'); END;

CREATE TRIGGER prediction_agent_r3_run_update BEFORE UPDATE ON prediction_agent_r3_run
BEGIN SELECT RAISE(ABORT,'agent run is frozen'); END;

CREATE TRIGGER prediction_agent_r3_score_delete BEFORE DELETE ON prediction_agent_r3_score
BEGIN SELECT RAISE(ABORT,'agent score is append only'); END;

CREATE TRIGGER prediction_agent_r3_score_insert BEFORE INSERT ON prediction_agent_r3_score
WHEN EXISTS(SELECT 1 FROM prediction_agent_r3_score WHERE episode_hash=NEW.episode_hash AND window_code=NEW.window_code AND k=NEW.k AND scoring_mode=NEW.scoring_mode) OR (SELECT count(*) FROM prediction_agent_r3_episode WHERE step_count>0)<>2157
BEGIN SELECT RAISE(ABORT,'invalid agent score insertion'); END;

CREATE TRIGGER prediction_agent_r3_score_update BEFORE UPDATE ON prediction_agent_r3_score
BEGIN SELECT RAISE(ABORT,'agent score is frozen'); END;

CREATE TRIGGER prediction_agent_r3_step_delete BEFORE DELETE ON prediction_agent_r3_step
BEGIN SELECT RAISE(ABORT,'agent step is append only'); END;

CREATE TRIGGER prediction_agent_r3_step_insert BEFORE INSERT ON prediction_agent_r3_step
WHEN EXISTS(SELECT 1 FROM prediction_agent_r3_step WHERE rowid=NEW.rowid OR step_hash=NEW.step_hash OR body_json=NEW.body_json OR (episode_hash=NEW.episode_hash AND step_idx=NEW.step_idx))
 OR NEW.raw_cache_relpath IS NOT NULL OR NEW.raw_cache_sha256 IS NOT NULL
 OR NEW.status<>'in_flight' OR NOT EXISTS(SELECT 1 FROM prediction_agent_r3_episode
    WHERE episode_hash=NEW.episode_hash AND status='in_flight')
 OR (NEW.step_idx>0 AND NOT EXISTS(SELECT 1 FROM prediction_agent_r3_step
    WHERE episode_hash=NEW.episode_hash AND step_idx=NEW.step_idx-1 AND status='tool'))
BEGIN SELECT RAISE(ABORT,'invalid agent step insertion'); END;

CREATE TRIGGER prediction_agent_r3_step_update BEFORE UPDATE ON prediction_agent_r3_step
WHEN NEW.rowid IS NOT OLD.rowid OR NEW.step_hash IS NOT OLD.step_hash
 OR NEW.episode_hash IS NOT OLD.episode_hash
 OR NEW.step_idx IS NOT OLD.step_idx
 OR NEW.run_id IS NOT OLD.run_id
 OR NEW.body_json IS NOT OLD.body_json
 OR NEW.key_slot IS NOT OLD.key_slot
 OR OLD.status<>'in_flight' OR NEW.status='in_flight'
 OR EXISTS(SELECT 1 FROM prediction_agent_r3_step WHERE raw_cache_relpath=NEW.raw_cache_relpath)
 OR NEW.cumulative_tool_chars_after<>NEW.tool_observation_chars+coalesce((SELECT cumulative_tool_chars_after
    FROM prediction_agent_r3_step WHERE episode_hash=NEW.episode_hash AND step_idx=NEW.step_idx-1),0)
BEGIN SELECT RAISE(ABORT,'agent step is frozen'); END;

CREATE TRIGGER prediction_batch_delete BEFORE DELETE ON prediction_batch_job
BEGIN SELECT RAISE(ABORT,'prediction batches cannot be deleted'); END;

CREATE TRIGGER prediction_batch_insert BEFORE INSERT ON prediction_batch_job
WHEN NEW.status<>'prepared' OR NEW.run_id IS NOT NULL OR NEW.input_file_id IS NOT NULL
 OR NEW.batch_id IS NOT NULL OR NEW.remote_status IS NOT NULL OR NEW.cache_json IS NOT NULL
 OR NEW.error IS NOT NULL OR EXISTS(SELECT 1 FROM prediction_batch_job
    WHERE experiment_version=NEW.experiment_version AND shard=NEW.shard)
BEGIN SELECT RAISE(ABORT,'invalid initial prediction batch'); END;

CREATE TRIGGER prediction_batch_transition BEFORE UPDATE ON prediction_batch_job
WHEN NEW.experiment_version IS NOT OLD.experiment_version OR NEW.shard IS NOT OLD.shard
 OR NEW.request_count IS NOT OLD.request_count
 OR (OLD.run_id IS NOT NULL AND NEW.run_id IS NOT OLD.run_id)
 OR (OLD.input_file_id IS NOT NULL AND NEW.input_file_id IS NOT OLD.input_file_id)
 OR (OLD.batch_id IS NOT NULL AND NEW.batch_id IS NOT OLD.batch_id)
 OR EXISTS(SELECT 1 FROM prediction_batch_job WHERE rowid<>OLD.rowid
            AND (batch_id=NEW.batch_id OR input_file_id=NEW.input_file_id))
 OR NOT ((OLD.status='prepared' AND NEW.status='uploading')
     OR (OLD.status='uploading' AND NEW.status IN ('uploaded','failed'))
     OR (OLD.status='uploaded' AND NEW.status='creating')
     OR (OLD.status='creating' AND NEW.status IN ('submitted','failed'))
     OR (OLD.status='submitted' AND NEW.status IN ('completed','failed')))
BEGIN SELECT RAISE(ABORT,'invalid prediction batch transition'); END;

CREATE TRIGGER prediction_realtime_request_delete BEFORE DELETE ON prediction_realtime_request
BEGIN SELECT RAISE(ABORT,'prediction requests cannot be deleted'); END;

CREATE TRIGGER prediction_realtime_request_insert BEFORE INSERT ON prediction_realtime_request
WHEN NEW.status<>'prepared' OR EXISTS(SELECT 1 FROM prediction_realtime_request WHERE request_hash=NEW.request_hash OR custom_id=NEW.custom_id
        OR (experiment_version=NEW.experiment_version AND question_id=NEW.question_id AND condition=NEW.condition
          AND view_name=NEW.view_name AND retrieval_mode=NEW.retrieval_mode AND repeat_idx=NEW.repeat_idx))
BEGIN SELECT RAISE(ABORT,'invalid or duplicate prediction request'); END;

CREATE TRIGGER prediction_realtime_request_update BEFORE UPDATE ON prediction_realtime_request
WHEN NOT ((OLD.status='prepared' AND NEW.status='in_flight')
       OR (OLD.status='in_flight' AND NEW.status IN ('success','invalid','missing','http_error')
          AND NEW.run_id IS OLD.run_id AND NEW.started_at IS OLD.started_at))
 OR NEW.request_hash IS NOT OLD.request_hash OR NEW.experiment_version IS NOT OLD.experiment_version
 OR NEW.question_id IS NOT OLD.question_id OR NEW.condition IS NOT OLD.condition
 OR NEW.view_name IS NOT OLD.view_name OR NEW.retrieval_mode IS NOT OLD.retrieval_mode
 OR NEW.repeat_idx IS NOT OLD.repeat_idx OR NEW.seed IS NOT OLD.seed OR NEW.text_cutoff IS NOT OLD.text_cutoff
 OR NEW.context_sha256 IS NOT OLD.context_sha256 OR NEW.prompt_sha256 IS NOT OLD.prompt_sha256
 OR NEW.custom_id IS NOT OLD.custom_id OR NEW.shard IS NOT OLD.shard OR NEW.body_json IS NOT OLD.body_json
 OR NEW.upper_cost_cny IS NOT OLD.upper_cost_cny
 OR EXISTS(SELECT 1 FROM prediction_realtime_score WHERE request_hash=OLD.request_hash)
BEGIN SELECT RAISE(ABORT,'prediction input or terminal state is immutable'); END;

CREATE TRIGGER prediction_realtime_run_delete BEFORE DELETE ON prediction_realtime_run
BEGIN SELECT RAISE(ABORT,'prediction run is frozen'); END;

CREATE TRIGGER prediction_realtime_run_insert BEFORE INSERT ON prediction_realtime_run
WHEN EXISTS(SELECT 1 FROM prediction_realtime_run WHERE experiment_version=NEW.experiment_version)
BEGIN SELECT RAISE(ABORT,'prediction run is frozen'); END;

CREATE TRIGGER prediction_realtime_run_update BEFORE UPDATE ON prediction_realtime_run
BEGIN SELECT RAISE(ABORT,'prediction run is frozen'); END;

CREATE TRIGGER prediction_realtime_score_delete BEFORE DELETE ON prediction_realtime_score
BEGIN SELECT RAISE(ABORT,'prediction scores are immutable'); END;

CREATE TRIGGER prediction_realtime_score_insert BEFORE INSERT ON prediction_realtime_score
WHEN EXISTS(SELECT 1 FROM prediction_realtime_score WHERE request_hash=NEW.request_hash AND window_code=NEW.window_code
            AND k=NEW.k AND scoring_mode=NEW.scoring_mode)
 OR EXISTS(SELECT 1 FROM prediction_realtime_request WHERE request_hash=NEW.request_hash AND status='prepared')
BEGIN SELECT RAISE(ABORT,'prediction must be attempted and scored once'); END;

CREATE TRIGGER prediction_realtime_score_update BEFORE UPDATE ON prediction_realtime_score
BEGIN SELECT RAISE(ABORT,'prediction scores are immutable'); END;

CREATE TRIGGER prediction_request_delete BEFORE DELETE ON prediction_request
BEGIN SELECT RAISE(ABORT,'prediction requests cannot be deleted'); END;

CREATE TRIGGER prediction_request_insert BEFORE INSERT ON prediction_request
WHEN NEW.status<>'prepared' OR NEW.content IS NOT NULL OR NEW.parsed_json IS NOT NULL
 OR NEW.cost_cny IS NOT NULL OR NEW.http_status IS NOT NULL OR NEW.raw_cache_sha256 IS NOT NULL
 OR NEW.finish_reason IS NOT NULL OR NEW.prompt_tokens IS NOT NULL OR NEW.completion_tokens IS NOT NULL
 OR NEW.reasoning_tokens IS NOT NULL OR NEW.error IS NOT NULL
 OR EXISTS(SELECT 1 FROM prediction_request WHERE request_hash=NEW.request_hash OR custom_id=NEW.custom_id
        OR (experiment_version=NEW.experiment_version AND question_id=NEW.question_id AND condition=NEW.condition
          AND view_name=NEW.view_name AND retrieval_mode=NEW.retrieval_mode AND repeat_idx=NEW.repeat_idx))
BEGIN SELECT RAISE(ABORT,'invalid or duplicate prediction request'); END;

CREATE TRIGGER prediction_request_update BEFORE UPDATE ON prediction_request
WHEN OLD.status<>'prepared' OR NEW.status='prepared'
 OR NEW.request_hash IS NOT OLD.request_hash OR NEW.experiment_version IS NOT OLD.experiment_version
 OR NEW.question_id IS NOT OLD.question_id OR NEW.condition IS NOT OLD.condition
 OR NEW.view_name IS NOT OLD.view_name OR NEW.retrieval_mode IS NOT OLD.retrieval_mode
 OR NEW.repeat_idx IS NOT OLD.repeat_idx OR NEW.seed IS NOT OLD.seed OR NEW.text_cutoff IS NOT OLD.text_cutoff
 OR NEW.context_sha256 IS NOT OLD.context_sha256 OR NEW.prompt_sha256 IS NOT OLD.prompt_sha256
 OR NEW.custom_id IS NOT OLD.custom_id OR NEW.shard IS NOT OLD.shard OR NEW.body_json IS NOT OLD.body_json
 OR NEW.upper_cost_cny IS NOT OLD.upper_cost_cny
BEGIN SELECT RAISE(ABORT,'prediction input or terminal state is immutable'); END;

CREATE TRIGGER prediction_run_delete BEFORE DELETE ON prediction_run
BEGIN SELECT RAISE(ABORT,'prediction run is frozen'); END;

CREATE TRIGGER prediction_run_insert BEFORE INSERT ON prediction_run
WHEN EXISTS(SELECT 1 FROM prediction_run WHERE experiment_version=NEW.experiment_version)
BEGIN SELECT RAISE(ABORT,'prediction run is frozen'); END;

CREATE TRIGGER prediction_run_update BEFORE UPDATE ON prediction_run
BEGIN SELECT RAISE(ABORT,'prediction run is frozen'); END;

CREATE TRIGGER prediction_score_delete BEFORE DELETE ON prediction_score
BEGIN SELECT RAISE(ABORT,'prediction scores are immutable'); END;

CREATE TRIGGER prediction_score_insert BEFORE INSERT ON prediction_score
WHEN EXISTS(SELECT 1 FROM prediction_score WHERE request_hash=NEW.request_hash AND window_code=NEW.window_code
            AND k=NEW.k AND scoring_mode=NEW.scoring_mode)
 OR EXISTS(SELECT 1 FROM prediction_request WHERE request_hash=NEW.request_hash AND status='prepared')
BEGIN SELECT RAISE(ABORT,'prediction must be terminal and scored once'); END;

CREATE TRIGGER prediction_score_update BEFORE UPDATE ON prediction_score
BEGIN SELECT RAISE(ABORT,'prediction scores are immutable'); END;

CREATE TRIGGER report_requires_matching_pit BEFORE INSERT ON gold_sample_report
BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM document_pit_version WHERE announcement_id=NEW.announcement_id
        AND company_key=NEW.company_key AND report_year=NEW.report_year AND in_scope=1)
        THEN RAISE(ABORT,'Sample report must match its in-scope PIT identity') END;
END;

CREATE TRIGGER section_source_bounds BEFORE INSERT ON document_section
BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM parsed_document p WHERE p.announcement_id=NEW.announcement_id
        AND NEW.char_end<=p.char_count AND NEW.page_end<=p.page_count AND NEW.evidence_char_end<=p.char_count)
        THEN RAISE(ABORT,'Section outside its parsed document') END;
    SELECT CASE WHEN EXISTS(SELECT 1 FROM document_section s WHERE s.announcement_id=NEW.announcement_id
        AND s.char_start<NEW.char_end AND NEW.char_start<s.char_end)
        THEN RAISE(ABORT,'Overlapping top-level sections') END;
END;

CREATE TRIGGER unit_source_bounds BEFORE INSERT ON text_unit
BEGIN
    SELECT CASE WHEN NOT EXISTS(SELECT 1 FROM document_section s WHERE s.section_id=NEW.section_id
        AND s.announcement_id=NEW.announcement_id AND s.char_start<=NEW.char_start AND NEW.char_end<=s.char_end
        AND s.page_start<=NEW.page_start AND NEW.page_end<=s.page_end)
        THEN RAISE(ABORT,'Text unit outside its section') END;
    SELECT CASE WHEN EXISTS(SELECT 1 FROM text_unit u WHERE u.announcement_id=NEW.announcement_id
        AND u.char_start<NEW.char_end AND NEW.char_start<u.char_end)
        THEN RAISE(ABORT,'Overlapping text units') END;
END;

