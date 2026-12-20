"""Define the relation schema, load extraction settings and render prompts."""

from __future__ import annotations

import hashlib
import json
import re
import tomllib

from pact.storage import config_dir

CORE_TOPICS = (
    'main_business_and_products',
    'industry',
    'operating_regions',
    'major_customers_and_suppliers',
    'major_subsidiaries',
)


ENTITY_TYPES = ('company', 'product_or_service', 'raw_material', 'industry', 'region')


RELATION_OBJECT_TYPES = {
    'operates_in_industry': 'industry',
    'produces': 'product_or_service',
    'uses_material': 'raw_material',
    'supplies_to': 'company',
    'purchases_from': 'company',
    'operates_in_region': 'region',
}


RELATION_TYPES = tuple(RELATION_OBJECT_TYPES)


FACT_STATUSES = ('active', 'uncertain', 'historical_or_terminated')


SUBJECT_ROLES = ('issuer', 'named_subsidiary_or_affiliate', 'named_counterparty')


MAX_OFFSET_CORRECTION_CHARS = 8


FACT_FIELDS = (
    'subject_text',
    'subject_type',
    'subject_role',
    'relation_type',
    'object_text',
    'object_type',
    'fact_status',
    'fact_valid_from',
    'fact_valid_to',
    'evidence_quote',
    'unit_char_start',
    'unit_char_end',
)


RELATION_OBJECT_TYPES_V4 = {**RELATION_OBJECT_TYPES, 'holds_equity_in': 'company'}


RELATION_TYPES_V4 = tuple(RELATION_OBJECT_TYPES_V4)


EXPOSURE_FIELDS = ('exposure_metric', 'exposure_value', 'exposure_unit', 'exposure_quote')


QUALIFIER_FIELDS = ('qualifier_product', 'qualifier_region')


FACT_FIELDS_V4 = FACT_FIELDS + EXPOSURE_FIELDS + QUALIFIER_FIELDS


EXPOSURE_METRICS = (
    'revenue_share_pct',
    'cost_or_purchase_share_pct',
    'profit_share_pct',
    'amount_cny',
    'equity_share_pct',
    'other_share_pct',
)


def schema_version(config):
    """Check the schema shared by the gold sample and extraction prompts."""
    version = config.get('schema_version', config['version'])
    if version != 'extract_v4' or not config['version'].startswith('extract_v4'):
        raise ValueError('Expected the seven-relation extract_v4 schema')
    return version


def load_extract_config(version='extract_v4_p2_r2'):
    if not isinstance(version, str) or not re.fullmatch(r'extract_v[0-9]+(?:_[a-z0-9]+)*', version):
        raise ValueError('Unknown extraction configuration version')
    actual = (
        'extract_v4_p2_r2'
        if version == 'extract_v4' and not (config_dir() / 'extract_v4.toml').is_file()
        else version
    )
    path = config_dir() / f'{actual}.toml'
    if not path.is_file():
        raise ValueError('Unknown extraction configuration version')
    raw = path.read_bytes()
    config = tomllib.loads(raw.decode('utf-8'))
    if config['version'] != actual or config['parse_build_key'] != 'S04_parse_v4':
        raise ValueError('Unexpected extraction configuration binding')
    if actual != version:
        config['version'] = version
    schema_version(config)
    expected = {
        'input_topics': CORE_TOPICS,
        'entity_types': ENTITY_TYPES,
        'relation_types': RELATION_TYPES_V4,
        'fact_statuses': FACT_STATUSES,
        'subject_roles': SUBJECT_ROLES,
    }
    if any(tuple(config[key]) != value for key, value in expected.items()):
        raise ValueError('Extraction configuration enums differ from validator')
    config['output_schema'] = json.loads(config['output_schema_json'])
    if config['execution']['network_enabled'] or config['execution']['model_calls_enabled']:
        raise ValueError('S05 configuration cannot authorize calls')
    if config['validation']['max_offset_correction_chars'] != MAX_OFFSET_CORRECTION_CHARS:
        raise ValueError('Offset correction window differs from the frozen validator')
    return config, hashlib.sha256(raw).hexdigest()


def render_prompt(unit, config, issuer=None):
    unit_text = unit.get('text') if isinstance(unit, dict) else unit
    if not isinstance(unit_text, str):
        raise TypeError('Prompt input must be the unmodified unit text')
    schema = config.get('output_schema')
    if schema is None:
        schema = json.loads(config['output_schema_json'])
    fields = dict(
        json_schema=json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(',', ':')),
        text_unit=unit_text,
    )
    schema_version(config)
    if not isinstance(unit, dict) or not isinstance(issuer, dict):
        raise TypeError('Expected a source unit and verified issuer context')
    names = issuer.get('names', [])
    if (
        not names
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or type(issuer.get('report_year')) is not int
        or not isinstance(unit.get('section_path'), str)
    ):
        raise ValueError('Prompt requires verified names, report year and section path')
    context = {
        'issuer_names': sorted(set(names)),
        'report_year': issuer['report_year'],
        'section_path': unit['section_path'],
        'core_topics': _unit_topics(unit),
    }
    fields['source_context_json'] = json.dumps(
        context, ensure_ascii=False, sort_keys=True, separators=(',', ':')
    )
    return {
        'system': config['prompts']['system'],
        'user': config['prompts']['user'].format(**fields),
    }


def _unit_topics(unit):
    topics = unit.get('topics')
    if topics is None:
        topics = json.loads(unit.get('topics_json', '[]'))
    if not isinstance(topics, (list, tuple)) or any(not isinstance(item, str) for item in topics):
        raise ValueError('Unit topics must be source topic labels')
    return [topic for topic in CORE_TOPICS if topic in topics]
