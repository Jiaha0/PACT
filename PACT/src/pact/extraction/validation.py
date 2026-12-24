"""Combine structural, semantic and source-grounding checks for each fact."""

from __future__ import annotations

from pact.extraction.equity import _equity_active_conflict, _equity_support
from pact.extraction.evidence import _SELF_NAMES, bind_evidence, normalize_entity
from pact.extraction.exposure import _exposure_validation
from pact.extraction.relations import (
    ACCOUNTING_COST_ITEMS,
    _entity_spans,
    _named_company,
    check_relations,
)
from pact.extraction.schema import (
    QUALIFIER_FIELDS,
    schema_version,
)


def _check_semantics(result, unit, issuer):
    schema, grounding = check_relations(result, unit, issuer)
    relation, object_ = result['relation_type'], result['object_text']
    if relation == 'uses_material' and normalize_entity(object_) in ACCOUNTING_COST_ITEMS:
        schema.append('accounting_cost_item_not_material')
    if relation == 'holds_equity_in':
        grounding = [
            reason
            for reason in grounding
            if reason
            not in ('status_conflicts_with_termination', 'status_conflicts_with_uncertainty')
        ]
        names = {normalize_entity(name) for name in issuer.get('names', [])}
        if not _named_company(object_):
            schema.append('anonymous_equity_object')
        if result['normalized_subject'] == result['normalized_object'] or (
            result['subject_role'] == 'issuer'
            and result['normalized_object'] in names | _SELF_NAMES
        ):
            schema.append('equity_self_loop')
        support = _equity_support(result, unit, issuer)
        if not support:
            grounding.append('cooccurrence_or_no_explicit_equity')
        else:
            result['equity_evidence'] = support
            if 'issuer_section_not_supported' in grounding:
                grounding.remove('issuer_section_not_supported')
        if result['fact_status'] == 'active' and (
            _equity_active_conflict(result['evidence_quote'], object_)
            or _equity_active_conflict(unit['text'], object_, include_future=False)
        ):
            grounding.append('status_conflicts_with_equity_negation')
    extra_schema, extra_grounding = _exposure_validation(result, unit)
    schema.extend(extra_schema)
    grounding.extend(extra_grounding)
    for field in QUALIFIER_FIELDS:
        value = result[field]
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            schema.append(field + '_not_nonempty_text')
            continue
        if not _entity_spans(value, result['evidence_quote']):
            grounding.append(field + '_not_in_evidence')
        if (
            (relation == 'produces' and field == 'qualifier_product')
            or (relation == 'operates_in_region' and field == 'qualifier_region')
        ) and normalize_entity(value) == normalize_entity(object_):
            schema.append(field + '_duplicates_object')
    return schema, grounding


def validate_fact(fact, unit, full_text, issuer, *, config=None, human=False):
    """Bind evidence before testing semantics. Human offsets must match exactly."""
    if config is not None:
        schema_version(config)
    result, schema, grounding = bind_evidence(fact, unit, full_text, issuer)
    if not schema:
        more_schema, more_grounding = _check_semantics(result, dict(unit), dict(issuer))
        schema.extend(more_schema)
        grounding.extend(more_grounding)
    result['reasons'] = list(dict.fromkeys(schema + grounding))
    result['validation_status'] = (
        'rejected_schema' if schema else 'rejected_ungrounded' if grounding else 'valid'
    )
    if human and result['offset_corrected']:
        result['reasons'].append('human_offsets_must_be_exact')
        if result['validation_status'] == 'valid':
            result['validation_status'] = 'rejected_ungrounded'
        result.update(
            offset_corrected=False,
            offset_correction=None,
            doc_char_start=None,
            doc_char_end=None,
            evidence_sha256=None,
            unit_char_start=fact.get('unit_char_start'),
            unit_char_end=fact.get('unit_char_end'),
        )
    return result
