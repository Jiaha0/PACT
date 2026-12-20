"""Match predictions to annotated facts and report precision and recall."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from uuid import uuid4

from pact.extraction.annotation import _validated_facts, load_unit_context
from pact.extraction.evidence import normalize_entity
from pact.extraction.schema import RELATION_TYPES as RELATIONS
from pact.extraction.schema import load_extract_config, schema_version
from pact.extraction.validation import validate_fact
from pact.serialization import strict_json_dumps
from pact.storage import now

DENSE_RELATIONS = ("operates_in_industry", "produces", "uses_material", "operates_in_region")


ERRORS = (
    "ungrounded_hallucination",
    "anonymous_counterparty",
    "cooccurrence_as_trade",
    "type_mismatch",
    "missed_extraction",
    "evidence_mismatch",
    "unmatched",
)


def _ratio(numerator, denominator):
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def _metrics(tp, predicted, gold):
    return {
        "tp": tp,
        "fp": predicted - tp,
        "fn": gold - tp,
        "predicted": predicted,
        "gold": gold,
        "precision": _ratio(tp, predicted),
        "recall": _ratio(tp, gold),
        "f1": _ratio(2 * tp, predicted + gold),
    }


def _key(fact):
    subject = fact.get("subject_key") or fact.get("normalized_subject")
    obj = fact.get("normalized_object")
    if not subject and isinstance(fact.get("subject_text"), str):
        subject = normalize_entity(fact["subject_text"])
    if not obj and isinstance(fact.get("object_text"), str):
        obj = normalize_entity(fact["object_text"])
    if not isinstance(subject, str) or not subject or not isinstance(obj, str) or not obj:
        return None
    return fact["unit_id"], subject, fact["relation_type"], obj


def _overlap(left, right):
    fields = ("unit_char_start", "unit_char_end")
    if any(type(item.get(field)) is not int for item in (left, right) for field in fields):
        return False
    return max(left[fields[0]], right[fields[0]]) < min(left[fields[1]], right[fields[1]])


def _grouped_facts(facts):
    """Keep the first triple's presentation, but match every validated interval."""
    groups, result = {}, []
    for fact in facts:
        key = _key(fact)
        if fact.get("relation_type") not in RELATIONS or key is None:
            result.append(fact)
            continue
        if key not in groups:
            groups[key] = {**fact, "_evidence": []}
            result.append(groups[key])
        group = groups[key]
        for member in [fact, *fact.get("additional_evidence", [])]:
            if _key(member) != key:
                raise ValueError("Derived additional evidence belongs to a different unit triple")
            if member.get("validation_status", "valid") == "valid":
                group["_evidence"].append(member)
        if group["_evidence"]:
            group["validation_status"] = "valid"
    return result


def _any_overlap(left, right):
    return any(
        _overlap(a, b)
        for a in left.get("_evidence", [left])
        for b in right.get("_evidence", [right])
    )


def _matching(predictions, gold, strict):
    """Maximum bipartite matching; a broad quote must not consume two facts."""
    edges = [
        [
            j
            for j, target in enumerate(gold)
            if candidate.get("validation_status", "valid") == "valid"
            and _key(candidate) == _key(target)
            and (not strict or _any_overlap(candidate, target))
        ]
        for candidate in predictions
    ]
    owners = {}

    def assign(index, visited):
        for target in edges[index]:
            if target in visited:
                continue
            visited.add(target)
            if target not in owners or assign(owners[target], visited):
                owners[target] = index
                return True
        return False

    for index in range(len(predictions)):
        assign(index, set())
    return set(owners.values()), set(owners)


def _error(fact, gold, strict):
    explicit = fact.get("error_category")
    if explicit in ERRORS and explicit != "missed_extraction":
        return explicit
    reasons = fact.get("reasons", fact.get("validation_reasons", []))
    text = strict_json_dumps(reasons).lower()
    if "anonymous" in text or "匿名" in text:
        return "anonymous_counterparty"
    if "cooccurrence" in text or "co_occurrence" in text or "共现" in text:
        return "cooccurrence_as_trade"
    if "type" in text or "类型" in text:
        return "type_mismatch"
    if fact.get("validation_status") == "rejected_ungrounded":
        return "ungrounded_hallucination"
    if strict and _key(fact) is not None and any(_key(fact) == _key(target) for target in gold):
        return "evidence_mismatch"
    return "unmatched"


def _score_core_relations(predictions, gold, reviewed):
    """Compute the six non-equity metrics reported alongside the full audit."""
    ignored = sum(fact["unit_id"] not in reviewed for fact in predictions)
    predictions = [fact for fact in predictions if fact["unit_id"] in reviewed]
    unassigned = [fact for fact in predictions if fact.get("relation_type") not in RELATIONS]
    result = {
        "reviewed_units": len(reviewed),
        "ignored_predictions_unreviewed": ignored,
        "unassigned_schema_errors": len(unassigned),
        "rejected_candidates": {
            status: sum(fact.get("validation_status") == status for fact in predictions)
            for status in ("rejected_schema", "rejected_ungrounded")
        },
        "macro_basis": "relation_class; undefined ratios excluded with explicit denominator",
        "matching_basis": "same unit and normalized subject/relation/object; one-to-one maximum matching",
        "modes": {},
    }
    raw_counts = {"predicted": len(predictions), "gold": len(gold)}
    predictions, gold = _grouped_facts(predictions), _grouped_facts(gold)
    result["deduplication"] = {
        "basis": "same unit, subject_key, relation_type, normalized_object",
        "before": raw_counts,
        "after": {"predicted": len(predictions), "gold": len(gold)},
    }
    result["matching_basis"] = (
        "same unit triple, one-to-one after deduplication; any valid evidence overlap"
    )
    for mode, strict in (("strict_evidence_overlap", True), ("normalized_entities", False)):
        by_relation = {}
        for relation in RELATIONS:
            predicted = [fact for fact in predictions if fact["relation_type"] == relation]
            target = [fact for fact in gold if fact["relation_type"] == relation]
            matched, matched_gold = _matching(predicted, target, strict)
            errors = dict.fromkeys(ERRORS, 0)
            errors["missed_extraction"] = len(target) - len(matched_gold)
            for index, fact in enumerate(predicted):
                if index not in matched:
                    errors[_error(fact, target, strict)] += 1
            by_relation[relation] = {
                **_metrics(len(matched), len(predicted), len(target)),
                "errors": errors,
            }
        dense = [by_relation[relation] for relation in DENSE_RELATIONS]
        macro = {}
        for metric in ("precision", "recall", "f1"):
            values = [item[metric]["value"] for item in dense if item[metric]["value"] is not None]
            macro[metric] = _ratio(sum(values), len(values))
        macro["relation_count"] = len(DENSE_RELATIONS)
        mode_result = {"by_relation": by_relation, "dense_macro": macro}
        for name, values in (("all_micro", list(by_relation.values())), ("dense_micro", dense)):
            extra = len(unassigned) if name == "all_micro" else 0
            mode_result[name] = _metrics(
                sum(x["tp"] for x in values),
                sum(x["predicted"] for x in values) + extra,
                sum(x["gold"] for x in values),
            )
        result["modes"][mode] = mode_result
    return result


def _triple_key(fact):
    if not isinstance(fact.get('unit_id'), str) or not isinstance(fact.get('relation_type'), str):
        return None
    return _key(fact)


def _qualified_key(fact):
    key = _triple_key(fact)
    if any(
        fact.get(field) is not None and not isinstance(fact[field], str)
        for field in ('qualifier_product', 'qualifier_region')
    ):
        return None
    return (
        None
        if key is None
        else key
        + tuple(
            normalize_entity(fact.get(field) or "")
            for field in ("qualifier_product", "qualifier_region")
        )
    )


def _group_triples(facts, *, qualified):
    """Preserve all validated intervals/attributes without counting repeats twice."""
    groups, result = {}, []
    key_fn = _qualified_key if qualified else _triple_key
    for fact in facts:
        key = key_fn(fact)
        if key is None or fact.get("relation_type") not in (*RELATIONS, "holds_equity_in"):
            result.append(fact)
            continue
        if key not in groups:
            groups[key] = {**fact, "_evidence": []}
            result.append(groups[key])
        group = groups[key]
        for member in [fact, *fact.get("additional_evidence", [])]:
            if key_fn(member) != key:
                raise ValueError("Additional evidence belongs to a different fact key")
            if member.get("validation_status", "valid") == "valid":
                group["_evidence"].append(member)
        if group["_evidence"]:
            group["validation_status"] = "valid"
    return result


def _pair_indices(predictions, gold, compatible):
    """Deterministic maximum one-to-one matching, including attribute sets."""
    edges = [
        [j for j, target in enumerate(gold) if compatible(candidate, target)]
        for candidate in predictions
    ]
    owners = {}

    def assign(index, seen):
        for target in edges[index]:
            if target not in seen:
                seen.add(target)
                if target not in owners or assign(owners[target], seen):
                    owners[target] = index
                    return True
        return False

    for index in range(len(predictions)):
        assign(index, set())
    return [(index, target) for target, index in sorted(owners.items())]


def _attribute_metrics(predictions, gold, field, strict):
    """Measure optional attributes only on triples matched in the stated mode.

    Coverage uses qualified facts on matched triples; exact match uses gold
    nonempty attribute values. Also expose precision to reveal extra attributes.
    Alternative evidence cannot duplicate the same attribute for one fact.
    """

    def values(fact):
        result = []
        for member in fact.get("_evidence", [fact]):
            if field == "exposure":
                if member.get("exposure_metric") is None:
                    continue
                value = (
                    member.get("exposure_metric"),
                    member.get("exposure_unit"),
                    member.get("exposure_value"),
                )
            else:
                if not member.get(field):
                    continue
                value = normalize_entity(member[field])
            if value not in result:
                result.append(value)
        return result

    predicted = [(fact, value) for fact in predictions for value in values(fact)]
    target = [(fact, value) for fact in gold for value in values(fact)]

    def compatible(left, right):
        if _key(left[0]) != _key(right[0]) or (strict and not _any_overlap(left[0], right[0])):
            return False
        if field != "exposure":
            return left[1] == right[1]
        a, b = left[1], right[1]
        return (
            a[:2] == b[:2]
            and type(a[2]) in (int, float)
            and type(b[2]) in (int, float)
            and Decimal(str(a[2])).is_finite()
            and Decimal(str(b[2])).is_finite()
            and abs(Decimal(str(a[2])) - Decimal(str(b[2]))) <= Decimal("0.000001")
        )

    matches = len(_pair_indices(predicted, target, compatible))
    return {
        "predicted_coverage": _ratio(
            sum(bool(values(fact)) for fact in predictions), len(predictions)
        ),
        "gold_coverage": _ratio(sum(bool(values(fact)) for fact in gold), len(gold)),
        "predicted_values": len(predicted),
        "gold_values": len(target),
        "exact_matches": matches,
        "exact_match_rate": _ratio(matches, len(target)),
        "exact_match_precision": _ratio(matches, len(predicted)),
        "numeric_tolerance": 1e-6 if field == "exposure" else None,
    }


def score_facts(predictions, gold, reviewed_unit_ids, *, version="extract_v4"):
    """Score all seven relations in reviewed units, retaining rejected candidates."""
    if version != "extract_v4":
        raise ValueError("Expected extract_v4 scoring")
    reviewed = set(reviewed_unit_ids)
    predictions, gold = list(predictions), list(gold)
    seven = (*RELATIONS, "holds_equity_in")
    if any(fact.get("relation_type") not in seven for fact in gold):
        raise ValueError("Gold accepts only the seven extract_v4 relation types")
    if any(fact["unit_id"] not in reviewed for fact in gold):
        raise ValueError("Gold fact is not in a completed annotation unit")
    if any(fact.get("validation_status", "valid") != "valid" for fact in gold):
        raise ValueError("Gold facts must be validated")
    result = _score_core_relations(
        [f for f in predictions if f.get("relation_type") != "holds_equity_in"],
        [f for f in gold if f["relation_type"] != "holds_equity_in"],
        reviewed,
    )
    for mode in result["modes"].values():
        mode["core_all_micro"] = dict(mode["all_micro"])
    result["ignored_predictions_unreviewed"] = sum(
        f["unit_id"] not in reviewed for f in predictions
    )
    predictions = [f for f in predictions if f["unit_id"] in reviewed]
    result["rejected_candidates"] = {
        status: sum(f.get("validation_status") == status for f in predictions)
        for status in ("rejected_schema", "rejected_ungrounded")
    }
    p_extended = _group_triples(predictions, qualified=True)
    g_extended = _group_triples(gold, qualified=True)
    p_triples = _group_triples(predictions, qualified=False)
    g_triples = _group_triples(gold, qualified=False)
    extended = {
        "matching_basis": "same unit triple plus normalized product and region qualifiers",
        "attribute_basis": "valid qualified facts on mode-matched triples; exact rate denominator is gold nonempty values",
        "deduplication": {
            "before": {"predicted": len(predictions), "gold": len(gold)},
            "after": {"predicted": len(p_extended), "gold": len(g_extended)},
        },
        "modes": {},
    }
    for mode, strict in (("strict_evidence_overlap", True), ("normalized_entities", False)):
        p_equity = [f for f in p_triples if f["relation_type"] == "holds_equity_in"]
        g_equity = [f for f in g_triples if f["relation_type"] == "holds_equity_in"]
        matched, _ = _matching(p_equity, g_equity, strict)
        qualified_pairs = _pair_indices(
            p_extended,
            g_extended,
            lambda a, b: (
                a.get("validation_status", "valid") == "valid"
                and _qualified_key(a) is not None
                and _qualified_key(a) == _qualified_key(b)
                and (not strict or _any_overlap(a, b))
            ),
        )
        triple_pairs = _pair_indices(
            p_triples,
            g_triples,
            lambda a, b: (
                a.get("validation_status", "valid") == "valid"
                and _triple_key(a) is not None
                and _triple_key(a) == _triple_key(b)
                and (not strict or _any_overlap(a, b))
            ),
        )
        matched_keys = {_triple_key(p_triples[a]) for a, _ in triple_pairs}
        pp = [
            f
            for f in p_extended
            if _triple_key(f) in matched_keys and f.get("validation_status", "valid") == "valid"
        ]
        gg = [f for f in g_extended if _triple_key(f) in matched_keys]
        extended["modes"][mode] = {
            "holds_equity_in": _metrics(len(matched), len(p_equity), len(g_equity)),
            "qualified_all_micro": _metrics(len(qualified_pairs), len(p_extended), len(g_extended)),
            "matched_triples": len(matched_keys),
            **{
                field: _attribute_metrics(pp, gg, field, strict)
                for field in ("exposure", "qualifier_product", "qualifier_region")
            },
        }
    result["v4_extended"] = extended
    return result


def score_extraction(
    db,
    extraction_run_id,
    sample_id="extract_v4",
    *,
    config_sha256,
    run_id=None,
    context_loader=None,
):
    """Persist an immutable metric record; never use model output in annotation UI."""
    gold_config = load_extract_config(sample_id)[0]
    context_loader = context_loader or load_unit_context
    extraction = db.execute(
        "SELECT * FROM extraction_run WHERE extraction_run_id=?", (extraction_run_id,)
    ).fetchone()
    if extraction is None or extraction["status"] != "completed":
        raise ValueError("Scoring requires a completed extraction run")
    if extraction["stage"] == "dev" or extraction["sample_id"] not in (None, sample_id):
        raise ValueError(
            "Development or another sample cannot be scored against independent K0 gold"
        )
    if extraction["config_sha256"] != config_sha256:
        raise ValueError(
            "Extraction configuration differs from the requested scoring configuration"
        )
    config = gold_config
    if extraction["config_version"] != sample_id:
        config, actual_digest = load_extract_config(extraction["config_version"])
        if sample_id != "extract_v4" or schema_version(config) != "extract_v4":
            raise ValueError("Extraction schema is incompatible with the requested gold sample")
        if actual_digest != config_sha256:
            raise ValueError("Extraction configuration differs from its frozen configuration file")
    annotations = list(
        db.execute(
            "SELECT * FROM gold_completed_annotation WHERE sample_id=? ORDER BY unit_id",
            (sample_id,),
        )
    )
    if not annotations:
        raise ValueError("No completed human annotations; accuracy/recall cannot be evaluated")
    gold, gold_revisions, contexts = [], [], {}
    for annotation in annotations:
        unit, full_text, issuer = context_loader(db, annotation["unit_id"])
        contexts[annotation["unit_id"]] = (unit, full_text, issuer)
        facts = [
            json.loads(row[0])
            for row in db.execute(
                "SELECT fact_json FROM gold_fact WHERE annotation_id=? ORDER BY fact_order",
                (annotation["annotation_id"],),
            )
        ]
        validated = _validated_facts(
            facts, unit, full_text, issuer, config=gold_config, allow_derived=True
        )
        if strict_json_dumps(facts) != strict_json_dumps(validated):
            raise ValueError("Stored gold fact differs from deterministic source validation")
        gold.extend(validated)
        gold_revisions.append(
            {
                "annotation_id": annotation["annotation_id"],
                "unit_id": annotation["unit_id"],
                "revision": annotation["revision"],
                "review_status": annotation["review_status"],
                "facts": validated,
            }
        )
    audit_labels = {}
    categories = {
        "ungrounded": "ungrounded_hallucination",
        "cooccurrence": "cooccurrence_as_trade",
        "other": "unmatched",
    }
    for row in db.execute(
        "SELECT a.* FROM gold_precision_audit a JOIN extracted_fact f USING(fact_id) "
        "WHERE f.extraction_run_id=? ORDER BY a.audited_at,a.audit_id",
        (extraction_run_id,),
    ):
        audit_labels[row["fact_id"]] = (
            categories.get(row["error_category"], row["error_category"])
            if row["verdict"] == "rejected"
            else None
        )
    predictions = []
    for row in db.execute(
        "SELECT * FROM extracted_fact WHERE extraction_run_id=? ORDER BY unit_id,fact_order,fact_id",
        (extraction_run_id,),
    ):
        fact = json.loads(row["fact_json"])
        if row["unit_id"] in contexts:
            source_unit, source_text, source_issuer = contexts[row["unit_id"]]
            checked = validate_fact(
                json.loads(row["original_fact_json"]),
                source_unit,
                source_text,
                source_issuer,
                config=config,
            )
            if (
                strict_json_dumps(checked) != strict_json_dumps(fact)
                or checked["validation_status"] != row["validation_status"]
                or strict_json_dumps(checked["reasons"]) != row["validation_reasons_json"]
            ):
                raise ValueError(
                    "Stored extraction candidate differs from deterministic source validation"
                )
        fact.update(
            unit_id=row["unit_id"],
            fact_id=row["fact_id"],
            validation_status=row["validation_status"],
            reasons=json.loads(row["validation_reasons_json"]),
        )
        if audit_labels.get(row["fact_id"]):
            fact["error_category"] = audit_labels[row["fact_id"]]
        predictions.append(fact)
    metrics = score_facts(
        predictions, gold, [item["unit_id"] for item in annotations], version=schema_version(config)
    )
    metrics["sample_units"] = db.execute(
        "SELECT count(*) FROM gold_sample_unit WHERE sample_id=?", (sample_id,)
    ).fetchone()[0]
    metrics["prediction_sha256"] = hashlib.sha256(
        strict_json_dumps(predictions).encode("utf8")
    ).hexdigest()
    metrics["checkpoint"] = {}
    complete = metrics["reviewed_units"] == metrics["sample_units"]
    for mode, values in metrics["modes"].items():
        precision = values["dense_micro"]["precision"]["value"]
        recall = values["dense_micro"]["recall"]["value"]
        eligible = precision is not None and recall is not None
        observed = (precision >= 0.90 and recall >= 0.60) if eligible else None
        metrics["checkpoint"][mode] = {
            "basis": "dense_micro",
            "precision_required": 0.90,
            "recall_required": 0.60,
            "evaluable": eligible,
            "annotation_complete": complete,
            "reviewed_units": metrics["reviewed_units"],
            "sample_units": metrics["sample_units"],
            "observed_passed": observed,
            "passed": observed if complete else None,
        }
    gold_digest = hashlib.sha256(strict_json_dumps(gold_revisions).encode("utf8")).hexdigest()
    prior = db.execute(
        "SELECT * FROM extraction_eval_run WHERE extraction_run_id=? AND sample_id=? AND config_sha256=? AND gold_revision_sha256=?",
        (extraction_run_id, sample_id, config_sha256, gold_digest),
    ).fetchone()
    if prior:
        if prior["metrics_json"] != strict_json_dumps(metrics):
            raise ValueError(
                "Previously scored extraction/gold inputs changed; immutable evaluation retained"
            )
        return {"eval_id": prior["eval_id"], "gold_revision_sha256": gold_digest, **metrics}
    eval_id = uuid4().hex
    with db:
        db.execute(
            "INSERT INTO extraction_eval_run VALUES (?,?,?,?,?,?,?,?)",
            (
                eval_id,
                extraction_run_id,
                sample_id,
                config_sha256,
                gold_digest,
                strict_json_dumps(metrics),
                now(),
                run_id,
            ),
        )
    return {"eval_id": eval_id, "gold_revision_sha256": gold_digest, **metrics}
