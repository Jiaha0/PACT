"""Read the question set and check its links, quoted spans, and file hashes."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

from pact.serialization import sha256_text

from .calendar import Calendar
from .windows import first_reaction_day, local_time


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def _float(value):
    number = float(value)
    if not math.isfinite(number):
        _constant(value)
    return number


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return json.load(
            handle, object_pairs_hook=_object, parse_constant=_constant, parse_float=_float
        )


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    row = json.loads(
                        line,
                        object_pairs_hook=_object,
                        parse_constant=_constant,
                        parse_float=_float,
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid JSON in {Path(path).name}, line {number}: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected an object in {Path(path).name}, line {number}")
                rows.append(row)
    return rows


def index_rows(rows, field):
    result = {}
    for row in rows:
        key = row.get(field)
        if not isinstance(key, str) or not key or key.strip() != key or key in result:
            raise ValueError(f"Missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def article_text(article):
    return article["title"] + "\n" + article["body"]


def load_dataset(data_dir):
    folder = Path(data_dir)
    return (
        read_jsonl(folder / "questions.jsonl"),
        index_rows(read_jsonl(folder / "articles.jsonl"), "article_id"),
        read_json(folder / "dataset.json"),
    )


def check_span(text, span, description):
    start, end = span["start"], span["end"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise ValueError(f"Invalid quote offsets: {description}")
    if text[start:end] != span["quote"]:
        raise ValueError(f"Quote does not match source: {description}")


def _published_time(value):
    parsed = datetime.fromisoformat(value)
    beijing = timezone(timedelta(hours=8))
    return parsed.replace(tzinfo=beijing) if parsed.tzinfo is None else parsed.astimezone(beijing)


def _check_article(article, *, sentences_required):
    aid = article["article_id"]
    text = article_text(article)
    if sha256_text(text) != article["text_sha256"]:
        raise ValueError(f"Article text hash mismatch: {aid}")
    if not article["body"].strip():
        raise ValueError(f"Empty original article: {aid}")
    _published_time(article["published_at"])
    if sentences_required:
        spans = index_rows(article["sentences"], "sentence_id")
        previous = 0
        for sid, span in spans.items():
            start, end = span["start"], span["end"]
            if (
                type(start) is not int
                or type(end) is not int
                or start != previous
                or not start < end <= len(text)
            ):
                raise ValueError(f"Invalid sentence offsets: {aid}/{sid}")
            previous = end
        if previous != len(text):
            raise ValueError(f"Sentence spans do not cover the source: {aid}")


def _check_evidence_links(value, articles, description):
    if isinstance(value, dict):
        if "article_id" in value and value["article_id"] not in articles:
            raise ValueError(f"Unknown evidence article: {description}/{value['article_id']}")
        for key, item in value.items():
            _check_evidence_links(item, articles, description + "/" + key)
    elif isinstance(value, list):
        for item in value:
            _check_evidence_links(item, articles, description)


def validate_dataset(data_dir):
    folder = Path(data_dir)
    questions, articles, metadata = load_dataset(folder)
    by_id = index_rows(questions, "question_id")
    index_rows(questions, "event_id")
    index_rows(questions, "event_family_id")
    calendar_days = read_json(folder / "calendar.json")["days"]
    if (
        not calendar_days
        or any(type(day) is not int for day in calendar_days)
        or calendar_days != sorted(set(calendar_days))
    ):
        raise ValueError("Calendar dates must be nonempty, unique, increasing integers")
    cal = Calendar(calendar_days)
    sets = Counter(q["set"] for q in questions)
    if sets != Counter(
        {"main": metadata["counts"]["main"], "reserve": metadata["counts"]["reserve"]}
    ):
        raise ValueError("Question counts do not match dataset.json")
    if len(articles) != metadata["counts"]["articles"]:
        raise ValueError("Article count does not match dataset.json")
    for aid, article in articles.items():
        _check_article(article, sentences_required=True)
    used_articles = set()
    families = Counter()
    for q in questions:
        qid, aid = q["question_id"], q["article_id"]
        if aid not in articles:
            raise ValueError(f"Missing source article: {qid}")
        article = articles[aid]
        used_articles.add(aid)
        if q["article_text_sha256"] != article["text_sha256"]:
            raise ValueError(f"Question/source hash mismatch: {qid}")
        check_span(article_text(article), q["focus"], qid)
        for context in q["context"]:
            check_span(article_text(article), context, qid)
        p = q["publication_interval"]
        lower, upper, cutoff = (_published_time(p[k]) for k in ("t_L", "t_U", "text_cutoff"))
        width = (upper - lower).total_seconds()
        # Some source records retain a second-precision tag on an explicitly
        # bounded minute interval. Check the bounds; preserve the source tag.
        valid_width = (
            width == 0
            and lower.microsecond == 0
            or lower.second == lower.microsecond == 0
            and 59.999 <= width < 60
        )
        if not valid_width or cutoff != upper or p["time_precision"] not in {"minute", "second"}:
            raise ValueError(f"Invalid publication interval: {qid}")
        if not lower <= _published_time(article["published_at"]) <= upper:
            raise ValueError(f"Publication interval does not contain source timestamp: {qid}")
        reaction_day = first_reaction_day(cal, local_time(p["t_L"]))
        if datetime.strptime(str(reaction_day), "%Y%m%d").date().isoformat() != q["reaction_date"]:
            raise ValueError(f"Reaction date differs from the trading calendar: {qid}")
        if q["category"] not in metadata["categories"]:
            raise ValueError(f"Unknown category: {qid}")
        families[q["event_family_id"]] += 1
    if used_articles != articles.keys():
        raise ValueError("Unused source articles in the question-text file")
    if any(n > 1 for n in families.values()):
        raise ValueError("An event family occupies more than one question slot")
    main = [q for q in questions if q["set"] == "main"]
    summaries = {
        "main_by_category": dict(Counter(q["category"] for q in main)),
        "main_by_year": dict(Counter(q["publication_interval"]["t_L"][:4] for q in main)),
        "main_reaction_days": len({q["reaction_date"] for q in main}),
    }
    for key, value in summaries.items():
        if key in metadata and metadata[key] != value:
            raise ValueError(f"Dataset summary differs from question records: {key}")
    selections = index_rows(read_jsonl(folder / "annotations/selection.jsonl"), "question_id")
    if selections.keys() != by_id.keys():
        raise ValueError("Selection annotations do not cover the exact question set")
    scores = read_jsonl(folder / "annotations/model_scores.jsonl")
    rubric = read_json(folder / "annotations/rubric.json")
    model_spec = index_rows(rubric["models"], "id")
    models = set(model_spec)
    dimensions = index_rows(rubric["dimensions"], "id")
    pairs = [(row["question_id"], row["model_id"]) for row in scores]
    if len(pairs) != len(set(pairs)) or set(pairs) != {
        (qid, model) for qid in by_id for model in models
    }:
        raise ValueError("Model scoring records are missing or duplicated")
    if len(scores) != metadata["counts"]["scoring_records"]:
        raise ValueError("Model scoring record count does not match dataset.json")
    by_question = defaultdict(list)
    for row in scores:
        article = articles[by_id[row["question_id"]]["article_id"]]
        sentence_ids = {s["sentence_id"] for s in article["sentences"]}
        if (
            row["model"] != model_spec[row["model_id"]]["model"]
            or row["status"] not in {"ok", "invalid"}
            or set(row["dimensions"]) != dimensions.keys()
        ):
            raise ValueError(
                f"Invalid model scoring schema: {row['question_id']}/{row['model_id']}"
            )
        for value in row["dimensions"].values():
            score, ids = value["score"], value["evidence_ids"]
            if (
                score is not None
                and (type(score) is not int or not 0 <= score <= 4)
                or row["status"] == "invalid"
                and score is not None
            ):
                raise ValueError(f"Invalid dimension score: {row['question_id']}/{row['model_id']}")
            if not isinstance(ids, list) or len(ids) != len(set(ids)) or len(ids) > 6:
                raise ValueError(f"Invalid cited sentences: {row['question_id']}/{row['model_id']}")
            if not set(ids) <= sentence_ids:
                raise ValueError(f"Unknown cited sentence: {row['question_id']}/{row['model_id']}")
        by_question[row["question_id"]].append(row)
    for qid, annotation in selections.items():
        if (
            set(annotation["median_scores"]) != dimensions.keys()
            or set(annotation["valid_model_counts"]) != dimensions.keys()
        ):
            raise ValueError(f"Selection score dimensions differ from rubric: {qid}")
        for dim in dimensions:
            values = [
                row["dimensions"][dim]["score"]
                for row in by_question[qid]
                if row["status"] == "ok" and row["dimensions"][dim]["score"] is not None
            ]
            expected = median(values) if len(values) >= 2 else None
            if (
                isinstance(annotation["median_scores"][dim], bool)
                or type(annotation["valid_model_counts"][dim]) is not int
                or annotation["median_scores"][dim] != expected
                or annotation["valid_model_counts"][dim] != len(values)
            ):
                raise ValueError(f"Selection median/count differs from model records: {qid}/{dim}")
    evidence = index_rows(read_jsonl(folder / "evidence.jsonl"), "question_id")
    if evidence.keys() != by_id.keys():
        raise ValueError("Evidence index does not cover the exact question set")
    extra = index_rows(read_jsonl(folder / "evidence_articles.jsonl"), "article_id")
    if extra.keys() & articles.keys():
        raise ValueError("Primary and evidence article IDs overlap")
    for article in extra.values():
        _check_article(article, sentences_required=False)
    all_articles = {**articles, **extra}
    n_reviews = 0
    for qid, row in evidence.items():
        if row["event_id"] != by_id[qid]["event_id"]:
            raise ValueError(f"Evidence event differs from question: {qid}")
        related = row["related_article_ids"]
        if len(related) != len(set(related)) or not set(related) <= all_articles.keys():
            raise ValueError(f"Unknown or duplicate related article: {qid}")
        for group in ("substantive_reviews", "source_checks", "family_checks", "context_checks"):
            index_rows(row[group], "evidence_id")
            for review in row[group]:
                encoded = json.dumps(
                    review["data"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
                record_hash = review["record_sha256"]
                if (
                    not isinstance(record_hash, str)
                    or len(record_hash) != 64
                    or any(char not in "0123456789abcdef" for char in record_hash)
                    or review["export_sha256"] != sha256_text(encoded)
                    or review["evidence_id"] != "R" + review["record_sha256"][:24]
                ):
                    raise ValueError(
                        f"Evidence record hash mismatch: {qid}/{review['evidence_id']}"
                    )
                _check_evidence_links(review["data"], all_articles, qid)
                n_reviews += 1
    return {
        "status": "passed",
        "questions": len(questions),
        "sets": dict(sets),
        "articles": len(articles),
        "model_scoring_records": len(scores),
        "evidence_records": len(evidence),
        "saved_reviews": n_reviews,
        "evidence_articles": len(extra),
        "answers_available": metadata["answers_available"],
    }


def verify_manifest(package_dir):
    root = Path(package_dir).resolve()
    manifest = read_json(root / "MANIFEST.json")
    for relative, expected in manifest["files"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or invalid manifest path: {relative}")
        data = path.read_bytes()
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"File differs from manifest: {relative}")
    return {"status": "passed", "files": len(manifest["files"])}
