"""Stable text encodings shared by the storage and retrieval layers."""

import hashlib
import json


def canonical_json(value: object) -> str:
    """Encode records with stable key ordering and no optional whitespace."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def strict_json_dumps(value: object) -> str:
    """Encode records that must reject non-finite JSON numbers."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
