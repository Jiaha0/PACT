"""Record source files and identify documents by their content."""

from __future__ import annotations

import hashlib
import os
import re
from collections import defaultdict
from pathlib import Path

from pact.corpus.normalization import normalize_attachment_url
from pact.storage import bulk_root

CHUNK_BYTES = 1024 * 1024


def inspect_pdf(body: bytes) -> dict:
    """Apply S03's literal PDF header/EOF checks; do not claim parser validity."""
    if not isinstance(body, bytes):
        raise TypeError("PDF body must be bytes")
    header = body.startswith(b"%PDF-")
    eof = b"%%EOF" in body
    return {
        "byte_count": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "pdf_header": header,
        "pdf_eof": eof,
        "valid_pdf": header and eof,
    }


def _document_storage_reject_link(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"Document path must not contain links: {path}")


def document_path(relative_path: str) -> Path:
    """Validate a literal observed finalpage path without rewriting its spelling."""
    normalized = normalize_attachment_url(relative_path)
    if normalized is None or normalized != relative_path:
        raise ValueError("Document path must be the original attachment relative path")
    base = bulk_root()
    _document_storage_reject_link(base)
    target = base
    for component in ("raw", "cninfo", *relative_path.split("/")):
        target /= component
        _document_storage_reject_link(target)
    if not target.resolve().is_relative_to(base.resolve()):
        raise ValueError("Document path escaped the bulk root")
    return target


def _file_state(path: Path) -> tuple:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _validate_expected(byte_count: int, sha256: str) -> None:
    if not isinstance(byte_count, int) or isinstance(byte_count, bool) or byte_count < 0:
        raise ValueError("Expected byte count must be a nonnegative integer")
    if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
        raise ValueError("Expected SHA256 must be lowercase hexadecimal")


def verify_document(relative_path: str, byte_count: int, sha256: str) -> Path:
    """Verify registered hash and size before returning an existing original."""
    _validate_expected(byte_count, sha256)
    path = document_path(relative_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document is not a regular file: {path}")
    before = _file_state(path)
    if before[2] != byte_count:
        raise ValueError(f"Document byte count differs; not overwritten: {relative_path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    document_path(relative_path)
    if _file_state(path) != before:
        raise ValueError(f"Document changed during verification: {relative_path}")
    if digest != sha256:
        raise ValueError(f"Document SHA256 differs; not overwritten: {relative_path}")
    return path


def _matches_body(path: Path, body: bytes) -> bool:
    before = _file_state(path)
    offset = 0
    matched = True
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            if chunk != body[offset : offset + len(chunk)]:
                matched = False
                break
            offset += len(chunk)
    if _file_state(path) != before:
        raise ValueError(f"Document changed during byte comparison: {path}")
    return matched and offset == len(body)


def install_pdf(relative_path: str, body: bytes) -> tuple[Path, dict]:
    """Exclusively create a checked PDF, or adopt an identical existing file.

    Different existing bytes and partial files are never replaced or removed.
    A failed write is retained for inspection and will fail verification on a
    later run, rather than being silently overwritten.
    """
    details = inspect_pdf(body)
    if not details["valid_pdf"]:
        raise ValueError("Refusing to store body without both %PDF- and %%EOF markers")
    path = document_path(relative_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path = document_path(relative_path)
    if path.exists():
        verify_document(relative_path, details["byte_count"], details["sha256"])
        if not _matches_body(path, body):
            raise ValueError(f"Existing document bytes differ; not overwritten: {relative_path}")
        return path, details
    try:
        with path.open("xb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        verify_document(relative_path, details["byte_count"], details["sha256"])
        if not _matches_body(path, body):
            raise ValueError(f"Existing document bytes differ; not overwritten: {relative_path}")
    verify_document(relative_path, details["byte_count"], details["sha256"])
    return path, details


def _same_file_bytes(left: Path, right: Path) -> bool:
    before = (_file_state(left), _file_state(right))
    matched = True
    with left.open("rb") as first, right.open("rb") as second:
        while True:
            a, b = first.read(CHUNK_BYTES), second.read(CHUNK_BYTES)
            if a != b:
                matched = False
                break
            if not a:
                break
    if (_file_state(left), _file_state(right)) != before:
        raise ValueError("Document changed during duplicate-byte comparison")
    return matched


def identical_byte_groups(records) -> list[dict]:
    """Verify all file records, then compare actual bytes within hash/size groups.

    Each input mapping has announcement_id, relative_path, byte_count, sha256.
    A group is returned only for at least two different announcements whose
    complete file bytes compare equal; matching hashes alone never creates it.
    """
    candidates = defaultdict(list)
    seen = set()
    for source in records:
        row = dict(source)
        announcement_id = row["announcement_id"]
        if not isinstance(announcement_id, str) or not announcement_id:
            raise ValueError("Announcement ID must be a nonempty string")
        if announcement_id in seen:
            raise ValueError(f"Duplicate document record for announcement {announcement_id}")
        seen.add(announcement_id)
        row["path"] = verify_document(row["relative_path"], row["byte_count"], row["sha256"])
        candidates[row["sha256"], row["byte_count"]].append(row)
    result = []
    for (digest, size), rows in sorted(candidates.items()):
        if len(rows) < 2:
            continue
        equivalence_classes = []
        for row in sorted(rows, key=lambda item: item["announcement_id"]):
            for same_bytes in equivalence_classes:
                if _same_file_bytes(row["path"], same_bytes[0]["path"]):
                    same_bytes.append(row)
                    break
            else:
                equivalence_classes.append([row])
        for row in rows:
            verify_document(row["relative_path"], size, digest)
        for same_bytes in equivalence_classes:
            if len(same_bytes) > 1:
                result.append(
                    {
                        "announcement_ids": [row["announcement_id"] for row in same_bytes],
                        "sha256": digest,
                        "byte_count": size,
                        "bytes_verified": True,
                    }
                )
    return sorted(result, key=lambda group: group["announcement_ids"])
