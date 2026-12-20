"""Extract report text and page metadata from PDF documents."""

from __future__ import annotations

from pathlib import Path

import pymupdf

PAGE_SEPARATOR = "\n\f\n"


def _normalize_text(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _non_whitespace_chars(text):
    return sum(not character.isspace() for character in text)


def _settings(config):
    parser = config["parser"]
    minimum = parser["min_non_whitespace_chars"]
    text_sort = parser["text_sort"]
    if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 1:
        raise ValueError("parser.min_non_whitespace_chars must be a positive integer")
    if not isinstance(text_sort, bool):
        raise ValueError("parser.text_sort must be a boolean")
    return minimum, text_sort


def _empty_result():
    return {
        "full_text": "",
        "pages": [],
        "outline": [],
        "parser_name": "pymupdf",
        "parser_version": str(pymupdf.VersionBind),
        "page_count": 0,
        "char_count": 0,
        "non_whitespace_chars": 0,
        "text_page_count": 0,
        "outline_count": 0,
        "status": "failed",
        "reasons": [],
    }


def _parse_errors():
    return (
        pymupdf.FileDataError,
        pymupdf.EmptyFileError,
        pymupdf.mupdf.FzErrorBase,
        RuntimeError,
        ValueError,
    )


def parse_pdf(path, config):
    """Return full text, exact page offsets, outline, and parsing diagnostics.

    The caller must verify the original's registered hash before calling this
    function. Reading the original is outside the parser exception handler, so
    missing files, permission failures, and other I/O errors stop the caller.
    A broken/encrypted PDF produces a ``failed`` record. Incomplete extraction
    is never returned as a usable partial text; the known PDF page count and
    reason still survive. Successful sparse extraction is ``low_text``, which
    indicates an anomaly or possible scan, not proof that the PDF is a scan.
    """
    minimum, text_sort = _settings(config)
    raw = Path(path).read_bytes()
    result = _empty_result()
    stage, page_number = "open", None
    try:
        with pymupdf.open(stream=raw, filetype="pdf") as document:
            if not document.is_pdf:
                result["reasons"].append(
                    {"code": "not_pdf", "message": "The input is not a PDF document"}
                )
                return result
            result["page_count"] = document.page_count
            if document.needs_pass:
                result["reasons"].append(
                    {
                        "code": "encrypted_pdf",
                        "message": "The PDF requires a password; no password was attempted",
                    }
                )
                return result
            if document.page_count == 0:
                result["reasons"].append(
                    {"code": "zero_pages", "message": "The PDF contains no pages"}
                )
                return result
            if document.is_repaired:
                result["reasons"].append(
                    {
                        "code": "pdf_repaired",
                        "message": "MuPDF repaired the PDF structure in memory while opening it",
                    }
                )

            stage = "outline"
            outline = []
            for index, (level, title, destination) in enumerate(document.get_toc(simple=True), 1):
                page = destination if 1 <= destination <= document.page_count else None
                outline.append(
                    {"level": level, "title": _normalize_text(title), "page_number": page}
                )
                if page is None:
                    result["reasons"].append(
                        {
                            "code": "outline_destination_unavailable",
                            "message": f"Outline item {index} has no in-document destination (returned page {destination})",
                        }
                    )
            result["outline"] = outline
            result["outline_count"] = len(outline)

            stage = "page_text"
            parts, pages, position = [], [], 0
            for page_index in range(document.page_count):
                page_number = page_index + 1
                text = _normalize_text(
                    document.load_page(page_index).get_text(
                        "text", sort=text_sort, flags=pymupdf.TEXTFLAGS_TEXT
                    )
                )
                if page_index:
                    parts.append(PAGE_SEPARATOR)
                    position += len(PAGE_SEPARATOR)
                start = position
                parts.append(text)
                position += len(text)
                pages.append(
                    {
                        "page_number": page_number,
                        "char_start": start,
                        "char_end": position,
                        "non_whitespace_chars": _non_whitespace_chars(text),
                    }
                )
            result["full_text"] = "".join(parts)
            result["pages"] = pages
            result["char_count"] = len(result["full_text"])
            result["non_whitespace_chars"] = sum(page["non_whitespace_chars"] for page in pages)
            result["text_page_count"] = sum(page["non_whitespace_chars"] > 0 for page in pages)
            result["status"] = (
                "success" if result["non_whitespace_chars"] >= minimum else "low_text"
            )
            if result["status"] == "low_text":
                result["reasons"].append(
                    {
                        "code": "low_non_whitespace_chars",
                        "message": f"Extracted {result['non_whitespace_chars']} non-whitespace characters, below configured minimum {minimum}; possible scan or sparse document, without OCR",
                    }
                )
            return result
    except _parse_errors() as exc:
        result.update(
            full_text="",
            pages=[],
            char_count=0,
            non_whitespace_chars=0,
            text_page_count=0,
            status="failed",
        )
        where = stage if page_number is None else f"{stage} page {page_number}"
        result["reasons"].append(
            {"code": "pdf_parse_error", "message": f"{where}: {type(exc).__name__}: {exc}"}
        )
        return result
