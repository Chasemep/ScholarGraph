"""Hierarchical PDF parser and section-aware spatial chunker using pdfplumber and pypdf (T037).

Supports single-column and two-column scientific layouts, extracts bibliographic metadata,
and computes normalized paragraph bounding-box coordinates [page, x, y, width, height].
"""

import logging
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber
import pypdf

# Suppress noisy pypdf warnings on malformed PDF xref tables (e.g. "Ignoring wrong pointing object")
logging.getLogger("pypdf").setLevel(logging.ERROR)

try:
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c
except Exception:  # pragma: no cover - fallback when pypdfium2 is unavailable
    pdfium = None  # type: ignore[assignment]
    pdfium_c = None  # type: ignore[assignment]

from backend.models.paper import BoundingBox, PaperMetadata, TextChunk
from backend.parsers.text_cleaner import categorize_section_heading, clean_scientific_text
from backend.storage.file_store import file_store

# PDFium C++ internals are not thread-safe across concurrent threads in the same process.
_PDFIUM_LOCK = threading.Lock()


def _extract_words_from_pdfium_page(
    page: Any,
    rotated_out: Optional[List[str]] = None,
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Extract horizontal word-level bounding boxes from a PDFium page without parsing vector graphics.

    PDFs with dense vectorized plots (e.g. cosmology/MCMC figures) can contain hundreds of
    thousands of curve/path objects that stall pure-Python pdfminer/pdfplumber parsers for
    minutes per page. PDFium extracts character Unicode codepoints and font boxes in C++
    while skipping vector drawing instructions completely.

    Rotated margin text (such as vertical 90-degree arXiv left-margin stamps) is excluded from
    spatial body words so it never pollutes paragraph text or stretches bounding boxes into the
    left margin; its characters are optionally appended to ``rotated_out`` for year/DOI extraction.
    """
    page_w, page_h = page.get_size()
    page_w = float(page_w or 612.0)
    page_h = float(page_h or 792.0)
    origin_x, origin_y = 0.0, 0.0
    try:
        bx0, by0, bx1, by1 = page.get_bbox()
        box_w = float(bx1 - bx0)
        box_h = float(by1 - by0)
        if box_w > 0 and box_h > 0:
            origin_x = float(bx0)
            origin_y = float(by0)
            page_w, page_h = box_w, box_h
    except Exception:
        pass

    tp = page.get_textpage()
    try:
        n_chars = tp.count_chars()
        if n_chars <= 0:
            return page_w, page_h, []

        raw_tp = tp.raw
        get_unicode = pdfium_c.FPDFText_GetUnicode
        get_angle = getattr(pdfium_c, "FPDFText_GetCharAngle", None)
        get_charbox = tp.get_charbox

        words: List[Dict[str, Any]] = []
        buf_chars: List[str] = []
        min_x0 = float("inf")
        max_x1 = float("-inf")
        min_top = float("inf")
        max_bottom = float("-inf")
        prev_x1: Optional[float] = None
        prev_y_mid: Optional[float] = None

        def _flush_word() -> None:
            nonlocal buf_chars, min_x0, max_x1, min_top, max_bottom
            if buf_chars and min_x0 != float("inf"):
                words.append(
                    {
                        "text": "".join(buf_chars),
                        "x0": min_x0,
                        "x1": max_x1,
                        "top": min_top,
                        "bottom": max_bottom,
                    }
                )
            buf_chars = []
            min_x0 = float("inf")
            max_x1 = float("-inf")
            min_top = float("inf")
            max_bottom = float("-inf")

        for ci in range(n_chars):
            code = get_unicode(raw_tp, ci)
            if code == 0:
                continue
            ch = chr(code)

            # Skip rotated vertical text (e.g., arXiv left-margin stamps at ~pi/2 rad)
            if get_angle is not None:
                try:
                    angle = float(get_angle(raw_tp, ci))
                    if abs(angle) > 0.35:
                        _flush_word()
                        prev_x1 = None
                        prev_y_mid = None
                        if rotated_out is not None:
                            rotated_out.append(ch)
                        continue
                except Exception:
                    pass

            if ch.isspace() or code in (0x00A0, 0xFFFE, 0xFFFF):
                _flush_word()
                prev_x1 = None
                prev_y_mid = None
                continue

            try:
                l, b, r, t = get_charbox(ci, loose=True)
            except Exception:
                continue

            if r <= l and t <= b:
                if buf_chars:
                    buf_chars.append(ch)
                continue

            x0 = l - origin_x
            x1 = r - origin_x
            top_y = page_h - (t - origin_y)
            bot_y = page_h - (b - origin_y)
            y_mid = 0.5 * (top_y + bot_y)
            char_h = max(4.0, bot_y - top_y)

            if buf_chars and prev_x1 is not None and prev_y_mid is not None:
                if (
                    abs(y_mid - prev_y_mid) > max(4.0, char_h * 0.7)
                    or (x0 - prev_x1) > max(1.8, char_h * 0.25)
                    or x0 < prev_x1 - char_h * 2.0
                ):
                    _flush_word()

            buf_chars.append(ch)
            if x0 < min_x0:
                min_x0 = x0
            if x1 > max_x1:
                max_x1 = x1
            if top_y < min_top:
                min_top = top_y
            if bot_y > max_bottom:
                max_bottom = bot_y
            prev_x1 = x1
            prev_y_mid = y_mid

        _flush_word()
        return page_w, page_h, words
    finally:
        tp.close()


def _extract_pages_words(
    resolved_path: Path,
    page1_margin_out: Optional[List[str]] = None,
) -> List[Tuple[float, float, List[Dict[str, Any]]]]:
    """Extract (page_w, page_h, words) for every page using PDFium with pdfplumber fallback."""
    if pdfium is not None and pdfium_c is not None:
        try:
            pages_out: List[Tuple[float, float, List[Dict[str, Any]]]] = []
            with _PDFIUM_LOCK:
                doc = pdfium.PdfDocument(str(resolved_path))
                try:
                    n_pages = len(doc)
                    for idx in range(n_pages):
                        page = doc[idx]
                        try:
                            rot_buf = page1_margin_out if idx == 0 else None
                            pages_out.append(_extract_words_from_pdfium_page(page, rotated_out=rot_buf))
                        finally:
                            page.close()
                finally:
                    doc.close()
            return pages_out
        except Exception:
            pass

    pages_out = []
    with pdfplumber.open(str(resolved_path)) as pdf:
        for page in pdf.pages:
            page_w = float(page.width or 612.0)
            page_h = float(page.height or 792.0)
            words = page.extract_words(
                x_tolerance=1.5,
                y_tolerance=3.0,
                keep_blank_chars=False,
            )
            pages_out.append((page_w, page_h, words))
            try:
                page.flush_cache()
            except Exception:
                pass
    return pages_out


def _classify_horizontal_row(
    row: List[Dict[str, Any]],
    midpoint: float,
    gutter_tol: float,
    gutter_min_gap: float,
) -> str:
    """Classify a horizontal visual line as 'left', 'right', 'gutter_split', or 'spans_center'."""
    row_min_x = min(float(w["x0"]) for w in row)
    row_max_x = max(float(w["x1"]) for w in row)
    if row_max_x <= midpoint + gutter_tol:
        return "left"
    if row_min_x >= midpoint - gutter_tol:
        return "right"

    # Any single word straddling the center means this line flows continuously across the page
    if any(float(w["x0"]) < midpoint - 1.5 and float(w["x1"]) > midpoint + 1.5 for w in row):
        return "spans_center"

    # Find the horizontal gap between the rightmost left-side word and leftmost right-side word
    left_side = [w for w in row if (float(w["x0"]) + float(w["x1"])) * 0.5 <= midpoint]
    right_side = [w for w in row if (float(w["x0"]) + float(w["x1"])) * 0.5 > midpoint]
    if left_side and right_side:
        gap = min(float(w["x0"]) for w in right_side) - max(float(w["x1"]) for w in left_side)
        if gap >= gutter_min_gap:
            return "gutter_split"
    return "spans_center"


def _detect_and_order_columns_with_regions(
    words: List[Dict[str, Any]],
    page_width: float,
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Detect single- vs two-column layouts line-by-line and return (region, line_words) pairs.

    Preserves full-width headers/titles/abstracts above the two-column body intact (never slicing
    titles or full-width abstracts in half), splits two-column body rows cleanly at the gutter into
    left-column then right-column reading order, and tags every line with its layout region so
    chunking never merges across columns or full-width headers.
    """
    if not words:
        return []

    full_page_lines = _group_words_into_lines(words)
    if len(words) < 40:
        return [("body", row) for row in full_page_lines]

    midpoint = page_width / 2.0
    gutter_tol = page_width * 0.025
    gutter_min_gap = max(10.0, page_width * 0.018)

    row_kinds = [
        _classify_horizontal_row(row, midpoint, gutter_tol, gutter_min_gap)
        for row in full_page_lines
    ]

    # Count continuous vs gutter-split body rows (below top ~20% title/header area)
    body_continuous = 0
    gutter_split_rows = 0
    left_only_rows = 0
    right_only_rows = 0
    for row, kind in zip(full_page_lines, row_kinds):
        row_top = min(float(w["top"]) for w in row)
        if kind == "gutter_split" and len(row) >= 2:
            gutter_split_rows += 1
        elif kind == "left":
            left_only_rows += 1
        elif kind == "right":
            right_only_rows += 1
        elif kind == "spans_center" and len(row) >= 4 and row_top >= page_width * 0.22:
            body_continuous += 1

    # Single-column page if body lines flow continuously across center or lack a clear column gutter
    is_two_column = (
        gutter_split_rows >= 3
        and gutter_split_rows >= body_continuous
    ) or (
        gutter_split_rows >= 2
        and (left_only_rows + gutter_split_rows) >= 5
        and (right_only_rows + gutter_split_rows) >= 5
        and body_continuous <= 2
    )
    if not is_two_column:
        return [("body", row) for row in full_page_lines]

    # Find where the two-column body begins: the first cluster of >= 2 gutter-split rows within
    # 6 lines of each other (so lone page-top running headers like "Journal Name ... DOI" above a
    # full-width Title and full-width Abstract do NOT prematurely trigger column splitting!).
    first_split_idx = len(full_page_lines)
    for i, k in enumerate(row_kinds):
        if k == "gutter_split" and len(full_page_lines[i]) >= 2:
            nearby_splits = sum(
                1
                for j in range(i + 1, min(len(row_kinds), i + 7))
                if row_kinds[j] == "gutter_split" and len(full_page_lines[j]) >= 2
            )
            if nearby_splits >= 1:
                first_split_idx = i
                break
    if first_split_idx == len(full_page_lines):
        first_split_idx = next(
            (i for i, k in enumerate(row_kinds) if k == "gutter_split" and len(full_page_lines[i]) >= 2),
            len(full_page_lines),
        )
    two_col_start_idx = first_split_idx
    while two_col_start_idx > 0:
        prev_idx = two_col_start_idx - 1
        if row_kinds[prev_idx] not in ("left", "right"):
            break
        # Don't pull the trailing short line of a full-width abstract (immediately preceded by spans_center)
        # into the left column — keep it attached to the full-width header/abstract!
        if prev_idx > 0 and row_kinds[prev_idx - 1] == "spans_center":
            prev_prev_bot = max(float(w["bottom"]) for w in full_page_lines[prev_idx - 1])
            prev_top = min(float(w["top"]) for w in full_page_lines[prev_idx])
            if prev_top - prev_prev_bot <= 14.0:
                break
        prev_bot = max(float(w["bottom"]) for w in full_page_lines[prev_idx])
        next_top = min(float(w["top"]) for w in full_page_lines[two_col_start_idx])
        if next_top - prev_bot > 26.0:
            break
        two_col_start_idx = prev_idx

    header_lines: List[Tuple[str, List[Dict[str, Any]]]] = []
    left_lines: List[Tuple[str, List[Dict[str, Any]]]] = []
    right_lines: List[Tuple[str, List[Dict[str, Any]]]] = []
    spanning_lines: List[Tuple[str, List[Dict[str, Any]]]] = []

    for idx, (row, kind) in enumerate(zip(full_page_lines, row_kinds)):
        if idx < two_col_start_idx:
            header_lines.append(("header", row))
            continue

        if kind == "spans_center":
            # Keep full-width equations, tables, and captions intact rather than splitting them in half
            spanning_lines.append(("spanning", row))
        elif kind == "left":
            left_lines.append(("left", row))
        elif kind == "right":
            right_lines.append(("right", row))
        else:
            # gutter_split: split cleanly into left-column line and right-column line
            l_words = [w for w in row if (float(w["x0"]) + float(w["x1"])) * 0.5 <= midpoint]
            r_words = [w for w in row if (float(w["x0"]) + float(w["x1"])) * 0.5 > midpoint]
            if l_words:
                left_lines.append(("left", l_words))
            if r_words:
                right_lines.append(("right", r_words))

    return header_lines + left_lines + right_lines + spanning_lines


def _detect_and_order_columns(words: List[Dict[str, Any]], page_width: float) -> List[List[Dict[str, Any]]]:
    """Detect whether a page uses a two-column layout and return ordered visual lines."""
    return [line for _, line in _detect_and_order_columns_with_regions(words, page_width)]


def _group_words_into_lines(words: List[Dict[str, Any]], y_tol: float = 4.5) -> List[List[Dict[str, Any]]]:
    """Group a list of words into top-to-bottom, left-to-right visual lines."""
    if not words:
        return []

    sorted_words = sorted(words, key=lambda w: (float(w["top"]), float(w["x0"])))
    lines: List[List[Dict[str, Any]]] = []
    cur_line: List[Dict[str, Any]] = []
    cur_top: Optional[float] = None

    for w in sorted_words:
        top = float(w["top"])
        if cur_top is not None and abs(top - cur_top) > y_tol and cur_line:
            cur_line.sort(key=lambda item: float(item["x0"]))
            lines.append(cur_line)
            cur_line = [w]
            cur_top = top
        else:
            cur_line.append(w)
            if cur_top is None:
                cur_top = top

    if cur_line:
        cur_line.sort(key=lambda item: float(item["x0"]))
        lines.append(cur_line)

    return lines


_INVALID_METADATA_TITLE_TERMS = (
    "overleaf example",
    "untitled",
    "microsoft word",
    "latex",
    "draft version",
    "accepted version",
    "manuscript no",
    "report matter",
    "arxiv:",
    "doi:",
    "http://",
    "https://",
    "publications of the",
    "proceedings of the",
    "journal of ",
    "transactions on ",
    "workshop on ",
    "full author details",
)

_TITLE_BOILERPLATE_PREFIXES = (
    "arxiv:",
    "published as",
    "published in",
    "published online",
    "preprint",
    "draft version",
    "accepted version",
    "accepted for",
    "submitted to",
    "to appear in",
    "doi:",
    "received:",
    "accepted:",
    "communicated by:",
    "japan. j. math",
    "the mathematical society",
    "copyright",
    "vol.",
    "issn",
    "isbn",
    "manuscript",
    "current climate change reports",
    "publications of",
    "proceedings of",
    "european workshop",
    "international conference",
    "annual conference",
    "journal of ",
    "astronomy & astrophysics",
    "monthly notices",
    "physical review",
    "nature ",
    "science ",
    "et al.",
    "report matter",
    "corresponding author",
    "correspondence",
    "provided proper attribution",
)

_MONTH_NAMES = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
}

_INVALID_AUTHOR_TOKENS = {
    "aastex", "copyright", "author", "authors", "author(s)", "editor", "editors",
    "iitm", "correspondence", "university", "institute", "department", "laboratory",
    "college", "school", "center", "centre", "preprint", "manuscript", "draft",
    "version", "abstract", "keywords", "arxiv", "ieee", "acm", "springer", "elsevier",
    "consistent", "unknown", "overleaf", "latex", "revtex", "published", "accepted",
    "submitted", "received", "journal", "proceedings", "workshop", "conference",
}


def _is_valid_title_candidate(text: str) -> bool:
    """Return True if a line/metadata string looks like a real scientific paper title."""
    s = text.strip("[]•\ufffd ")
    if len(s) < 10 or len(s) > 220 or " " not in s:
        return False
    low = s.lower()
    if "@" in s or "http://" in low or "https://" in low or "www." in low:
        return False
    if low.endswith((".pdf", ".dvi", ".tex", ".ps", ".doc", ".docx")):
        return False
    if any(low.startswith(p) for p in _TITLE_BOILERPLATE_PREFIXES):
        return False
    if any(term in low for term in _INVALID_METADATA_TITLE_TERMS):
        return False
    # Reject pure date/month lines like "November 2024" or "April 26, 2023"
    alpha_words = [w.lower() for w in re.findall(r"[A-Za-z]+", s)]
    if not alpha_words or len(alpha_words) < 2:
        return False
    if alpha_words[0] in _MONTH_NAMES and len(alpha_words) <= 3:
        return False
    if re.match(r"^[A-Za-z.\s]+\d+,\s*\d+[\-\u2013\ufffd]\d+\s*\(\d{4}\)", s):
        return False
    if categorize_section_heading(s) is not None:
        return False
    return True


def _is_valid_author_name(raw_name: str) -> bool:
    """Reject institutions, boilerplate words, emails, and numeric tokens from author names."""
    name = re.sub(r"[\d*†‡§¶]+", "", raw_name).strip(" .,;:()[]{}•·")
    if len(name) < 3 or len(name) > 50 or "@" in name or ":" in name:
        return False
    tokens = [t.strip(".").lower() for t in name.split() if t.strip(".")]
    if not tokens or len(tokens) > 5:
        return False
    if any(t in _INVALID_AUTHOR_TOKENS for t in tokens):
        return False
    # Must contain at least one alphabetic surname >= 2 chars
    if not any(len(t) >= 2 and t.isalpha() for t in tokens):
        return False
    return True


def _extract_year_from_arxiv_id(text: str) -> Optional[int]:
    """Derive exact publication year from an arXiv identifier (e.g. 2206.11770 -> 2022, quant-ph/0105031 -> 2001)."""
    m_new = re.search(r"(?:arXiv:|_)(\d{2})(0[1-9]|1[0-2])\.\d{4,5}", text, flags=re.IGNORECASE)
    if m_new:
        yy = int(m_new.group(1))
        yr = 2000 + yy if yy <= 30 else 1900 + yy
        if 1991 <= yr <= 2030:
            return yr
    m_old = re.search(r"(?:arXiv:|/|_)(?:quant-ph|hep-th|astro-ph|cond-mat|gr-qc|math|cs)[/_](\d{2})(0[1-9]|1[0-2])\d{3}", text, flags=re.IGNORECASE)
    if m_old:
        yy = int(m_old.group(1))
        yr = 2000 + yy if yy <= 30 else 1900 + yy
        if 1991 <= yr <= 2030:
            return yr
    return None


def extract_bibliographic_metadata(
    pdf_path: Path,
    first_page_lines: List[List[Dict[str, Any]]],
    total_pages: int,
    paper_id_override: Optional[str] = None,
    page1_margin_text: str = "",
) -> PaperMetadata:
    """Extract paper title, authors, publication year, DOI, and abstract from PDF metadata & page 1."""
    pypdf_title = ""
    pypdf_author = ""
    pypdf_year: Optional[int] = None
    try:
        reader = pypdf.PdfReader(str(pdf_path))
        if reader.metadata:
            pypdf_title = (reader.metadata.title or "").strip()
            pypdf_author = (reader.metadata.author or "").strip()
            raw_date = str(
                reader.metadata.get("/CreationDate")
                or reader.metadata.get("/ModDate")
                or ""
            )
            dm = re.search(r"D:((?:199|20[0-2])\d)", raw_date)
            if dm:
                pypdf_year = int(dm.group(1))
    except Exception:
        pass

    line_entries: List[Tuple[str, float]] = []
    for line in first_page_lines:
        txt = clean_scientific_text(" ".join(w["text"] for w in line))
        if not txt:
            continue
        heights = [max(1.0, float(w["bottom"]) - float(w["top"])) for w in line]
        heights.sort()
        med_h = heights[len(heights) // 2]
        line_entries.append((txt, med_h))

    line_strings = [s for s, _ in line_entries]

    # Title heuristic: prefer valid pypdf title, else select the largest-font valid title lines on page 1
    title = ""
    title_line_idx = -1
    if _is_valid_title_candidate(pypdf_title):
        title = clean_scientific_text(pypdf_title)
    else:
        top_candidates = [
            (idx, txt, h)
            for idx, (txt, h) in enumerate(line_entries[:14])
            if _is_valid_title_candidate(txt)
        ]
        if top_candidates:
            # Prefer lines with the largest font height among top valid lines (avoids small 8pt journal banners)
            max_h = max(h for _, _, h in top_candidates)
            best_idx, best_txt, best_h = next(
                (idx, txt, h) for idx, txt, h in top_candidates if h >= max_h * 0.88
            )
            title_parts = [best_txt.strip("[]•\ufffd ")]
            title_line_idx = best_idx
            # Join up to 3 immediately following continuation lines sharing the same large title font
            for cont_offset in range(1, 4):
                if best_idx + cont_offset >= len(line_entries):
                    break
                next_txt, next_h = line_entries[best_idx + cont_offset]
                joined_so_far = " ".join(title_parts)
                if (
                    abs(next_h - best_h) <= max(1.5, best_h * 0.14)
                    and len(next_txt) >= 3
                    and len(joined_so_far) + len(next_txt) <= 200
                    and not next_txt.lower().startswith(("abstract", "authors:", "by ", "1.", "i."))
                    and "@" not in next_txt
                    and categorize_section_heading(next_txt) is None
                    and not _is_valid_author_name(next_txt.split(",")[0])
                ):
                    title_parts.append(next_txt.strip("[]•\ufffd "))
                else:
                    break
            title = " ".join(title_parts)

    if not title:
        # Clean filename stem fallback (strip trailing arXiv ID if present)
        clean_stem = re.sub(r"_(?:\d{4}\.\d{4,5}|[a-z-]+_\d{7})$", "", pdf_path.stem, flags=re.IGNORECASE)
        title = clean_stem.replace("_", " ").strip() or pdf_path.stem.replace("_", " ").title()

    # Authors heuristic (strictly filtered against boilerplate / institutions)
    authors: List[str] = []
    if pypdf_author and len(pypdf_author) > 2:
        raw_parts = [a.strip() for a in re.split(r"[,;]| and ", pypdf_author) if a.strip()]
        authors = [a for a in raw_parts if _is_valid_author_name(a)]
    if not authors:
        for line_str in line_strings[1:10]:
            if line_str.lower().startswith("authors:"):
                raw_auth = line_str.split(":", 1)[1]
                raw_auth = re.sub(r"\(\d{4}\)", "", raw_auth)
                authors = [a.strip() for a in raw_auth.split(",") if _is_valid_author_name(a)]
                if authors:
                    break
    if not authors and title_line_idx >= 0:
        for offset in (1, 2):
            if title_line_idx + offset >= len(line_strings):
                break
            candidate_auth_line = line_strings[title_line_idx + offset].strip()
            if (
                3 <= len(candidate_auth_line) <= 130
                and "@" not in candidate_auth_line
                and not candidate_auth_line.lower().startswith(("abstract", "received:", "doi:", "1.", "keywords", "draft"))
            ):
                parts = [
                    p.strip(" •·*†‡1234567890\ufffd")
                    for p in re.split(r"[,;•·\u00b7\ufffd]|\band\b", candidate_auth_line)
                ]
                valid = [p for p in parts if _is_valid_author_name(p)]
                if valid:
                    authors = valid
                    break
    if not authors:
        authors = ["Unknown Author"]

    # Year heuristic: prioritize exact arXiv stamp (page 1, rotated margin stamp, or filename) > header date > PDF CreationDate > page-1 fallback
    page1_full = "\n".join(line_strings)
    year: Optional[int] = (
        _extract_year_from_arxiv_id(page1_margin_text)
        or _extract_year_from_arxiv_id(page1_full)
        or _extract_year_from_arxiv_id(pdf_path.name)
    )
    if year is None:
        # Look for explicit date lines near top of page 1 (before Abstract)
        header_block = "\n".join(line_strings[:10])
        date_match = re.search(
            r"(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+(?:\d{1,2},?\s+)?(199\d|20[0-2]\d)",
            header_block,
            flags=re.IGNORECASE,
        )
        if date_match:
            year = int(date_match.group(1))
    if year is None and pypdf_year is not None:
        year = pypdf_year
    if year is None:
        header_years = re.findall(r"\b(199\d|20[0-2]\d)\b", "\n".join(line_strings[:8]))
        if header_years:
            year = int(header_years[0])
    if year is None:
        year_matches = re.findall(r"\b(199\d|20[0-2]\d)\b", page1_full)
        if year_matches:
            # Prefer the most recent plausible year on page 1 rather than an old historical citation
            year = max(int(y) for y in year_matches)

    # Append clean author surnames to title only when surnames are genuine person names (not boilerplate)
    if authors and authors != ["Unknown Author"]:
        surnames = [
            a.split()[-1].strip(",.")
            for a in authors[:2]
            if a.split() and _is_valid_author_name(a) and len(a.split()[-1].strip(",.")) >= 3 and a.split()[-1].strip(",.").isalpha()
        ]
        if surnames and not any(s.lower() in title.lower() for s in surnames):
            author_tag = " & ".join(surnames)
            title = f"{title} ({author_tag}{f', {year}' if year else ''})"

    doi: Optional[str] = None
    doi_match = re.search(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b", page1_full)
    if doi_match:
        doi = doi_match.group(1)
    else:
        arxiv_match = re.search(
            r"arXiv:(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})",
            f"{page1_margin_text}\n{page1_full}",
            flags=re.IGNORECASE,
        )
        if arxiv_match:
            doi = f"10.48550/arXiv.{arxiv_match.group(1)}"

    # Abstract heuristic
    abstract = ""
    abs_match = re.search(
        r"(?:Abstract[:\s—\-]*)(.+?)(?:\n\s*(?:1\.?\s+Introduction|I\.?\s+Introduction)\b|\Z)",
        page1_full,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if abs_match:
        abstract = clean_scientific_text(abs_match.group(1))[:900]
    elif len(line_strings) > 2:
        abstract = clean_scientific_text(" ".join(line_strings[2:6]))[:600]

    # Deterministic or generated paper_id
    if paper_id_override:
        paper_id = paper_id_override
    else:
        stem_slug = re.sub(r"[^a-z0-9]+", "_", pdf_path.stem.lower()).strip("_")
        paper_id = f"paper_{stem_slug[:28]}" if stem_slug else f"paper_{uuid.uuid4().hex[:8]}"

    rel_filepath = file_store.get_relative_filepath(pdf_path)

    return PaperMetadata(
        id=paper_id,
        title=title,
        authors=authors[:10],
        year=year,
        abstract=abstract or None,
        doi=doi,
        filepath=rel_filepath,
        total_pages=max(1, total_pages),
    )


_PROSE_FUNCTION_WORDS = {
    "the", "is", "are", "was", "were", "we", "our", "this", "that", "these", "those",
    "for", "with", "from", "by", "in", "of", "to", "an", "as", "can", "have", "has",
    "been", "be", "which", "not", "but", "here", "show", "shows", "present", "propose",
    "introduce", "demonstrate", "study", "find", "describe", "consider", "prove",
    "where", "when", "that", "into", "between", "such", "also", "more", "than", "their",
}

_PAGE1_BANNER_PHRASES = (
    "provided proper attribution",
    "grants permission to reproduce",
    "reproduce the tables and figures",
    "journalistic or scholarly works",
    "all rights reserved",
    "the astrophysical journal letters",
    "published by the american astronomical",
    "creative commons attribution",
    "contents lists available",
    "sciencedirect",
    "astronomy & astrophysics manuscript no.",
    "physical review letters",
    "selected for a viewpoint",
    "see the end matter for the full list",
    "a r t i c l e i n f o",
    "journal homepage",
    "communicated by:",
)

_AFFILIATION_TERMS = (
    "university", "institute", "institut", "department", "departement", "laboratory",
    "labs", "collaboration", "observatory", "college of", "school of", "center for",
    "centre for", "google brain", "google research", "microsoft", "bell labs",
    "received:", "accepted:", "published online", "(received", "dated:",
)

_MATH_EXPR_RE = re.compile(r"(=|\bdt\b|∑|Σ|α|β|τ|ξ|σ|ψ|≤|≥|\(\d{1,2}\))")


def _count_genuine_prose_sentences(text: str) -> int:
    """Count genuine punctuated prose sentences, excluding period-less titles and author initials."""
    if not text:
        return 0
    # Strip dotted initials/abbreviations (e.g. "B. P. Abbott", "et al.", "J. Math.")
    normalized = re.sub(r"\b(?:[A-Z]\.|et\s+al\.|No\.|Vol\.|Fig\.|Eq\.|Dr\.|Prof\.|St\.)", "", text)
    # Require explicit sentence-ending punctuation [.!?]
    matches = re.findall(r"[^.!?]{25,}[.!?](?=\s|$)", normalized)
    count = 0
    for seg in matches:
        tokens = re.findall(r"[A-Za-z]+", seg)
        if len(tokens) < 8:
            continue
        lower_tokens = [t for t in tokens if t.islower()]
        func_hits = sum(1 for t in lower_tokens if t in _PROSE_FUNCTION_WORDS)
        # Genuine prose has a healthy proportion of lowercase words and function words
        if func_hits >= 2 and (len(lower_tokens) / max(1, len(tokens))) >= 0.45:
            count += 1
    return count


def _is_header_block_so_far(
    block_words: List[Dict[str, Any]],
    page_h: float,
    paper_title: str,
) -> bool:
    """Return True only if accumulated Page-1 words look like a Title/Author/Affiliation header (not Abstract line 1)."""
    if not block_words:
        return False
    min_y_ratio = min(float(w["top"]) for w in block_words) / max(1.0, page_h)
    if min_y_ratio >= 0.28:
        return False
    raw = " ".join(str(w["text"]) for w in block_words)
    tl = raw.lower()
    if any(b in tl for b in _PAGE1_BANNER_PHRASES):
        return True
    if "@" in tl or any(term in tl for term in _AFFILIATION_TERMS):
        return True
    base_title = re.sub(r"\s*\([^)]*\d{4}[^)]*\)\s*$", "", paper_title or "").strip().lower()
    if base_title and len(base_title) >= 12 and base_title[:20] in tl:
        return True
    if re.search(r"[∗†‡]|et\s+al\.|\b\d{1,3},\s*\d{1,3}\b", raw):
        return True
    alpha = re.findall(r"[A-Za-z]+", raw)
    if alpha and (sum(1 for t in alpha if t[0].isupper()) / len(alpha)) >= 0.45:
        return True
    return False


def _line_starts_abstract_prose(line_raw: str, paper_title: str) -> bool:
    """Detect the first line of genuine Abstract prose on Page 1 so merged title/author lines split cleanly."""
    if not line_raw:
        return False
    stripped = line_raw.strip()
    tl = stripped.lower()
    if any(b in tl for b in _PAGE1_BANNER_PHRASES):
        return False
    if re.match(r"^(?:abstract|summary)\b[:.\s—\-]*", tl):
        return True
    # Reject obvious metadata/author/date lines
    if "@" in tl or any(
        term in tl
        for term in ("received:", "accepted:", "published online", "(received", "dated:", "collaboration)", "google brain", "bell labs")
    ):
        return False
    if re.search(r"[∗†‡]|et\s+al\.|\b\d{1,3},\s*\d{1,3}\b", stripped):
        return False
    # Reject lines that start directly with an affiliation/institution header (e.g. "1Centre for...", "Department of...")
    if re.match(r"^(?:\d+\s*)?(?:department|departement|institute|institut|university|college|school|center|centre|laboratory)\b", tl):
        return False

    # Do not mistake the title itself (even if multi-line) for abstract prose
    base_title = re.sub(r"\s*\([^)]*\d{4}[^)]*\)\s*$", "", paper_title or "").strip().lower()
    if base_title and len(stripped) >= 12 and stripped[:24].lower() in base_title:
        return False

    words = re.findall(r"[A-Za-z]+", stripped)
    if len(words) < 6:
        return False
    lower_words = [w for w in words if w.islower()]
    func_hits = sum(1 for w in lower_words if w in _PROSE_FUNCTION_WORDS)
    # Must look like running lowercase prose, not Title Case or ALL CAPS
    return func_hits >= 2 and (len(lower_words) / len(words)) >= 0.42


def _is_page1_title_or_boilerplate_block(
    cleaned_text: str,
    block_words: List[Dict[str, Any]],
    page_h: float,
    paper_title: str,
) -> bool:
    """Detect pure title/author/email/permission banner blocks on Page 1 so citations highlight prose, not titles."""
    if not cleaned_text or not block_words:
        return False
    tl = cleaned_text.lower()
    words = cleaned_text.split()
    n_words = len(words)
    genuine_sents = _count_genuine_prose_sentences(cleaned_text)

    # 1. Journal banners / copyright / attribution / permission notices
    if any(b in tl for b in _PAGE1_BANNER_PHRASES) and (n_words < 65 or genuine_sents == 0):
        return True

    # 2. Page-1 author-contribution footnotes (e.g. "*Equal contribution. Listing order is random...")
    if (
        ("equal contribution" in tl or "equal technical contribution" in tl)
        and (
            "listing order" in tl
            or "work performed while" in tl
            or "corresponding author" in tl
            or tl.lstrip().startswith(("*", "∗", "†", "‡"))
        )
        and n_words < 180
    ):
        return True

    # 3. Emails / affiliation blocks without genuine prose sentences
    if tl.count("@") >= 1 and genuine_sents == 0 and n_words < 120:
        return True

    # 4. Pure Table of Contents blocks on Page 1 (e.g. "CONTENTS I. Device design 2 II. Fabrication 2")
    if re.search(r"\bcontents\b", tl) and len(re.findall(r"\b[IVX]+\.\s+[A-Z]", cleaned_text)) >= 2 and genuine_sents == 0:
        return True

    # 5. Pure Title / Author / Collaboration / Affiliation blocks with 0 genuine prose sentences
    has_math = len(_MATH_EXPR_RE.findall(cleaned_text)) >= 3
    if genuine_sents == 0 and not has_math:
        min_y_ratio = min(float(w["top"]) for w in block_words) / max(1.0, page_h)
        # Anything in the top 42% of Page 1 with zero genuine prose sentences is title/authors/banner
        if min_y_ratio < 0.42:
            return True
        # Anywhere on Page 1: massive author/collaboration/affiliation lists (e.g. Planck, LSST)
        alpha_tokens = re.findall(r"[A-Za-z]+", cleaned_text)
        cap_ratio = (
            sum(1 for t in alpha_tokens if t[0].isupper()) / max(1, len(alpha_tokens))
        )
        affil_hits = sum(1 for term in _AFFILIATION_TERMS if term in tl)
        if cap_ratio >= 0.55 or affil_hits >= 2:
            return True

    return False


class HierarchicalPDFParser:
    """Parses scientific PDFs into section-labeled TextChunks with normalized bounding boxes."""

    def __init__(
        self,
        min_chunk_words: int = 12,
        target_chunk_words: int = 140,
        max_chunk_words: int = 210,
    ) -> None:
        self.min_chunk_words = min_chunk_words
        self.target_chunk_words = target_chunk_words
        self.max_chunk_words = max_chunk_words

    def parse_pdf(
        self,
        pdf_path: Path,
        paper_metadata_override: Optional[PaperMetadata] = None,
        paper_id_override: Optional[str] = None,
    ) -> Tuple[PaperMetadata, List[TextChunk]]:
        """Parse a PDF document and return (PaperMetadata, List[TextChunk])."""
        resolved_path = Path(pdf_path).resolve()
        if not resolved_path.exists():
            raise FileNotFoundError(f"PDF file not found: {resolved_path}")

        chunks: List[TextChunk] = []
        chunk_counter = 0
        current_section = "Abstract"

        page1_margin_chars: List[str] = []
        pages_data = _extract_pages_words(resolved_path, page1_margin_out=page1_margin_chars)
        total_pages = len(pages_data)
        if total_pages == 0:
            raise ValueError(f"PDF '{resolved_path.name}' contains 0 pages")

        first_page_w, _, first_page_words = pages_data[0]
        first_page_region_lines = _detect_and_order_columns_with_regions(first_page_words, first_page_w)
        first_page_lines = [line for _, line in first_page_region_lines]

        paper_meta = paper_metadata_override or extract_bibliographic_metadata(
            resolved_path,
            first_page_lines,
            total_pages=total_pages,
            paper_id_override=paper_id_override,
            page1_margin_text="".join(page1_margin_chars),
        )

        for page_idx, (page_w, page_h, words) in enumerate(pages_data):
            page_num = page_idx + 1
            if not words:
                continue

            region_lines = (
                first_page_region_lines
                if page_idx == 0
                else _detect_and_order_columns_with_regions(words, page_w)
            )

            current_block_words: List[Dict[str, Any]] = []
            current_word_count = 0
            block_has_prose_start = False
            prev_line_bottom: Optional[float] = None
            prev_line_x0: Optional[float] = None
            prev_region: Optional[str] = None

            def _flush_chunk(block_words: List[Dict[str, Any]], sec_name: str) -> None:
                nonlocal chunk_counter
                if not block_words:
                    return
                raw_str = " ".join(str(w["text"]) for w in block_words)
                cleaned_str = clean_scientific_text(raw_str)
                word_list = cleaned_str.split()
                if len(word_list) < self.min_chunk_words:
                    return

                # Skip pure Page-1 title/author/permission banners so citations highlight actual content
                if page_num == 1 and _is_page1_title_or_boilerplate_block(
                    cleaned_str, block_words, page_h, paper_meta.title
                ):
                    return

                # Compute tight bbox from spatially contiguous words (reject stray vertical outliers > 48pt away)
                bbox_words = block_words
                if len(block_words) >= 8:
                    tops = sorted(float(w["top"]) for w in block_words)
                    # Trim any isolated top/bottom outlier separated by > 48pt from its neighbor
                    low_cut = tops[0]
                    for ti in range(min(3, len(tops) - 1)):
                        if tops[ti + 1] - tops[ti] > 48.0:
                            low_cut = tops[ti + 1]
                    high_cut = tops[-1]
                    for ti in range(len(tops) - 1, max(len(tops) - 4, 0), -1):
                        if tops[ti] - tops[ti - 1] > 48.0:
                            high_cut = tops[ti - 1]
                    filtered = [w for w in block_words if low_cut - 1.0 <= float(w["top"]) <= high_cut + 1.0]
                    if len(filtered) >= max(4, len(block_words) // 2):
                        bbox_words = filtered

                x0 = min(0.98, max(0.0, min(float(w["x0"]) for w in bbox_words) / page_w))
                y0 = min(0.98, max(0.0, min(float(w["top"]) for w in bbox_words) / page_h))
                x1 = min(1.0, max(float(w["x1"]) for w in bbox_words) / page_w)
                y1 = min(1.0, max(float(w["bottom"]) for w in bbox_words) / page_h)

                x0_val = round(x0, 4)
                y0_val = round(y0, 4)
                width_val = max(0.02, min(round(1.0 - x0_val, 4), round(max(0.02, x1 - x0), 4)))
                height_val = max(0.02, min(round(1.0 - y0_val, 4), round(max(0.02, y1 - y0), 4)))

                chunks.append(
                    TextChunk(
                        id=f"{paper_meta.id}_c{chunk_counter}",
                        paper_id=paper_meta.id,
                        paper_title=paper_meta.title,
                        section=sec_name,
                        page_number=page_num,
                        bbox=BoundingBox(
                            page=page_num,
                            x=x0_val,
                            y=y0_val,
                            width=width_val,
                            height=height_val,
                        ),
                        text=cleaned_str,
                        token_count=max(1, len(word_list)),
                    )
                )
                chunk_counter += 1

            for region, line in region_lines:
                line_raw = " ".join(str(w["text"]) for w in line).strip()
                line_top = min(float(w["top"]) for w in line)
                line_bottom = max(float(w["bottom"]) for w in line)
                line_x0 = min(float(w["x0"]) for w in line)

                detected_section = categorize_section_heading(line_raw)
                if detected_section is not None:
                    _flush_chunk(current_block_words, current_section)
                    current_block_words = []
                    current_word_count = 0
                    block_has_prose_start = False
                    current_section = detected_section
                    prev_line_bottom = line_bottom
                    prev_line_x0 = line_x0
                    prev_region = region
                    continue

                region_changed = prev_region is not None and region != prev_region
                vertical_gap = (
                    (line_top - prev_line_bottom) if prev_line_bottom is not None else 0.0
                )
                # Split merged Page-1 Title/Author/Affiliation headers away from the first line of the Abstract
                line_is_abstract_prose = (
                    page_num == 1
                    and current_section == "Abstract"
                    and (line_top / max(1.0, page_h)) < 0.48
                    and _line_starts_abstract_prose(line_raw, paper_meta.title)
                )
                header_to_abstract_break = (
                    bool(current_block_words)
                    and not block_has_prose_start
                    and line_is_abstract_prose
                    and _is_header_block_so_far(current_block_words, page_h, paper_meta.title)
                )
                # Unconditionally break on column/region switches, upward jumps, or large whitespace/figure gaps
                hard_layout_break = (
                    region_changed
                    or header_to_abstract_break
                    or vertical_gap < -15.0
                    or vertical_gap > 20.0
                )
                # Prefer breaking at a sentence boundary once past target_chunk_words so paragraphs aren't sliced mid-sentence
                prev_ends_sentence = (
                    bool(current_block_words)
                    and str(current_block_words[-1].get("text", "")).rstrip("\"'”’)]").endswith((".", "!", "?"))
                )
                size_break = (
                    (current_word_count >= self.target_chunk_words and prev_ends_sentence)
                    or (current_word_count + len(line) > self.max_chunk_words)
                )

                if (
                    hard_layout_break
                    or (vertical_gap > 11.0 and current_word_count >= self.min_chunk_words)
                    or size_break
                ):
                    _flush_chunk(current_block_words, current_section)
                    current_block_words = list(line)
                    current_word_count = len(line)
                    block_has_prose_start = line_is_abstract_prose
                else:
                    if not current_block_words:
                        block_has_prose_start = line_is_abstract_prose
                    current_block_words.extend(line)
                    current_word_count += len(line)

                prev_line_bottom = line_bottom
                prev_line_x0 = line_x0
                prev_region = region

            _flush_chunk(current_block_words, current_section)

        return paper_meta, chunks


pdf_parser = HierarchicalPDFParser()

