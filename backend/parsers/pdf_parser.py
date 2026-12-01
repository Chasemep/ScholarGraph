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


def _extract_words_from_pdfium_page(page: Any) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Extract word-level bounding boxes from a PDFium page without parsing vector graphics.

    PDFs with dense vectorized plots (e.g. cosmology/MCMC figures) can contain hundreds of
    thousands of curve/path objects that stall pure-Python pdfminer/pdfplumber parsers for
    minutes per page. PDFium extracts character Unicode codepoints and font boxes in C++
    while skipping vector drawing instructions completely.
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


def _extract_pages_words(resolved_path: Path) -> List[Tuple[float, float, List[Dict[str, Any]]]]:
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
                            pages_out.append(_extract_words_from_pdfium_page(page))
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


def _detect_and_order_columns(words: List[Dict[str, Any]], page_width: float) -> List[List[Dict[str, Any]]]:
    """Detect whether a page uses a two-column layout and return ordered visual lines.

    In two-column academic papers, words in the left column (x1 <= midpoint + margin)
    must be read top-to-bottom before words in the right column (x0 >= midpoint - margin),
    while full-width headers/titles at the top span across the midpoint.
    """
    if not words:
        return []

    full_page_lines = _group_words_into_lines(words)
    if len(words) < 40:
        return full_page_lines

    midpoint = page_width / 2.0
    gutter_tol = page_width * 0.025

    # Check if horizontal rows flow continuously across the page center (single-column layout).
    # In a single-column page, body lines have words on both sides of `midpoint` separated by
    # normal word spacing (< 9.5pt) or a word straddling the center.
    # In a two-column page, the left and right columns are separated by a vertical gutter (>= 10pt).
    continuous_center_rows = 0
    gutter_split_rows = 0

    for row in full_page_lines:
        if len(row) < 4:
            continue
        row_top = min(float(w["top"]) for w in row)
        if row_top < page_width * 0.22:
            continue
        row_min_x = min(float(w["x0"]) for w in row)
        row_max_x = max(float(w["x1"]) for w in row)
        if not (row_min_x < midpoint - page_width * 0.08 and row_max_x > midpoint + page_width * 0.08):
            continue

        # Check words around the center region [midpoint - 25pt, midpoint + 25pt]
        straddles_center = any(
            float(w["x0"]) < midpoint - 1.5 and float(w["x1"]) > midpoint + 1.5
            for w in row
        )
        if straddles_center:
            continuous_center_rows += 1
            continue

        # Find the gap between consecutive words that crosses midpoint
        center_gap = None
        for idx in range(len(row) - 1):
            w_left = row[idx]
            w_right = row[idx + 1]
            if float(w_left["x1"]) <= midpoint + gutter_tol and float(w_right["x0"]) >= midpoint - gutter_tol:
                center_gap = float(w_right["x0"]) - float(w_left["x1"])
                break

        if center_gap is not None:
            if center_gap < max(9.5, page_width * 0.017):
                continuous_center_rows += 1
            else:
                gutter_split_rows += 1

    # If multiple body lines flow continuously across the midpoint with normal word spacing,
    # the page is single-column.
    if continuous_center_rows >= 3 and continuous_center_rows >= gutter_split_rows:
        return full_page_lines

    header_words: List[Dict[str, Any]] = []
    left_words: List[Dict[str, Any]] = []
    right_words: List[Dict[str, Any]] = []
    spanning_words: List[Dict[str, Any]] = []

    for w in words:
        x0 = float(w["x0"])
        x1 = float(w["x1"])
        top = float(w["top"])

        if x1 <= midpoint + gutter_tol:
            left_words.append(w)
        elif x0 >= midpoint - gutter_tol:
            right_words.append(w)
        else:
            if top < page_width * 0.28:
                header_words.append(w)
            else:
                spanning_words.append(w)

    total = len(words)
    is_two_column = (
        total >= 40
        and len(left_words) >= total * 0.20
        and len(right_words) >= total * 0.20
        and len(spanning_words) <= total * 0.12
        and gutter_split_rows >= 2
    )

    if is_two_column:
        for sw in spanning_words:
            center_x = (float(sw["x0"]) + float(sw["x1"])) / 2.0
            if center_x <= midpoint:
                left_words.append(sw)
            else:
                right_words.append(sw)

        lines: List[List[Dict[str, Any]]] = []
        lines.extend(_group_words_into_lines(header_words))
        lines.extend(_group_words_into_lines(left_words))
        lines.extend(_group_words_into_lines(right_words))
        return lines

    return full_page_lines


def _group_words_into_lines(words: List[Dict[str, Any]], y_tol: float = 4.5) -> List[List[Dict[str, Any]]]:
    """Group a list of words into top-to-bottom, left-to-right visual lines."""
    if not words:
        return []

    sorted_words = sorted(words, key=lambda w: (round(float(w["top"]) / y_tol), float(w["x0"])))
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
            # Join an immediately following continuation line if it shares the same large title font
            if best_idx + 1 < len(line_entries):
                next_txt, next_h = line_entries[best_idx + 1]
                if (
                    abs(next_h - best_h) <= max(1.5, best_h * 0.14)
                    and len(next_txt) >= 4
                    and len(title_parts[0]) + len(next_txt) <= 180
                    and not next_txt.lower().startswith(("abstract", "authors:", "by "))
                    and "@" not in next_txt
                    and categorize_section_heading(next_txt) is None
                    and not _is_valid_author_name(next_txt.split(",")[0])
                ):
                    title_parts.append(next_txt.strip("[]•\ufffd "))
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

    # Year heuristic: prioritize exact arXiv stamp (page 1 or filename) > header date > PDF CreationDate > page-1 fallback
    page1_full = "\n".join(line_strings)
    year: Optional[int] = (
        _extract_year_from_arxiv_id(page1_full)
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
        arxiv_match = re.search(r"arXiv:(\d{4}\.\d{4,5})", page1_full, flags=re.IGNORECASE)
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

        pages_data = _extract_pages_words(resolved_path)
        total_pages = len(pages_data)
        if total_pages == 0:
            raise ValueError(f"PDF '{resolved_path.name}' contains 0 pages")

        first_page_w, _, first_page_words = pages_data[0]
        first_page_lines = _detect_and_order_columns(first_page_words, first_page_w)

        paper_meta = paper_metadata_override or extract_bibliographic_metadata(
            resolved_path,
            first_page_lines,
            total_pages=total_pages,
            paper_id_override=paper_id_override,
        )

        for page_idx, (page_w, page_h, words) in enumerate(pages_data):
            page_num = page_idx + 1
            if not words:
                continue

            lines = (
                first_page_lines
                if page_idx == 0
                else _detect_and_order_columns(words, page_w)
            )

            current_block_words: List[Dict[str, Any]] = []
            current_word_count = 0
            prev_line_bottom: Optional[float] = None
            prev_line_x0: Optional[float] = None

            def _flush_chunk(block_words: List[Dict[str, Any]], sec_name: str) -> None:
                nonlocal chunk_counter
                if not block_words:
                    return
                raw_str = " ".join(str(w["text"]) for w in block_words)
                cleaned_str = clean_scientific_text(raw_str)
                word_list = cleaned_str.split()
                if len(word_list) < self.min_chunk_words:
                    return

                x0 = min(0.98, max(0.0, min(float(w["x0"]) for w in block_words) / page_w))
                y0 = min(0.98, max(0.0, min(float(w["top"]) for w in block_words) / page_h))
                x1 = min(1.0, max(float(w["x1"]) for w in block_words) / page_w)
                y1 = min(1.0, max(float(w["bottom"]) for w in block_words) / page_h)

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

            for line in lines:
                line_raw = " ".join(str(w["text"]) for w in line).strip()
                line_top = min(float(w["top"]) for w in line)
                line_bottom = max(float(w["bottom"]) for w in line)
                line_x0 = min(float(w["x0"]) for w in line)

                detected_section = categorize_section_heading(line_raw)
                if detected_section is not None:
                    _flush_chunk(current_block_words, current_section)
                    current_block_words = []
                    current_word_count = 0
                    current_section = detected_section
                    prev_line_bottom = line_bottom
                    prev_line_x0 = line_x0
                    continue

                # Detect column switch (when x0 jumps from left column to right column and y jumps upward)
                column_switched = (
                    prev_line_bottom is not None
                    and prev_line_x0 is not None
                    and (line_top < prev_line_bottom - 40.0)
                    and abs(line_x0 - prev_line_x0) > page_w * 0.25
                )
                vertical_gap = (
                    (line_top - prev_line_bottom) if prev_line_bottom is not None else 0.0
                )

                if (
                    column_switched
                    or (vertical_gap > 11.0 and current_word_count >= self.min_chunk_words)
                    or (current_word_count + len(line) > self.max_chunk_words)
                ):
                    _flush_chunk(current_block_words, current_section)
                    current_block_words = list(line)
                    current_word_count = len(line)
                else:
                    current_block_words.extend(line)
                    current_word_count += len(line)

                prev_line_bottom = line_bottom
                prev_line_x0 = line_x0

            _flush_chunk(current_block_words, current_section)

        return paper_meta, chunks


pdf_parser = HierarchicalPDFParser()

