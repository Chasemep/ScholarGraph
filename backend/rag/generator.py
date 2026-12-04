"""Strict context-constrained synthesis generator with Gemini API & deterministic extractive fallback."""

import difflib
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
import httpx

from backend.config import settings
from backend.core.prompts import (
    COMPARATIVE_PROMPT_EXTENSION,
    FORMULA_PROMPT_EXTENSION,
    REFUSAL_MESSAGE,
    SYSTEM_GENERAL_PROMPT,
    SYSTEM_GROUNDING_PROMPT,
    generate_clarifying_refusal,
    generate_followup_suggestions,
)
from backend.models.paper import TextChunk
from backend.models.rag import CitationToken
from backend.rag.bm25_index import tokenize_scientific_text


def _has_query_overlap(query: str, ranked_candidates: List[Dict[str, Any]]) -> bool:
    """Verify whether the top retrieved candidates share meaningful domain overlap with the query."""
    if not ranked_candidates:
        return False

    query_tokens = set(tokenize_scientific_text(query))
    if not query_tokens:
        return False

    min_overlap = 2 if len(query_tokens) >= 3 else 1

    for cand in ranked_candidates[:5]:
        chunk: TextChunk = cand["chunk"]
        chunk_tokens = set(
            tokenize_scientific_text(f"{chunk.paper_title or ''} {chunk.section} {chunk.text}")
        )
        overlap = query_tokens.intersection(chunk_tokens)
        # Also allow close fuzzy token matches for minor typos (e.g. "idenitication" -> "identification")
        fuzzy_hits = 0
        if len(overlap) < min_overlap:
            for qt in query_tokens - overlap:
                if len(qt) >= 5 and any(
                    abs(len(qt) - len(ct)) <= 2 and difflib.SequenceMatcher(None, qt, ct).ratio() >= 0.80
                    for ct in chunk_tokens
                ):
                    fuzzy_hits += 1
        effective_overlap = len(overlap) + fuzzy_hits
        score = float(cand.get("relevance_score", 0.0))
        if effective_overlap >= min_overlap and score >= settings.min_relevance_threshold:
            return True
        if effective_overlap >= 1 and score >= (settings.min_relevance_threshold + 0.10):
            return True

    top_score = float(ranked_candidates[0].get("relevance_score", 0.0))
    return top_score >= (settings.min_relevance_threshold + 0.30)


def build_citation_tokens(ranked_candidates: List[Dict[str, Any]]) -> List[CitationToken]:
    """Convert ranked candidate dicts into validated CitationToken objects."""
    citations: List[CitationToken] = []
    for cand in ranked_candidates:
        chunk: TextChunk = cand["chunk"]
        score = float(cand.get("relevance_score", 0.0))
        snippet = chunk.text[:240].strip() + ("..." if len(chunk.text) > 240 else "")
        citations.append(
            CitationToken(
                paper_id=chunk.paper_id,
                paper_title=chunk.paper_title or chunk.paper_id,
                page=chunk.page_number,
                bbox=chunk.bbox,
                chunk_id=chunk.id,
                section=chunk.section,
                snippet=snippet,
                relevance_score=round(max(0.0, min(1.0, score)), 4),
            )
        )
    return citations


def extractive_fallback_synthesis(
    query: str,
    ranked_candidates: List[Dict[str, Any]],
) -> str:
    """Deterministic, 100% grounded extractive synthesis when LLM API is unavailable or disabled."""
    query_tokens = set(tokenize_scientific_text(query))
    synthesized_sentences: List[str] = []
    seen_sentences: set[str] = set()

    for cand in ranked_candidates:
        chunk: TextChunk = cand["chunk"]
        raw_sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", chunk.text.strip())
            if len(s.strip()) > 20
        ]
        if not raw_sentences:
            raw_sentences = [chunk.text.strip()]

        scored_sents: List[Tuple[int, str]] = []
        for s in raw_sentences:
            s_tokens = set(tokenize_scientific_text(s))
            overlap_count = len(query_tokens.intersection(s_tokens))
            scored_sents.append((overlap_count, s))

        scored_sents.sort(key=lambda x: x[0], reverse=True)
        if not scored_sents or scored_sents[0][0] == 0:
            continue
        best_sent = scored_sents[0][1].rstrip(".")
        norm_key = best_sent.lower()
        if norm_key in seen_sentences:
            continue
        seen_sentences.add(norm_key)

        citation_badge = f"[{chunk.paper_id}, Page {chunk.page_number}]"
        synthesized_sentences.append(f"{best_sent} {citation_badge}.")
        if len(synthesized_sentences) >= 4:
            break

    if not synthesized_sentences:
        return REFUSAL_MESSAGE

    return " ".join(synthesized_sentences)


def _repair_bare_page_citations(text: str, valid_paper_ids: set) -> str:
    """Attach a paper_id to bare "[Page N]" tokens so every citation is clickable.

    - In markdown tables, the paper is taken from the column header (e.g. "Finite Speed [paper_paper1]").
    - Elsewhere, the most recent paper_id mentioned earlier in the same line/paragraph is used.
    """
    if "[Page" not in text and "[p." not in text:
        return text

    bare_re = re.compile(r"\[(?:Pages?|p\.?)\s*(\d+(?:\s*[-–,]\s*\d+)*)\]", re.IGNORECASE)
    pid_re = re.compile(r"(paper_[\w-]+)")
    lines = text.split("\n")
    header_cols: Optional[List[Optional[str]]] = None
    last_pid: Optional[str] = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            last_pid = None
            header_cols = None if not stripped.startswith("|") else header_cols
            continue

        if stripped.startswith("|"):
            cells = stripped.strip("|").split("|")
            if header_cols is None:
                header_cols = []
                for cell in cells:
                    m = pid_re.search(cell)
                    header_cols.append(m.group(1) if m and m.group(1) in valid_paper_ids else None)
                continue
            new_cells = []
            for col, cell in enumerate(cells):
                col_pid = header_cols[col] if col < len(header_cols) else None
                if col_pid:
                    cell = bare_re.sub(lambda m: f"[{col_pid}, Page {m.group(1)}]", cell)
                new_cells.append(cell)
            lines[i] = "|" + "|".join(new_cells) + "|"
            continue

        header_cols = None

        def _fix(m: "re.Match[str]", line_text: str = line) -> str:
            before = line_text[: m.start()]
            found = pid_re.findall(before)
            pid = next((p for p in reversed(found) if p in valid_paper_ids), None) or last_pid
            return f"[{pid}, Page {m.group(1)}]" if pid else m.group(0)

        lines[i] = bare_re.sub(_fix, line)
        found_line = [p for p in pid_re.findall(lines[i]) if p in valid_paper_ids]
        if found_line:
            last_pid = found_line[-1]

    return "\n".join(lines)


def _verify_and_repair_inline_citations(
    text: str,
    citations: List[CitationToken],
) -> Tuple[str, List[CitationToken]]:
    """Verify every inline [paper_id, Page N] tag against retrieved chunks (and SQLite fallback).

    Prevents LLMs from citing hallucinated or misread page numbers (e.g. citing Page 10
    References instead of Page 3 Model Architecture) by remapping ungrounded page numbers
    to the actual chunk containing the surrounding claim and ensuring that chunk is included
    in the returned citations list with its true bounding box.
    """
    if not text or not citations:
        return text, citations

    valid_pairs = {(c.paper_id, int(c.page)) for c in citations}
    valid_paper_ids = {c.paper_id for c in citations}
    citations_by_paper: Dict[str, List[CitationToken]] = {}
    for c in citations:
        citations_by_paper.setdefault(c.paper_id, []).append(c)

    extra_citations_by_key: Dict[Tuple[str, int, str], CitationToken] = {}
    db_chunks_cache: Dict[str, List[TextChunk]] = {}

    def _get_paper_chunks(pid: str) -> List[TextChunk]:
        if pid not in db_chunks_cache:
            try:
                from backend.storage.db import db

                db_chunks_cache[pid] = db.get_chunks_by_paper(pid)
            except Exception:
                db_chunks_cache[pid] = []
        return db_chunks_cache[pid]

    def _best_page_for_claim(pid: str, claim_context: str) -> Optional[int]:
        claim_tokens = set(tokenize_scientific_text(claim_context))
        # Also extract numeric/technical tokens (e.g. "110m", "340m", "768", "175")
        claim_nums = set(re.findall(r"\b\d+[a-zA-Z]?\b", claim_context.lower()))

        # 1. Check already-retrieved citations for this paper first
        best_cit_score = 0.0
        best_cit_page: Optional[int] = None
        for c in citations_by_paper.get(pid, []):
            c_text = f"{c.section} {c.snippet}"
            c_tokens = set(tokenize_scientific_text(c_text))
            c_nums = set(re.findall(r"\b\d+[a-zA-Z]?\b", c_text.lower()))
            score = len(claim_tokens & c_tokens) + 1.5 * len(claim_nums & c_nums)
            if score > best_cit_score:
                best_cit_score = score
                best_cit_page = int(c.page)

        # 2. Search all SQLite chunks for this paper (excluding References!) to locate exact ground truth
        best_db_score = 0.0
        best_db_chunk: Optional[TextChunk] = None
        for ch in _get_paper_chunks(pid):
            if (ch.section or "").strip().lower() == "references":
                continue
            ch_tokens = set(tokenize_scientific_text(f"{ch.section} {ch.text}"))
            ch_nums = set(re.findall(r"\b\d+[a-zA-Z]?\b", ch.text.lower()))
            score = len(claim_tokens & ch_tokens) + 1.5 * len(claim_nums & ch_nums)
            if score > best_db_score:
                best_db_score = score
                best_db_chunk = ch

        # Prefer an already-retrieved citation unless a DB chunk is a clearly stronger match
        if best_db_chunk is not None and best_db_score >= max(3.0, best_cit_score + 2.0):
            key = (best_db_chunk.paper_id, int(best_db_chunk.page_number), best_db_chunk.id)
            if key not in extra_citations_by_key and (best_db_chunk.paper_id, int(best_db_chunk.page_number)) not in valid_pairs:
                snippet = best_db_chunk.text[:240].strip() + ("..." if len(best_db_chunk.text) > 240 else "")
                extra_citations_by_key[key] = CitationToken(
                    paper_id=best_db_chunk.paper_id,
                    paper_title=best_db_chunk.paper_title or best_db_chunk.paper_id,
                    page=int(best_db_chunk.page_number),
                    bbox=best_db_chunk.bbox,
                    chunk_id=best_db_chunk.id,
                    section=best_db_chunk.section,
                    snippet=snippet,
                    relevance_score=0.75,
                )
            return int(best_db_chunk.page_number)

        if best_cit_page is not None:
            return best_cit_page
        p_cits = citations_by_paper.get(pid, [])
        return int(p_cits[0].page) if p_cits else None

    bracket_re = re.compile(r"\[([^\]]+)\]")
    part_re = re.compile(r"^\s*(paper_[\w-]+)\s*,\s*(?:Pages?|p\.?)\s*([\d\s,\-–]+)\s*$", re.IGNORECASE)

    def _replace_bracket(match: "re.Match[str]") -> str:
        inner = match.group(1)
        # Extract local surrounding sentence before this bracket as claim context
        start_pos = match.start()
        ctx_window = text[max(0, start_pos - 260) : start_pos]
        # Keep only the current line / last sentence
        ctx_window = ctx_window.split("\n")[-1]
        parts = [p.strip() for p in inner.split(";") if p.strip()]
        rebuilt: List[str] = []
        changed = False

        for part in parts:
            pm = part_re.match(part)
            if not pm:
                rebuilt.append(part)
                continue
            pid = pm.group(1)
            if pid not in valid_paper_ids:
                # Heal minor LLM typos in long paper_ids (e.g. "..._of_type" -> "..._of_deep")
                close = difflib.get_close_matches(pid, list(valid_paper_ids), n=1, cutoff=0.72)
                if close:
                    pid = close[0]
                    changed = True
                else:
                    rebuilt.append(part)
                    continue
            nums = [int(n) for n in re.findall(r"\d+", pm.group(2))]
            if len(nums) == 2 and re.search(r"[-–]", pm.group(2)) and 0 <= nums[1] - nums[0] <= 10:
                nums = list(range(nums[0], nums[1] + 1))

            resolved_pages: List[int] = []
            for pnum in nums:
                if (pid, pnum) in valid_pairs:
                    if pnum not in resolved_pages:
                        resolved_pages.append(pnum)
                else:
                    changed = True
                    repaired = _best_page_for_claim(pid, ctx_window)
                    if repaired is not None and repaired not in resolved_pages:
                        resolved_pages.append(repaired)

            for rp in resolved_pages:
                rebuilt.append(f"{pid}, Page {rp}")

        if not changed:
            return match.group(0)
        return "[" + "; ".join(rebuilt) + "]" if rebuilt else ""

    repaired_text = bracket_re.sub(_replace_bracket, text)
    combined_citations = list(citations) + list(extra_citations_by_key.values())
    return repaired_text, combined_citations


def _move_citations_outside_math(text: str) -> str:
    """Move any [paper_id, Page X] or [Page X] citations out of $$...$$ and $...$ blocks so KaTeX renders cleanly."""
    if not text or "[" not in text:
        return text

    cit_token_re = re.compile(
        r"\s*\[(?:(?:paper_[\w-]+,\s*)?(?:Pages?|p\.?)\s*\d+(?:\s*[-–,]\s*(?:Pages?|p\.?)?\s*\d+)*\s*;?)+\]",
        re.IGNORECASE,
    )

    def _fix_display(match: "re.Match[str]") -> str:
        inner = match.group(1)
        found = cit_token_re.findall(inner)
        if not found:
            return match.group(0)
        clean_inner = cit_token_re.sub("", inner).strip()
        cits_str = " ".join(c.strip() for c in found)
        return f"$$\n{clean_inner}\n$$ {cits_str}"

    # Fix $$ ... $$ display math blocks first
    text = re.sub(r"\$\$([\s\S]+?)\$\$", _fix_display, text)

    def _fix_inline(match: "re.Match[str]") -> str:
        inner = match.group(1)
        found = cit_token_re.findall(inner)
        if not found:
            return match.group(0)
        clean_inner = cit_token_re.sub("", inner).strip()
        cits_str = " ".join(c.strip() for c in found)
        return f"${clean_inner}$ {cits_str}"

    # Fix single-line $ ... $ inline math blocks
    text = re.sub(r"(?<!\$)\$([^$\n]+?)\$(?!\$)", _fix_inline, text)
    return text


class GroundedGenerator:
    """Executes strictly grounded answer synthesis with zero-hallucination guardrails."""

    def __init__(
        self,
        llm_callable: Optional[Callable[[str, str, str], str]] = None,
    ) -> None:
        self._llm_callable = llm_callable

    def _call_gemini(
        self,
        prompt: str,
        api_key: str,
        system_prompt: str = SYSTEM_GROUNDING_PROMPT,
    ) -> Tuple[str, str]:
        """Invoke Google Gemini REST API with temperature=0.0 for deterministic grounded generation."""
        if self._llm_callable is not None:
            return self._llm_callable(system_prompt, prompt, api_key), settings.gemini_model

        candidate_models = [
            "gemini-flash-lite-latest",
            settings.gemini_model,
            "gemini-3-flash-preview",
        ]
        seen: set[str] = set()
        models_to_try = [m for m in candidate_models if not (m in seen or seen.add(m))]

        payload = {
            "systemInstruction": {
                "parts": [{"text": system_prompt}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 4096,
            },
        }

        last_err: Optional[Exception] = None
        with httpx.Client(timeout=15.0) as client:
            for model_name in models_to_try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                try:
                    resp = client.post(url, params={"key": api_key}, json=payload)
                    if resp.status_code == 200:
                        data = resp.json()
                        parts = (
                            data.get("candidates", [{}])[0]
                            .get("content", {})
                            .get("parts", [])
                        )
                        text_chunks = [p.get("text", "") for p in parts if "text" in p]
                        text_out = "".join(text_chunks).strip()
                        if text_out:
                            return text_out, model_name
                except Exception as exc:
                    last_err = exc
                    continue

        if last_err:
            raise last_err
        raise RuntimeError("All Gemini model endpoints failed or returned empty responses.")

    def quick_completion(self, prompt: str, api_key: str) -> str:
        """Fast, short, non-grounded completion used only for query rewriting. Returns '' on failure."""
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 120},
        }
        models = list(dict.fromkeys(["gemini-flash-lite-latest", settings.gemini_model]))
        try:
            with httpx.Client(timeout=8.0) as client:
                for model_name in models:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                    try:
                        resp = client.post(url, params={"key": api_key}, json=payload)
                    except Exception:
                        continue
                    if resp.status_code != 200:
                        continue
                    parts = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    text_out = "".join(p.get("text", "") for p in parts if "text" in p).strip()
                    if text_out:
                        return text_out.splitlines()[0]
        except Exception:
            return ""
        return ""

    def _generate_marked_ungrounded_supplement(
        self,
        query: str,
        api_key: str,
        related_titles: Optional[List[str]] = None,
    ) -> str:
        """Generate a concise general-knowledge answer wrapped cleanly in {{ungrounded}}...{{/ungrounded}}."""
        if not api_key or api_key == "LOCAL_FALLBACK":
            return ""
        rel_note = (
            f"The user's library contains papers such as: {', '.join(related_titles[:3])}. "
            if related_titles
            else ""
        )
        prompt = (
            f"{rel_note}"
            f"The user asked: \"{query}\"\n"
            "This question is not explicitly answered in the uploaded PDFs. "
            "Provide a clear, concise, helpful answer (2-4 sentences) from general knowledge, "
            "and briefly mention any loose connection to the listed papers if relevant. "
            "Do NOT include any citation brackets like [paper_id, Page X] or raw HTML tags."
        )
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 450},
        }
        models = list(dict.fromkeys(["gemini-flash-lite-latest", settings.gemini_model]))
        try:
            with httpx.Client(timeout=12.0) as client:
                for model_name in models:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                    try:
                        resp = client.post(url, params={"key": api_key}, json=payload)
                    except Exception:
                        continue
                    if resp.status_code != 200:
                        continue
                    parts = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    text_out = "".join(p.get("text", "") for p in parts if "text" in p).strip()
                    if text_out and len(text_out) >= 20:
                        # Strip any accidental citation tags or nested markers and wrap every paragraph cleanly
                        cleaned = re.sub(r"\{\{/?ungrounded\}\}", "", text_out).strip()
                        paras = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
                        return "\n\n".join(f"{{{{ungrounded}}}}{p}{{{{/ungrounded}}}}" for p in paras)
        except Exception:
            return ""
        return ""

    def _refusal_with_optional_ungrounded(
        self,
        query: str,
        history: Optional[List[Any]],
        ranked_candidates: List[Dict[str, Any]],
        loose_candidates: Optional[List[Dict[str, Any]]],
        effective_api_key: str,
        prefer_extractive: bool,
        mode: str = "grounded",
    ) -> Dict[str, Any]:
        """Build refusal with verified follow-ups; in 'general' mode also add a marked {{ungrounded}} answer."""
        refusal = generate_clarifying_refusal(
            query,
            history=history,
            ranked_candidates=ranked_candidates,
            loose_candidates=loose_candidates,
        )
        # Strict Grounded mode NEVER includes ungrounded general knowledge!
        if mode != "general":
            return refusal

        if effective_api_key and not prefer_extractive and self._llm_callable is None:
            related_titles = []
            for cand in (loose_candidates or ranked_candidates or [])[:4]:
                ch = cand.get("chunk")
                if ch and getattr(ch, "paper_title", None) and ch.paper_title not in related_titles:
                    related_titles.append(ch.paper_title)
            ungrounded_block = self._generate_marked_ungrounded_supplement(
                query=query,
                api_key=effective_api_key,
                related_titles=related_titles,
            )
            if ungrounded_block:
                refusal["answer"] = ungrounded_block
        return refusal

    def generate(
        self,
        query: str,
        ranked_candidates: List[Dict[str, Any]],
        api_key_override: Optional[str] = None,
        prefer_extractive: bool = False,
        comparative: bool = False,
        formula_mode: bool = False,
        history: Optional[List[Any]] = None,
        retrieval_query: Optional[str] = None,
        loose_candidates: Optional[List[Dict[str, Any]]] = None,
        partial_grounding: bool = False,
        mode: str = "grounded",
    ) -> Dict[str, Any]:
        """Generate an answer in 'grounded' (paper-only) or 'general' (hybrid with highlighted ungrounded spans) mode."""
        effective_mode = "general" if mode == "general" else "grounded"
        if api_key_override and api_key_override.strip() == "LOCAL_FALLBACK":
            prefer_extractive = True
            effective_api_key = ""
        else:
            effective_api_key = (api_key_override or settings.gemini_api_key or "").strip()

        guard_query = retrieval_query or query
        if not ranked_candidates or (not partial_grounding and not _has_query_overlap(guard_query, ranked_candidates)):
            return self._refusal_with_optional_ungrounded(
                query,
                history=history,
                ranked_candidates=ranked_candidates,
                loose_candidates=loose_candidates,
                effective_api_key=effective_api_key,
                prefer_extractive=prefer_extractive,
                mode=effective_mode,
            )

        valid_candidates = [
            c
            for c in ranked_candidates
            if float(c.get("relevance_score", 0.0)) >= settings.min_relevance_threshold
        ]
        if not valid_candidates:
            return self._refusal_with_optional_ungrounded(
                query,
                history=history,
                ranked_candidates=ranked_candidates,
                loose_candidates=loose_candidates,
                effective_api_key=effective_api_key,
                prefer_extractive=prefer_extractive,
                mode=effective_mode,
            )

        citations = build_citation_tokens(valid_candidates)

        if effective_api_key and not prefer_extractive:
            # Group passages by paper so the model can contrast papers side by side
            by_paper: Dict[str, List[TextChunk]] = {}
            for cand in valid_candidates:
                c: TextChunk = cand["chunk"]
                by_paper.setdefault(c.paper_id, []).append(c)

            context_blocks: List[str] = []
            for pid, p_chunks in by_paper.items():
                title = p_chunks[0].paper_title or pid
                block_lines = [f"=== PAPER paper_id={pid} | title={title} ==="]
                for c in sorted(p_chunks, key=lambda x: (x.page_number, x.id)):
                    block_lines.append(
                        f"EXCERPT (cite as [{c.paper_id}, Page {c.page_number}] | Section: {c.section}):\n"
                        f"{c.text}"
                    )
                context_blocks.append("\n\n".join(block_lines))

            if formula_mode:
                instruction = (
                    "Output ONLY the governing equations of each paper's model: one short heading per paper, then "
                    "the reconstructed LaTeX display equations ($$...$$ on its own line, placing the citation AFTER "
                    "the closing $$), each followed by a single compact line defining new symbols. No introduction, "
                    "no comparison table, no prose summary unless the user asked for it. Cite [paper_id, Page X] for every equation:"
                )
            elif comparative and len(by_paper) > 1:
                instruction = (
                    "Compare the papers above: describe each paper's model/approach (include its key equations "
                    "in LaTeX with citations AFTER the closing $$), then explicitly list the differences and similarities "
                    "you can infer from the passages. Cite [paper_id, Page X] for every claim:"
                )
            elif effective_mode == "general" and partial_grounding:
                instruction = (
                    "Answer the user's question directly and clearly. Wrap EVERY explanation, definition, or fact "
                    "that comes from general knowledge (not explicitly stated in the excerpts) inside "
                    "{{ungrounded}}...{{/ungrounded}} markers. Also include a grounded example or connection from "
                    "the relevant uploaded paper(s) above, citing [paper_id, Page X] (placed AFTER any closing $$):"
                )
            elif effective_mode == "general":
                instruction = (
                    "Provide a thorough, well-structured answer. Prioritize and cite [paper_id, Page X] for every "
                    "fact supported by the passages (placing citations AFTER any closing $$). If the user asks for "
                    "a general definition or background concept not explicitly stated in the passages, provide it "
                    "wrapped strictly inside {{ungrounded}}...{{/ungrounded}} markers:"
                )
            else:
                instruction = (
                    "Provide a concise, strictly grounded answer using ONLY the passages above. "
                    "Cite [paper_id, Page X] for every claim (placing citations AFTER any closing $$). "
                    "Do NOT include any outside or ungrounded knowledge:"
                )

            history_block = ""
            if history:
                lines = []
                for turn in history[-6:]:
                    content = (getattr(turn, "content", "") or "").strip()
                    if not content:
                        continue
                    role = getattr(turn, "role", "user").upper()
                    lines.append(f"{role}: {content[:700]}")
                if lines:
                    history_block = "CONVERSATION HISTORY (for reference resolution only):\n" + "\n".join(lines) + "\n\n"

            resolved = (
                f"\n(Interpreted in context as: {retrieval_query})"
                if retrieval_query and retrieval_query.strip() != query.strip()
                else ""
            )
            user_prompt = (
                history_block
                + f"CONTEXT PASSAGES ({len(by_paper)} papers):\n\n"
                + "\n\n".join(context_blocks)
                + f"\n\nUSER QUESTION: {query}{resolved}\n\n"
                + instruction
            )
            active_system_prompt = (
                SYSTEM_GENERAL_PROMPT if effective_mode == "general" else SYSTEM_GROUNDING_PROMPT
            )
            try:
                llm_text, used_model_name = self._call_gemini(
                    user_prompt,
                    effective_api_key,
                    system_prompt=active_system_prompt,
                )
                llm_lower = llm_text.lower()
                is_refusal = (
                    "insufficient evidence" in llm_lower
                    or "does not contain sufficient" in llm_lower
                    or "couldn't find relevant information" in llm_lower
                )
                if is_refusal:
                    top_score = float(valid_candidates[0].get("relevance_score", 0.0)) if valid_candidates else 0.0
                    if top_score < (settings.min_relevance_threshold + 0.25) or effective_mode == "grounded":
                        clarification = self._refusal_with_optional_ungrounded(
                            query,
                            history=history,
                            ranked_candidates=valid_candidates,
                            loose_candidates=loose_candidates,
                            effective_api_key=effective_api_key,
                            prefer_extractive=prefer_extractive,
                            mode=effective_mode,
                        )
                        clarification["model_used"] = used_model_name
                        return clarification
                    # Strong evidence present in valid candidates; proceed to extractive synthesis fallback
                valid_paper_ids = {c.paper_id for c in citations}
                has_valid_citation = any(pid in llm_text for pid in valid_paper_ids)
                has_ungrounded_block = "{{ungrounded}}" in llm_text.lower()
                if llm_text and (has_valid_citation or (effective_mode == "general" and has_ungrounded_block)):
                    if effective_mode == "grounded":
                        # Strict grounded mode must never emit ungrounded markers
                        llm_text = re.sub(r"\{\{/?ungrounded\}\}", "", llm_text)
                    llm_text = _repair_bare_page_citations(llm_text, valid_paper_ids)
                    llm_text, all_verified_citations = _verify_and_repair_inline_citations(llm_text, citations)
                    llm_text = _move_citations_outside_math(llm_text)
                    # Only list sources the answer actually cites (paper_id + page), not every passage sent
                    cited_pairs = set()
                    for m in re.finditer(r"\[([^\]]+)\]", llm_text):
                        for part in m.group(1).split(";"):
                            pm = re.match(r"\s*(paper_[\w-]+)\s*,\s*(?:Pages?|p\.?)\s*([\d\s,\-–]+)", part, re.I)
                            if not pm:
                                continue
                            nums = [int(n) for n in re.findall(r"\d+", pm.group(2))]
                            if len(nums) == 2 and re.search(r"[-–]", pm.group(2)):
                                nums = list(range(nums[0], nums[1] + 1))
                            for n in nums:
                                cited_pairs.add((pm.group(1), n))
                    used = [c for c in all_verified_citations if (c.paper_id, c.page) in cited_pairs]
                    final_cits = used if has_valid_citation else []
                    followups = generate_followup_suggestions(
                        query=query,
                        cited_paper_ids=[c.paper_id for c in (final_cits or all_verified_citations)],
                        history=history,
                        loose_candidates=loose_candidates,
                        limit=3,
                    )
                    return {
                        "answer": llm_text,
                        "status": "success",
                        "citations": final_cits,
                        "suggested_followups": followups,
                        "model_used": used_model_name,
                    }
            except Exception:
                pass

        extractive_answer = extractive_fallback_synthesis(query, valid_candidates)
        if "insufficient evidence" in extractive_answer.lower() or len(extractive_answer.strip()) < 30:
            return self._refusal_with_optional_ungrounded(
                query,
                history=history,
                ranked_candidates=valid_candidates,
                loose_candidates=loose_candidates,
                effective_api_key=effective_api_key,
                prefer_extractive=prefer_extractive,
                mode=effective_mode,
            )

        followups = generate_followup_suggestions(
            query=query,
            cited_paper_ids=[c.paper_id for c in citations],
            history=history,
            loose_candidates=loose_candidates,
            limit=3,
        )
        return {
            "answer": extractive_answer,
            "status": "success",
            "citations": citations,
            "suggested_followups": followups,
            "model_used": "extractive-fallback",
        }


generator = GroundedGenerator()
