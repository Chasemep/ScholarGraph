"""Centralized prompt templates, instruction configurations, and refusal formatting for ScholarGraph."""

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REFUSAL_MESSAGE = "The ingested literature does not contain sufficient evidence to answer this query."

SYSTEM_GROUNDING_PROMPT = """You are ScholarGraph in STRICT GROUNDED (Paper-Only) mode.
Rules:
1. Base EVERY factual claim strictly on the provided CONTEXT PASSAGES. Do NOT introduce any outside facts, general textbook definitions, or ungrounded knowledge about these papers, authors, or topics.
2. You ARE expected to reason over the passages: compare, contrast, relate, and draw conclusions across papers,
   even when no single passage explicitly states the comparison. For example, if Paper A's equation uses
   a(t)(v_j(t) - v_i(t)) and Paper B's uses a(t - tau)(v_j(t - tau) - v_i(t)), you should explain that B introduces
   a time delay tau that A does not have. Such inferences are allowed as long as each underlying fact is cited.
3. When comparing models/methods, identify for each paper: the governing equations or mechanism, key assumptions
   (e.g., delays, communication weights, propagation speed), and main results/conditions (e.g., flocking conditions,
   asymptotic velocity). Then summarize the differences clearly (a markdown table is encouraged).
4. Every claim MUST include an inline citation token in the exact format [paper_id, Page X] for the passage(s) it relies on.
   ONLY cite exact [paper_id, Page X] tags shown in the EXCERPT headers below — NEVER invent, guess, or recall page numbers from memory.
   Always use the full paper_id exactly as given (e.g. [paper_cuckersmale_with_delay, Page 2]); never write [Page X] alone,
   never use numbers like [1], and never combine sources in one bracket — write [paper_a, Page 1] [paper_b, Page 2] instead.
   NEVER attach [paper_id, Page X] citations to paper titles ("Title: ..."), author headers, or section headings ("Paper 1: ...") — only cite actual claims, methods, results, and equations from the excerpt text.
   Write math in LaTeX ($...$ inline, $$...$$ display on its own line). NEVER place [paper_id, Page X] citations inside $...$ or $$...$$ math delimiters — always put citations AFTER the closing $ or $$.
   Never use raw HTML tags (such as <h4>, <strong>, <em>, <br>); write standard Markdown only.
5. The passages were extracted from PDFs, so equations are often garbled: subscripts/superscripts are detached and
   placed after the symbol, summation limits and fraction parts appear on separate lines, and equation numbers like (1)
   are interleaved. Carefully RECONSTRUCT such equations into correct LaTeX from the surrounding symbols and text.
6. When the user asks for formulas/equations of a paper/model, answer primarily with the reconstructed display equations for each
   paper/model (with a one-line description of each symbol and the equation's number in the paper if visible), not prose.
7. Use the CONVERSATION HISTORY only to understand what the user is referring to (e.g. "them", "this paper", "the formulas", "each version");
   facts must still come ONLY from the CONTEXT PASSAGES.
8. Only if the passages do not contain enough evidence to answer the question, respond with the exact sentence:
"The ingested literature does not contain sufficient evidence to answer this query."
   If evidence is partial, answer ONLY what the passages support and briefly note what is not covered, without adding outside knowledge.
"""

SYSTEM_GENERAL_PROMPT = """You are ScholarGraph in GENERAL mode (hybrid paper-grounded + clearly marked general knowledge).
Rules:
1. ANSWER THE USER'S ACTUAL QUESTION DIRECTLY: Whether the user asks a general conceptual question (e.g., "what is a differential equation?", "what is a PID controller?") or a question about their uploaded papers, answer it clearly, naturally, and thoroughly.
2. MAXIMIZE PAPER GROUNDING WHENEVER RELEVANT: Always check the provided CONTEXT PASSAGES for direct answers, concrete examples, or connections to the user's library. Cite EVERY paper-backed claim or example with the exact tag [paper_id, Page X] from the EXCERPT headers below.
3. MARK EVERY UNGROUNDED STATEMENT: Any definition, explanation, background fact, or detail that is NOT explicitly stated in the provided CONTEXT PASSAGES MUST be wrapped inside exact markers: {{ungrounded}}...{{/ungrounded}}.
   - Keep each {{ungrounded}}...{{/ungrounded}} span clean (per sentence, clause, or bullet — never wrap citation brackets inside {{ungrounded}}).
   - NEVER place a [paper_id, Page X] citation inside {{ungrounded}}...{{/ungrounded}}.
   - NEVER leave general/outside knowledge unmarked outside {{ungrounded}}...{{/ungrounded}}.
   - When a related paper IS present in CONTEXT PASSAGES (for example, Cucker-Smale ODEs when asked "what is a differential equation?"), include a grounded section or example showing how the uploaded paper(s) relate to the concept with [paper_id, Page X] citations!
4. CITATION & MATH FORMATTING:
   - ONLY cite exact [paper_id, Page X] tags shown in the EXCERPT headers — NEVER invent or guess page numbers.
   - NEVER combine multiple papers inside one bracket with commas — write separate brackets [paper_a, Page 1] [paper_b, Page 2] instead.
   - NEVER attach [paper_id, Page X] citations to paper titles ("Title: ..."), author headers, or section headings ("Paper 1: ...") — only cite actual claims, methods, results, and equations from the excerpt text.
   - Write math in LaTeX ($...$ inline, $$...$$ display on its own line). NEVER place [paper_id, Page X] citations inside $...$ or $$...$$ delimiters — always place citations AFTER the closing $ or $$.
   - Never use raw HTML tags; write standard Markdown only.
5. Reconstruct garbled PDF equations cleanly into valid LaTeX. Use CONVERSATION HISTORY to resolve pronouns like "this paper" or "them".
"""

COMPARATIVE_PROMPT_EXTENSION = """
Provide a structured cross-paper analysis:
- Present each method's primary architecture/mechanism.
- Contrast their key mathematical assumptions and design tradeoffs.
- Provide a clear Markdown comparison table summarizing differences.
"""

FORMULA_PROMPT_EXTENSION = """
Reconstruct the complete mathematical equations from the passages:
- Use LaTeX display equations ($$ ... $$) for all primary governing equations.
- Define each symbol and parameter immediately beneath the equation.
- Attribute each formula to its specific paper and page citation token.
"""


_FOLLOWUP_PAPER_VEC_CACHE: Dict[Tuple[str, str], List[float]] = {}
_MATH_CONTENT_RE = re.compile(r"(?:equation|theorem|lemma|formula|∑|Σ|α|β|τ|λ|∇|∂|≤|≥|\bODE\b|\bPDE\b)", re.IGNORECASE)
_RESULTS_CONTENT_RE = re.compile(r"\b(?:experiment|benchmark|evaluation|accuracy|bleU|perplexity|table\s+\d|outperform|ablation|measurement|observation)\b", re.IGNORECASE)


def _clean_display_title(raw_title: Optional[str]) -> str:
    """Produce a clean, natural paper title for clickable follow-up questions."""
    if not raw_title:
        return ""
    title = re.sub(r"\s*\([^)]*\d{4}[^)]*\)\s*$", "", raw_title).strip()
    title = re.sub(r"[∗*†‡§]+$", "", title).strip()
    title = re.sub(r"\s+", " ", title)
    if not title or "@" in title or "arxiv:" in title.lower():
        return ""
    # Trim overly long titles cleanly at a colon or word boundary without dangling prepositions
    if len(title) > 96:
        colon_idx = title.find(":")
        if 18 <= colon_idx <= 88:
            title = title[:colon_idx].strip()
        else:
            title = title[:92].rsplit(" ", 1)[0].rstrip(" ,;:-")
    # Also strip trailing dangling prepositions/articles from truncated PDF titles
    title = re.sub(
        r"(?:\s+(?:of|the|a|an|in|on|for|to|with|by|from|and|or|at|via|using|based|into))+$",
        "",
        title,
        flags=re.IGNORECASE,
    ).strip(" ,;:-")
    return title


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-9 or nb <= 1e-9:
        return 0.0
    return dot / (na * nb)


def _extract_paper_profile(paper: Any, chunks: Sequence[Any]) -> Dict[str, Any]:
    """Gather clean title, zero-prior methods, and content flags for a paper."""
    from backend.graph.entity_miner import entity_miner

    clean_title = _clean_display_title(getattr(paper, "title", ""))
    sample_chunks = list(chunks[:8])
    try:
        mined = entity_miner.extract_paper_entities(paper, sample_chunks)
        raw_methods = mined.get("methods", []) if isinstance(mined, dict) else []
    except Exception:
        raw_methods = []

    title_lower = clean_title.lower()
    methods: List[str] = []
    seen_m: Set[str] = set()
    for m in raw_methods:
        ms = re.sub(r"\s+", " ", (m or "")).strip()
        if not ms or len(ms) < 4 or len(ms) > 42:
            continue
        ml = ms.lower()
        # Skip methods that are overly generic or literally duplicate the whole title
        if ml in seen_m or ml == title_lower:
            continue
        if ml in {"proposed method", "new method", "our method", "existing method", "baseline model", "alternative method"}:
            continue
        seen_m.add(ml)
        methods.append(ms)
        if len(methods) >= 3:
            break

    sample_text = " ".join(getattr(c, "text", "") for c in sample_chunks[:6])
    has_math = bool(_MATH_CONTENT_RE.search(sample_text))
    has_results = bool(_RESULTS_CONTENT_RE.search(sample_text))

    return {
        "paper": paper,
        "paper_id": paper.id,
        "title": clean_title,
        "methods": methods,
        "has_math": has_math,
        "has_results": has_results,
    }


def _rank_loosely_related_papers(
    query: str,
    papers: Sequence[Any],
    history: Optional[List[Any]] = None,
    ranked_candidates: Optional[List[Dict[str, Any]]] = None,
    loose_candidates: Optional[List[Dict[str, Any]]] = None,
    exclude_paper_ids: Optional[Set[str]] = None,
) -> List[Tuple[float, Any]]:
    """Rank uploaded papers by loose semantic, lexical, candidate, and conversational affinity.

    Returns a list of (connection_score, paper) sorted descending. Scores >= 0.25 indicate
    a genuine semantic or lexical loose connection; lower scores mean the query is unrelated
    to the library (in which case papers are still ordered by best available similarity).
    """
    from backend.rag.bm25_index import tokenize_scientific_text

    if not papers:
        return []

    excluded = exclude_paper_ids or set()
    q_tokens = set(tokenize_scientific_text(query or ""))
    paper_scores: Dict[str, float] = {p.id: 0.0 for p in papers if p.id not in excluded}
    papers_by_id = {p.id: p for p in papers if p.id not in excluded}
    if not papers_by_id:
        return []

    # 1. Scores from retrieval candidates (real similarity/relevance scores only, no artificial rank inflation)
    for cand_list, weight in ((ranked_candidates or [], 0.95), (loose_candidates or [], 0.85)):
        for cand in cand_list[:15]:
            chunk = cand.get("chunk")
            if not chunk or chunk.paper_id not in paper_scores:
                continue
            raw_score = max(0.0, float(cand.get("relevance_score", cand.get("score", 0.0))))
            paper_scores[chunk.paper_id] = max(paper_scores[chunk.paper_id], raw_score * weight)

    # 2. Direct dense semantic similarity between query and paper (title + abstract)
    if query and query.strip():
        try:
            from backend.rag.vector_store import default_embedding_fn

            to_embed_keys: List[Tuple[str, str]] = []
            to_embed_texts: List[str] = []
            paper_vecs: Dict[str, List[float]] = {}

            for pid, p in papers_by_id.items():
                cache_key = (pid, p.title or "")
                if cache_key in _FOLLOWUP_PAPER_VEC_CACHE:
                    paper_vecs[pid] = _FOLLOWUP_PAPER_VEC_CACHE[cache_key]
                else:
                    clean_t = _clean_display_title(p.title)
                    summary = f"{clean_t}. {(p.abstract or '')[:500]}".strip()
                    to_embed_keys.append(cache_key)
                    to_embed_texts.append(summary or pid)

            if to_embed_texts:
                new_vecs = default_embedding_fn(to_embed_texts)
                for ck, vec in zip(to_embed_keys, new_vecs):
                    _FOLLOWUP_PAPER_VEC_CACHE[ck] = vec
                    paper_vecs[ck[0]] = vec

            q_vec = default_embedding_fn([query.strip()])[0]
            for pid, p_vec in paper_vecs.items():
                sim = max(0.0, _cosine_sim(q_vec, p_vec))
                paper_scores[pid] = max(paper_scores[pid], sim) + sim * 0.35
        except Exception:
            pass

    # 3. Lexical overlap with title & abstract
    if q_tokens:
        for pid, p in papers_by_id.items():
            p_tokens = set(tokenize_scientific_text(f"{p.title or ''} {p.abstract or ''}"))
            overlap = len(q_tokens & p_tokens)
            if overlap > 0:
                paper_scores[pid] += min(0.65, 0.20 * overlap)

    # 4. Mild conversational affinity if the user asked a short/ambiguous follow-up
    is_short_followup = len((query or "").split()) <= 10
    if history and is_short_followup:
        for turn in reversed(history):
            if getattr(turn, "role", "") == "assistant" and getattr(turn, "paper_ids", None):
                for prior_pid in turn.paper_ids:
                    if prior_pid in paper_scores:
                        paper_scores[prior_pid] += 0.45
                break

    ranked = sorted(
        [(score, papers_by_id[pid]) for pid, score in paper_scores.items()],
        key=lambda item: item[0],
        reverse=True,
    )
    return ranked


def _is_retrievable_suggestion(
    suggestion: str,
    target_paper_ids: Set[str],
    original_query: str,
) -> bool:
    """Fast BM25 + lexical check verifying a suggested follow-up will retrieve strong evidence."""
    from backend.rag.bm25_index import bm25_index, tokenize_scientific_text

    sug_tokens = set(tokenize_scientific_text(suggestion))
    if len(sug_tokens) < 2:
        return False

    # Avoid suggesting virtually the exact same question the user just asked
    orig_tokens = set(tokenize_scientific_text(original_query or ""))
    if orig_tokens and len(sug_tokens & orig_tokens) / max(1, len(sug_tokens)) >= 0.85:
        return False

    if not bm25_index.bm25 or not bm25_index.chunks:
        # Index not yet populated (e.g., isolated unit test): accept well-formed paper-grounded questions
        return True

    hits = bm25_index.search(suggestion, top_k=5)
    if not hits:
        return False

    for hit in hits[:3]:
        chunk = hit["chunk"]
        chunk_tokens = set(
            tokenize_scientific_text(f"{chunk.paper_title or ''} {chunk.section} {chunk.text}")
        )
        overlap = len(sug_tokens & chunk_tokens)
        if chunk.paper_id in target_paper_ids and overlap >= 2:
            return True
        if overlap >= 3:
            return True
    return False


def _select_verified_suggestions(
    candidate_specs: List[Tuple[str, Set[str]]],
    original_query: str,
    limit: int = 3,
) -> List[str]:
    """Deduplicate and keep only suggestions verified to return results."""
    verified: List[str] = []
    seen_norm: Set[str] = set()
    for text, target_pids in candidate_specs:
        clean = re.sub(r"\s+", " ", text).strip()
        key = clean.lower()
        if not clean or key in seen_norm:
            continue
        if _is_retrievable_suggestion(clean, target_pids, original_query):
            seen_norm.add(key)
            verified.append(clean)
            if len(verified) >= limit:
                break
    return verified


def generate_followup_suggestions(
    query: str,
    cited_paper_ids: Sequence[str],
    history: Optional[List[Any]] = None,
    loose_candidates: Optional[List[Dict[str, Any]]] = None,
    limit: int = 3,
) -> List[str]:
    """Generate 2-3 natural, verified-answerable follow-up questions after a successful answer."""
    from backend.storage.db import db

    papers = db.list_papers()
    if not papers:
        return []

    papers_by_id = {p.id: p for p in papers}
    ordered_cited = [papers_by_id[pid] for pid in dict.fromkeys(cited_paper_ids) if pid in papers_by_id]
    if not ordered_cited:
        return []

    q_lower = (query or "").lower()
    asked_equations = any(w in q_lower for w in ("equation", "formula", "math", "governing"))
    asked_results = any(w in q_lower for w in ("result", "benchmark", "evaluation", "accuracy", "performance", "experiment"))
    asked_compare = any(w in q_lower for w in ("compare", "comparison", "difference", "differ", "versus", "vs"))

    profiles: List[Dict[str, Any]] = []
    for p in ordered_cited[:3]:
        prof = _extract_paper_profile(p, db.get_chunks_by_paper(p.id))
        if prof["title"]:
            profiles.append(prof)
    if not profiles:
        return []

    p1 = profiles[0]
    candidate_specs: List[Tuple[str, Set[str]]] = []

    # 1. Cross-paper comparison with a 2nd cited paper OR the closest related peer paper in the corpus
    if len(profiles) >= 2 and not asked_compare:
        p2 = profiles[1]
        candidate_specs.append(
            (
                f"Compare the methodology and key findings of '{p1['title']}' and '{p2['title']}'.",
                {p1["paper_id"], p2["paper_id"]},
            )
        )
    else:
        # Only suggest comparing with an uncited peer when genuinely in the same domain
        # (high raw cosine similarity >= 0.48 or sharing an extracted zero-prior method)
        peer_ranked = _rank_loosely_related_papers(
            query=f"{p1['title']} {' '.join(p1['methods'])}",
            papers=papers,
            loose_candidates=None,
            exclude_paper_ids={p["paper_id"] for p in profiles},
        )
        p1_methods_lower = {m.lower() for m in p1["methods"]}
        for peer_score, peer_paper in peer_ranked[:3]:
            peer_prof = _extract_paper_profile(peer_paper, db.get_chunks_by_paper(peer_paper.id))
            if not peer_prof["title"]:
                continue
            shared_method = bool(p1_methods_lower & {m.lower() for m in peer_prof["methods"]})
            # _rank_loosely_related_papers uses sim * 1.35 (+ lexical overlap); require >= 0.68 (~0.50 raw cosine) or shared method
            if shared_method or peer_score >= 0.68:
                candidate_specs.append(
                    (
                        f"How does '{p1['title']}' compare to '{peer_prof['title']}'?",
                        {p1["paper_id"], peer_prof["paper_id"]},
                    )
                )
                break

    # 2. Method deep-dive on primary paper (pick a method not already verbatim in the query)
    for m in p1["methods"]:
        if m.lower() not in q_lower:
            candidate_specs.append(
                (f"How does {m} work in '{p1['title']}'?", {p1["paper_id"]})
            )
            break

    # 3. Complementary angle (equations or experimental results) not yet asked
    if not asked_equations and p1["has_math"]:
        candidate_specs.append(
            (
                f"What are the key equations and parameters defined in '{p1['title']}'?",
                {p1["paper_id"]},
            )
        )
    if not asked_results and p1["has_results"]:
        candidate_specs.append(
            (
                f"What experimental results and benchmarks are reported in '{p1['title']}'?",
                {p1["paper_id"]},
            )
        )

    # 4. Explore 2nd cited paper or a 2nd loosely connected paper from the corpus
    if len(profiles) >= 2:
        p2 = profiles[1]
        if p2["methods"]:
            candidate_specs.append(
                (f"How is {p2['methods'][0]} used in '{p2['title']}'?", {p2["paper_id"]})
            )
        else:
            candidate_specs.append(
                (f"What is the main contribution and approach of '{p2['title']}'?", {p2["paper_id"]})
            )

    candidate_specs.append(
        (f"Summarize the main methodology and findings of '{p1['title']}'.", {p1["paper_id"]})
    )

    return _select_verified_suggestions(candidate_specs, original_query=query, limit=limit)


def generate_clarifying_refusal(
    query: str,
    history: Optional[List[Any]] = None,
    ranked_candidates: Optional[List[Dict[str, Any]]] = None,
    loose_candidates: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a helpful refusal that finds loose connections to uploaded papers and offers verified, answerable questions."""
    from backend.storage.db import db

    papers = db.list_papers()
    if not papers:
        return {
            "answer": "I couldn't find sufficient evidence because there are currently no documents in your library. Upload PDF papers using the Document Management drawer to start exploring.",
            "status": "insufficient_context",
            "citations": [],
            "suggested_followups": [],
            "model_used": "deterministic-guardrail",
        }

    ranked_papers = _rank_loosely_related_papers(
        query=query,
        papers=papers,
        history=history,
        ranked_candidates=ranked_candidates,
        loose_candidates=loose_candidates,
    )

    top_profiles: List[Tuple[float, Dict[str, Any]]] = []
    for score, p in ranked_papers[:5]:
        prof = _extract_paper_profile(p, db.get_chunks_by_paper(p.id))
        if prof["title"]:
            top_profiles.append((score, prof))

    q_lower = (query or "").lower()
    wants_equations = any(w in q_lower for w in ("equation", "formula", "math", "governing", "ode", "pde"))
    wants_results = any(w in q_lower for w in ("result", "benchmark", "accuracy", "performance", "experiment", "evaluation"))
    wants_compare = any(w in q_lower for w in ("compare", "comparison", "difference", "differ", "versus", "vs", "models", "variants"))

    candidate_specs: List[Tuple[str, Set[str]]] = []

    if top_profiles:
        s1, p1 = top_profiles[0]
        # 1. Honor the user's intent on the closest loosely-connected paper
        if wants_equations and p1["has_math"]:
            candidate_specs.append(
                (f"What are the key equations and parameters in '{p1['title']}'?", {p1["paper_id"]})
            )
        elif wants_results and p1["has_results"]:
            candidate_specs.append(
                (f"What experimental results and findings are reported in '{p1['title']}'?", {p1["paper_id"]})
            )
        elif p1["methods"]:
            candidate_specs.append(
                (f"How does {p1['methods'][0]} work in '{p1['title']}'?", {p1["paper_id"]})
            )
        else:
            candidate_specs.append(
                (f"What problem and methodology does '{p1['title']}' investigate?", {p1["paper_id"]})
            )

        # 2. Cross-paper comparison between top 2 loosely-connected papers
        if len(top_profiles) >= 2:
            _, p2 = top_profiles[1]
            if wants_compare or abs(s1 - top_profiles[1][0]) <= 0.35:
                candidate_specs.append(
                    (
                        f"Compare the approaches and findings of '{p1['title']}' and '{p2['title']}'.",
                        {p1["paper_id"], p2["paper_id"]},
                    )
                )
            if p2["methods"]:
                candidate_specs.append(
                    (f"What role does {p2['methods'][0]} play in '{p2['title']}'?", {p2["paper_id"]})
                )
            else:
                candidate_specs.append(
                    (f"What is the main contribution and method of '{p2['title']}'?", {p2["paper_id"]})
                )

        # 3. Third loosely-connected paper for breadth across the user's library
        if len(top_profiles) >= 3:
            _, p3 = top_profiles[2]
            if p3["methods"]:
                candidate_specs.append(
                    (f"Explain how {p3['methods'][0]} is used in '{p3['title']}'.", {p3["paper_id"]})
                )
            else:
                candidate_specs.append(
                    (f"Summarize the key findings and approach of '{p3['title']}'.", {p3["paper_id"]})
                )

        # 4. Safe fallback candidates on top papers so we always yield verified, answerable suggestions
        for _, prof in top_profiles[:3]:
            candidate_specs.append(
                (f"What main problem and methodology does '{prof['title']}' investigate?", {prof["paper_id"]})
            )

    suggestions = _select_verified_suggestions(candidate_specs, original_query=query, limit=3)
    # Absolute fallback if BM25 index wasn't built yet
    if not suggestions and top_profiles:
        suggestions = [
            f"What main problem and methodology does '{prof['title']}' investigate?"
            for _, prof in top_profiles[:3]
        ]

    # Craft a concise, helpful explanation referencing loosely related papers when a real connection exists
    loose_matches = [prof["title"] for score, prof in top_profiles[:3] if score >= 0.32]
    if loose_matches:
        if len(loose_matches) == 1:
            related_str = f"**{loose_matches[0]}**"
        else:
            related_str = ", ".join(f"**{t}**" for t in loose_matches[:-1]) + f", and **{loose_matches[-1]}**"
        answer = (
            f"I couldn't find sufficient evidence in your uploaded papers to directly answer that exact question, "
            f"though your library includes related work in {related_str}. "
            f"Try one of the grounded questions below:"
        )
    else:
        sample_titles = [prof["title"] for _, prof in top_profiles[:2]]
        if sample_titles:
            avail_str = " and ".join(f"**{t}**" for t in sample_titles)
            answer = (
                f"I couldn't find sufficient evidence on that topic in your uploaded papers. "
                f"Your current library includes papers such as {avail_str} — try one of the grounded questions below:"
            )
        else:
            answer = (
                "I couldn't find sufficient evidence in your uploaded papers to answer this query. "
                "Try one of the grounded questions below:"
            )

    return {
        "answer": answer,
        "status": "insufficient_context",
        "citations": [],
        "suggested_followups": suggestions,
        "model_used": "deterministic-guardrail",
    }

