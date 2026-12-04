"""Targeted Unit and Integration tests to maximize coverage beyond 85% across RAG, APIs, and Parsers."""

import pytest
from unittest.mock import MagicMock, patch
from backend.models.paper import TextChunk, BoundingBox
from backend.rag.generator import (
    GroundedGenerator,
    generator,
    generate_clarifying_refusal,
    _repair_bare_page_citations,
    extractive_fallback_synthesis,
    _has_query_overlap,
    REFUSAL_MESSAGE,
)
from backend.api.query_routes import (
    _math_density,
    _model_definition_score,
    _is_comparative_query,
    _is_formula_query,
    _is_followup_query,
    _is_boilerplate_chunk,
)
from backend.main import app
from fastapi.testclient import TestClient


def _make_dummy_chunk(chunk_id: str, paper_id: str, text: str, page: int = 1, section: str = "Methods") -> TextChunk:
    return TextChunk(
        id=chunk_id,
        paper_id=paper_id,
        page_number=page,
        text=text,
        section=section,
        bbox=BoundingBox(page=page, x=0.1, y=0.1, width=0.8, height=0.2),
        paper_title=f"Title of {paper_id}",
        token_count=len(text.split()),
    )


def test_repair_bare_page_citations():
    # Single paper preceding citation
    text = "Under [paper_vaswani2017, Page 1], the attention mechanism is computed as follows [Page 3] and also [p. 4]."
    repaired = _repair_bare_page_citations(text, {"paper_vaswani2017"})
    assert "[paper_vaswani2017, Page 3]" in repaired
    assert "[paper_vaswani2017, Page 4]" in repaired

    # Markdown table columns
    table_text = "| paper_hu2021 | paper_vaswani2017 |\n| [Page 2] | [Page 5] |"
    repaired_table = _repair_bare_page_citations(table_text, {"paper_hu2021", "paper_vaswani2017"})
    assert "[paper_hu2021, Page 2]" in repaired_table
    assert "[paper_vaswani2017, Page 5]" in repaired_table


def test_has_query_overlap():
    chunk = _make_dummy_chunk("c1", "p1", "Self-attention layer computes scaled dot product representations.")
    cand = {"chunk": chunk, "relevance_score": 0.8}

    # Meaningful overlap
    assert _has_query_overlap("How does self-attention work?", [cand]) is True

    # Empty candidate list
    assert _has_query_overlap("How does self-attention work?", []) is False

    # Empty query
    assert _has_query_overlap("", [cand]) is False

    # Irrelevant query
    irrel_chunk = _make_dummy_chunk("c2", "p2", "Ancient Mesopotamian irrigation canals and barley agriculture.")
    irrel_cand = {"chunk": irrel_chunk, "relevance_score": 0.1}
    assert _has_query_overlap("quantum cryptography key distribution", [irrel_cand]) is False


def test_generate_clarifying_refusal():
    from backend.api.query_routes import ensure_corpus_indexed
    ensure_corpus_indexed()
    # Without history: should produce concrete, executable paper-grounded questions (never meta-clarifications!)
    res = generate_clarifying_refusal("What is the difference between the models?")
    assert res["status"] == "insufficient_context"
    assert len(res["suggested_followups"]) >= 1
    for sug in res["suggested_followups"]:
        assert "which model(s)" not in sug.lower()
        assert "could you clarify" not in sug.lower()
        assert "are you following up" not in sug.lower()

    # With dummy turn history referencing an indexed paper
    dummy_turn = MagicMock()
    dummy_turn.role = "assistant"
    dummy_turn.content = "Here is info about [paper_vaswani2017, Page 1]."
    dummy_turn.paper_ids = ["paper_vaswani2017"]
    res_hist = generate_clarifying_refusal("tell me more", history=[dummy_turn])
    assert res_hist["status"] == "insufficient_context"
    assert len(res_hist["suggested_followups"]) >= 1
    assert any(
        "attention" in s.lower() or "transformer" in s.lower() or "vaswani" in s.lower()
        for s in res_hist["suggested_followups"]
    )


def test_extractive_fallback_synthesis():
    c1 = _make_dummy_chunk("c1", "paper_a", "Low rank adaptation modifies pre trained weights efficiently. It uses low rank matrix decomposition to optimize memory.", page=2)
    c2 = _make_dummy_chunk("c2", "paper_b", "Transformers employ multi-head attention. Each attention head operates in parallel.", page=5)
    candidates = [
        {"chunk": c1, "relevance_score": 0.9},
        {"chunk": c2, "relevance_score": 0.7},
    ]
    synthesis = extractive_fallback_synthesis("low rank adaptation memory", candidates)
    assert "[paper_a, Page 2]" in synthesis
    assert "Low rank adaptation" in synthesis


def test_quick_completion_and_gemini_fallback():
    gen = GroundedGenerator()

    # Quick completion success
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "rewritten query"}]}}]
    }
    with patch("httpx.Client.post", return_value=mock_resp):
        out = gen.quick_completion("test prompt", "fake_key")
        assert out == "rewritten query"

    # Quick completion failure handles gracefully
    with patch("httpx.Client.post", side_effect=Exception("network timeout")):
        out_err = gen.quick_completion("test prompt", "fake_key")
        assert out_err == ""


def test_generator_local_fallback_mode():
    gen = GroundedGenerator()
    c1 = _make_dummy_chunk("c1", "p1", "Adam optimizer computes adaptive learning rates for each parameter using first and second moments.")
    cand = {"chunk": c1, "relevance_score": 0.85}

    out = gen.generate(
        query="Adam learning rate moments",
        ranked_candidates=[cand],
        api_key_override="LOCAL_FALLBACK",
    )
    assert out["status"] == "success"
    assert out["model_used"] == "extractive-fallback"
    assert len(out["citations"]) >= 1
    assert "Adam optimizer" in out["answer"]


def test_query_route_helper_functions():
    # Math density
    math_text = "dv_i / dt = alpha / N * sum_{j=1}^N a_ij (v_j - v_i)"
    plain_text = "This is a simple textual description of neural network training without formulas."
    assert _math_density(math_text) > _math_density(plain_text)

    # Model definition score
    assert _model_definition_score(_make_dummy_chunk("c1", "p1", "The model is governed by the system of ordinary differential equations.", page=1)) > 1.5
    assert _model_definition_score(_make_dummy_chunk("c2", "p2", "We would like to thank our colleagues for discussions.", page=10)) < 0.2

    # Query intent classification
    assert _is_comparative_query("What are the differences between the 3 models?") is True
    assert _is_comparative_query("Compare ViT and ResNet architectures") is True
    assert _is_comparative_query("How does LoRA reduce memory compared to full fine-tuning?") is False

    assert _is_formula_query("What is the governing equation for velocity update?") is True
    assert _is_formula_query("Summarize the authors and contributions") is False

    # Followup query detection
    history = [MagicMock()]
    assert _is_followup_query("just the equations", history) is True
    assert _is_followup_query("what about the second one", history) is True
    assert _is_followup_query("what about the second one", []) is False

    # Boilerplate detection
    boilerplate_chunk = _make_dummy_chunk("c3", "p3", "Journal homepage: www.elsevier.com/locate/jmaa Copyright 2020 Elsevier B.V. All rights reserved.")
    assert _is_boilerplate_chunk(boilerplate_chunk) is True
    content_chunk = _make_dummy_chunk(
        "c4",
        "p4",
        "We introduce the residual learning framework to ease the training of networks that are substantially deeper than those used previously. Our explicit formulation facilitates deep representations without degradation.",
    )
    assert _is_boilerplate_chunk(content_chunk) is False


def test_api_delete_document_endpoints():
    client = TestClient(app)

    # 404 on nonexistent paper
    res_404 = client.delete("/api/documents/paper_nonexistent_test_999")
    assert res_404.status_code == 404

    # Delete existing test paper if present
    # We test deleting a temporary mock paper
    from backend.storage.db import db
    from backend.models.paper import PaperMetadata
    mock_paper = PaperMetadata(
        id="paper_temp_test_del",
        title="Temporary Paper for Deletion Test",
        authors=["Test Author"],
        year=2024,
        abstract="Test abstract",
        categories=["Computer Science"],
        subcategories=["AI"],
        doi=None,
        filepath="temp.pdf",
        total_pages=1,
        chunk_ids=["temp_c1"],
    )
    db.upsert_paper(mock_paper)
    del_res = client.delete("/api/documents/paper_temp_test_del")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert del_res.json()["paper_id"] == "paper_temp_test_del"


def test_vector_store_hnsw_reset_and_compaction_recovery():
    """Verify ChromaDB collection reset, HNSW compaction detection, and self-healing recovery."""
    import tempfile
    from pathlib import Path
    from backend.rag.vector_store import VectorStoreManager

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        vs = VectorStoreManager(
            persist_dir=Path(td),
            collection_name="test_hnsw_recovery",
            embedding_fn=lambda texts: [[0.1] * 384 for _ in texts],
        )
        assert vs.is_compaction_or_hnsw_error(
            RuntimeError("Error in compaction: Failed to apply logs to the hnsw segment writer")
        )
        assert vs.is_compaction_or_hnsw_error(ValueError("unrelated parse error")) is False

        chunks = [
            _make_dummy_chunk(f"p1_c{i}", "p1", f"Transformer self-attention layer block {i}.", page=1)
            for i in range(4)
        ]
        assert vs.index_chunks(chunks) == 4
        assert vs.count() == 4

        # Reset collection cleanly
        vs.reset_collection()
        assert vs.count() == 0

        # Recover and re-index all chunks
        assert vs.recover_and_reindex(chunks) == 4
        assert vs.count() == 4
        hits = vs.search("self-attention layer", top_k=2, paper_ids=["p1"])
        assert len(hits) >= 1

        # Simulate stale collection handle / HNSW error on delete_collection fallback path
        with patch.object(vs.client, "delete_collection", side_effect=RuntimeError("Error in compaction")):
            vs.reset_collection()
        assert vs.count() == 0
        assert vs.recover_and_reindex([]) == 0


def test_inline_citation_verification_math_relocation_and_chat_modes():
    """Verify _verify_and_repair_inline_citations, _move_citations_outside_math, and General vs Paper-Only modes."""
    from backend.rag.generator import (
        _move_citations_outside_math,
        _verify_and_repair_inline_citations,
    )
    from backend.models.rag import CitationToken

    # 1. Move inline citations placed inside $$...$$ and $...$ outside the delimiters
    raw_math = r"Equation: $$ \frac{dx_i}{dt} = v_i(t) [paper_a, Page 2] [paper_a, Page 3] $$ and inline $a_{ij} [paper_a, Page 4]$."
    fixed_math = _move_citations_outside_math(raw_math)
    assert "[paper_a, Page 2]" not in fixed_math.split("$$")[1]
    assert "$$ [paper_a, Page 2] [paper_a, Page 3]" in fixed_math
    assert "$a_{ij}$ [paper_a, Page 4]" in fixed_math

    # 2. Verify & repair hallucinated page number + fuzzy paper_id typo
    cits = [
        CitationToken(
            paper_id="paper_vaswani2017",
            paper_title="Attention Is All You Need",
            page=1,
            bbox=BoundingBox(page=1, x=0.1, y=0.2, width=0.5, height=0.1),
            chunk_id="paper_vaswani2017_c0",
            section="Abstract",
            snippet="We propose the Transformer based solely on attention mechanisms.",
            relevance_score=0.9,
        )
    ]
    bad_text = "The Transformer uses attention [paper_vaswani2018, Page 99]."
    repaired, combined = _verify_and_repair_inline_citations(bad_text, cits)
    assert "paper_vaswani2017" in repaired
    assert "Page 99" not in repaired
    assert len(combined) >= 1

    # 3. General mode with mocked Gemini response containing {{ungrounded}} + paper citation
    cand = {"chunk": _make_dummy_chunk("c1", "paper_vaswani2017", "Multi-head attention computes parallel projections.", page=3), "relevance_score": 0.85}
    mock_llm_resp = MagicMock()
    mock_llm_resp.status_code = 200
    mock_llm_resp.json.return_value = {
        "candidates": [{
            "content": {
                "parts": [{
                    "text": "{{ungrounded}}A differential equation relates a function to its derivatives.{{/ungrounded}} Transformers use multi-head attention [paper_vaswani2017, Page 3]."
                }]
            }
        }]
    }
    gen = GroundedGenerator()
    with patch("httpx.Client.post", return_value=mock_llm_resp):
        gen_out = gen.generate(
            query="What is a differential equation?",
            ranked_candidates=[cand],
            api_key_override="fake_key",
            mode="general",
            partial_grounding=True,
        )
        assert gen_out["status"] == "success"
        assert "{{ungrounded}}" in gen_out["answer"]

        # Same response in strict 'grounded' mode strips {{ungrounded}} markers
        strict_out = gen.generate(
            query="How does multi-head attention work?",
            ranked_candidates=[cand],
            api_key_override="fake_key",
            mode="grounded",
        )
        assert strict_out["status"] == "success"
        assert "{{ungrounded}}" not in strict_out["answer"]

    # 4. General mode ungrounded supplement on OOS refusal vs strict Paper-Only refusal
    mock_ug_resp = MagicMock()
    mock_ug_resp.status_code = 200
    mock_ug_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "Croissants are laminated yeast pastries folded with cold butter."}]}}]
    }
    with patch("httpx.Client.post", return_value=mock_ug_resp):
        oos_general = gen.generate(
            query="How do you bake French croissants?",
            ranked_candidates=[],
            api_key_override="fake_key",
            mode="general",
        )
        assert oos_general["status"] == "insufficient_context"
        assert "{{ungrounded}}" in oos_general["answer"]

        oos_grounded = gen.generate(
            query="How do you bake French croissants?",
            ranked_candidates=[],
            api_key_override="fake_key",
            mode="grounded",
        )
        assert oos_grounded["status"] == "insufficient_context"
        assert "{{ungrounded}}" not in oos_grounded["answer"]


def test_fuzzy_paper_detection_summary_and_loose_relation_helpers():
    """Verify typo-tolerant paper matching, summary/section detection, loose evidence, and follow-up helpers."""
    from backend.api.query_routes import (
        _collect_loose_related_evidence,
        _detect_mentioned_papers,
        _detect_requested_section,
        _gather_summary_evidence,
        _is_summary_query,
    )
    from backend.core.prompts import _clean_display_title, generate_followup_suggestions
    from backend.models.paper import PaperMetadata
    from backend.parsers.pdf_parser import _is_page1_title_or_boilerplate_block

    papers = [
        PaperMetadata(
            id="paper_quadrotor_uav",
            title="System Identification and Controller Optimization of a Quadrotor Unmanned Aerial Vehicle (Wei, 2017)",
            authors=["Wei Wei"],
            year=2017,
            filepath="quad.pdf",
            total_pages=10,
        ),
        PaperMetadata(
            id="paper_brain_porn",
            title="Your Brain on Porn: Internet Pornography and the Emerging Science of Addiction (Wilson, 2019)",
            authors=["Gary Wilson"],
            year=2019,
            filepath="brain.pdf",
            total_pages=120,
        ),
    ]
    # Typo tolerance: "idenitication" -> "identification"
    assert "paper_quadrotor_uav" in _detect_mentioned_papers(
        "Summarize system idenitication and controller optimization paper", papers
    )
    assert "paper_brain_porn" in _detect_mentioned_papers("summarize Your Brain on Porn", papers)
    assert _is_summary_query("summarize this paper in more detail") is True
    assert _is_formula_query("what is a differential equation?") is False
    assert _detect_requested_section("theres literally a conclusions section") == "conclusion"
    assert _detect_requested_section("show me the experimental results") == "results"

    # Loose-related evidence promotion (realistic 2-sentence body chunk)
    pid_chunk = _make_dummy_chunk(
        "q_c1",
        "paper_quadrotor_uav",
        "The quadrotor UAV uses a dual PID controller implemented in Simulink to stabilize hover flight. Along the lateral axis, the attitude PID controller computes roll rate commands from attitude error.",
        page=5,
    )
    loose = _collect_loose_related_evidence(
        query="Explain what a PID controller is",
        bm25_hits=[{"chunk": pid_chunk, "score": 4.2}],
        vector_hits=[{"chunk": pid_chunk, "score": 0.48}],
        history_paper_ids=[],
    )
    assert len(loose) == 1 and loose[0]["chunk"].paper_id == "paper_quadrotor_uav"

    # Clean display title & Page-1 boilerplate detection
    assert _clean_display_title("ON SELF-ORGANIZED DYNAMICS WITH FINITE SPEED OF (DELAY, 2026)") == "ON SELF-ORGANIZED DYNAMICS WITH FINITE SPEED"
    assert _is_page1_title_or_boilerplate_block(
        "Provided proper attribution is provided, Google hereby grants permission to reproduce.",
        [{"top": 40.0}],
        792.0,
        "Attention Is All You Need",
    ) is True

    # Summary evidence & follow-up generation against seeded DB
    from backend.api.query_routes import ensure_corpus_indexed
    from backend.storage.db import db
    if not db.list_papers():
        ensure_corpus_indexed(force_reingest=True)
    else:
        ensure_corpus_indexed()
    summary_ev = _gather_summary_evidence("summarize attention paper", ["paper_vaswani2017"], requested_section="conclusion")
    assert len(summary_ev) >= 1
    fups = generate_followup_suggestions("How does FlashAttention work?", ["paper_dao2022"], limit=3)
    assert len(fups) >= 1


def test_page1_header_filtering_and_exact_citation_chunk_binding():
    """Verify Page-1 title/author filtering and full-text + math-aware claim-to-chunk citation selection."""
    from backend.models.rag import CitationToken
    from backend.parsers.pdf_parser import (
        _count_genuine_prose_sentences,
        _is_header_block_so_far,
        _is_page1_title_or_boilerplate_block,
        _line_starts_abstract_prose,
    )
    from backend.rag.generator import (
        _extract_focused_claim_context,
        _normalize_math_for_matching,
        _score_claim_against_chunk,
        _select_referenced_citations,
    )

    # 1. Page-1 title / author / footnote filtering
    assert _count_genuine_prose_sentences("AN IMAGE IS WORTH 16X16 WORDS: TRANSFORMERS FOR IMAGE RECOGNITION AT SCALE") == 0
    assert _count_genuine_prose_sentences("Tom B. Brown* Benjamin Mann* Nick Ryder* Melanie Subbiah*") == 0
    assert _count_genuine_prose_sentences(
        "We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers."
    ) == 1

    assert _is_page1_title_or_boilerplate_block(
        "AN IMAGE IS WORTH 16X16 WORDS: TRANSFORMERS FOR IMAGE RECOGNITION AT SCALE",
        [{"top": 80.0}],
        792.0,
        "AN IMAGE IS WORTH 16X16 WORDS: TRANSFORMERS FOR IMAGE RECOGNITION AT SCALE",
    ) is True
    assert _is_page1_title_or_boilerplate_block(
        "∗Equal contribution. Listing order is random. Jakob proposed replacing RNNs with self-attention. Work performed while at Google Brain.",
        [{"top": 600.0}],
        792.0,
        "Attention Is All You Need",
    ) is True
    assert _is_page1_title_or_boilerplate_block(
        "While the Transformer architecture has become the de-facto standard for natural language processing tasks, its applications to computer vision remain limited. We show that reliance on CNNs is not necessary.",
        [{"top": 260.0}],
        792.0,
        "AN IMAGE IS WORTH 16X16 WORDS",
    ) is False

    # Header-to-Abstract split helpers
    assert _is_header_block_so_far(
        [{"text": "Observation", "top": 65.0}, {"text": "B. P. Abbott et al.*", "top": 95.0}],
        792.0,
        "Observation of Gravitational Waves from a Binary Black Hole Merger",
    ) is True
    assert _line_starts_abstract_prose(
        "On September 14, 2015 at 09:50:45 UTC the two detectors of the Laser Interferometer Gravitational-Wave Observatory simultaneously observed a signal.",
        "Observation of Gravitational Waves from a Binary Black Hole Merger",
    ) is True
    assert _line_starts_abstract_prose(
        "1Centre for Quantum Photonics, H. H. Wills Physics Laboratory",
        "A variational eigenvalue solver on a quantum processor",
    ) is False

    # 2. Full-text prose matching (fact after char 260!) & pruning unreferenced same-page chunks
    abs_full = (
        "We introduce a new language representation model called BERT. " * 6
        + "BERT obtains new state-of-the-art results on eleven NLP tasks, including pushing the GLUE score to 80.5% (7.7% point absolute improvement)."
    )
    intro_full = (
        "In this paper, we improve the fine-tuning based approaches by proposing BERT: Bidirectional Encoder Representations from Transformers."
    )
    cit_abs = CitationToken(
        paper_id="paper_bert",
        paper_title="BERT",
        page=1,
        bbox=BoundingBox(page=1, x=0.14, y=0.29, width=0.31, height=0.35),
        chunk_id="paper_bert_c0",
        section="Abstract",
        snippet=abs_full[:260] + "...",
        match_text=abs_full,
        relevance_score=0.92,
    )
    cit_intro = CitationToken(
        paper_id="paper_bert",
        paper_title="BERT",
        page=1,
        bbox=BoundingBox(page=1, x=0.51, y=0.75, width=0.36, height=0.15),
        chunk_id="paper_bert_c1",
        section="Introduction",
        snippet=intro_full,
        match_text=intro_full,
        relevance_score=0.88,
    )
    ans_prose = "From its abstract, BERT pushes the GLUE score to 80.5%, a 7.7% point absolute improvement [paper_bert, Page 1]."
    selected_prose = _select_referenced_citations(ans_prose, [cit_intro, cit_abs])
    assert len(selected_prose) == 1
    assert selected_prose[0].chunk_id == "paper_bert_c0"

    # 3. Math / LaTeX equation citation selection (Equation (1) vs prose paragraph on same page)
    assert "dxi" in _normalize_math_for_matching(r"$$\frac{dx_i}{dt} = v_i, \quad \frac{dv_i}{dt} = \alpha \sum_{j \neq i} a_{ij}(v_j - v_i)$$")
    cit_eq = CitationToken(
        paper_id="paper_cs",
        paper_title="Cucker-Smale with Delay",
        page=2,
        bbox=BoundingBox(page=2, x=0.1, y=0.46, width=0.8, height=0.09),
        chunk_id="paper_cs_eq1",
        section="Introduction",
        snippet="dxi dvi N = vi, = α aij (x)(vj − vi), (1) dt dt j=i",
        match_text="dxi dvi N = vi, = α aij (x)(vj − vi), (1) dt dt j=i",
        relevance_score=0.90,
    )
    cit_prose = CitationToken(
        paper_id="paper_cs",
        paper_title="Cucker-Smale with Delay",
        page=2,
        bbox=BoundingBox(page=2, x=0.1, y=0.28, width=0.8, height=0.05),
        chunk_id="paper_cs_intro",
        section="Introduction",
        snippet="After a brief introduction into the Cucker-Smale model, we justify the introduction of time delay.",
        match_text="After a brief introduction into the Cucker-Smale model, we justify the introduction of time delay.",
        relevance_score=0.91,
    )
    ans_eq = "### Cucker-Smale Model with Delay\n$$\n\\frac{dv_i}{dt} = \\alpha \\sum_{j \\neq i} a_{ij}(v_j - v_i)\n$$ (1) [paper_cs, Page 2]"
    focused = _extract_focused_claim_context(ans_eq, ans_eq.index("[paper_cs"))
    assert "$$" in focused
    assert _score_claim_against_chunk(focused, cit_eq.match_text) > _score_claim_against_chunk(focused, cit_prose.match_text)
    selected_eq = _select_referenced_citations(ans_eq, [cit_prose, cit_eq])
    assert len(selected_eq) == 1
    assert selected_eq[0].chunk_id == "paper_cs_eq1"

    # 4. Comma-separated multi-paper bracket normalization & stripping citations from pure Title lines
    from backend.api.query_routes import _detect_mentioned_papers
    from backend.models.paper import PaperMetadata
    from backend.rag.generator import _normalize_multi_paper_citations, _strip_title_line_citations

    norm = _normalize_multi_paper_citations(
        "All models examine flocking [paper_a, Page 1, paper_b, Page 2]."
    )
    assert norm == "All models examine flocking [paper_a, Page 1] [paper_b, Page 2]."

    stripped = _strip_title_line_citations(
        "### Paper 1: Liu (2014) [paper_a, Page 1]\n"
        "- **Title:** Flocking of the Cucker-Smale model [paper_a, Page 1]\n"
        "- **Approach:** Uses a Lyapunov functional [paper_a, Page 1]"
    )
    assert "[paper_a, Page 1]" not in stripped.splitlines()[0]
    assert "[paper_a, Page 1]" not in stripped.splitlines()[1]
    assert "[paper_a, Page 1]" in stripped.splitlines()[2]

    cs_paper = PaperMetadata(
        id="paper_cs_orig",
        title="On the mathematics of emergence (Cucker & Smale, 2006)",
        authors=["Felipe Cucker", "Steve Smale"],
        year=2006,
        filepath="cs.pdf",
        total_pages=31,
    )
    assert "paper_cs_orig" in _detect_mentioned_papers("compere the 3 cucker-smale models", [cs_paper])
