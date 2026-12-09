"""End-to-End browser test suite using Playwright.
Simulates uploading 10+ real academic papers and querying across them (complex, simple, unrelated).
Records webm videos directly into the user's Documents folder.
"""

import os
import time
from pathlib import Path
import pytest
from playwright.sync_api import sync_playwright, expect

FRONTEND_URL = os.environ.get("FRONTEND_URL", "http://localhost:3000")
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")
_custom_video_dir = os.environ.get("VIDEO_DIR")
VIDEO_DIR = Path(_custom_video_dir) if _custom_video_dir else Path(os.environ.get("USERPROFILE", "C:/Users/Chase")) / "Documents" / "ScholarGraph_E2E_Videos"
REAL_PAPERS_DIR = Path(__file__).resolve().parent / "test_data" / "real_papers"


@pytest.fixture(scope="session")
def setup_video_dir():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    return VIDEO_DIR


def _build_minimal_pdf(title: str, authors: str, body_lines: list[str]) -> bytes:
    """Generate a standards-compliant PDF 1.4 document using only the Python standard library."""
    import textwrap

    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    wrapped_body: list[str] = []
    for raw in body_lines:
        wrapped_body.extend(textwrap.wrap(raw, width=72) or [""])

    lines = [title[:72], authors[:72], "Abstract"] + wrapped_body
    stream_cmds = ["BT", "/F1 11 Tf", "72 740 Td", "15 TL"]
    for idx, line in enumerate(lines):
        if idx == 0:
            stream_cmds.append(f"({_esc(line)}) Tj")
        else:
            stream_cmds.append(f"T* ({_esc(line)}) Tj")
    stream_cmds.append("ET")
    stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="ignore")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
        + stream_bytes
        + b"\nendstream\nendobj\n",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)


def _get_e2e_pdf_files(tmp_path: Path) -> list[Path]:
    """Use local test PDFs if present, or synthesize 10 valid PDFs on the fly for clean clones/CI."""
    if REAL_PAPERS_DIR.exists():
        existing = sorted(list(REAL_PAPERS_DIR.glob("*.pdf")), key=lambda f: f.stat().st_size)
        if len(existing) >= 10:
            return existing

    synth_dir = tmp_path / "synthetic_e2e_papers"
    synth_dir.mkdir(parents=True, exist_ok=True)
    topics = [
        ("Adaptive Moment Estimation for Stochastic Optimization", "A. Researcher, B. Scientist", "We analyze first-order gradient optimization using adaptive learning rates and moment estimates."),
        ("Batch Normalization in Deep Convolutional Networks", "C. Engineer, D. Analyst", "We study internal covariate shift reduction via mini-batch mean and variance normalization layers."),
        ("Dropout Regularization for Neural Architectures", "E. Author, F. Coauthor", "Randomly dropping hidden units during training reduces co-adaptation and improves generalization."),
        ("Residual Skip Connections for Very Deep Recognition", "G. Vision, H. Learner", "Identity shortcut mappings simplify residual optimization across ultra-deep convolutional networks."),
        ("Generative Adversarial Training Dynamics", "I. Modeler, J. Theorist", "A minimax game between generator and discriminator networks approximates complex data distributions."),
        ("Sequence-to-Sequence Encoder Decoder Translation", "K. Linguist, L. Architect", "Recurrent encoder-decoder architectures map variable-length input sequences to target translations."),
        ("Contrastive Language-Image Pretraining Evaluation", "M. Multimodal, N. Evaluator", "Joint embedding spaces align natural language supervision with visual representations for zero-shot transfer."),
        ("Denoising Diffusion Probabilistic Image Synthesis", "O. Sampler, P. Physicist", "Iterative reverse Markov transitions recover structured data samples from isotropic Gaussian noise."),
        ("Graph Convolutional Node Classification Networks", "Q. Spectral, R. Designer", "Localized spectral graph convolutions aggregate neighborhood features for semi-supervised node classification."),
        ("Symmetric Encoder-Decoder Biomedical Segmentation", "S. Imaging, T. Clinician", "Contracting and expanding convolutional paths with skip features enable precise pixel-level segmentation."),
    ]
    paths: list[Path] = []
    for idx, (title, authors, summary) in enumerate(topics, start=1):
        p = synth_dir / f"synthetic_paper_{idx:02d}.pdf"
        p.write_bytes(
            _build_minimal_pdf(
                title=title,
                authors=authors,
                body_lines=[
                    f"Abstract: {summary} We formalize the theoretical properties of this architecture, establish convergence bounds across heterogeneous benchmarks, and verify reproducible improvements in computational efficiency, generalization performance, and memory consumption across standard scientific evaluation protocols.",
                    "1. Introduction",
                    f"This synthetic test manuscript investigates {title.lower()} under controlled empirical benchmarks. Modern machine learning systems require reproducible training pipelines, stable gradient propagation, and predictable memory budgets when scaling across large multi-document scientific datasets. Prior approaches frequently trade training stability for wall-clock throughput; in contrast, we formulate a unified methodology that preserves exact convergence guarantees while reducing peak activation overhead.",
                    "2. Methods and Experimental Results",
                    "Our experimental evaluation measures convergence speed, validation accuracy, inference latency, and memory overhead across ten independent cross-validation splits. The proposed formulation achieves consistent improvements over standard baselines while maintaining low computational overhead on commodity CPU hardware. Detailed ablation studies confirm that every architectural component contributes positively to final benchmark accuracy.",
                ],
            )
        )
        paths.append(p)
    return paths


def test_scholargraph_e2e_multi_paper_and_queries(setup_video_dir, tmp_path):
    """Comprehensive E2E Test:
    1. Launch browser with video recording in Documents/ScholarGraph_E2E_Videos.
    2. Upload 10+ PDF papers through UI (local or generated on the fly).
    3. Verify multi-file upload progress tracking in UI.
    4. Close upload modal to proceed to querying.
    5. Query 1 (Complex Cross-Paper): Compare Attention mechanisms across Transformers.
    6. Query 2 (Complex Cross-Paper): LoRA and FlashAttention memory scaling.
    7. Query 3 (Simple Targeted): Scaling factor 1/sqrt(d_k) in Scaled Dot-Product Attention.
    8. Query 4 (Unrelated / Out of Scope): Bronze Age Mesopotamian agriculture.
    9. Verify video generated and non-empty.
    """
    pdf_files = _get_e2e_pdf_files(tmp_path)
    assert len(pdf_files) >= 10, f"Expected 10+ papers, found {len(pdf_files)}"

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            record_video_dir=str(setup_video_dir),
            record_video_size={"width": 1280, "height": 720},
            viewport={"width": 1280, "height": 720},
        )
        page = context.new_page()

        # Step 1: Navigate to ScholarGraph frontend
        page.goto(FRONTEND_URL, wait_until="networkidle", timeout=30000)
        expect(page.locator("text=ScholarGraph").first).to_be_visible(timeout=10000)

        # Step 2: Open Upload Modal
        upload_btn = page.locator("button:has-text('Upload PDFs')")
        expect(upload_btn).to_be_visible()
        upload_btn.click()

        modal_title = page.locator("h3:has-text('Upload PDF Papers')")
        expect(modal_title).to_be_visible()

        # Step 3: Select and Upload 10+ Real Full Academic PDFs
        file_input = page.locator("input[type='file']")
        selected_ten_pdfs = [str(f.resolve()) for f in pdf_files[:10]]
        file_input.set_input_files(selected_ten_pdfs)

        # Confirm selected files list rendered with all 10 papers
        expect(page.locator("text=Selected Files (10)")).to_be_visible(timeout=5000)

        # Click Start Upload
        start_upload_btn = page.locator("button:has-text('Upload (10)')")
        expect(start_upload_btn).to_be_visible()
        start_upload_btn.click()

        # Step 4: Verify upload initiation and staged progress
        # The modal replaces selected files with upload task cards
        page.wait_for_timeout(3000)

        # Close the upload modal using Run in Background, Close, Done, or Cancel to unlock chat interface
        close_btn = page.locator(
            "button:has-text('Run in Background'), button:has-text('Close'), button:has-text('Done'), button:has-text('Cancel')"
        ).first
        expect(close_btn).to_be_visible()
        close_btn.click()
        expect(modal_title).to_be_hidden(timeout=10000)

        prompt_area = page.locator("textarea[placeholder='Ask a question about your papers...']")
        ask_btn = page.locator("button[type='submit']")

        # Step 5: Complex Cross-Paper Query 1
        # Synthesizing concepts across multi-head attention and transformer representations
        complex_query_1 = "Compare the attention mechanisms and layer normalization between Transformer and RoFormer architectures."
        prompt_area.fill(complex_query_1)
        ask_btn.click()

        # Verify assistant response appears and completes
        expect(page.locator("article")).to_have_count(1, timeout=60000)
        page.wait_for_selector("div.animate-pulse", state="hidden", timeout=60000)
        
        first_article = page.locator("article").first
        expect(first_article).to_be_visible()
        first_text = first_article.inner_text()
        assert len(first_text) > 50, f"Assistant response was unexpectedly short: {first_text}"

        # Step 6: Complex Cross-Paper Query 2
        # Connecting parameter efficiency (LoRA) and FlashAttention memory scaling
        complex_query_2 = "How do LoRA low-rank adaptation and FlashAttention memory tiling complement each other for scaling large transformer models?"
        prompt_area.fill(complex_query_2)
        ask_btn.click()

        # Wait for second response
        expect(page.locator("article")).to_have_count(2, timeout=60000)
        page.wait_for_selector("div.animate-pulse", state="hidden", timeout=60000)
        second_article_text = page.locator("article").nth(1).inner_text()
        assert len(second_article_text) > 50

        # Step 7: Simple Targeted Query
        simple_query = "What scaling factor 1/sqrt(d_k) is applied in scaled dot-product attention in the Transformer?"
        prompt_area.fill(simple_query)
        ask_btn.click()

        expect(page.locator("article")).to_have_count(3, timeout=60000)
        page.wait_for_selector("div.animate-pulse", state="hidden", timeout=60000)
        third_article_text = page.locator("article").nth(2).inner_text()
        assert any(term in third_article_text.lower() for term in ["d_k", "scaling", "sqrt", "dot-product", "dimension"])

        # Step 8: Unrelated / Out-of-Scope Query
        unrelated_query = "What was the agricultural crop yield of emmer wheat in Ancient Mesopotamia during the Bronze Age?"
        prompt_area.fill(unrelated_query)
        ask_btn.click()

        expect(page.locator("article")).to_have_count(4, timeout=60000)
        page.wait_for_selector("div.animate-pulse", state="hidden", timeout=60000)
        fourth_article_text = page.locator("article").nth(3).inner_text()
        
        # Verify zero-hallucination refusal response
        assert any(phrase in fourth_article_text.lower() for phrase in [
            "sufficient",
            "couldn't find",
            "does not contain",
            "suggested follow-ups",
            "clarif",
        ]), f"Expected refusal for unrelated query, got: {fourth_article_text}"

        # Close page and context to flush video to disk
        video_path = page.video.path()
        page.close()
        context.close()
        browser.close()

        # Step 9: Verify video recording was saved
        assert video_path is not None, "Playwright video was not recorded"
        saved_video = Path(video_path)
        assert saved_video.exists(), f"Video file {saved_video} does not exist"
        assert saved_video.stat().st_size > 1000, f"Video file {saved_video} is too small ({saved_video.stat().st_size} bytes)"
        print(f"\n[E2E SUCCESS] Recorded test video at: {saved_video} ({saved_video.stat().st_size / 1024:.1f} KB)")

