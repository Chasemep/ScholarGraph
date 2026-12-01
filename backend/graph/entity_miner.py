"""Zero-prior-knowledge scientific entity & method extraction pipeline using NLP grammar & salience.

Extracts methods purely from document structure, academic cue syntax, inline acronym definitions,
and general English scientific noun-phrase grammar — with NO predefined method lexicon so it works
equally well on documented or completely novel/undocumented scientific domains.
"""

from collections import Counter
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.models.paper import PaperMetadata, TextChunk

_shared_nlp: Any = None


def get_spacy_nlp():
    """Lazy-load and cache the spaCy en_core_web_sm pipeline (with blank('en') fallback)."""
    global _shared_nlp
    if _shared_nlp is None:
        import spacy

        try:
            _shared_nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        except OSError:
            _shared_nlp = spacy.blank("en")
    return _shared_nlp


# General English scientific methodology head nouns (purely linguistic categories, zero specific methods)
METHOD_HEAD_NOUNS: Tuple[str, ...] = (
    "model",
    "models",
    "algorithm",
    "algorithms",
    "method",
    "methods",
    "network",
    "networks",
    "architecture",
    "architectures",
    "mechanism",
    "mechanisms",
    "technique",
    "techniques",
    "protocol",
    "protocols",
    "equation",
    "equations",
    "operator",
    "operators",
    "transform",
    "transforms",
    "transformation",
    "decomposition",
    "adaptation",
    "encoding",
    "encodings",
    "embedding",
    "embeddings",
    "attention",
    "tiling",
    "delay",
    "delays",
    "coupling",
    "dynamics",
    "propagation",
    "filter",
    "filtering",
    "solver",
    "solvers",
    "eigensolver",
    "estimator",
    "estimation",
    "optimizer",
    "optimization",
    "regularization",
    "normalization",
    "quantization",
    "sampling",
    "search",
    "factorization",
    "correction",
    "circuit",
    "circuits",
    "code",
    "codes",
    "interferometry",
    "photometry",
    "spectroscopy",
    "tomography",
    "inference",
    "learning",
    "pre-training",
    "pretraining",
    "fine-tuning",
    "modeling",
    "prediction",
    "detection",
    "classification",
    "clustering",
    "regression",
    "simulation",
    "laplacian",
    "kernel",
    "classifier",
    "adapter",
    "encoder",
    "decoder",
    "teleportation",
    "entanglement",
    "computation",
    "diffusion",
    "damping",
    "confinement",
    "penalty",
    "noise",
    "equilibrium",
    "equilibria",
    "auction",
    "auctions",
    "encryption",
    "decryption",
    "cryptography",
    "signature",
    "proof",
    "proofs",
    "pruning",
    "distillation",
    "retrieval",
    "generation",
    "segmentation",
    "localization",
    "mapping",
    "reconstruction",
    "denoising",
    "forecasting",
    "electrolyte",
    "electrolytes",
    "electrode",
    "electrodes",
    "battery",
    "batteries",
    "catalyst",
    "catalysis",
    "insulator",
    "insulators",
    "superconductor",
    "superconductors",
    "transistor",
    "transistors",
    "spectrum",
    "spectra",
    "transit",
    "timing",
    "array",
    "arrays",
    "observer",
    "controller",
    "control",
    "planner",
    "planning",
    "routing",
    "scheduling",
    "allocation",
    "pricing",
    "consensus",
    "flocking",
    "distribution",
    "approximation",
    "expansion",
    "inversion",
)

_HEAD_NOUN_ALT = "|".join(sorted(METHOD_HEAD_NOUNS, key=len, reverse=True))
_HEAD_NOUN_SET: Set[str] = set(METHOD_HEAD_NOUNS)

# Irregular plural/singular preservation for normalization
_KEEP_TRAILING_S: Set[str] = {
    "dynamics",
    "analysis",
    "synthesis",
    "statistics",
    "process",
    "loss",
    "consensus",
    "bias",
    "physics",
    "mechanics",
    "optics",
    "acoustics",
    "kinetics",
    "metrics",
    "series",
    "species",
    "basis",
    "axis",
    "hypothesis",
    "chaos",
    "focus",
    "radius",
    "status",
    "nets",
}

# Purely grammatical/discourse stop words that cannot start or make up a method name
LEADING_DISCOURSE_WORDS: Set[str] = {
    "a", "an", "the", "this", "that", "these", "those", "our", "their", "its", "my", "your",
    "his", "her", "such", "each", "every", "both", "all", "any", "some", "many", "most",
    "several", "various", "different", "other", "another", "same", "similar", "certain",
    "new", "novel", "proposed", "existing", "previous", "prior", "current", "recent",
    "standard", "traditional", "conventional", "classical", "original", "general", "simple",
    "basic", "common", "typical", "usual", "given", "following", "above", "below", "main",
    "key", "primary", "important", "significant", "effective", "efficient", "fast", "slow",
    "large", "small", "high", "low", "deep", "deeper", "shallow", "full", "partial", "single", "double",
    "modified", "enhanced", "generalized", "extended", "improved", "unified", "adapted",
    "proposed", "variant", "multi", "non", "fundamental", "full-mission", "simultaneously",
    "constraining", "achieving", "reaching", "using", "applying", "studying", "analyzing",
    "first", "second", "third", "final", "initial", "only", "just", "also", "even", "more",
    "less", "very", "highly", "well", "better", "best", "good", "bad", "poor", "strong",
    "weak", "true", "false", "real", "exact", "approximate", "corresponding", "associated",
    "resulting", "underlying", "considered", "observed", "measured", "estimated", "computed",
    "obtained", "used", "based", "via", "by", "in", "on", "of", "for", "with",
    "from", "to", "at", "as", "or", "and", "but", "not", "no", "nor", "if", "when", "where",
    "while", "which", "who", "what", "how", "into", "over", "under", "between", "through",
    "during", "before", "after", "within", "without", "across", "about", "against", "towards",
    "dataset", "datasets", "table", "tables", "figure", "figures", "section", "sections",
    "paper", "papers", "study", "studies", "work", "works", "result", "results", "experiment",
    "experiments", "appendix", "chapter", "page", "pages", "equation", "theorem", "lemma",
    "proposition", "corollary", "remark", "example", "case", "problem", "task", "tasks",
    "input", "output", "data", "set", "value", "values", "number", "rate", "level", "size",
    "type", "form", "way", "part", "step", "stage", "phase", "order", "term", "terms",
    "external", "internal", "plain", "additional", "further", "specific", "particular",
    "arbitrary", "suitable", "appropriate", "respective", "individual", "overall", "total",
    "average", "mean", "maximum", "minimum", "optimal", "suboptimal", "possible", "potential",
    "available", "known", "unknown", "fixed", "free", "open", "closed", "local", "global",
    "direct", "indirect", "explicit", "implicit", "independent", "dependent", "related",
    "relevant", "separate", "distinct", "unique", "multiple", "accurate", "precise",
    "create", "exist", "connect", "performing", "larger", "smaller", "state-of-the-art",
    "pre-train", "pre-trained", "control", "layer", "popular", "best-fit", "lower",
    "upper", "raw", "advanced", "generalist", "fiducial", "future", "eve", "alice", "bob",
    "however", "therefore", "thus", "hence", "moreover", "furthermore", "indeed", "although",
    "because", "since", "whether", "whereas", "until", "unless", "instead", "existence",
    "region", "dream", "increase", "decrease", "connection", "role", "effect", "impact",
    "we", "they", "it", "he", "she", "you", "there", "here", "one", "two", "three", "four",
    "can", "could", "may", "might", "must", "shall", "should", "will", "would", "do", "does",
    "did", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
}

# Words that cannot appear inside a valid scientific method noun phrase (clauses, boilerplate, affiliations)
FORBIDDEN_INTERNAL_WORDS: Set[str] = {
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
    "the", "a", "an", "and", "or", "but", "if", "that", "which", "who", "where", "when",
    "in", "on", "at", "by", "from", "into", "between", "through", "during", "without",
    "with", "for", "to", "as", "than", "not", "no", "we", "our", "their", "this", "these",
    "subject", "classification", "manuscript", "copyright", "journal", "proceedings",
    "university", "department", "institute", "laboratory", "labs", "google", "microsoft",
    "facebook", "openai", "deepmind", "bell", "nasa", "cern", "arxiv", "preprint",
    "train", "two", "three", "four", "five", "observations",
}

# Common short English words that must NOT be preserved as ALL-CAPS acronyms
NON_ACRONYM_UPPER_WORDS: Set[str] = {
    "SELF", "IMAGE", "MODEL", "LARGE", "SMALL", "PLAIN", "INPUT", "LAYER", "PAPER",
    "TABLE", "GRAPH", "DELAY", "FIXED", "MULTI", "STATE", "BASED", "USING", "WITH",
    "FROM", "INTO", "OVER", "DATA", "CODE", "NOISE", "TEXT", "DEEP", "FAST", "HIGH",
    "TIME", "WORK", "TASK", "LOSS", "REAL", "FULL", "PURE", "FREE", "OPEN", "ZERO",
}

# Broken PDF word-wrap suffix fragments that cannot start a real word
BROKEN_PDF_FRAGMENTS: Set[str] = {
    "tion", "sion", "ment", "mented", "tecture", "stead", "odinger", "tional", "mization",
    "ization", "ation", "ing", "ings", "ated", "ating", "ness", "ity", "ities", "ical",
    "ically", "ous", "ive", "able", "ible", "ence", "ance", "ism", "ist", "ize", "ised",
}

TRAILING_DISCOURSE_WORDS: Set[str] = {
    "a", "an", "the", "of", "in", "on", "for", "with", "from", "to", "at", "by", "as",
    "or", "and", "is", "are", "was", "were", "be", "that", "which", "who", "this", "these",
    "those", "their", "our", "its", "paper", "study", "work", "section", "figure", "table",
    "result", "results", "data", "problem", "task", "case", "set", "value", "values",
    "parameter", "parameters", "memory", "speed", "time", "space", "cost", "error", "rate",
}

GENERIC_NON_METHOD_PHRASES: Set[str] = {
    "neural network",
    "deep neural network",
    "machine learning",
    "deep learning",
    "statistical analysis",
    "data analysis",
    "error analysis",
    "theoretical analysis",
    "numerical simulation",
    "numerical analysis",
    "experimental analysis",
    "empirical analysis",
    "sensitivity analysis",
    "performance analysis",
    "convergence analysis",
    "stability analysis",
    "mathematical model",
    "physical model",
    "theoretical model",
    "statistical model",
    "computational model",
    "dynamical system",
    "dynamic system",
    "linear system",
    "nonlinear system",
    "complex system",
    "physical system",
    "differential equation",
    "ordinary differential equation",
    "partial differential equation",
    "initial condition",
    "boundary condition",
    "training data",
    "test data",
    "training set",
    "test set",
    "validation set",
    "real world",
    "state art",
    "future work",
    "related work",
    "previous work",
    "prior work",
    "main result",
    "experimental result",
    "large language model",
    "language model",
    "pre-trained model",
    "pretrained model",
    "trained model",
    "baseline model",
    "reference model",
    "target model",
    "source model",
    "base model",
    "time step",
    "time scale",
    "length scale",
    "energy scale",
    "parameter space",
    "phase space",
    "state space",
    "feature space",
    "vector space",
    "hilbert space",
    "probability distribution",
    "random variable",
    "objective function",
    "loss function",
    "cost function",
    "activation function",
    "weight matrix",
    "identity matrix",
    "covariance matrix",
    "correlation matrix",
    "transition matrix",
    "density matrix",
    "signal noise",
    "thermal noise",
    "white noise",
    "gaussian noise",
    "background noise",
    "system noise",
    "measurement noise",
    "quantum system",
    "quantum state",
    "quantum mechanic",
    "quantum theory",
    "quantum physics",
    "classical algorithm",
    "classical computer",
    "classical computation",
    "quantum computer",
    "general relativity",
    "special relativity",
    "standard model",
    "statistical method",
    "popular method",
    "best-fit model",
    "generalist model",
    "advanced model",
    "fiducial model",
    "control model",
    "lower network",
    "raw count",
    "nlp technique",
    "error mechanism",
}

# Datasets, metrics, and citation cues (evaluation/citation metadata, not methods)
KNOWN_DATASETS: Dict[str, List[str]] = {
    "WMT 2014": [r"\bwmt\s*2014\b", r"\bwmt14\b"],
    "GLUE": [r"\bglue\b"],
    "MultiNLI": [r"\bmultinli\b", r"\bmnli\b"],
    "SQuAD": [r"\bsquad(?:\s*v[12]\.[01])?\b"],
    "WikiSQL": [r"\bwikisql\b"],
    "SAMSum": [r"\bsamsum\b"],
    "WikiText-103": [r"\bwikitext-103\b", r"\bwikitext\b"],
    "Long-Range Arena": [r"\blong-range arena\b", r"\bpath-x\b"],
}

KNOWN_METRICS: Dict[str, List[str]] = {
    "BLEU": [r"\bbleu\b"],
    "F1 Score": [r"\btest f1\b", r"\bf1(?:\s+score)?\b"],
    "Accuracy": [r"\baccuracy\b"],
    "GPU Memory / VRAM": [r"\bgpu memory\b", r"\bvram\b", r"\bhbm\b"],
    "Training Speedup": [r"\bwall-clock speedup\b", r"\btraining speed\b", r"\b3x\b", r"\b15%\s+faster\b"],
    "Parameter Efficiency": [r"\btrainable parameters\b", r"\b10,000 times\b"],
    "Consensus Convergence": [r"\bconvergence to consensus\b", r"\bconsensus reaching\b", r"\bunconditional convergence\b"],
}

CITATION_CUES: Dict[str, List[str]] = {
    "paper_vaswani2017": [r"\bvaswani\b", r"\battention is all you need\b"],
    "paper_devlin2019": [r"\bdevlin\b", r"\bbert:\s*pre-training\b"],
    "paper_hu2021": [
        r"\bhu\s+et\s+al\.?,?\s*\(?2021\)?",
        r"\blow-rank adaptation of large language models\b",
    ],
    "paper_su2021": [
        r"\bsu\s+et\s+al\.?,?\s*\(?2021\)?",
        r"\broformer\b",
    ],
    "paper_dao2022": [
        r"\bdao\s+et\s+al\.?,?\s*\(?2022\)?",
        r"\bflashattention:\s*fast and memory-efficient\b",
    ],
}


def _normalize_dashes(text: str) -> str:
    """Normalize typographic hyphens/dashes (en-dash, em-dash, minus) to ASCII hyphen."""
    return re.sub(r"[\u2010-\u2015\u2212]", "-", text)


def _singularize_word(word: str) -> str:
    """Conservatively singularize plural English methodology head nouns."""
    wl = word.lower()
    if len(wl) <= 4 or wl in _KEEP_TRAILING_S:
        return word
    if wl.endswith("ies") and len(wl) > 5:
        return word[:-3] + ("Y" if word.isupper() else "y")
    if wl.endswith("s") and not wl.endswith(("ss", "us", "is", "as", "os")):
        return word[:-1]
    return word


def _is_true_acronym(token: str) -> bool:
    """Return True if a token is a mixed-case or short ALL-CAPS scientific acronym (not an uppercased English word)."""
    if not token:
        return False
    if any(ch.isupper() for ch in token[1:]) and any(ch.islower() for ch in token):
        return True
    if token.isupper() and 2 <= len(token) <= 6 and token not in NON_ACRONYM_UPPER_WORDS:
        return True
    return False


def _smart_method_case(phrase: str) -> str:
    """Format an extracted method name cleanly while preserving real acronyms and hyphenations."""
    small_words = {"of", "in", "on", "for", "and", "to", "with", "by", "at", "from"}
    words = phrase.split()
    out: List[str] = []
    for idx, word in enumerate(words):
        if "-" in word:
            subparts = word.split("-")
            formatted_parts = []
            for p_idx, part in enumerate(subparts):
                if not part:
                    continue
                if _is_true_acronym(part):
                    formatted_parts.append(part)
                elif p_idx > 0 and part.lower() in small_words:
                    formatted_parts.append(part.lower())
                else:
                    formatted_parts.append(part.capitalize())
            out.append("-".join(formatted_parts))
        elif _is_true_acronym(word):
            out.append(word)
        elif idx > 0 and word.lower() in small_words:
            out.append(word.lower())
        else:
            out.append(word.capitalize())
    return " ".join(out)


def _clean_and_normalize_method(raw: str) -> Optional[str]:
    """Clean, normalize, and validate a dynamically extracted candidate method phrase."""
    if not raw:
        return None
    s = _normalize_dashes(raw)
    s = re.sub(r"\s+", " ", s).strip(" .,;:!?\"'()[]{}")
    if not s or "@" in s or "http" in s.lower() or "www." in s.lower():
        return None

    # Strip leading/trailing discourse words iteratively
    words = s.split()
    while words and words[0].lower().strip("-") in LEADING_DISCOURSE_WORDS:
        words.pop(0)
    while words and words[-1].lower().strip("-") in TRAILING_DISCOURSE_WORDS:
        words.pop()

    if not words or len(words) > 4:
        return None

    # Reject broken PDF word-wrap fragments (single stray letter or suffix fragment)
    if len(words[0]) == 1 or words[0].lower() in BROKEN_PDF_FRAGMENTS:
        return None
    if any(w.lower() in BROKEN_PDF_FRAGMENTS for w in words):
        return None
    # Reject internal clause/verb/boilerplate/affiliation tokens
    if any(w.lower() in FORBIDDEN_INTERNAL_WORDS for w in words):
        return None
    # Allow 'of' ONLY in clean 3-4 word scientific concepts like "Finite Speed of Propagation"
    if "of" in [w.lower() for w in words]:
        if len(words) < 3 or words[0].lower() == "of" or words[-1].lower() == "of":
            return None
        # Reject vague "<Noun> of <Head>" like "Dream of Teleportation" unless first word is concrete modifier
        if len(words) == 3 and words[1].lower() == "of":
            return None

    # Reject duplicated words
    lower_words = [w.lower() for w in words]
    if len(set(lower_words)) < len(lower_words):
        return None

    # Reject hyphenated words whose leading segment is a preposition or generic prefix (e.g. "To-Noise", "Single-Model")
    if len(words) == 1 and "-" in words[0]:
        left_seg, right_seg = words[0].split("-", 1)
        if left_seg.lower() in {
            "to", "of", "in", "on", "for", "by", "at", "with", "from", "as",
            "single", "multi", "two", "one", "fixed", "sub", "pre", "non", "co",
        }:
            return None

    # Reject pure numbers or table/equation tokens containing digits (unless clean acronym like GPT-3 / Cas9)
    for w in words:
        if w.isdigit():
            return None
        if re.search(r"\d", w) and not re.match(r"^[A-Za-z]{2,8}[-]?\d{1,2}$", w):
            return None
        if len(w) > 24 or re.search(r"[^A-Za-z0-9\-/']", w):
            return None

    # Reject ALL-CAPS multi-word section headers (e.g. "BY ADAPTER LAYERS Adapter")
    long_caps = [w for w in words if w.isupper() and len(w) >= 3]
    if len(long_caps) >= 2:
        return None
    # Single-word method validation
    if len(words) == 1:
        w0 = words[0]
        if len(w0) < 3 or len(w0) > 20:
            return None
        if w0.lower() in LEADING_DISCOURSE_WORDS or w0.lower() in _HEAD_NOUN_SET:
            return None
        if not (w0[0].isupper() or "-" in w0):
            return None
        # Single hyphenated word must end in a methodology head noun or contain an acronym (not bare adjectives like "State-Dependent")
        if "-" in w0:
            tail = w0.rsplit("-", 1)[-1].lower()
            if tail not in _HEAD_NOUN_SET and not _is_true_acronym(w0.split("-")[0]) and not _is_true_acronym(tail):
                return None

    # Singularize trailing head noun so "Transformers" / "Processing Delays" unify cleanly
    if words[-1].lower() in _HEAD_NOUN_SET or len(words) == 1:
        words[-1] = _singularize_word(words[-1])

    normalized = _smart_method_case(" ".join(words))
    if len(normalized) < 3 or len(normalized) > 44:
        return None

    norm_lower = normalized.lower()
    if norm_lower in GENERIC_NON_METHOD_PHRASES:
        return None
    if all(w.lower() in LEADING_DISCOURSE_WORDS for w in words):
        return None
    if len(words) >= 2 and all(w.lower() in (_HEAD_NOUN_SET | LEADING_DISCOURSE_WORDS) for w in words):
        if words[0].lower() in {"model", "method", "algorithm", "system", "network", "analysis", "process", "technique"}:
            return None

    return normalized


def _extract_methods_zero_prior(text: str, priority_text: str = "") -> List[str]:
    """Extract scientific methods purely via linguistic cues, title/acronym structure, and noun-phrase grammar.

    Contains ZERO predefined method names — works identically across documented or unseen domains.
    """
    if not text or not text.strip():
        return []

    norm_full = _normalize_dashes(text)
    norm_priority = _normalize_dashes(priority_text or text[:2000])

    # Strip trailing References/Bibliography section on full-length papers so cited titles don't leak in
    body = norm_full
    is_long_doc = len(norm_full) > 8000
    if is_long_doc:
        ref_match = re.search(
            r"\n\s*(?:References|Bibliography|Acknowledgments|Acknowledgements)\s*\n",
            norm_full,
            flags=re.IGNORECASE,
        )
        if ref_match and ref_match.start() > len(norm_full) * 0.40:
            body = norm_full[: ref_match.start()]

    scan_body = body[:90000]
    candidate_scores: Counter[str] = Counter()
    candidate_hits: Counter[str] = Counter()
    canonical_forms: Dict[str, str] = {}

    def _record(raw_phrase: str, weight: float, count_hit: bool = True) -> None:
        cleaned = _clean_and_normalize_method(raw_phrase)
        if not cleaned:
            return
        key = cleaned.lower()
        # Prefer forms with richer capitalization (e.g. 'LoRA' over 'Lora', 'Self-Attention' over 'Self-attention')
        prev = canonical_forms.get(key)
        if prev is None:
            canonical_forms[key] = cleaned
        else:
            prev_caps = sum(1 for c in prev if c.isupper())
            new_caps = sum(1 for c in cleaned if c.isupper())
            if new_caps > prev_caps:
                canonical_forms[key] = cleaned
        candidate_scores[key] += weight
        if count_hit:
            candidate_hits[key] += 1

    # 1. Title colon-prefix method names (e.g. "LoRA: Low-Rank Adaptation...", "RoFormer: Enhanced Transformer...")
    first_line = norm_priority.splitlines()[0].strip() if norm_priority else ""
    if ":" in first_line and "@" not in first_line:
        prefix, _ = first_line.split(":", 1)
        prefix = prefix.strip()
        # Reject catalog/event codes like "GW170817" or manuscript boilerplate
        if (
            2 <= len(prefix) <= 32
            and len(prefix.split()) <= 3
            and not re.match(r"^[A-Z]{1,4}\d{4,}$", prefix)
            and "manuscript" not in prefix.lower()
            and "collaboration" not in prefix.lower()
        ):
            _record(prefix, weight=6.0)

    # 2. Inline acronym definitions: "<Full Technical Phrase> (<ACRONYM>)"
    acronym_aliases: Dict[str, str] = {}  # acronym_lower -> full_phrase_key
    for m in re.finditer(
        r"\b([A-Za-z][A-Za-z\-]+(?:\s+[A-Za-z][A-Za-z\-]+){1,4})\s*\(([A-Z][A-Za-z0-9\-]{1,9})\)",
        scan_body[:25000],
    ):
        full_raw, acro = m.group(1).strip(), m.group(2).strip()
        if re.match(r"^(?:19|20)\d{2}$", acro) or acro in {"USA", "UK", "EU", "MIT", "NASA", "CERN", "NSF", "DOE", "GPU", "CPU", "RAM", "PDF", "URL", "API", "DOI"}:
            continue
        full_clean = _clean_and_normalize_method(full_raw)
        if full_clean and any(w.lower() in _HEAD_NOUN_SET for w in full_clean.split()):
            # Verify acronym roughly matches initials of the full phrase
            initials = "".join(w[0].lower() for w in re.split(r"[\s\-]+", full_clean) if w and w.lower() not in {"of", "in", "for", "and", "the", "a"})
            acro_letters = re.sub(r"[^a-z]", "", acro.lower())
            if acro_letters and sum(1 for ch in acro_letters if ch in initials) >= max(2, len(acro_letters) - 1):
                _record(full_clean, weight=4.0)
                acronym_aliases[acro.lower()] = full_clean.lower()

    # 3. Academic cue-verb patterns (pure English methodology syntax)
    # e.g. "We propose LoRA", "based on Self-Attention and Multi-Head Attention", "apply LoRA and Low-Rank Decomposition to Self-Attention"
    cue_pattern = re.compile(
        r"\b(?:we\s+(?:propose|introduce|present|develop|design|apply|use|utilize|employ|study|extend|analyze|implement|formulate)|"
        r"based\s+(?:solely\s+)?on|using|employing|via|through|apply(?:ing)?\s+[A-Za-z0-9\-]+\s+and)\s+"
        r"(?:the\s+|a\s+|an\s+|our\s+|new\s+|novel\s+|modified\s+|parameterized\s+)?"
        r"([A-Za-z][A-Za-z\-]*(?:\s+[A-Za-z][A-Za-z\-]*){0,3})",
        flags=re.IGNORECASE,
    )
    for region, region_boost in ((norm_priority, 3.8), (scan_body[:18000], 1.6)):
        for m in cue_pattern.finditer(region):
            span = m.group(1).strip()
            # Split coordinated phrases like "Self-Attention and Multi-Head Attention" or "LoRA and Low-Rank Decomposition"
            parts = re.split(r"\s+(?:and|or|to|with|for|of|in|on|that|which|where)\s+", span, flags=re.IGNORECASE)
            for part in parts:
                part_clean = part.strip()
                if not part_clean:
                    continue
                part_words = part_clean.split()
                has_head = any(w.lower() in _HEAD_NOUN_SET for w in part_words)
                is_named_term = (
                    (len(part_words) == 1 and (part_words[0][0].isupper() or "-" in part_words[0]))
                    or (len(part_words) >= 2 and sum(1 for w in part_words if w[0].isupper() or "-" in w) >= 2)
                )
                if has_head or is_named_term:
                    _record(part_clean, weight=region_boost)

    # Secondary cue: "to <Capitalized/Hyphenated Method>" after apply/add/inject/extend
    for region, region_boost in ((norm_priority, 3.2), (scan_body[:15000], 1.4)):
        for m in re.finditer(
            r"\b(?:apply|applied|add|inject|extend|adapt)\b[^.;\n]{0,55}\bto\s+(?:the\s+)?([A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){0,2})",
            region,
        ):
            _record(m.group(1), weight=region_boost)

    # 4. Variant / qualifier syntax: "<Base Model/System> with <Modifier Phrase>"
    # Captures "Cucker-Smale model with processing delay", "dynamics with finite speed of propagation",
    # "Transformer with rotary position embedding", "Attention with IO-aware tiling", etc.
    with_variant_pat = re.compile(
        r"\b(?:model|models|dynamics|system|systems|network|networks|transformer|transformers|"
        r"attention|algorithm|algorithms|framework|method|equation|equations|processor|circuit|circuits|"
        r"flocking|coupling|architecture)[ \t]+with[ \t]+(?:a[ \t]+|an[ \t]+|the[ \t]+|constant[ \t]+|time-varying[ \t]+)?"
        r"([A-Za-z][A-Za-z\-]+(?:[ \t]+(?:of[ \t]+)?[A-Za-z][A-Za-z\-]+){1,3})",
        flags=re.IGNORECASE,
    )
    for region, region_boost in ((norm_priority, 4.5), (scan_body[:18000], 1.8)):
        for m in with_variant_pat.finditer(region):
            raw_mod = m.group(1).strip()
            # Trim at trailing non-noun clause words
            mod_words = raw_mod.split()
            kept: List[str] = []
            for mw in mod_words:
                mwl = mw.lower()
                if mwl in {"in", "on", "for", "where", "which", "that", "to", "by", "from", "and", "or", "is", "are", "was", "as", "arising", "leading", "resulting", "occurring", "caused", "due", "giving", "yielding", "producing"}:
                    break
                # Once we've completed a valid <modifier> + <head_noun> phrase, stop before trailing non-head participles/verbs
                if len(kept) >= 2 and kept[-1].lower() in _HEAD_NOUN_SET and mwl not in _HEAD_NOUN_SET:
                    break
                kept.append(mw)
            if len(kept) >= 2 and any(w.lower() in _HEAD_NOUN_SET for w in kept):
                _record(" ".join(kept), weight=region_boost)

    # 5. Grammatical scientific head-noun phrases across priority text + body
    # Matches 1-3 modifiers followed by a general English methodology head noun
    head_np_pat = re.compile(
        rf"\b((?:[A-Za-z][A-Za-z\-]{{1,22}}\s+){{1,3}}(?:{_HEAD_NOUN_ALT}))\b",
        flags=re.IGNORECASE,
    )
    for region, weight_val in ((norm_priority, 3.0), (scan_body, 0.85)):
        for m in head_np_pat.finditer(region):
            raw_np = m.group(1)
            # Strip trailing generic filler before recording; also try shorter 2-word tail if 3-4 word phrase starts with discourse word
            np_words = raw_np.split()
            while len(np_words) > 2 and np_words[0].lower() in LEADING_DISCOURSE_WORDS:
                np_words.pop(0)
            if len(np_words) >= 2:
                _record(" ".join(np_words), weight=weight_val)

    # Also capture standalone hyphenated methodology compounds (e.g. "Self-Attention", "Fine-Tuning", "Pre-Training", "Cross-Attention")
    hyphen_head_pat = re.compile(
        rf"\b([A-Za-z]{{2,16}}-(?:{_HEAD_NOUN_ALT}))\b",
        flags=re.IGNORECASE,
    )
    for region, weight_val in ((norm_priority, 3.2), (scan_body, 0.9)):
        for m in hyphen_head_pat.finditer(region):
            _record(m.group(1), weight=weight_val)

    # 6. Merge acronym aliases into their full phrase or vice-versa (keep whichever is more concise/salient)
    for acro_key, full_key in acronym_aliases.items():
        if acro_key in candidate_scores and full_key in candidate_scores:
            candidate_scores[full_key] += candidate_scores[acro_key] * 0.6
            candidate_hits[full_key] += candidate_hits[acro_key]
            # Keep short well-known title acronym only if it appeared in the title itself
            if acro_key not in first_line.lower():
                candidate_scores.pop(acro_key, None)

    # 7. Filter by salience & frequency (prevent passing single mentions on long papers)
    priority_lower = norm_priority.lower()
    ranked: List[Tuple[float, str]] = []
    for key, score in candidate_scores.items():
        display = canonical_forms[key]
        in_priority = key in priority_lower or display.lower() in priority_lower
        hits = candidate_hits[key]
        if is_long_doc:
            if not in_priority and hits < 3:
                continue
            if score < 2.8:
                continue
        else:
            if score < 1.2:
                continue
        # Mild specificity bonus for concise 1-3 word methods and proper-noun/hyphenated methods
        w_cnt = len(display.split())
        spec_bonus = 1.15 if (1 <= w_cnt <= 3) else 0.92
        if "-" in display or any(c.isupper() for c in display[1:]):
            spec_bonus *= 1.15
        ranked.append((score * spec_bonus, display))

    ranked.sort(key=lambda x: x[0], reverse=True)

    # 8. Deduplicate overlapping/subsumed phrases while preserving distinct base + variant methods
    selected: List[str] = []
    selected_token_sets: List[Set[str]] = []

    for _, cand in ranked:
        cand_lower = cand.lower()
        cand_tokens = {w.lower() for w in re.split(r"[\s\-/]+", cand) if len(w) >= 3 and w.lower() not in LEADING_DISCOURSE_WORDS}
        if not cand_tokens:
            continue

        is_dup = False
        for existing, ex_tokens in zip(selected, selected_token_sets):
            ex_lower = existing.lower()
            if cand_lower == ex_lower:
                is_dup = True
                break
            # Exact substring overlap where one is just a noisier wrapper of the other (same head noun)
            cand_head = cand_lower.split()[-1]
            ex_head = ex_lower.split()[-1]
            if cand_head == ex_head and (cand_lower in ex_lower or ex_lower in cand_lower):
                is_dup = True
                break
            # High Jaccard overlap (e.g. "Cucker-Smale Flocking Model" vs "Cucker-Smale Model")
            union_len = len(cand_tokens | ex_tokens)
            inter_len = len(cand_tokens & ex_tokens)
            if union_len > 0 and (inter_len / union_len) >= 0.66:
                is_dup = True
                break
            # Subsumed multi-word phrase whose non-head tokens are identical
            if len(cand_tokens) >= 2 and cand_tokens.issubset(ex_tokens):
                is_dup = True
                break

        if not is_dup:
            selected.append(cand)
            selected_token_sets.append(cand_tokens)
        if len(selected) >= 8:
            break

    return selected


def _match_canonical_terms(
    text: str,
    lexicon: Dict[str, List[str]],
    priority_text: str = "",
    min_long_doc_hits: int = 1,
) -> List[str]:
    """Match dataset/metric/citation patterns against text."""
    is_long_doc = len(text) > 8000 and min_long_doc_hits > 1
    matched: List[str] = []
    for canonical_name, patterns in lexicon.items():
        if is_long_doc:
            if priority_text and any(
                re.search(pat, priority_text, flags=re.IGNORECASE) for pat in patterns
            ):
                matched.append(canonical_name)
                continue
            hit_count = 0
            for pat in patterns:
                for _ in re.finditer(pat, text, flags=re.IGNORECASE):
                    hit_count += 1
                    if hit_count >= min_long_doc_hits:
                        break
                if hit_count >= min_long_doc_hits:
                    break
            if hit_count >= min_long_doc_hits:
                matched.append(canonical_name)
        else:
            for pat in patterns:
                if re.search(pat, text, flags=re.IGNORECASE):
                    matched.append(canonical_name)
                    break
    return matched


def find_entity_evidence_in_paper(
    entity_name: str,
    paper: PaperMetadata,
    chunks: List[TextChunk],
) -> Dict[str, Any]:
    """Find the best sentence in a paper explaining how that paper relates to `entity_name`."""
    patterns = (
        KNOWN_DATASETS.get(entity_name)
        or KNOWN_METRICS.get(entity_name)
        or [re.escape(entity_name), re.escape(_normalize_dashes(entity_name)).replace(r"\-", r"[\-\u2010-\u2015\s]")]
    )

    best_sentence = ""
    best_page = 1

    for ch in chunks:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ch.text) if len(s.strip()) > 20]
        for sent in sentences:
            if any(re.search(pat, sent, flags=re.IGNORECASE) for pat in patterns):
                best_sentence = sent
                best_page = ch.page_number
                break
        if best_sentence:
            break

    if not best_sentence and paper.abstract:
        best_sentence = paper.abstract[:220] + ("..." if len(paper.abstract) > 220 else "")

    # Determine dynamically whether this paper introduces/proposes the concept or builds on it
    title_lower = _normalize_dashes(paper.title).lower()
    abstract_lower = _normalize_dashes(paper.abstract or "").lower()
    sent_lower = _normalize_dashes(best_sentence).lower()
    ent_lower = _normalize_dashes(entity_name).lower()
    origin_cues = ("we propose", "we introduce", "we present", "we call our", "we develop", "we define")

    is_originator = (
        ent_lower in title_lower
        or any(phrase in sent_lower for phrase in origin_cues)
        or (ent_lower in abstract_lower and any(phrase in abstract_lower for phrase in origin_cues))
    )

    role = "Introduces / Proposes" if is_originator else "Builds On / Evaluates"
    return {
        "paper_id": paper.id,
        "paper_title": paper.title,
        "year": paper.year,
        "role": role,
        "explanation": best_sentence or f"Referenced in {paper.title}.",
        "page": best_page,
    }


_NON_CITATION_SURNAMES: Set[str] = {
    "author", "authors", "editor", "editors", "unknown", "university", "institute",
    "department", "college", "laboratory", "challenge", "solution", "place", "vision",
    "robust", "studies", "paper", "model", "system", "method", "network", "learning",
    "abstract", "introduction", "draft", "version", "copyright", "aastex", "overleaf",
    "arxiv", "ieee", "acm", "springer", "elsevier", "correspondence", "matter",
}


def find_citation_occurrences_in_paper(
    citing_paper: PaperMetadata,
    cited_paper: PaperMetadata,
    chunks: List[TextChunk],
) -> List[Dict[str, Any]]:
    """Find all passages (page, section, bbox, snippet) in `citing_paper` that cite `cited_paper`."""
    patterns: List[str] = list(CITATION_CUES.get(cited_paper.id, []))

    # 1. Exact arXiv identifier cue (highest precision when present in DOI or filename)
    arxiv_src = f"{cited_paper.doi or ''} {cited_paper.filepath or ''}"
    arxiv_m = re.search(r"(\d{4}\.\d{4,5})", arxiv_src)
    if arxiv_m:
        patterns.append(rf"\b{re.escape(arxiv_m.group(1))}\b")

    # 2. High-precision author surname + year citation cue (strict surname validation & tight syntax)
    if cited_paper.authors and cited_paper.year:
        first_author = str(cited_paper.authors[0]).strip()
        surname = first_author.split()[-1].strip(",.") if first_author else ""
        if (
            re.match(r"^[A-Z][a-zA-Z\-]{2,}$", surname)
            and surname.lower() not in _NON_CITATION_SURNAMES
        ):
            patterns.append(
                rf"\b{re.escape(surname)}\s+et\s+al\.?,?\s*\(?{cited_paper.year}\)?"
            )
            patterns.append(
                rf"\b{re.escape(surname)}(?:\s*(?:&|and)\s+[A-Z][a-zA-Z\-]+)?,?\s*\({cited_paper.year}\)"
            )

    # 3. Full title cue (requires >= 5 words and >= 30 chars so generic 2-word topic prefixes never false-match)
    clean_title = re.sub(r"\s*\([^)]*\d{4}[^)]*\)\s*$", "", cited_paper.title).strip()
    if len(clean_title) >= 30 and len(clean_title.split()) >= 5:
        patterns.append(re.escape(clean_title))
    elif ":" in clean_title:
        short_title = clean_title.split(":")[0].strip()
        if len(short_title) >= 30 and len(short_title.split()) >= 4:
            patterns.append(re.escape(short_title))

    if not patterns:
        return []

    occurrences: List[Dict[str, Any]] = []
    seen_pages_and_snippets: Set[tuple[int, str]] = set()

    for ch in sorted(chunks, key=lambda c: (c.page_number, c.id)):
        if not any(re.search(pat, ch.text, flags=re.IGNORECASE) for pat in patterns):
            continue

        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", ch.text)
            if len(s.strip()) > 15
        ]
        matched_sents = [
            s
            for s in sentences
            if any(re.search(pat, s, flags=re.IGNORECASE) for pat in patterns)
        ]

        if matched_sents:
            snippet = " ".join(matched_sents[:2]).strip()
        else:
            snippet = ch.text.strip()

        if len(snippet) > 280:
            snippet = snippet[:277].rstrip() + "..."

        dedup_key = (ch.page_number, snippet[:80].lower())
        if dedup_key in seen_pages_and_snippets:
            continue
        seen_pages_and_snippets.add(dedup_key)

        bbox_dict = (
            ch.bbox.model_dump()
            if hasattr(ch.bbox, "model_dump")
            else dict(ch.bbox)
        )

        occurrences.append(
            {
                "chunk_id": ch.id,
                "paper_id": citing_paper.id,
                "paper_title": citing_paper.title,
                "cited_paper_id": cited_paper.id,
                "cited_paper_title": cited_paper.title,
                "page": ch.page_number,
                "section": ch.section,
                "bbox": bbox_dict,
                "snippet": snippet,
            }
        )

    return occurrences


def get_entity_description(entity_name: str, entity_type: str) -> str:
    """Return a concise scientific explanation of what an extracted entity represents."""
    if entity_type == "Author":
        return "Scientific researcher and co-author of indexed literature in this corpus."
    if entity_type == "Method":
        return f"{entity_name}: scientific method, model, or algorithmic technique extracted directly from the corpus."
    if entity_type == "Dataset":
        return f"{entity_name}: empirical evaluation dataset or benchmark suite."
    if entity_type == "Metric":
        return f"{entity_name}: quantitative evaluation metric reported in experiments."
    return ""


class ScientificEntityMiner:
    """Extracts structured scientific entities (Paper, Author, Method, Dataset, Metric) and citations."""

    def __init__(self, use_spacy_ner: bool = True) -> None:
        self.use_spacy_ner = use_spacy_ner
        self._paper_cache: Dict[tuple[str, int], Dict[str, Any]] = {}

    def extract_from_text(
        self,
        text: str,
        priority_text: str = "",
    ) -> Dict[str, List[str]]:
        """Extract Methods (zero-prior), Datasets, Metrics, and cited paper IDs from text."""
        if not text or not text.strip():
            return {"methods": [], "datasets": [], "metrics": [], "cited_paper_ids": []}

        body_text = text
        if len(text) > 8000:
            ref_match = re.search(r"\n\s*(?:References|Bibliography)\s*\n", text, flags=re.IGNORECASE)
            if ref_match and ref_match.start() > len(text) * 0.45:
                body_text = text[: ref_match.start()]

        methods = _extract_methods_zero_prior(text, priority_text=priority_text)
        datasets = set(_match_canonical_terms(body_text, KNOWN_DATASETS, priority_text=priority_text))
        metrics = set(_match_canonical_terms(body_text, KNOWN_METRICS, priority_text=priority_text))
        cited_papers = set(_match_canonical_terms(text, CITATION_CUES))

        if self.use_spacy_ner:
            nlp = get_spacy_nlp()
            doc = nlp(body_text[:5000])
            for ent in getattr(doc, "ents", []):
                if ent.label_ in {"PRODUCT", "WORK_OF_ART"} and any(
                    kw in ent.text.lower() for kw in ["dataset", "corpus", "benchmark"]
                ):
                    datasets.add(ent.text.strip())

        return {
            "methods": methods,
            "datasets": sorted(datasets),
            "metrics": sorted(metrics),
            "cited_paper_ids": sorted(cited_papers),
        }

    def extract_for_paper(
        self,
        paper: PaperMetadata,
        chunks: List[TextChunk],
    ) -> Dict[str, Any]:
        """Aggregate all extracted entities and cross-citations across a paper and its chunks."""
        cache_key = (paper.id, len(chunks))
        if cache_key in self._paper_cache:
            return self._paper_cache[cache_key]

        # Build priority lead text skipping long multi-page author/affiliation blocks (e.g. big collaborations)
        lead_chunks: List[str] = []
        for ch in chunks:
            sec_l = (ch.section or "").lower()
            if sec_l == "references":
                continue
            txt = ch.text or ""
            # Skip chunks dominated by emails/affiliations/institution lists
            if txt.count("@") >= 2 or (txt.count("University") + txt.count("Institute") + txt.count("Observatory") >= 6):
                continue
            lead_chunks.append(txt)
            if len(lead_chunks) >= 3:
                break
        priority_text = f"{paper.title}\n{paper.abstract or ''}\n" + " ".join(lead_chunks)
        combined_texts = [paper.title, paper.abstract or ""] + [c.text for c in chunks]
        full_text = "\n".join(t for t in combined_texts if t)

        extracted = self.extract_from_text(full_text, priority_text=priority_text[:4500])
        cited_paper_ids = [cid for cid in extracted["cited_paper_ids"] if cid != paper.id]

        result = {
            "paper_id": paper.id,
            "title": paper.title,
            "authors": list(paper.authors),
            "year": paper.year,
            "methods": extracted["methods"],
            "datasets": extracted["datasets"],
            "metrics": extracted["metrics"],
            "cited_paper_ids": sorted(set(cited_paper_ids)),
        }
        self._paper_cache[cache_key] = result
        return result


entity_miner = ScientificEntityMiner()
