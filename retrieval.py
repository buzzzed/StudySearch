"""
StudySearch retrieval: BM25 (always available, no API key) fused with optional local dense embeddings.

  * ``tokenize``      - lowercase word tokens + compound tokens (``4:15``, ``pfk-1``), light stemming
  * ``retrieve``      - conversation-aware hybrid retrieval over the passages of ONE notebook
  * ``Embedder``      - local ONNX sentence embedder (fastembed); entirely optional, off => BM25 only
  * ``highlight``     - HTML-escaped <mark> highlighting (document text is untrusted)

Nothing in this module touches the database or the network (except the one-time embedding-model download
that fastembed performs the first time the embedder loads).
"""
import html
import math
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

try:
    import snowballstemmer
    _stemmer = snowballstemmer.stemmer("english")
except Exception:  # pragma: no cover - stemming is a nicety
    _stemmer = None

INDEX_VERSION = 2          # bump when tokenisation / stored passage layout changes (triggers re-index)

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "may",
    "might", "this", "that", "these", "those", "it", "its", "they", "their", "them", "we", "our", "you", "your",
    "i", "me", "my", "he", "she", "his", "her", "from", "by", "as", "if", "so", "than", "then", "there", "here",
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how", "can", "about", "into", "over", "also",
    "any", "some", "go", "get", "got", "much", "many", "one", "ones", "up", "out", "off", "just", "tell", "me",
    "between", "during", "each", "both", "other", "such", "only", "own", "same", "too", "very", "s", "t",
}
QUERY_ONLY_STOP = {"about", "slide", "slides", "page", "pages", "section", "notes", "note", "deck", "document", "doc",
                   "file", "explain", "describe", "mean", "means", "meant"}

_WORD = re.compile(r"[a-z0-9]+(?:[-:.'+][a-z0-9]+)*\+?")


@dataclass
class RetrievalConfig:
    use_dense: bool = True
    rrf_k: int = 60
    w_bm25: float = 1.0
    w_dense: float = 1.0
    heading_boost: int = 2          # repeat heading tokens N times in the lexical index
    filename_tokens: bool = True
    k1: float = 1.2
    b: float = 0.75
    hist_user_weight: float = 0.5   # weight of earlier user questions when the question is a follow-up
    hist_assistant_weight: float = 0.15
    hist_turns: int = 2
    dense_history: bool = True
    pool: int = 30                  # candidates taken from each ranker before fusion
    # sufficiency gate (see ``assess``)
    gate_min_cov: float = 0.34      # lexical coverage of the best passage needed ...
    gate_min_dense: float = 0.50    # ... or dense similarity of the best passage needed
    gate_enabled: bool = False      # off: retrieval-level abstention did not separate answerable from unanswerable (eval/REPORT.md)


CONFIG = RetrievalConfig()


# ───────────────────────────── tokenisation ─────────────────────────────────
def _stem(w: str) -> str:
    if _stemmer is None or len(w) <= 3 or not w.isalpha():
        return w
    return _stemmer.stemWord(w)


def tokenize(text: str, drop_stop: bool = True, query: bool = False) -> List[str]:
    out: List[str] = []
    for m in _WORD.finditer((text or "").lower().replace("’", "'")):
        w = m.group(0)
        pieces = re.split(r"[-:.'+]", w)
        pieces = [p for p in pieces if p]
        if len(pieces) > 1:
            compound = w.rstrip(".'")
            out.append(compound)                      # "4:15", "pfk-1", "p.m"
        for p in pieces:
            if p.endswith("s") and p[:-1] and w.endswith("'s"):
                p = p[:-1]
            if drop_stop and (p in STOPWORDS or (query and p in QUERY_ONLY_STOP)):
                continue
            out.append(_stem(p))
    return out


def index_tokens(heading: str, text: str, doc_name: str = "", cfg: RetrievalConfig = None) -> List[str]:
    cfg = cfg or CONFIG
    toks: List[str] = []
    if heading:
        ht = tokenize(heading)
        toks.extend(ht * max(1, cfg.heading_boost))
    toks.extend(tokenize(text))
    if cfg.filename_tokens and doc_name:
        toks.extend(tokenize(re.sub(r"\.[A-Za-z0-9]+$", "", doc_name).replace("_", " ")))
    return toks


# ───────────────────────────── highlighting ─────────────────────────────────
def highlight(text: str, query: str) -> str:
    """Return HTML-safe text with query terms wrapped in <mark>. The source text is escaped FIRST."""
    q = set(tokenize(query, query=True))
    q |= {t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if t not in STOPWORDS}
    out, pos = [], 0
    for m in re.finditer(r"[A-Za-z0-9]+(?:[-:.'+][A-Za-z0-9]+)*", text or ""):
        out.append(html.escape(text[pos:m.start()], quote=False))
        w = m.group(0)
        pieces = tokenize(w, drop_stop=True, query=True)
        hit = any(p in q for p in pieces) or w.lower() in q
        esc = html.escape(w, quote=False)
        out.append(f"<mark>{esc}</mark>" if hit else esc)
        pos = m.end()
    out.append(html.escape((text or "")[pos:], quote=False))
    return "".join(out)


# ───────────────────────────── embeddings ───────────────────────────────────
class Embedder:
    """Local sentence embedder (fastembed / ONNX). ``vec`` methods return L2-normalised float32 arrays."""
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str = None, cache_dir: str = None):
        self.model_name = model or os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
        self.cache_dir = cache_dir or os.getenv("FASTEMBED_CACHE") or None
        self._model = None
        self._lock = threading.Lock()
        self.failed: Optional[str] = None

    def _load(self):
        with self._lock:
            if self._model is None and not self.failed:
                try:
                    from fastembed import TextEmbedding
                    kw = {"cache_dir": self.cache_dir} if self.cache_dir else {}
                    self._model = TextEmbedding(self.model_name, **kw)
                except Exception as e:  # missing package, no network on first run, ...
                    self.failed = f"{type(e).__name__}: {e}"
        return self._model

    @property
    def available(self) -> bool:
        return self._load() is not None

    def embed_passages(self, texts: Sequence[str]):
        import numpy as np
        m = self._load()
        if m is None:
            return None
        arr = np.array(list(m.embed(list(texts))), dtype="float32")
        return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)

    def embed_query(self, text: str):
        import numpy as np
        m = self._load()
        if m is None:
            return None
        v = np.array(list(m.embed([self.QUERY_PREFIX + text]))[0], dtype="float32")
        return v / max(float(np.linalg.norm(v)), 1e-9)


_EMBEDDER: Optional[object] = None
_EMBEDDER_INIT = False
_EMBEDDER_LOCK = threading.Lock()


def get_embedder():
    """The process-wide embedder, or None when semantic search is off / unavailable. Thread-safe."""
    global _EMBEDDER, _EMBEDDER_INIT
    if _EMBEDDER_INIT:
        return _EMBEDDER
    with _EMBEDDER_LOCK:
        if _EMBEDDER_INIT:
            return _EMBEDDER
        found = None
        if os.getenv("SEMANTIC_SEARCH", "auto").lower() not in ("off", "0", "false", "no"):
            try:
                import fastembed  # noqa: F401
                import numpy  # noqa: F401
                e = Embedder()
                found = e if e.available else None
            except Exception:
                found = None
        _EMBEDDER = found
        _EMBEDDER_INIT = True          # published only once the model is loaded (or known to be unavailable)
        return _EMBEDDER


def set_embedder(e) -> None:
    """Install a specific embedder (tests / experiments). ``None`` disables dense retrieval."""
    global _EMBEDDER, _EMBEDDER_INIT
    _EMBEDDER, _EMBEDDER_INIT = e, True


def vec_to_blob(v) -> bytes:
    return v.astype("float32").tobytes()


def blob_to_vec(b):
    import numpy as np
    return np.frombuffer(b, dtype="float32")


def passage_embed_text(heading: str, text: str) -> str:
    return f"{heading}\n{text}" if heading and not text.startswith(heading) else text


# ───────────────────────────── BM25 ─────────────────────────────────────────
class BM25:
    def __init__(self, token_lists: List[List[str]], k1: float, b: float):
        self.k1, self.b = k1, b
        self.N = len(token_lists)
        self.tf: List[Dict[str, int]] = []
        self.dl: List[int] = []
        df: Dict[str, int] = {}
        for toks in token_lists:
            f: Dict[str, int] = {}
            for t in toks:
                f[t] = f.get(t, 0) + 1
            self.tf.append(f)
            self.dl.append(len(toks))
            for t in f:
                df[t] = df.get(t, 0) + 1
        self.df = df
        self.avgdl = (sum(self.dl) / self.N) if self.N else 1.0

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)

    def scores(self, weights: Dict[str, float]) -> List[float]:
        out = [0.0] * self.N
        for term, w in weights.items():
            if term not in self.df:
                continue
            idf = self.idf(term)
            for i in range(self.N):
                f = self.tf[i].get(term)
                if not f:
                    continue
                out[i] += w * idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        return out


# ───────────────────────────── query building ───────────────────────────────
def build_query(question: str, history: Optional[List[dict]], cfg: RetrievalConfig, rewritten: str = None):
    """Lexical term weights + dense query text. Conversation history only *helps resolve* the question."""
    weights: Dict[str, float] = {}

    def add(text, w):
        for t in tokenize(text, query=True):
            weights[t] = max(weights.get(t, 0.0), w)

    add(rewritten or question, 1.0)
    if rewritten:
        add(question, 1.0)
    dense_text = rewritten or question
    if history:
        turns = [m for m in history if m.get("content")]
        users = [m["content"] for m in turns if m.get("role") == "user"][-cfg.hist_turns:]
        asst = [m["content"] for m in turns if m.get("role") == "assistant"][-1:]
        if not rewritten:  # an LLM rewrite already carries the context
            for u in users:
                add(u, cfg.hist_user_weight)
            for a in asst:
                add(a[:300], cfg.hist_assistant_weight)
            if cfg.dense_history and users:
                dense_text = f"{users[-1]} {question}"
    return weights, dense_text


# ───────────────────────────── retrieval ────────────────────────────────────
def _rank(scores: List[float], pool: int) -> List[int]:
    idx = [i for i, s in enumerate(scores) if s > 0]
    idx.sort(key=lambda i: scores[i], reverse=True)
    return idx[:pool]


def retrieve(question: str, history: Optional[List[dict]], chunks: List[dict], top_k: int = 8,
             cfg: RetrievalConfig = None, embedder=None, rewritten: str = None, extra_terms: str = "") -> dict:
    """
    ``chunks``: dicts with id, doc_name, tokens (list[str]), emb (float32 array or None), ...
    Returns {"results": [...], "weights": {...}, "assessment": {...}}; each result is a copy of its chunk with
    ``score`` (fused), ``bm25``, ``dense`` and the ranks from each ranker.
    """
    cfg = cfg or CONFIG
    if not chunks:
        return {"results": [], "weights": {}, "assessment": {"sufficient": False, "reason": "empty_notebook"}}
    weights, dense_text = build_query(question, history, cfg, rewritten)
    if extra_terms:
        for t in tokenize(extra_terms, query=True):
            weights.setdefault(t, 0.5)
    bm = BM25([c["tokens"] for c in chunks], cfg.k1, cfg.b)
    lex_scores = bm.scores(weights)
    lex_rank = _rank(lex_scores, cfg.pool)

    dense_scores = None
    dense_rank: List[int] = []
    if cfg.use_dense and embedder is not None and all(c.get("emb") is not None for c in chunks):
        qv = embedder.embed_query(dense_text)
        if qv is not None:
            import numpy as np
            mat = np.stack([c["emb"] for c in chunks])
            dense_scores = (mat @ qv).tolist()
            dense_rank = sorted(range(len(chunks)), key=lambda i: dense_scores[i], reverse=True)[:cfg.pool]

    fused: Dict[int, float] = {}
    for r, i in enumerate(lex_rank, 1):
        fused[i] = fused.get(i, 0.0) + cfg.w_bm25 / (cfg.rrf_k + r)
    for r, i in enumerate(dense_rank, 1):
        fused[i] = fused.get(i, 0.0) + cfg.w_dense / (cfg.rrf_k + r)
    order = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
    lex_pos = {i: r for r, i in enumerate(lex_rank, 1)}
    den_pos = {i: r for r, i in enumerate(dense_rank, 1)}
    results = []
    for i in order:
        c = dict(chunks[i])
        c.pop("emb", None)
        c.update(score=round(fused[i] * (cfg.rrf_k + 1), 4), bm25=round(lex_scores[i], 3),
                 dense=round(dense_scores[i], 3) if dense_scores is not None else None,
                 lex_rank=lex_pos.get(i), dense_rank=den_pos.get(i))
        results.append(c)
    assessment = assess(question, results, chunks, bm, cfg, dense_scores, lex_scores)
    return {"results": results, "weights": weights, "assessment": assessment}


def assess(question: str, results: List[dict], chunks: List[dict], bm: BM25, cfg: RetrievalConfig,
           dense_scores, lex_scores) -> dict:
    """
    Cheap evidence-sufficiency check. It is deliberately permissive - the answer model is the real judge of
    whether the notes contain the answer; this only short-circuits queries that match NOTHING relevant.

    lexical coverage = IDF-weighted share of the question's content terms found in the best candidate passage.
    """
    q_terms = set(tokenize(question, query=True))
    q_terms = {t for t in q_terms if t in bm.df or True}
    if not results:
        return {"sufficient": False, "reason": "no_match", "coverage": 0.0, "dense": None}
    total = sum(bm.idf(t) if t in bm.df else math.log(bm.N + 1.5) for t in q_terms) or 1.0
    best_cov = 0.0
    id_to_idx = {c["id"]: i for i, c in enumerate(chunks)}
    for r in results[:5]:
        toks = set(chunks[id_to_idx[r["id"]]]["tokens"])
        cov = sum((bm.idf(t) if t in bm.df else math.log(bm.N + 1.5)) for t in q_terms if t in toks) / total
        best_cov = max(best_cov, cov)
    top_dense = max(dense_scores) if dense_scores is not None else None
    ok = best_cov >= cfg.gate_min_cov or (top_dense is not None and top_dense >= cfg.gate_min_dense and best_cov > 0.0)
    if not cfg.gate_enabled:
        ok = True
    return {"sufficient": bool(ok), "reason": "ok" if ok else "low_overlap",
            "coverage": round(best_cov, 3), "dense": round(top_dense, 3) if top_dense is not None else None}
