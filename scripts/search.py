"""
HPE Jira AI Search — Standalone module v5.0
Loads BM25 + NumPy embeddings built by ingest.py.

Columns supported:
    Issue Type, Summary, Assignee, Reporter, Priority, Status, Resolution,
    Created, Updated, Due Date, Sprint, Description, Issue key, Issue id

Usage:
    from search import search_similar_tickets, format_results
    results = search_similar_tickets("login NPE after password reset", top_k=5)
    print(format_results("login NPE", results))
"""

import re, pickle
from pathlib import Path
import numpy as np

# ── Paths (must match ingest.py) ──────────────────────────────────────────────
DATA_DIR      = Path("HPE_JIRA")
INDEX_DIR     = DATA_DIR / "index"
EMB_PATH      = INDEX_DIR / "embeddings.bin"
EMB_META_PATH = INDEX_DIR / "embeddings.meta.pkl"
META_PATH     = INDEX_DIR / "metadata.pkl"
BM25_PATH     = INDEX_DIR / "bm25_index.pkl"
MODEL_NAME    = "all-MiniLM-L6-v2"

# ── Column aliases (must match ingest.py) ─────────────────────────────────────
FIELD_ALIASES = {
    "issue_key":  ["Issue key",  "Issue Key",  "Key"],
    "issue_id":   ["Issue id",   "Issue Id",   "ID"],
    "summary":    ["Summary",    "Title",      "Subject"],
    "issue_type": ["Issue Type", "Type"],
    "status":     ["Status"],
    "priority":   ["Priority"],
    "resolution": ["Resolution"],
    "assignee":   ["Assignee"],
    "reporter":   ["Reporter"],
    "created":    ["Created"],
    "updated":    ["Updated"],
    "due_date":   ["Due Date",   "Due date",   "DueDate"],
    "sprint":     ["Sprint"],
    "description":["Description"],
}

_JIRA_KEY_RE = re.compile(r'^[A-Z][A-Z0-9_]+-\d+$')


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_col(df_columns: list, *candidates) -> str | None:
    norm = {c.strip().lower(): c for c in df_columns}
    for c in candidates:
        found = norm.get(c.strip().lower())
        if found:
            return found
    return None


def _get(row, field: str, df_columns: list,
         default: str = "", maxlen: int = 0) -> str:
    col = _resolve_col(df_columns, *FIELD_ALIASES.get(field, []))
    if col is None:
        return default
    val = row.get(col, default)
    if val is None or (isinstance(val, float) and str(val) == "nan"):
        return default
    result = str(val).strip()
    return result[:maxlen] if maxlen and len(result) > maxlen else result


def _tokenize(text: str) -> list:
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text.lower())
    return re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', text)


# ─────────────────────────────────────────────────────────────────────────────
# Lazy-loaded globals
# ─────────────────────────────────────────────────────────────────────────────
_model      = None
_embeddings = None
_df         = None
_df_cols    = None
_bm25       = None


def _load_all():
    global _model, _embeddings, _df, _df_cols, _bm25

    if _model is not None:
        return  # already loaded

    missing = [str(p) for p in [EMB_PATH, EMB_META_PATH, META_PATH, BM25_PATH]
               if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Index files not found: {missing}\n"
            f"Run ingest.py first to build the search index."
        )

    print("[..] Loading search engine...")

    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer(MODEL_NAME)
    print("  [OK] Model loaded")

    with open(EMB_META_PATH, "rb") as f:
        meta = pickle.load(f)
    with open(EMB_PATH, "rb") as f:
        _embeddings = np.fromfile(
            f, dtype=meta.get("dtype", "float32")
        ).reshape(meta["shape"])
    print(f"  [OK] Embeddings: {_embeddings.shape[0]:,} x {_embeddings.shape[1]}")

    with open(META_PATH, "rb") as f:
        _df = pickle.load(f)
    _df_cols = _df.columns.tolist()
    print(f"  [OK] Metadata: {len(_df):,} tickets")

    with open(BM25_PATH, "rb") as f:
        bm25_data = pickle.load(f)
    _bm25 = bm25_data["bm25"] if isinstance(bm25_data, dict) else bm25_data
    print(f"  [OK] BM25 index loaded")
    print(f"\n[OK] Search engine ready — {_embeddings.shape[0]:,} tickets indexed.\n")


# ─────────────────────────────────────────────────────────────────────────────
# Core search
# ─────────────────────────────────────────────────────────────────────────────

def _dense_search(query: str, top_k: int) -> list[tuple[int, float]]:
    """Dense vector search using cosine similarity."""
    vec    = _model.encode([query], normalize_embeddings=True).astype("float32")
    scores = (_embeddings @ vec.T).flatten()
    top_idx = np.argpartition(scores, -top_k)[-top_k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    return [(int(i), float(scores[i])) for i in top_idx]


def _bm25_search(query: str, top_k: int) -> list[tuple[int, float]]:
    """BM25 keyword search with normalised scores."""
    if _bm25 is None:
        return []
    tokens     = _tokenize(query)
    raw_scores = _bm25.get_scores(tokens)
    top_idx    = np.argpartition(raw_scores, -top_k)[-top_k:]
    top_idx    = top_idx[np.argsort(raw_scores[top_idx])[::-1]]
    max_score  = float(raw_scores[top_idx[0]]) if len(top_idx) else 1.0
    if max_score == 0:
        return []
    return [(int(i), float(raw_scores[i]) / max_score) for i in top_idx]


def _hybrid_search(query: str, top_k: int,
                   dense_w: float = 0.7,
                   sparse_w: float = 0.3) -> list[tuple[int, float]]:
    """Fuse dense + BM25 with reciprocal rank."""
    candidates = top_k * 3
    dense      = _dense_search(query, candidates)
    sparse     = _bm25_search(query, candidates)
    scores: dict[int, float] = {}
    for idx, s in dense:
        scores[idx] = scores.get(idx, 0.0) + dense_w  * s
    for idx, s in sparse:
        scores[idx] = scores.get(idx, 0.0) + sparse_w * s
    return sorted(scores.items(), key=lambda x: -x[1])[:top_k]


def _build_result(idx: int, score: float) -> dict:
    row  = _df.iloc[idx]
    cols = _df_cols
    return {
        "similarity_percentage": round(score * 100, 2),
        "issue_key":    _get(row, "issue_key",  cols, default="N/A"),
        "issue_id":     _get(row, "issue_id",   cols, default="N/A"),
        "issue_type":   _get(row, "issue_type", cols, default="N/A"),
        "summary":      _get(row, "summary",    cols, default="N/A"),
        "status":       _get(row, "status",     cols, default="N/A"),
        "priority":     _get(row, "priority",   cols, default="N/A"),
        "resolution":   _get(row, "resolution", cols, default="N/A"),
        "assignee":     _get(row, "assignee",   cols, default="N/A"),
        "reporter":     _get(row, "reporter",   cols, default="N/A"),
        "created":      _get(row, "created",    cols, default="N/A"),
        "updated":      _get(row, "updated",    cols, default="N/A"),
        "due_date":     _get(row, "due_date",   cols, default="N/A"),
        "sprint":       _get(row, "sprint",     cols, default="N/A"),
        "description":  _get(row, "description", cols, maxlen=500),
        "source_file":  str(row.get("_source_file", "")),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def search_similar_tickets(query: str, top_k: int = 5,
                           mode: str = "hybrid") -> list[dict]:
    """
    Search for Jira tickets similar to `query`.

    Args:
        query:  Natural language description of the issue.
        top_k:  Number of results to return (default 5).
        mode:   "hybrid" | "dense" | "bm25"

    Returns:
        List of result dicts sorted by similarity (descending).
    """
    _load_all()
    if mode == "dense":
        ranked = _dense_search(query, top_k)
    elif mode == "bm25":
        ranked = _bm25_search(query, top_k)
    else:
        ranked = _hybrid_search(query, top_k)
    return [_build_result(idx, score) for idx, score in ranked]


def format_results(query: str, results: list[dict]) -> str:
    """Format search results as a readable markdown string."""
    if not results:
        return "No similar tickets found."

    out = f"## Similar Tickets for: '{query}'\n\n"
    for i, r in enumerate(results, 1):
        sim  = r["similarity_percentage"]
        flag = ("LIKELY DUPLICATE" if sim > 80
                else "Possibly Related" if sim > 50
                else "Low Similarity")
        out += f"---\n### Match #{i} — {sim}% {flag}\n\n"
        out += (f"Ticket  : {r['issue_key']}  (ID: {r['issue_id']})\n"
                f"Type    : {r['issue_type']}\n"
                f"Summary : {r['summary']}\n"
                f"Status  : {r['status']}  | Priority: {r['priority']}\n"
                f"Resolved: {r['resolution']}\n"
                f"Assignee: {r['assignee']}  | Reporter: {r['reporter']}\n"
                f"Created : {r['created']}   | Updated: {r['updated']}\n"
                f"Due     : {r['due_date']}  | Sprint: {r['sprint']}\n")
        if r["description"].strip():
            out += f"\nDescription:\n{r['description']}\n"
        out += "\n"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    if not query:
        print('Usage: python search.py "your issue description here"')
        sys.exit(0)
    results = search_similar_tickets(query, top_k=5)
    print(format_results(query, results))