"""
Jira AI Search Agent — Production Server v3.1 (Fixed)
Key fixes:
  1. IndexIVFFlat instead of IVF-PQ (no lossy compression)
  2. nprobe raised to cover full index
  3. BM25 runs across all data (main + delta)
  4. RRF weights balanced: BM25 = semantic = 1.0
  5. Model switchable via MODEL_NAME env var
  6. Exact-match boost: query tokens found verbatim → score boosted
  7. Candidate pool enlarged for re-ranker
"""

import os, json, threading, time, pickle, sqlite3, re, uuid
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import numpy as np
from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    # dotenv is optional at runtime; environment variables still work.
    pass

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────
# Paths
# ─────────────────────────────────────────
DATA_DIR         = "HPE_JIRA/index"
INDEX_PATH       = f"{DATA_DIR}/faiss_index.bin"
DELTA_INDEX_PATH = f"{DATA_DIR}/faiss_delta.bin"
META_PATH        = f"{DATA_DIR}/metadata.pkl"
DELTA_META_PATH  = f"{DATA_DIR}/metadata_delta.pkl"
BM25_PATH        = f"{DATA_DIR}/bm25_index.pkl"
CLUSTERS_PATH    = f"{DATA_DIR}/clusters.pkl"
ANALYTICS_DB     = f"{DATA_DIR}/analytics.db"
# Numpy embedding paths (written by scripts/ingest.py)
EMB_PATH         = f"{DATA_DIR}/embeddings.bin"
EMB_META_PATH    = f"{DATA_DIR}/embeddings.meta.pkl"
UPLOAD_DIR       = f"{DATA_DIR}/uploads"

# ── Model selection: set env var to override ──────────────────
# Options (best → good):
#   multi-qa-mpnet-base-dot-v1   ← best for Q&A / bug search
#   all-mpnet-base-v2            ← best general accuracy
#   all-MiniLM-L6-v2             ← fast but weaker (old default)
MODEL_NAME   = os.getenv("JIRA_EMBED_MODEL",   "multi-qa-mpnet-base-dot-v1")
RERANKER_NAME = os.getenv("JIRA_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ─────────────────────────────────────────
# Global state
# ─────────────────────────────────────────
model       = None
reranker    = None
index       = None
delta_index = None
df          = None
delta_df    = None
bm25        = None
clusters    = None
ready       = False

# In-memory chat history per session (simple local memory).
chat_sessions = {}

ingest_status = {
    "running": False, "progress": 0, "total": 0,
    "message": "Idle", "last_run": None, "error": None, "phase": ""
}

# ─────────────────────────────────────────
# Chat / model integration
# ─────────────────────────────────────────
GITHUB_MODELS_BASE = os.getenv("GITHUB_MODELS_BASE", "https://models.github.ai")
GITHUB_MODELS_CHAT_PATH = os.getenv("GITHUB_MODELS_CHAT_PATH", "/inference/chat/completions")
GITHUB_CHAT_MODEL = os.getenv("GITHUB_CHAT_MODEL", "openai/gpt-4.1-mini")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

# Chat backend selection:
# - copilot-extension: send chat requests to your Copilot Extension backend URL
# - copilot-sdk-service: send chat requests to a backend that uses GitHub Copilot SDK
# - github-models: use GitHub Models REST API directly
# - auto: try Copilot SDK service, then Copilot Extension, then fall back to GitHub Models
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "copilot-extension").strip().lower()
COPILOT_EXTENSION_URL = os.getenv("COPILOT_EXTENSION_URL", "").strip()
COPILOT_EXTENSION_TOKEN = os.getenv("COPILOT_EXTENSION_TOKEN", "").strip()
COPILOT_SDK_SERVICE_URL = os.getenv("COPILOT_SDK_SERVICE_URL", "").strip()
MODEL_HTTP_TIMEOUT = int(os.getenv("MODEL_HTTP_TIMEOUT", "120"))
CHAT_HISTORY_LIMIT = int(os.getenv("CHAT_HISTORY_LIMIT", "20"))
CHAT_FORCE_JIRA_DEFAULT = os.getenv("CHAT_FORCE_JIRA_DEFAULT", "false").strip().lower() in ("1", "true", "yes")

JIRA_TRIGGER_RE = re.compile(
    r"(error|failure|exception|stack\s*trace|timeout|crash|not\s+working|"
    r"bug|incident|regression|cve|firmware|fwe-\d+|reported\s+before|"
    r"similar\s+ticket|known\s+fix|workaround)",
    re.IGNORECASE,
)

SYSTEM_PROMPT = (
    "You are a Jira support assistant integrated in a web chat. "
    "When Jira matches are provided, classify as duplicate/related/new based on similarity: "
    ">80 duplicate, 50-80 related, <50 likely new. "
    "For top matches include similarity, ticket ID, assignee, status, resolution, short summary, "
    "likely reasons, and recommended next steps. "
    "Be concise and factual."
)


def _trim_history(messages, max_messages=CHAT_HISTORY_LIMIT):
    if len(messages) <= max_messages:
        return messages
    return messages[-max_messages:]


def _should_use_jira_search(user_query: str) -> bool:
    return bool(JIRA_TRIGGER_RE.search(user_query or ""))


def _build_jira_context(user_query: str, top_k=5):
    if not ready:
        return {"used": False, "reason": "index_not_ready", "results": []}

    t0 = time.time()
    try:
        results = hybrid_search(user_query, top_k=top_k, filters={}, use_reranker=True, use_hyde=False, mode="hybrid")
        return {
            "used": True,
            "reason": "intent_triggered",
            "latency_ms": round((time.time() - t0) * 1000, 1),
            "results": results,
            "formatted_summary": format_results(user_query, results, top_k),
        }
    except Exception as e:
        return {
            "used": False,
            "reason": f"search_error: {e}",
            "results": [],
        }


def _github_models_chat(messages, stream=False):
    if not GITHUB_TOKEN:
        raise RuntimeError("GITHUB_TOKEN is not configured in environment.")

    url = f"{GITHUB_MODELS_BASE.rstrip('/')}{GITHUB_MODELS_CHAT_PATH}"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GITHUB_CHAT_MODEL,
        "messages": messages,
        "temperature": 0.2,
        "stream": bool(stream),
    }
    return requests.post(url, headers=headers, json=payload, timeout=MODEL_HTTP_TIMEOUT, stream=bool(stream))


def _copilot_extension_chat(messages, stream=False):
    if not COPILOT_EXTENSION_URL:
        raise RuntimeError("COPILOT_EXTENSION_URL is not configured in environment.")

    headers = {
        "Content-Type": "application/json",
    }
    if COPILOT_EXTENSION_TOKEN:
        headers["Authorization"] = f"Bearer {COPILOT_EXTENSION_TOKEN}"

    payload = {
        "model": GITHUB_CHAT_MODEL,
        "messages": messages,
        "temperature": 0.2,
        "stream": bool(stream),
    }
    return requests.post(
        COPILOT_EXTENSION_URL,
        headers=headers,
        json=payload,
        timeout=MODEL_HTTP_TIMEOUT,
        stream=bool(stream),
    )


def _copilot_sdk_service_chat(session_id, user_query):
    if not COPILOT_SDK_SERVICE_URL:
        raise RuntimeError("COPILOT_SDK_SERVICE_URL is not configured in environment.")

    headers = {
        "Content-Type": "application/json",
    }
    payload = {
        "sessionId": session_id,
        "message": user_query,
    }
    return requests.post(
        COPILOT_SDK_SERVICE_URL,
        headers=headers,
        json=payload,
        timeout=MODEL_HTTP_TIMEOUT,
        stream=False,
    )


def _flatten_messages_for_sdk(messages, fallback_user_query=""):
    """
    Copilot SDK reference service accepts a single message string. Flatten the
    OpenAI-style messages so system/Jira context is preserved for SDK backends.
    """
    if not messages:
        return fallback_user_query or ""

    role_map = {
        "system": "SYSTEM",
        "user": "USER",
        "assistant": "ASSISTANT",
        "tool": "TOOL",
    }
    parts = []
    for m in messages:
        role = role_map.get(str(m.get("role", "user")).lower(), "USER")
        content = str(m.get("content", "")).strip()
        if not content:
            continue
        parts.append(f"[{role}]\n{content}")

    flattened = "\n\n".join(parts).strip()
    return flattened or (fallback_user_query or "")


def _dispatch_chat_request(messages, stream=False, session_id=None, user_query=None):
    backend = MODEL_BACKEND if MODEL_BACKEND else "copilot-extension"

    if backend == "copilot-sdk-service":
        sdk_prompt = _flatten_messages_for_sdk(messages, fallback_user_query=user_query)
        return _copilot_sdk_service_chat(session_id, sdk_prompt), "copilot-sdk-service"

    if backend == "copilot-extension":
        return _copilot_extension_chat(messages, stream=stream), "copilot-extension"

    if backend == "github-models":
        return _github_models_chat(messages, stream=stream), "github-models"

    if backend == "auto":
        if COPILOT_SDK_SERVICE_URL:
            try:
                resp = _copilot_sdk_service_chat(session_id, user_query)
                if resp.status_code < 500:
                    return resp, "copilot-sdk-service"
            except Exception:
                pass
        if COPILOT_EXTENSION_URL:
            try:
                resp = _copilot_extension_chat(messages, stream=stream)
                if resp.status_code < 500:
                    return resp, "copilot-extension"
            except Exception:
                pass
        return _github_models_chat(messages, stream=stream), "github-models"

    raise RuntimeError(f"Unsupported MODEL_BACKEND: {backend}")


def _extract_text_from_non_stream_response(resp_json):
    # OpenAI-compatible response shape.
    try:
        content = resp_json["choices"][0]["message"]["content"]
        if isinstance(content, list):
            return "".join(str(item.get("text", "")) for item in content if isinstance(item, dict)).strip()
        return str(content)
    except Exception:
        pass

    # Copilot SDK service example shape from docs.
    if isinstance(resp_json, dict):
        if isinstance(resp_json.get("content"), str):
            return resp_json.get("content", "").strip()
        data = resp_json.get("data")
        if isinstance(data, dict) and isinstance(data.get("content"), str):
            return data.get("content", "").strip()
        reply = resp_json.get("reply")
        if isinstance(reply, str):
            return reply.strip()

    return "I could not parse model output."


def _extract_delta_from_stream_chunk(chunk):
    # OpenAI-compatible streaming chunks.
    try:
        delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
        if isinstance(delta, str) and delta:
            return delta
    except Exception:
        pass

    # Generic fallback streaming keys used by some backends.
    for key in ("delta", "content", "text"):
        value = chunk.get(key)
        if isinstance(value, str) and value:
            return value
    data = chunk.get("data")
    if isinstance(data, dict):
        for key in ("deltaContent", "content", "text"):
            value = data.get(key)
            if isinstance(value, str) and value:
                return value

    return ""


def _compose_model_messages(session_history, user_query, jira_ctx):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(session_history)

    if jira_ctx.get("used") and jira_ctx.get("results"):
        jira_blob = {
            "jira_search_used": True,
            "jira_reason": jira_ctx.get("reason"),
            "jira_latency_ms": jira_ctx.get("latency_ms"),
            "jira_top_matches": jira_ctx.get("results", []),
        }
        messages.append({
            "role": "system",
            "content": "JIRA_CONTEXT_JSON:\n" + json.dumps(jira_blob, ensure_ascii=True),
        })

    messages.append({"role": "user", "content": user_query})
    return messages

COL = {
    "key":         "Issue key",
    "type":        "Issue Type",
    "summary":     "Summary",
    "status":      "Status",
    "priority":    "Priority",
    "resolution":  "Resolution",
    "assignee":    "Assignee",
    "reporter":    "Reporter",
    "created":     "Created",
    "updated":     "Updated",
    "resolved":    "Resolved",
    "project":     "Project name",
    "project_key": "Project key",
    "description": "Description",
    "environment": "Environment",
    "steps":       "Custom field (Steps to Reproduce)",
    "expected":    "Custom field (Expected Result)",
    "actual":      "Custom field (Actual Result)",
    "workaround":  "Custom field (Support Hot Issues Workaround)",
}

# ─────────────────────────────────────────
# Analytics DB
# ─────────────────────────────────────────
def init_analytics_db():
    conn = sqlite3.connect(ANALYTICS_DB)
    conn.execute("""CREATE TABLE IF NOT EXISTS searches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT, query TEXT, top_k INTEGER,
        filters TEXT, mode TEXT,
        results_count INTEGER, result_keys TEXT,
        latency_ms REAL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT, query TEXT, ticket_key TEXT, feedback TEXT
    )""")
    conn.commit(); conn.close()

# ─────────────────────────────────────────
# Tokenizer
# ─────────────────────────────────────────
def tokenize(text: str):
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text.lower())
    return re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', text)

# ─────────────────────────────────────────
# Startup
# ─────────────────────────────────────────
def load_assets():
    global model, reranker, index, delta_index, df, delta_df, bm25, clusters, ready
    import faiss
    from sentence_transformers import SentenceTransformer, CrossEncoder

    init_analytics_db()

    print(f"🔄 Loading bi-encoder: {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    print("✅ Bi-encoder ready")

    print("🔄 Loading cross-encoder re-ranker...")
    try:
        reranker = CrossEncoder(RERANKER_NAME, max_length=512)
        print("✅ Re-ranker ready")
    except Exception as e:
        print(f"⚠️  Re-ranker unavailable: {e}")

    if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
        print("🔄 Loading FAISS main index...")
        index = faiss.read_index(INDEX_PATH)
        # ── FIX #2: nprobe = 20% of nlist for much better recall ──
        if hasattr(index, 'nprobe'):
            nlist = getattr(index, 'nlist', 128)
            index.nprobe = max(64, nlist // 5)
            print(f"   nprobe set to {index.nprobe} (nlist={nlist})")
        with open(META_PATH, "rb") as f:
            df = pickle.load(f)
        print(f"✅ Main index: {index.ntotal:,} tickets")

        # ── FIX: verify model output dim matches the FAISS index dim ──────────
        index_dim = index.d
        model_dim = model.get_sentence_embedding_dimension()
        if model_dim != index_dim:
            print(f"⚠️  Dimension mismatch: model '{MODEL_NAME}' produces {model_dim}-d "
                  f"vectors but FAISS index expects {index_dim}-d.")
            print(f"   → Switching to 'all-MiniLM-L6-v2' (384-d) to match the index.")
            model = SentenceTransformer("all-MiniLM-L6-v2")
            new_dim = model.get_sentence_embedding_dimension()
            if new_dim != index_dim:
                raise RuntimeError(
                    f"Cannot resolve dimension mismatch: index is {index_dim}-d but "
                    f"'all-MiniLM-L6-v2' produces {new_dim}-d vectors. "
                    f"Please rebuild the index with MODEL_NAME='{MODEL_NAME}' "
                    f"or set JIRA_EMBED_MODEL to match the model used during ingest."
                )
            print(f"✅ Model switched to 'all-MiniLM-L6-v2' ({new_dim}-d) — matches index.")

    elif os.path.exists(EMB_PATH) and os.path.exists(EMB_META_PATH) and os.path.exists(META_PATH):
        # ── Fallback: load raw numpy embeddings from scripts/ingest.py ──
        print("🔄 No FAISS index found — loading numpy embeddings to build one...")
        with open(EMB_META_PATH, "rb") as f:
            emb_meta = pickle.load(f)
        shape = emb_meta["shape"]
        dtype = emb_meta.get("dtype", "float32")
        with open(EMB_PATH, "rb") as f:
            emb_matrix = np.fromfile(f, dtype=dtype).reshape(shape)
        emb_matrix = np.ascontiguousarray(emb_matrix, dtype="float32")
        faiss.normalize_L2(emb_matrix)
        dim = emb_matrix.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(emb_matrix)
        with open(META_PATH, "rb") as f:
            df = pickle.load(f)
        print(f"✅ Built FlatIP index from embeddings: {index.ntotal:,} tickets")

        # ── FIX: verify model output dim matches the embeddings dim ───────────
        model_dim = model.get_sentence_embedding_dimension()
        if model_dim != dim:
            print(f"⚠️  Dimension mismatch: model '{MODEL_NAME}' produces {model_dim}-d "
                  f"vectors but embeddings.bin is {dim}-d.")
            print(f"   → Switching to 'all-MiniLM-L6-v2' (384-d) to match the embeddings.")
            model = SentenceTransformer("all-MiniLM-L6-v2")
            new_dim = model.get_sentence_embedding_dimension()
            if new_dim != dim:
                raise RuntimeError(
                    f"Cannot resolve dimension mismatch: embeddings are {dim}-d but "
                    f"'all-MiniLM-L6-v2' produces {new_dim}-d vectors. "
                    f"Please rebuild the index with MODEL_NAME='{MODEL_NAME}' "
                    f"or set JIRA_EMBED_MODEL to match the model used during ingest."
                )
            print(f"✅ Model switched to 'all-MiniLM-L6-v2' ({new_dim}-d) — matches embeddings.")

    else:
        print("⚠️  No index found in HPE_JIRA/index/. Run scripts/ingest.py or use /ingest to build first.")

    # ── Shared: delta, BM25, clusters — loaded regardless of which path above ran ──
    if index is not None:
        if os.path.exists(DELTA_INDEX_PATH) and os.path.exists(DELTA_META_PATH):
            delta_index = faiss.read_index(DELTA_INDEX_PATH)
            if hasattr(delta_index, 'nprobe'):
                delta_index.nprobe = max(32, getattr(delta_index, 'nlist', 64) // 5)
            with open(DELTA_META_PATH, "rb") as f:
                delta_df = pickle.load(f)
            print(f"✅ Delta index: {delta_index.ntotal:,} tickets")

        if os.path.exists(BM25_PATH):
            with open(BM25_PATH, "rb") as f:
                bm25 = pickle.load(f)
            print("✅ BM25 loaded")

        if os.path.exists(CLUSTERS_PATH):
            with open(CLUSTERS_PATH, "rb") as f:
                clusters = pickle.load(f)
            print(f"✅ Clusters: {len(clusters.get('groups',[]))} duplicate groups")

        ready = True

    print(f"🚀 Server ready. Model: {MODEL_NAME}\n")

# ─────────────────────────────────────────
# HyDE expansion
# ─────────────────────────────────────────
def hyde_expand(query: str) -> str:
    return (
        f"Bug report: {query}. Steps: user attempts action, system fails. "
        f"Expected: operation completes successfully. Actual: error occurs. Priority: High. "
        f"Issue summary: {query}. Environment: production. "
        f"Resolution: investigated and fixed by engineering team."
    )

# ─────────────────────────────────────────
# Metadata filtering
# ─────────────────────────────────────────
def passes_filters(row, filters: dict) -> bool:
    if not filters:
        return True
    for fkey, col_name, is_list in [
        ("project_key", COL["project_key"], True),
        ("status",      COL["status"],      True),
        ("priority",    COL["priority"],    True),
        ("issue_type",  COL["type"],        True),
        ("assignee",    COL["assignee"],    False),
    ]:
        fval = filters.get(fkey)
        if not fval:
            continue
        cell = str(row.get(col_name, "")).lower()
        if is_list and isinstance(fval, list):
            if cell not in [v.lower() for v in fval]:
                return False
        else:
            if cell != str(fval).lower():
                return False
    return True

# ─────────────────────────────────────────
# Row → dict
# ─────────────────────────────────────────
def row_to_dict(row, sim_pct):
    return {
        "similarity_percentage": sim_pct,
        "issue_key":    str(row.get(COL["key"],         "N/A")),
        "issue_type":   str(row.get(COL["type"],         "N/A")),
        "summary":      str(row.get(COL["summary"],      "N/A")),
        "status":       str(row.get(COL["status"],       "N/A")),
        "priority":     str(row.get(COL["priority"],     "N/A")),
        "resolution":   str(row.get(COL["resolution"],   "N/A")),
        "assignee":     str(row.get(COL["assignee"],     "N/A")),
        "reporter":     str(row.get(COL["reporter"],     "N/A")),
        "created":      str(row.get(COL["created"],      "N/A")),
        "updated":      str(row.get(COL["updated"],      "N/A")),
        "resolved":     str(row.get(COL["resolved"],     "N/A")),
        "project_name": str(row.get(COL["project"],      "N/A")),
        "project_key":  str(row.get(COL["project_key"],  "N/A")),
        "description":  str(row.get(COL["description"],  ""))[:600],
        "environment":  str(row.get(COL["environment"],  ""))[:300],
        "steps":        str(row.get(COL["steps"],        ""))[:400],
        "expected":     str(row.get(COL["expected"],     ""))[:300],
        "actual":       str(row.get(COL["actual"],       ""))[:300],
        "workaround":   str(row.get(COL["workaround"],   ""))[:500],
        "comments":     str(row.get("all_comments",      ""))[:800],
        "labels":       str(row.get("all_labels",        "N/A")),
        "components":   str(row.get("all_components",    "N/A")),
    }

# ─────────────────────────────────────────
# Exact-match boost helper
# ─────────────────────────────────────────
def exact_match_boost(query: str, row) -> float:
    """
    Returns an additive score bonus when query tokens appear verbatim
    in the ticket summary or description. Ensures exact matches always
    surface at the top even when semantic score is average.
    """
    q_lower   = query.lower()
    q_tokens  = set(tokenize(q_lower))
    summary   = str(row.get(COL["summary"],     "")).lower()
    desc      = str(row.get(COL["description"], "")).lower()
    combined  = summary + " " + desc

    # Substring match in summary → strongest signal
    if q_lower in summary:
        return 0.35
    # Substring match anywhere
    if q_lower in combined:
        return 0.20
    # Token overlap ratio
    text_tokens = set(tokenize(combined))
    if not q_tokens:
        return 0.0
    overlap = len(q_tokens & text_tokens) / len(q_tokens)
    return overlap * 0.10


# ─────────────────────────────────────────
# Hybrid search: BM25 + FAISS + RRF + Re-rank
# ─────────────────────────────────────────
def hybrid_search(query, top_k=5, filters=None, use_reranker=True,
                  use_hyde=False, mode="hybrid"):
    import faiss
    filters = filters or {}
    RRF_K   = 60
    # FIX #7: Much larger candidate pool so re-ranker has more to work with
    pool    = min(top_k * 20, 200)

    sources = [(df, index), (delta_df, delta_index)]
    sources = [(f, i) for f, i in sources if f is not None and i is not None]
    if not sources:
        return []

    # ── BM25 scores ─────────────────────────────────────────────
    bm25_scores = {}  # issue_key -> score
    if bm25 and mode in ("hybrid", "keyword"):
        try:
            q_tokens = tokenize(query)
            # FIX #3: run BM25 across ALL frames, not just main
            for frame, _ in sources:
                n   = len(frame)
                raw = bm25.get_scores(q_tokens)
                top_idx = np.argsort(raw[:n])[::-1][:pool]
                for idx in top_idx:
                    if raw[idx] <= 0:
                        continue
                    row = frame.iloc[idx]
                    if not passes_filters(row, filters):
                        continue
                    key = str(row.get(COL["key"], f"__bm25_{idx}__"))
                    bm25_scores[key] = max(bm25_scores.get(key, 0.0), float(raw[idx]))
        except Exception as e:
            print(f"⚠️ BM25 error: {e}")

    # ── Semantic FAISS scores ────────────────────────────────────
    semantic_scores = {}  # issue_key -> score
    if mode in ("hybrid", "semantic"):
        embed_text = hyde_expand(query) if use_hyde else query
        q_vec = model.encode([embed_text], batch_size=1).astype("float32")
        faiss.normalize_L2(q_vec)

        for frame, idx in sources:
            k = min(pool, idx.ntotal)
            if k == 0:
                continue
            # ── FIX: guard against dimension mismatch at search time ──────────
            if q_vec.shape[1] != idx.d:
                raise RuntimeError(
                    f"Query vector dimension ({q_vec.shape[1]}) does not match "
                    f"FAISS index dimension ({idx.d}). The index was built with a "
                    f"different model than '{MODEL_NAME}'. Re-run ingest.py with "
                    f"JIRA_EMBED_MODEL={MODEL_NAME}, or set JIRA_EMBED_MODEL to "
                    f"match the model originally used during ingest (likely "
                    f"'all-MiniLM-L6-v2' for a {idx.d}-d index)."
                )
            dists, idxs = idx.search(q_vec, k)
            for score, raw_idx in zip(dists[0], idxs[0]):
                if raw_idx == -1:
                    continue
                row = frame.iloc[raw_idx]
                if not passes_filters(row, filters):
                    continue
                key = str(row.get(COL["key"], f"__sem_{raw_idx}__"))
                if key not in semantic_scores or score > semantic_scores[key]:
                    semantic_scores[key] = float(score)

    # ── Reciprocal Rank Fusion ───────────────────────────────────
    # FIX #4: equal weight for BM25 and semantic (both 1.0)
    rrf = defaultdict(float)

    if semantic_scores:
        for rank, (key, _) in enumerate(
                sorted(semantic_scores.items(), key=lambda x: -x[1])):
            rrf[key] += 1.0 / (RRF_K + rank + 1)

    if bm25_scores:
        for rank, (key, _) in enumerate(
                sorted(bm25_scores.items(), key=lambda x: -x[1])):
            # FIX #4: was 0.7, now 1.0 — equal weight
            rrf[key] += 1.0 / (RRF_K + rank + 1)

    if not rrf:
        return []

    # ── Build key → row lookup ───────────────────────────────────
    key_to_row = {}
    for frame, _ in sources:
        for _, row in frame.iterrows():
            k = str(row.get(COL["key"], ""))
            if k and k not in key_to_row:
                key_to_row[k] = row

    # ── Apply exact-match boost BEFORE re-ranker ────────────────
    boosted_rrf = {}
    for key, rrf_score in rrf.items():
        if key in key_to_row:
            boost = exact_match_boost(query, key_to_row[key])
            boosted_rrf[key] = rrf_score + boost

    rerank_n      = min(top_k * 8, 80)
    ranked_keys   = sorted(boosted_rrf.items(), key=lambda x: -x[1])[:rerank_n]
    candidates    = [(key, sc, key_to_row[key])
                     for key, sc in ranked_keys if key in key_to_row]

    # ── Cross-encoder re-ranking ────────────────────────────────
    if use_reranker and reranker and len(candidates) > top_k:
        pairs = [
            [query,
             f"{row.get(COL['summary'], '')} "
             f"{str(row.get(COL['description'], ''))[:400]} "
             f"{str(row.get(COL['steps'], ''))[:200]}"]
            for (_, _, row) in candidates
        ]
        try:
            ce_scores = reranker.predict(pairs, batch_size=32)
            candidates = [c for c, _ in
                          sorted(zip(candidates, ce_scores), key=lambda x: -x[1])]
        except Exception as e:
            print(f"⚠️ Re-ranker error: {e}")

    # ── Final results ────────────────────────────────────────────
    results = []
    for (key, rrf_score, row) in candidates[:top_k]:
        raw_sim = semantic_scores.get(key, rrf_score)
        sim_pct = round(min(float(raw_sim) * 100, 99.9), 1)
        results.append(row_to_dict(row, sim_pct))

    return results

# ─────────────────────────────────────────
# Formatted text output
# ─────────────────────────────────────────
def format_results(query, results, requested_k):
    if not results:
        return "No similar tickets found."
    found = len(results)
    note  = (f"\n> ℹ️ Requested {requested_k}, found {found} unique ticket"
             f"{'s' if found != 1 else ''}.\n") if found < requested_k else ""
    out   = f"## Similar Tickets: '{query}'\n{note}\n"
    for i, r in enumerate(results, 1):
        s    = r["similarity_percentage"]
        flag = ("🔴 LIKELY DUPLICATE" if s > 80 else
                "🟡 Possibly Related"  if s > 50 else "🟢 Low Similarity")
        out += f"---\n### #{i} — {s}% {flag}\n"
        out += f"**{r['issue_key']}** | {r['issue_type']} | {r['project_name']}\n"
        out += f"**{r['summary']}**\n"
        out += f"Status: {r['status']} | Priority: {r['priority']} | Resolution: {r['resolution']}\n"
        out += f"Assignee: {r['assignee']} | Created: {r['created']}\n\n"
        if r['description'].strip():
            out += f"Description: {r['description']}\n\n"
        if r['workaround'].strip():
            out += f"Workaround: {r['workaround']}\n\n"
        if r['comments'].strip():
            out += f"Solution: {r['comments']}\n\n"
    return out

# ─────────────────────────────────────────
# Analytics logger
# ─────────────────────────────────────────
def log_search(query, top_k, filters, mode, results, latency_ms):
    try:
        conn = sqlite3.connect(ANALYTICS_DB)
        conn.execute(
            "INSERT INTO searches "
            "(ts,query,top_k,filters,mode,results_count,result_keys,latency_ms) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (datetime.utcnow().isoformat(), query, top_k,
             json.dumps(filters or {}), mode, len(results),
             json.dumps([r["issue_key"] for r in results]),
             round(latency_ms, 1))
        )
        conn.commit(); conn.close()
    except Exception:
        pass

# ─────────────────────────────────────────
# Background ingest
# ─────────────────────────────────────────

def _load_csv_robust(path: str):
    """
    Try multiple encodings in order. Falls back to errors='replace' (never fails).
    Covers UTF-8, UTF-8 BOM, Windows-1252, Latin-1, iso-8859-1, cp1250.
    """
    import pandas as pd
    ENCODINGS = ["utf-8", "utf-8-sig", "cp1252", "latin-1", "iso-8859-1", "cp1250"]
    for enc in ENCODINGS:
        try:
            df = pd.read_csv(path, low_memory=False, encoding=enc)
            print(f"   [OK] {Path(path).name} loaded with encoding: {enc}")
            return df.fillna("")
        except (UnicodeDecodeError, UnicodeError):
            continue
        except Exception as e:
            raise RuntimeError(f"Failed to read {Path(path).name}: {e}") from e
    # Last resort — replace undecodable bytes
    print(f"   [!!] All encodings failed for {Path(path).name} — using replacement chars")
    return pd.read_csv(path, low_memory=False, encoding="utf-8", errors="replace").fillna("")

def run_ingest(csv_path: str, mode: str = "full"):
    global model, index, delta_index, df, delta_df, bm25, clusters, ready, ingest_status
    import faiss, pandas as pd

    ingest_status.update(running=True, error=None, progress=0,
                         message="Loading CSV...", phase="load")
    try:
        df_new = _load_csv_robust(csv_path)
        total  = len(df_new)
        ingest_status.update(total=total, message=f"Loaded {total:,} tickets")

        def merge_cols(prefix):
            cols = [c for c in df_new.columns
                    if c == prefix or c.startswith(f"{prefix}.")]
            if not cols:
                return pd.Series([""] * total)
            return df_new[cols].apply(
                lambda r: " | ".join(
                    str(v) for v in r if str(v).strip() not in ("", "nan")),
                axis=1)

        df_new["all_comments"]   = merge_cols("Comment")
        df_new["all_labels"]     = merge_cols("Labels")
        df_new["all_components"] = merge_cols("Component/s")

        def col(name):
            return df_new.get(name, pd.Series([""] * total)).astype(str)

        df_new["combined_text"] = (
            "Summary: "      + col(COL["summary"])     + " | " +
            "Issue Type: "   + col(COL["type"])         + " | " +
            "Description: "  + col(COL["description"])  + " | " +
            "Environment: "  + col(COL["environment"])  + " | " +
            "Steps: "        + col(COL["steps"])        + " | " +
            "Expected: "     + col(COL["expected"])     + " | " +
            "Actual: "       + col(COL["actual"])       + " | " +
            "Resolution: "   + col(COL["resolution"])   + " | " +
            "Labels: "       + df_new["all_labels"]     + " | " +
            "Components: "   + df_new["all_components"] + " | " +
            "Workaround: "   + col(COL["workaround"])   + " | " +
            "Comments: "     + df_new["all_comments"]
        )

        # BM25
        ingest_status.update(phase="bm25", message="Building BM25 index...")
        from rank_bm25 import BM25Okapi
        tokenized = [tokenize(t) for t in df_new["combined_text"].tolist()]
        new_bm25  = BM25Okapi(tokenized)
        with open(BM25_PATH, "wb") as f:
            pickle.dump(new_bm25, f)

        # Embeddings
        ingest_status.update(phase="embed", message="Embedding tickets...")
        # Small batch size to avoid OOM on CPU — each MPNet batch at 256 can
        # require 3 GB+ RAM; 32 keeps peak usage well under 1 GB per batch.
        batch_size = 32
        all_embs   = []
        for i in range(0, total, batch_size):
            batch = df_new["combined_text"].iloc[i:i+batch_size].tolist()
            all_embs.append(model.encode(batch, show_progress_bar=False,
                                         batch_size=batch_size))
            ingest_status["progress"] = min(i + batch_size, total)
            ingest_status["message"]  = (
                f"Embedding {ingest_status['progress']:,}/{total:,}...")

        emb_matrix = np.vstack(all_embs).astype("float32")
        dim = emb_matrix.shape[1]
        faiss.normalize_L2(emb_matrix)

        # ── FIX #1: IVFFlat instead of IVF-PQ (no lossy compression) ──
        ingest_status.update(phase="index", message="Building FAISS IVFFlat index...")
        if mode == "full":
            nlist = min(4096, max(64, total // 50))  # more clusters = better recall
            quantizer = faiss.IndexFlatIP(dim)
            # IVFFlat: exact distances within each cluster, no PQ compression
            new_idx = faiss.IndexIVFFlat(quantizer, dim, nlist,
                                          faiss.METRIC_INNER_PRODUCT)
            train_n   = min(total, 250_000)
            ingest_status["message"] = f"Training FAISS on {train_n:,} vectors..."
            new_idx.train(emb_matrix[:train_n])
            new_idx.add(emb_matrix)
            # FIX #2: nprobe = 20% of nlist
            new_idx.nprobe = max(64, nlist // 5)
            print(f"   IVFFlat: nlist={nlist}, nprobe={new_idx.nprobe}")
            faiss.write_index(new_idx, INDEX_PATH)
            with open(META_PATH, "wb") as f:
                pickle.dump(df_new, f)
        else:
            new_idx = faiss.IndexFlatIP(dim)
            new_idx.add(emb_matrix)
            faiss.write_index(new_idx, DELTA_INDEX_PATH)
            with open(DELTA_META_PATH, "wb") as f:
                pickle.dump(df_new, f)

        # Clustering
        ingest_status.update(phase="cluster", message="Detecting duplicate clusters...")
        try:
            _build_clusters(emb_matrix, df_new)
        except Exception as ce:
            print(f"⚠️  Clustering failed (non-fatal): {ce}")

        # Hot-reload into memory
        if mode == "full":
            index = new_idx
            if hasattr(index, 'nprobe'):
                index.nprobe = max(64, getattr(index, 'nlist', 128) // 5)
            df    = df_new
            bm25  = new_bm25
        else:
            delta_index = new_idx
            delta_df    = df_new

        ready = True
        ingest_status.update(
            progress=total,
            message=f"✅ Done! {total:,} tickets indexed.",
            last_run=datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            phase="done"
        )

    except Exception as e:
        ingest_status.update(error=str(e), message=f"❌ {e}", phase="error")
        import traceback; traceback.print_exc()
    finally:
        ingest_status["running"] = False

# ─────────────────────────────────────────
# Duplicate clustering (Union-Find)
# ─────────────────────────────────────────
def _build_clusters(embeddings, frame, threshold=0.88):
    import faiss
    n   = len(embeddings)
    emb = embeddings.copy()
    faiss.normalize_L2(emb)

    flat = faiss.IndexFlatIP(emb.shape[1])
    flat.add(emb)
    D, I = flat.search(emb, min(10, n))

    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b): parent[find(a)] = find(b)

    for i in range(n):
        for j, s in zip(I[i], D[i]):
            if j != i and s >= threshold:
                union(i, int(j))

    groups_map = defaultdict(list)
    for i in range(n): groups_map[find(i)].append(i)

    groups = []
    for _, members in groups_map.items():
        if len(members) < 2: continue
        tickets = [{
            "key":     str(frame.iloc[m].get(COL["key"],     "N/A")),
            "summary": str(frame.iloc[m].get(COL["summary"], "N/A")),
            "status":  str(frame.iloc[m].get(COL["status"],  "N/A")),
            "project": str(frame.iloc[m].get(COL["project"], "N/A")),
            "created": str(frame.iloc[m].get(COL["created"], "N/A")),
        } for m in members]
        groups.append({"size": len(members), "tickets": tickets})

    groups.sort(key=lambda g: -g["size"])
    global clusters
    clusters = {
        "groups": groups,
        "total_groups":   len(groups),
        "total_affected": sum(g["size"] for g in groups),
        "built_at":       datetime.utcnow().isoformat(),
        "threshold":      threshold,
    }
    with open(CLUSTERS_PATH, "wb") as f:
        pickle.dump(clusters, f)
    print(f"✅ Clusters: {len(groups)} groups, {clusters['total_affected']} affected")

# ─────────────────────────────────────────
# Routes
# ─────────────────────────────────────────
@app.route("/search", methods=["POST"])
def search():
    if not ready:
        return jsonify({"error": "Index not ready. Run /ingest first."}), 503
    t0   = time.time()
    data = request.json or {}
    query   = data.get("query", "").strip()
    top_k   = int(data.get("top_k", 5))
    filters = data.get("filters", {})
    mode    = data.get("mode", "hybrid")
    rerank  = bool(data.get("rerank", True))
    hyde    = bool(data.get("hyde", False))

    if not query:
        return jsonify({"error": "query is required"}), 400

    results  = hybrid_search(query, top_k, filters, rerank, hyde, mode)
    latency  = (time.time() - t0) * 1000
    log_search(query, top_k, filters, mode, results, latency)

    return jsonify({
        "query":             query,
        "requested":         top_k,
        "total_matches":     len(results),
        "latency_ms":        round(latency, 1),
        "mode":              mode,
        "reranked":          rerank and reranker is not None,
        "hyde":              hyde,
        "filters_applied":   bool(filters),
        "results":           results,
        "formatted_summary": format_results(query, results, top_k),
    })


@app.route("/health", methods=["GET"])
def health():
    main_n  = int(df.shape[0])       if df       is not None else 0
    delta_n = int(delta_df.shape[0]) if delta_df is not None else 0
    return jsonify({
        "status":         "ok" if ready else "no_index",
        "ready":          ready,
        "total_tickets":  main_n + delta_n,
        "main_tickets":   main_n,
        "delta_tickets":  delta_n,
        "bm25_ready":     bm25     is not None,
        "reranker_ready": reranker is not None,
        "clusters_ready": clusters is not None,
        "embed_model":    MODEL_NAME,
    })


@app.route("/stats", methods=["GET"])
def stats():
    if not ready or df is None:
        return jsonify({"error": "Not ready"}), 503
    import pandas as pd
    all_df = pd.concat([f for f in [df, delta_df] if f is not None], ignore_index=True)
    total  = int(all_df.shape[0])

    def vc(col, n=12):
        if col not in all_df.columns: return {}
        return {str(k): int(v) for k, v in all_df[col].value_counts().head(n).items()}

    trend = {}
    try:
        dates   = pd.to_datetime(all_df[COL["created"]], errors="coerce").dropna()
        monthly = dates.dt.to_period("M").value_counts().sort_index()
        trend   = {str(k): int(v) for k, v in monthly.tail(24).items()}
    except Exception: pass

    res_avg = None
    try:
        c = pd.to_datetime(all_df[COL["created"]],  errors="coerce")
        r = pd.to_datetime(all_df[COL["resolved"]], errors="coerce")
        d = (r - c).dt.days.dropna()
        d = d[d >= 0]
        if len(d): res_avg = round(float(d.mean()), 1)
    except Exception: pass

    return jsonify({
        "total_tickets":       total,
        "by_status":           vc(COL["status"]),
        "by_priority":         vc(COL["priority"]),
        "by_type":             vc(COL["type"]),
        "by_project":          vc(COL["project"], 15),
        "by_resolution":       vc(COL["resolution"]),
        "by_assignee":         vc(COL["assignee"]),
        "monthly_trend":       trend,
        "avg_resolution_days": res_avg,
        "duplicate_groups":    clusters["total_groups"]   if clusters else 0,
        "duplicate_affected":  clusters["total_affected"] if clusters else 0,
        "last_ingest":         ingest_status.get("last_run"),
        "bm25_active":         bm25     is not None,
        "reranker_active":     reranker is not None,
        "embed_model":         MODEL_NAME,
    })


@app.route("/filters/options", methods=["GET"])
def filter_options():
    if not ready or df is None:
        return jsonify({"error": "Not ready"}), 503
    import pandas as pd
    all_df = pd.concat([f for f in [df, delta_df] if f is not None], ignore_index=True)
    def uniq(col, n=60):
        if col not in all_df.columns: return []
        return sorted([str(v) for v in all_df[col].dropna().unique()[:n]
                       if str(v).strip() and str(v) != "nan"])
    return jsonify({
        "projects":    uniq(COL["project_key"]),
        "statuses":    uniq(COL["status"]),
        "priorities":  uniq(COL["priority"]),
        "issue_types": uniq(COL["type"]),
        "assignees":   uniq(COL["assignee"]),
    })


@app.route("/clusters", methods=["GET"])
def get_clusters():
    if clusters is None:
        return jsonify({"error": "No clusters. Run /ingest first."}), 404
    page     = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 20))
    min_size = int(request.args.get("min_size", 2))
    groups   = [g for g in clusters["groups"] if g["size"] >= min_size]
    start    = (page - 1) * per_page
    return jsonify({
        "total_groups":   len(groups),
        "total_affected": sum(g["size"] for g in groups),
        "threshold":      clusters.get("threshold", 0.88),
        "built_at":       clusters.get("built_at"),
        "page": page, "per_page": per_page,
        "groups": groups[start:start+per_page],
    })


@app.route("/analytics", methods=["GET"])
def analytics():
    try:
        conn = sqlite3.connect(ANALYTICS_DB)
        days = int(request.args.get("days", 7))
        recent  = conn.execute("SELECT ts,query,results_count,latency_ms,mode FROM searches ORDER BY id DESC LIMIT 50").fetchall()
        top_q   = conn.execute(f"SELECT query,COUNT(*) FROM searches WHERE ts>datetime('now','-{days} days') GROUP BY LOWER(query) ORDER BY 2 DESC LIMIT 20").fetchall()
        zero_q  = conn.execute(f"SELECT query,COUNT(*) FROM searches WHERE results_count=0 AND ts>datetime('now','-{days} days') GROUP BY LOWER(query) ORDER BY 2 DESC LIMIT 10").fetchall()
        totals  = conn.execute("SELECT COUNT(*),AVG(latency_ms) FROM searches").fetchone()
        by_day  = conn.execute(f"SELECT DATE(ts),COUNT(*) FROM searches WHERE ts>datetime('now','-{days} days') GROUP BY DATE(ts) ORDER BY 1").fetchall()
        by_mode = conn.execute("SELECT mode,COUNT(*) FROM searches GROUP BY mode").fetchall()
        conn.close()
        return jsonify({
            "total_searches":      totals[0] or 0,
            "avg_latency_ms":      round(totals[1] or 0, 1),
            "recent_searches":     [{"ts":r[0],"query":r[1],"results":r[2],"latency_ms":r[3],"mode":r[4]} for r in recent],
            "top_queries":         [{"query":r[0],"count":r[1]} for r in top_q],
            "zero_result_queries": [{"query":r[0],"count":r[1]} for r in zero_q],
            "searches_by_day":     [{"day":r[0],"count":r[1]} for r in by_day],
            "searches_by_mode":    {r[0]:r[1] for r in by_mode},
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/feedback", methods=["POST"])
def feedback():
    data = request.json or {}
    try:
        conn = sqlite3.connect(ANALYTICS_DB)
        conn.execute("INSERT INTO feedback (ts,query,ticket_key,feedback) VALUES (?,?,?,?)",
            (datetime.utcnow().isoformat(), data.get("query",""),
             data.get("ticket_key",""), data.get("feedback","")))
        conn.commit(); conn.close()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/chat/session", methods=["POST"])
def create_chat_session():
    data = request.json or {}
    session_id = str(data.get("session_id") or uuid.uuid4())
    if session_id not in chat_sessions:
        chat_sessions[session_id] = []
    return jsonify({"session_id": session_id, "message_count": len(chat_sessions[session_id])})


@app.route("/chat/session/<session_id>", methods=["DELETE"])
def clear_chat_session(session_id):
    chat_sessions.pop(session_id, None)
    return jsonify({"ok": True, "session_id": session_id})


@app.route("/chat", methods=["POST"])
def chat():
    data = request.json or {}
    user_query = str(data.get("message", "")).strip()
    session_id = str(data.get("session_id") or uuid.uuid4())
    force_jira = bool(data.get("force_jira", False)) or CHAT_FORCE_JIRA_DEFAULT

    if not user_query:
        return jsonify({"error": "message is required"}), 400

    history = chat_sessions.get(session_id, [])

    use_jira = force_jira or _should_use_jira_search(user_query)
    jira_ctx = _build_jira_context(user_query, top_k=5) if use_jira else {
        "used": False, "reason": "intent_not_triggered", "results": []
    }

    try:
        model_messages = _compose_model_messages(history, user_query, jira_ctx)
        resp, backend_used = _dispatch_chat_request(
            model_messages,
            stream=False,
            session_id=session_id,
            user_query=user_query,
        )
        if resp.status_code >= 400:
            return jsonify({
                "error": "Model API error",
                "backend": backend_used,
                "status_code": resp.status_code,
                "details": resp.text[:1200],
            }), 502

        model_json = resp.json()
        assistant_text = _extract_text_from_non_stream_response(model_json)

        history.append({"role": "user", "content": user_query})
        history.append({"role": "assistant", "content": assistant_text})
        chat_sessions[session_id] = _trim_history(history)

        return jsonify({
            "session_id": session_id,
            "reply": assistant_text,
            "model": GITHUB_CHAT_MODEL,
            "backend": backend_used,
            "jira": {
                "used": jira_ctx.get("used", False),
                "reason": jira_ctx.get("reason", ""),
                "top_matches": jira_ctx.get("results", []),
            },
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/chat/stream", methods=["POST"])
def chat_stream():
    data = request.json or {}
    user_query = str(data.get("message", "")).strip()
    session_id = str(data.get("session_id") or uuid.uuid4())
    force_jira = bool(data.get("force_jira", False)) or CHAT_FORCE_JIRA_DEFAULT

    if not user_query:
        return jsonify({"error": "message is required"}), 400

    history = chat_sessions.get(session_id, [])
    use_jira = force_jira or _should_use_jira_search(user_query)
    jira_ctx = _build_jira_context(user_query, top_k=5) if use_jira else {
        "used": False, "reason": "intent_not_triggered", "results": []
    }

    def sse(event, payload):
        return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=True)}\n\n"

    @stream_with_context
    def generate():
        assistant_parts = []
        try:
            model_messages = _compose_model_messages(history, user_query, jira_ctx)
            resp, backend_used = _dispatch_chat_request(
                model_messages,
                stream=True,
                session_id=session_id,
                user_query=user_query,
            )
            if resp.status_code >= 400:
                yield sse("error", {
                    "backend": backend_used,
                    "status_code": resp.status_code,
                    "details": resp.text[:1200],
                })
                return

            yield sse("meta", {
                "session_id": session_id,
                "model": GITHUB_CHAT_MODEL,
                "backend": backend_used,
                "jira": {
                    "used": jira_ctx.get("used", False),
                    "reason": jira_ctx.get("reason", ""),
                    "top_matches": jira_ctx.get("results", []),
                }
            })

            content_type = (resp.headers.get("Content-Type") or "").lower()
            is_sse = "text/event-stream" in content_type

            if is_sse:
                for line in resp.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    if not line.startswith("data:"):
                        continue
                    raw = line[len("data:"):].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                        delta = _extract_delta_from_stream_chunk(chunk)
                        if delta:
                            assistant_parts.append(delta)
                            yield sse("token", {"text": delta})
                    except Exception:
                        continue
            else:
                # Non-streaming JSON fallback (for backends that do not support SSE).
                try:
                    resp_json = resp.json()
                    text = _extract_text_from_non_stream_response(resp_json)
                    if text:
                        assistant_parts.append(text)
                        yield sse("token", {"text": text})
                except Exception:
                    pass

            assistant_text = "".join(assistant_parts).strip()
            history.append({"role": "user", "content": user_query})
            history.append({"role": "assistant", "content": assistant_text})
            chat_sessions[session_id] = _trim_history(history)
            yield sse("done", {"session_id": session_id})
        except Exception as e:
            yield sse("error", {"error": str(e)})

    return Response(generate(), mimetype="text/event-stream")


@app.route("/ingest", methods=["POST"])
def ingest():
    if ingest_status["running"]:
        return jsonify({"error": "Already running"}), 409
    data     = request.json or {}
    csv_path = data.get("csv_path", "data/jira_tickets.csv")
    mode     = data.get("mode", "full")
    if not os.path.exists(csv_path):
        return jsonify({"error": f"File not found: {csv_path}"}), 400
    threading.Thread(target=run_ingest, args=(csv_path, mode), daemon=True).start()
    return jsonify({"message": f"Ingest ({mode}) started", "csv_path": csv_path})


@app.route("/ingest/upload", methods=["POST"])
def ingest_upload():
    if ingest_status["running"]:
        return jsonify({"error": "Already running"}), 409
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    f    = request.files["file"]
    mode = request.form.get("mode", "full")
    allowed = {".csv", ".xlsx", ".xls"}
    if Path(f.filename).suffix.lower() not in allowed:
        return jsonify({"error": "Only CSV, XLSX and XLS files are accepted."}), 400
    import uuid as _uuid
    safe_name = Path(f.filename).name
    path = f"{UPLOAD_DIR}/{safe_name}"
    f.save(path)
    threading.Thread(target=run_ingest, args=(path, mode), daemon=True).start()
    return jsonify({"message": f"Uploaded & ingest ({mode}) started", "path": path})


@app.route("/ingest/status", methods=["GET"])
def ingest_status_route():
    return jsonify(ingest_status)


if __name__ == "__main__":
    load_assets()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)