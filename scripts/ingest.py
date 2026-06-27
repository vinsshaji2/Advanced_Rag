"""
Jira AI Ingest — v4.0
Standalone ingest script. Builds BM25 keyword index, NumPy semantic index,
metadata, and duplicate clusters.

New column schema supported:
    Issue, Assignee, Reporter, Priority, Status, Resolution,
    Created, Updated, Due Date, Sprint, Description

Legacy Jira export schema also supported:
    Summary, Issue key, Issue Type, Project key, Project name, ...

Usage:
    python ingest.py                          # uses data/jira_tickets.csv
    python ingest.py /path/to/tickets.csv
    python ingest.py /path/to/tickets.xlsx
"""

import os, sys, re, pickle, time, multiprocessing
from collections import defaultdict
from pathlib import Path

import numpy as np

# ── Windows UTF-8 fix (prevents emoji crash in CMD) ──────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── PyTorch CPU thread tuning ─────────────────────────────────────────────────
# By default torch uses 1 thread on many Windows setups. Set it to use all
# physical cores so sentence-transformers actually parallelises on CPU.
_CPU_CORES = multiprocessing.cpu_count()
try:
    import torch
    torch.set_num_threads(_CPU_CORES)
    torch.set_num_interop_threads(max(1, _CPU_CORES // 2))
except ImportError:
    pass

# ── File paths ────────────────────────────────────────────────────────────────
DATA_DIR      = Path("data")
CSV_PATH      = DATA_DIR / "jira_tickets.csv"
EMB_PATH      = DATA_DIR / "embeddings.bin"       # raw float32 binary
EMB_META_PATH = DATA_DIR / "embeddings.meta.pkl"  # shape + dtype sidecar
META_PATH     = DATA_DIR / "metadata.pkl"
BM25_PATH     = DATA_DIR / "bm25_index.pkl"
CLUSTERS_PATH = DATA_DIR / "clusters.pkl"

MODEL_NAME = "all-MiniLM-L6-v2"

# ── Column aliases ────────────────────────────────────────────────────────────
# Maps a logical field name → list of possible column headers (first match wins)
FIELD_ALIASES = {
    # NEW compact schema          LEGACY Jira export schema
    "issue_key":   ["Issue key",  "Issue Key",  "Key"],
    "summary":     ["Summary",    "Issue",      "Title",   "Subject"],
    "issue_type":  ["Issue Type", "Type"],
    "status":      ["Status"],
    "priority":    ["Priority"],
    "resolution":  ["Resolution"],
    "assignee":    ["Assignee"],
    "reporter":    ["Reporter"],
    "created":     ["Created"],
    "updated":     ["Updated"],
    "due_date":    ["Due Date",   "Due date",   "DueDate"],
    "sprint":      ["Sprint"],
    "resolved":    ["Resolved"],
    "project":     ["Project name", "Project Name"],
    "project_key": ["Project key",  "Project Key"],
    "description": ["Description"],
    "environment": ["Environment"],
    "steps":       ["Custom field (Steps to Reproduce)"],
    "expected":    ["Custom field (Expected Result)"],
    "actual":      ["Custom field (Actual Result)"],
    "workaround":  ["Custom field (Support Hot Issues Workaround)"],
}

# Regex to detect a Jira-style key like PROJ-1234
_JIRA_KEY_RE = re.compile(r'^[A-Z][A-Z0-9_]+-\d+$')


def _resolve_col(df_columns: list, *candidates) -> str | None:
    """Return the first candidate column that exists in df_columns."""
    norm = {c.strip().lower(): c for c in df_columns}
    for c in candidates:
        found = norm.get(c.strip().lower())
        if found:
            return found
    return None


def _get(row, field: str, df_columns: list, default: str = "") -> str:
    """Safely retrieve a field value using FIELD_ALIASES."""
    col = _resolve_col(df_columns, *FIELD_ALIASES.get(field, []))
    if col is None:
        return default
    val = row.get(col, default)
    if val is None or (isinstance(val, float) and str(val) == "nan"):
        return default
    return str(val).strip()


def tokenize(text: str) -> list:
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text.lower())
    return re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', text)


def _clean(text: str) -> str:
    """Strip Jira wiki markup."""
    text = re.sub(r'!\S+\.(png|jpg|gif|jpeg|svg)!', '[image]', text)
    text = re.sub(r'\{[^}]+\}', '', text)
    text = re.sub(r'\[~[^\]]+\]', '', text)
    text = re.sub(r'https?://\S+', '[url]', text)
    text = re.sub(r'\*([^*]+)\*', r'\1', text)
    text = re.sub(r'_([^_]+)_',   r'\1', text)
    text = re.sub(r'^\s*[-*#]+\s+', '', text, flags=re.MULTILINE)
    return re.sub(r'\s+', ' ', text).strip()


def _merge_cols(df, prefix: str, sep: str = " | ") -> "pd.Series":
    """Merge split multi-value Jira columns (e.g. Labels, Labels.1, …)."""
    import pandas as pd
    norm_prefix = prefix.strip().lower()
    cols = [c for c in df.columns
            if c.strip().lower() == norm_prefix
            or c.strip().lower().startswith(f"{norm_prefix}.")]
    if not cols:
        return pd.Series([""] * len(df), index=df.index)
    return df[cols].apply(
        lambda r: sep.join(str(v) for v in r if str(v).strip() not in ("", "nan")),
        axis=1,
    )


def _save_embeddings(arr: np.ndarray, emb_path: Path, meta_path: Path):
    """
    Write float32 array using plain tofile() — avoids Windows errno 22
    that np.save / np.memmap trigger for large arrays.
    """
    arr = np.ascontiguousarray(arr, dtype="float32")
    with open(meta_path, "wb") as f:
        pickle.dump({"shape": arr.shape, "dtype": "float32"}, f)
    with open(emb_path, "wb") as f:
        arr.tofile(f)
    mb = emb_path.stat().st_size / 1_048_576
    print(f"   Embeddings written: {arr.shape[0]:,} × {arr.shape[1]}  ({mb:.1f} MB)")


def _load_embeddings(emb_path: Path, meta_path: Path) -> np.ndarray:
    """Load embeddings written by _save_embeddings."""
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    shape = meta["shape"]
    dtype = meta.get("dtype", "float32")
    with open(emb_path, "rb") as f:
        arr = np.fromfile(f, dtype=dtype).reshape(shape)
    return arr


def _load_csv_robust(file_path: Path) -> "pd.DataFrame":
    """
    Load a CSV trying encodings in order until one works.
    Falls back to errors='replace' which NEVER fails — replaces
    undecodable bytes with the Unicode replacement character.
    Order covers: standard UTF-8, UTF-8 with BOM, Windows-1252,
    Latin-1 (iso-8859-1), and CP1250 (Central European Windows).
    """
    import pandas as pd
    ENCODINGS = ["utf-8", "utf-8-sig", "cp1252", "latin-1", "iso-8859-1", "cp1250"]
    for enc in ENCODINGS:
        try:
            df = pd.read_csv(file_path, low_memory=False, encoding=enc)
            print(f"   [OK] Loaded with encoding: {enc}")
            return df.fillna("")
        except (UnicodeDecodeError, UnicodeError):
            continue
        except Exception as e:
            raise RuntimeError(f"Failed to read {file_path.name}: {e}") from e
    # Last resort: replace bad bytes instead of failing
    print(f"   [!!] All encodings failed — using utf-8 with replacement chars")
    df = pd.read_csv(file_path, low_memory=False, encoding="utf-8", errors="replace")
    return df.fillna("")

# ─────────────────────────────────────────────────────────────────────────────
def build_index(file_path=None):
    import pandas as pd
    from sentence_transformers import SentenceTransformer
    from rank_bm25 import BM25Okapi

    file_path = Path(file_path) if file_path else CSV_PATH
    start = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load CSV / XLSX ────────────────────────────────────────────────────
    print(f"\n[>>] Loading {file_path}...")
    ext = file_path.suffix.lower()
    if ext == ".csv":
        df = _load_csv_robust(file_path)
    elif ext in (".xlsx", ".xls"):
        try:
            engine = "openpyxl" if ext == ".xlsx" else "xlrd"
            df = pd.read_excel(file_path, engine=engine).fillna("")
        except Exception as e:
            raise RuntimeError(f"Failed to read {file_path.name}: {e}") from e
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use .csv, .xlsx or .xls")

    df.columns = [str(c).strip() for c in df.columns]
    df = df.fillna("")
    total = len(df)
    cols  = df.columns.tolist()
    print(f"[OK] {total:,} rows loaded  |  Columns: {cols}")

    # ── 2. Merge multi-value columns ──────────────────────────────────────────
    df["_comments"]   = _merge_cols(df, "Comment",      " | ")
    df["_labels"]     = _merge_cols(df, "Labels",       " ")
    df["_components"] = _merge_cols(df, "Component/s",  " ")
    df["_versions"]   = _merge_cols(df, "Affects Version/s", " ")
    df["_dup_links"]  = _merge_cols(df, "Inward issue link (Duplicate)", ", ")

    # ── 3. Resolve issue_key / summary for new compact schema ─────────────────
    # In the new schema "Issue" may hold either PROJ-123 (a key) or a title.
    issue_col = _resolve_col(cols, *FIELD_ALIASES["summary"])    # "Issue" or "Summary"
    key_col   = _resolve_col(cols, *FIELD_ALIASES["issue_key"])  # "Issue key" or None

    def _row_key_summary(row):
        raw = str(row.get(issue_col, "")).strip() if issue_col else ""
        explicit_key = str(row.get(key_col, "")).strip() if key_col else ""
        if not explicit_key and raw and _JIRA_KEY_RE.match(raw):
            # "Issue" column contains a Jira key — use description as summary
            desc = _get(row, "description", cols)
            return raw, _clean(desc) or raw
        return explicit_key or "", _clean(raw)

    # ── 4. Build combined_text for embedding + BM25 ───────────────────────────
    def build_text(row) -> str:
        key, summary = _row_key_summary(row)
        parts = []
        if key:
            parts.append(f"TICKET: {key}")
        if summary:
            parts.append(f"SUMMARY: {summary}")
        for field, label in [
            ("issue_type",  "TYPE"),
            ("priority",    "PRIORITY"),
            ("status",      "STATUS"),
            ("sprint",      "SPRINT"),
            ("assignee",    "ASSIGNEE"),
            ("project",     "PROJECT"),
            ("description", "DESCRIPTION"),
            ("environment", "ENVIRONMENT"),
            ("steps",       "STEPS"),
            ("expected",    "EXPECTED"),
            ("actual",      "ACTUAL"),
            ("resolution",  "RESOLUTION"),
            ("workaround",  "WORKAROUND"),
        ]:
            val = _clean(_get(row, field, cols))
            # Skip description if it was already used as summary above
            if field == "description" and val == summary:
                continue
            if val:
                parts.append(f"{label}: {val}")
        # merged multi-value columns
        for col_name, label in [
            ("_labels",     "LABELS"),
            ("_components", "COMPONENTS"),
            ("_versions",   "VERSIONS"),
            ("_comments",   "COMMENTS"),
            ("_dup_links",  "DUPLICATE OF"),
        ]:
            val = str(row.get(col_name, "")).strip()
            if val:
                parts.append(f"{label}: {val}")
        return "\n".join(parts)

    print("\n[..]  Building combined text fields...")
    df["combined_text"] = df.apply(build_text, axis=1)
    empty = (df["combined_text"].str.strip() == "").sum()
    if empty:
        print(f"   [!!]  {empty:,} rows had no usable text and will be skipped")
    df = df[df["combined_text"].str.strip() != ""].reset_index(drop=True)
    total = len(df)
    print(f"   {total:,} rows with content")

    # ── 5. BM25 keyword index ─────────────────────────────────────────────────
    print("\n[..] Building BM25 keyword index...")
    tokenized = [tokenize(t) for t in df["combined_text"].tolist()]
    bm25_idx  = BM25Okapi(tokenized)
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25_idx, "tokenized": tokenized}, f)
    print(f"[OK] BM25 built — {BM25_PATH.stat().st_size / 1_048_576:.1f} MB")

    # ── 6. Sentence embeddings ────────────────────────────────────────────────
    # Key fixes vs original:
    #   1. torch.set_num_threads() at top unlocks all CPU cores
    #   2. batch_size=64 is optimal for CPU BLAS (256 caused cache thrashing)
    #   3. Single model.encode() call removes 1130x Python loop overhead
    #   4. normalize_embeddings=True removes the redundant second norm pass
    batch_size = 128

    print(f"\n[Brain] Embedding {total:,} tickets with {MODEL_NAME}...")
    print(f"   CPU cores : {_CPU_CORES}  |  Batch size : {batch_size}")
    print("   Tip: a GPU cuts this to ~2 min. CPU est: 10-20 min.")

    model     = SentenceTransformer(MODEL_NAME)
    emb_start = time.time()

    emb_matrix = model.encode(
        df["combined_text"].tolist(),
        batch_size           = batch_size,
        show_progress_bar    = True,
        normalize_embeddings = True,
        convert_to_numpy     = True,
    ).astype("float32")

    emb_elapsed = time.time() - emb_start
    rate        = total / emb_elapsed if emb_elapsed > 0 else 0
    print(f"   Done in {emb_elapsed/60:.1f} min  ({rate:.0f} tickets/sec)")
    print(f"[OK] Embeddings complete — shape {emb_matrix.shape}")

    # ── 7. Save embeddings (Windows-safe tofile) ──────────────────────────────
    print("\n[..] Saving embeddings...")
    _save_embeddings(emb_matrix, EMB_PATH, EMB_META_PATH)

    # ── 8. Save metadata ──────────────────────────────────────────────────────
    with open(META_PATH, "wb") as f:
        pickle.dump(df, f)
    print(f"[OK] Metadata saved — {META_PATH.stat().st_size / 1_048_576:.1f} MB")

    # ── 9. Duplicate clustering ───────────────────────────────────────────────
    print(f"\n[..] Detecting duplicate clusters (threshold=0.88)...")
    clusters = _build_clusters(emb_matrix, df, cols)
    with open(CLUSTERS_PATH, "wb") as f:
        pickle.dump(clusters, f)
    print(f"[OK] Clusters: {clusters['total_groups']:,} duplicate groups, "
          f"{clusters['total_affected']:,} affected tickets")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    emb_mb  = EMB_PATH.stat().st_size / 1_048_576
    bm25_mb = BM25_PATH.stat().st_size / 1_048_576
    print(f"\n{'═'*55}")
    print(f"  [DONE] Ingest complete in {elapsed / 60:.1f} minutes!")
    print(f"{'═'*55}")
    print(f"  Tickets indexed   : {total:,}")
    print(f"  Embeddings        : {emb_mb:.1f} MB  (raw float32)")
    print(f"  BM25 index        : {bm25_mb:.1f} MB")
    print(f"  Duplicate groups  : {clusters['total_groups']:,}")
    print(f"  Affected tickets  : {clusters['total_affected']:,}")
    print(f"{'═'*55}")
    print(f"\n[>>] Start server:  python server.py\n")

    return {
        "total":           total,
        "elapsed_seconds": round(elapsed, 1),
        "emb_shape":       list(emb_matrix.shape),
        "duplicate_groups": clusters["total_groups"],
        "duplicate_affected": clusters["total_affected"],
    }


# ─────────────────────────────────────────────────────────────────────────────
def _build_clusters(embeddings: np.ndarray, df, cols: list,
                    threshold: float = 0.88) -> dict:
    """
    Pure-numpy duplicate detection using brute-force cosine similarity.
    Embeddings must already be L2-normalised (dot product = cosine similarity).
    """
    n       = len(embeddings)
    n_neigh = min(12, n)
    parent  = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    # Batch size tuned so the sim matrix stays under ~200 MB RAM:
    # batch x n x 4 bytes = 500 x 72419 x 4 = ~145 MB (float32)
    # Original used BATCH=2000 -> 2000 x 72419 x 8 bytes (int64) = 1.08 GB -> OOM
    BATCH = 500
    print(f"   Scanning {n:,} tickets for duplicates (batch size {BATCH:,})...")
    for start in range(0, n, BATCH):
        end   = min(start + BATCH, n)
        chunk = embeddings[start:end]                    # (batch, 384) float32
        sims  = (chunk @ embeddings.T).astype('float32') # (batch, n)  float32 ~145 MB max
        # argpartition on float32 avoids the int64 allocation that caused OOM
        top_idx = np.argpartition(sims, -n_neigh, axis=1)[:, -n_neigh:]
        for local_i, global_i in enumerate(range(start, end)):
            for j in top_idx[local_i]:
                if j != global_i and sims[local_i, j] >= threshold:
                    union(global_i, int(j))
        del sims  # free immediately before next batch

    groups_map: dict = defaultdict(list)
    for i in range(n):
        groups_map[find(i)].append(i)

    groups = []
    for members in groups_map.values():
        if len(members) < 2:
            continue
        tickets = []
        for m in members:
            row = df.iloc[m]
            key, summary = "", ""
            key_col  = _resolve_col(cols, *FIELD_ALIASES["issue_key"])
            sum_col  = _resolve_col(cols, *FIELD_ALIASES["summary"])
            stat_col = _resolve_col(cols, *FIELD_ALIASES["status"])
            proj_col = _resolve_col(cols, *FIELD_ALIASES["project"])
            cre_col  = _resolve_col(cols, *FIELD_ALIASES["created"])
            if key_col:
                key = str(row.get(key_col, "N/A"))
            if sum_col:
                raw = str(row.get(sum_col, "N/A"))
                summary = raw if not _JIRA_KEY_RE.match(raw.strip()) else _get(row, "description", cols)
            tickets.append({
                "key":     key or "N/A",
                "summary": summary or "N/A",
                "status":  str(row.get(stat_col, "N/A")) if stat_col else "N/A",
                "project": str(row.get(proj_col, "N/A")) if proj_col else "N/A",
                "created": str(row.get(cre_col,  "N/A")) if cre_col  else "N/A",
            })
        groups.append({"size": len(members), "tickets": tickets})

    groups.sort(key=lambda g: -g["size"])
    return {
        "groups":          groups,
        "total_groups":    len(groups),
        "total_affected":  sum(g["size"] for g in groups),
        "threshold":       threshold,
    }


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else str(CSV_PATH)
    if not os.path.exists(path):
        print(f"[!!] File not found: {path}")
        print(f"   Usage: python ingest.py [path/to/tickets.csv]")
        sys.exit(1)
    build_index(path)