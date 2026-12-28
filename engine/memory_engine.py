#!/usr/bin/env python3
"""
Memory engine — ONNX embeddings + SQLite (sqlite-vec + FTS5).

Hybrid search (vector + full-text) via Reciprocal Rank Fusion (RRF).
Multilingual embeddings via Xenova/multilingual-e5-small (quantized ONNX).

Run with --worker to serve JSON-lines requests on stdin/stdout, or with
--daemon to serve the same JSON-lines protocol over a Unix domain socket
(PI_MEMORY_SOCKET, default ~/.pi/agent/memory/engine.sock) shared by all Pi
sessions (ops: status, store, update, search, get, recent, delete, find,
find_exact).
"""

import fcntl
import hashlib
import html
import json
import os
import re
import signal
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import closing
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sqlite_vec
from tokenizers import Tokenizer

_ENGINE_DIR = str(Path(__file__).resolve().parent)
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)
import session_index as _session_index
import maintenance as _maintenance

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MEMORY_ROOT = Path(os.environ.get("PI_MEMORY_DIR", str(Path.home() / ".pi" / "agent" / "memory")))
MODEL_DIR = Path(os.environ.get(
    "MEMORY_MODEL_DIR", str(Path.home() / ".pi" / "agent" / "memory" / "models" / "multilingual-e5-small")))
MODEL_PATH = MODEL_DIR / "model_quantized.onnx"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
DB_PATH = Path(os.environ.get("MEMORY_DB_PATH", str(Path.home() / ".pi" / "agent" / "memory" / "memory.db")))
SOCKET_PATH = Path(os.environ.get("PI_MEMORY_SOCKET", str(MEMORY_ROOT / "engine.sock")))

# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------
_ort_session: ort.InferenceSession | None = None
_tokenizer: Tokenizer | None = None


def _download_model():
    """Download the embedding model on first use (mirrors setup.sh).

    Only runs when the model files are missing — installations created by
    setup.sh already have them, so this is a no-op there. The ONNX file sits
    in the repo under onnx/ but the server expects it flat next to
    tokenizer.json, hence the explicit mapping.
    """
    import shutil
    from huggingface_hub import hf_hub_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        "onnx/model_quantized.onnx": "model_quantized.onnx",
        "tokenizer.json": "tokenizer.json",
        "config.json": "config.json",
        "tokenizer_config.json": "tokenizer_config.json",
        "special_tokens_map.json": "special_tokens_map.json",
    }
    for repo_path, dest_name in mapping.items():
        dest = MODEL_DIR / dest_name
        if dest.exists():
            continue
        src = hf_hub_download("Xenova/multilingual-e5-small", repo_path)
        shutil.copyfile(src, dest)


def _ensure_embedder():
    global _ort_session, _tokenizer
    if _ort_session is None:
        if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists():
            _download_model()
        _ort_session = ort.InferenceSession(str(MODEL_PATH))
    if _tokenizer is None:
        _tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
        # E5 accepts at most 512 tokens; longer input crashes ONNX inference
        _tokenizer.enable_truncation(max_length=512)


def _embed(text: str, *, prefix: str = "passage") -> list[float]:
    """Compute a normalised 384-d embedding for *text*."""
    _ensure_embedder()
    input_text = f"{prefix}: {text}"
    encoding = _tokenizer.encode(input_text)
    input_ids = np.array([encoding.ids], dtype=np.int64)
    attention_mask = np.array([encoding.attention_mask], dtype=np.int64)
    token_type_ids = np.zeros_like(input_ids)

    (last_hidden_state,) = _ort_session.run(
        None,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        },
    )

    # Mean pooling
    mask = attention_mask.astype(float).reshape(-1, 1)
    pooled = np.sum(last_hidden_state[0] * mask, axis=0) / np.sum(mask, axis=0)

    # L2 normalise
    norm = np.sqrt(np.sum(pooled**2))
    if norm > 0:
        pooled = pooled / norm
    return pooled.tolist()


# ---------------------------------------------------------------------------
# Chunked embedding — E5 accepts at most 512 tokens, so notes longer than
# CHUNK_MAX_TOKENS are embedded as consecutive chunks; the vector search
# aggregates chunk hits per note (minimum distance).
# CHUNK_OVERLAP_TOKENS = 0 since 19.9.2026 (Phase 3): overlap removed — no
# recall benefit in the literature (SeCom) and it inflated the index; the
# pre-change state is recoverable by setting the constant back to 50.
CHUNK_MAX_TOKENS = 450
CHUNK_OVERLAP_TOKENS = 0

# Hybrid-search weights, env-tunable since 20.9.2026 (Phase 3 grid):
# - FTS_KEY_WEIGHT: bm25 weight of the key column (fact-key boost).
# - FTS_ARM_WEIGHT: relative weight of the keyword arm in the RRF fusion
#   (vector arm = 1.0). Grid 20.9.2026 (3 baskets, 126 queries): equal
#   arms let lexical double-hits outvote vector-only hits on
#   vocabulary-gap queries; 0.85 recovers all four Runde-3 RRF losses
#   (R@5 68.4->76.3 %) and lifts Runde 2 to its best values (85.7 %),
#   at the cost of one lexical-only basket-1 hit (97.8->95.7 %, MRR
#   -0.003). Plateau 0.85-0.55 (robust); K (60) has no effect.
FTS_KEY_WEIGHT = float(os.environ.get("MEMORY_FTS_KEY_WEIGHT", "3.0"))
RRF_K = int(os.environ.get("MEMORY_RRF_K", "60"))
FTS_ARM_WEIGHT = float(os.environ.get("MEMORY_FTS_ARM_WEIGHT", "0.85"))

# Corpus-growth knobs, added 17.11.2026 (grid evidence: recall5-eval/grid-1711/).
# At 1272 notes (vs 449 at tuning time) dense same-topic neighbourhoods
# (chain/status/ADR notes) let vector+FTS double-hits outvote the exact FTS
# leader out of the top-k: Runde 3 hybrid R@5 fell 89.2 -> 73.0 % while the
# index itself stayed complete. Knobs (all MEMORY_*-env-tunable):
# - RRF_VEC_DEPTH / RRF_FTS_DEPTH: notes per arm fed into the fusion, as a
#   multiple of k (2.0 = the pre-17.11. k*2 behaviour). Deeper windows let
#   a target that is weak in one arm accumulate BOTH arms and outrank
#   single-arm distractors.
# - FTS_TOP_BONUS: flat RRF-scale bonus for the FTS arm's rank-1 hit
#   (0.016 ~= one vector-arm rank-1 vote); 0.0 = off. Rank-0 only, by
#   design: one knob, one effect.
# Grid 17.11.2026 (Runde 3, 37 queries): 73.0 % baseline -> depth 4/4 alone
# 78.4 % -> depth 4/4 + bonus 0.008 = 86.5 % (R@3 75.7, Top-1 54.1, MRR
# 0.656). Bonus 0.016 keeps 86.5 % but sinks Top-1 to 45.9 %; bonus 0.012
# identical to 0.008 (plateau -> smaller value). Depth 6/6 worse (R@3 73.0,
# Top-1 51.4). Defaults set to depth 4/4 + bonus 0.008.
RRF_VEC_DEPTH = float(os.environ.get("MEMORY_RRF_VEC_DEPTH", "4.0"))
RRF_FTS_DEPTH = float(os.environ.get("MEMORY_RRF_FTS_DEPTH", "4.0"))
FTS_TOP_BONUS = float(os.environ.get("MEMORY_FTS_TOP_BONUS", "0.008"))

# Query expansion (20.9.2026): everyday-word -> domain-term bridges loaded
# from synonyms.json. At search time, words matching a bridge append their
# expansion terms to BOTH the FTS terms and the embedding query text, so
# vocabulary gaps ("Tresor" vs KeepassXC) stop hiding results. Terms already
# present in the query are never duplicated. MEMORY_SYNONYMS=0 or a missing
# file disables expansion entirely.
SYNONYMS_PATH = os.environ.get(
    "MEMORY_SYNONYMS_PATH", str(Path.home() / ".pi" / "agent" / "memory" / "synonyms.json"))
SYNONYMS_ENABLED = os.environ.get("MEMORY_SYNONYMS", "1") != "0"

_synonym_map: dict[str, list[str]] | None = None


def _synonym_expansion(query: str) -> list[str]:
    global _synonym_map
    if not SYNONYMS_ENABLED:
        return []
    if _synonym_map is None:
        _synonym_map = {}
        try:
            with open(SYNONYMS_PATH, encoding="utf-8") as f:
                for group in json.load(f).get("groups", []):
                    for m in group.get("match", []):
                        _synonym_map[m.lower()] = list(group.get("expand", []))
        except (OSError, ValueError):
            _synonym_map = {}
    expand: list[str] = []
    # Match-Wörter gegen Randzeichen bereinigen ("anzulegen?" am Satzende wäre sonst unsichtbar)
    _norm = lambda w: w.strip(".,;:!?\"'„“()[]–—").lower()
    seen: set[str] = {_norm(w) for w in query.split()}
    for w in query.split():
        for t in _synonym_map.get(_norm(w), []):
            if t.lower() not in seen:
                seen.add(t.lower())
                expand.append(t)
    return expand

_count_tokenizer: Tokenizer | None = None


def _count_tokenizer_() -> Tokenizer:
    global _count_tokenizer
    if _count_tokenizer is None:
        _count_tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    return _count_tokenizer


def _count_tokens(text: str) -> int:
    return len(_count_tokenizer_().encode(text).ids)


def _split_segments(text: str) -> list[str]:
    """Split at blank lines; a markdown heading is glued to the paragraph
    that follows it so a section never starts without its heading."""
    segments: list[str] = []
    pending_heading = ""
    for raw in text.split("\n\n"):
        seg = raw.strip()
        if not seg:
            continue
        if seg.startswith("#"):
            pending_heading = f"{pending_heading}\n\n{seg}" if pending_heading else seg
        elif pending_heading:
            segments.append(f"{pending_heading}\n\n{seg}")
            pending_heading = ""
        else:
            segments.append(seg)
    if pending_heading:
        segments.append(pending_heading)
    return segments


def _chunk_text(text: str) -> list[str]:
    if _count_tokens(text) <= CHUNK_MAX_TOKENS:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for seg in _split_segments(text):
        seg_tokens = _count_tokens(seg)
        if seg_tokens > CHUNK_MAX_TOKENS:
            if current:
                chunks.append("\n\n".join(current))
                current, current_tokens = [], 0
            # oversized single segment: non-overlapping token windows
            ids = _count_tokenizer_().encode(seg).ids
            step = CHUNK_MAX_TOKENS - CHUNK_OVERLAP_TOKENS
            start = 0
            while start < len(ids):
                window = ids[start : start + CHUNK_MAX_TOKENS]
                chunks.append(_count_tokenizer_().decode(window))
                if start + CHUNK_MAX_TOKENS >= len(ids):
                    break
                start += step
            continue
        if current and current_tokens + seg_tokens > CHUNK_MAX_TOKENS:
            chunks.append("\n\n".join(current))
            current, current_tokens = [], 0
        current.append(seg)
        current_tokens += seg_tokens
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _reembed_note_chunks(db: sqlite3.Connection, note_id: int, content: str) -> int:
    """Replace all vector chunks of a note and return the chunk count."""
    db.execute(
        "DELETE FROM note_chunks WHERE rowid IN "
        "(SELECT chunk_rowid FROM note_chunks_map WHERE note_id = ?)",
        (note_id,),
    )
    db.execute("DELETE FROM note_chunks_map WHERE note_id = ?", (note_id,))
    next_rowid = db.execute("SELECT COALESCE(MAX(rowid), 0) + 1 FROM note_chunks").fetchone()[0]
    count = 0
    keyline = _keyline_of(content) if KEYLINE_PREFIX_EMBEDDING else ""
    for idx, chunk in enumerate(_chunk_text(content)):
        passage = chunk
        if keyline and not chunk.strip().startswith(keyline):
            passage = f"{keyline}\n\n{chunk}"
        emb = np.array(_embed(passage, prefix="passage"), dtype=np.float32).tobytes()
        db.execute(
            "INSERT INTO note_chunks(rowid, embedding) VALUES (?, ?)",
            (next_rowid, emb),
        )
        db.execute(
            "INSERT INTO note_chunks_map(chunk_rowid, note_id, chunk_idx) VALUES (?, ?, ?)",
            (next_rowid, note_id, idx),
        )
        next_rowid += 1
        count += 1
    return count


def _snippet_text(text: str, max_chars: int = 400) -> str:
    """Compressed retrieval output (RECOMP-style): the best chunk, cut at a
    word boundary. Additive search output only — never used for ranking."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut + " …"


# Server-side fact key (Phase 3 item 1a): every chunk embedding carries the
# note's first line as key context. Evidence: LongMemEval fact-key (+9 %),
# A-MEM "attributes into embedding" — the key always ADDS to the body,
# never replaces it (key-only collapses, summary bodies hurt).
# Revert switch: set to False and re-run phase3/rechunk-overlap0.py.
KEYLINE_PREFIX_EMBEDDING = True


def _keyline_of(content: str) -> str:
    """First non-blank line of the note (the Phase-0 keyline), trimmed to
    200 chars — the server-side fact key, derived, not stored separately."""
    for line in (content or "").strip().splitlines():
        line = line.strip()
        if line:
            return line[:200]
    return ""


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------
def _get_db() -> sqlite3.Connection:
    """Return a connection to the memory database (with extensions loaded)."""
    db = sqlite3.connect(str(DB_PATH), timeout=30)
    db.row_factory = sqlite3.Row
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    return db


def _init_db():
    """Create tables if they don't exist."""
    with closing(_get_db()) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS notes (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                content     TEXT    NOT NULL,
                tags        TEXT    NOT NULL DEFAULT '',
                source      TEXT    NOT NULL DEFAULT '',
                created_at  TEXT    NOT NULL,
                key         TEXT    NOT NULL DEFAULT ''
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                content,
                key,
                content=notes,
                content_rowid=id
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS note_chunks USING vec0(
                embedding float[384]
            );

            CREATE TABLE IF NOT EXISTS note_chunks_map (
                chunk_rowid INTEGER PRIMARY KEY,
                note_id     INTEGER NOT NULL,
                chunk_idx   INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_note ON note_chunks_map(note_id);

            CREATE INDEX IF NOT EXISTS idx_notes_created_at ON notes(created_at);
        """)
        _maintenance.ensure_schema(db)
        # Migrate databases created before the derived key column existed:
        # notes and notes_fts both need it, else startup and memory_store
        # crash with "no such column: key"
        if "key" not in {r[1] for r in db.execute("PRAGMA table_info(notes)")}:
            db.execute("ALTER TABLE notes ADD COLUMN key TEXT NOT NULL DEFAULT ''")
        if "key" not in {r[1] for r in db.execute("PRAGMA table_info(notes_fts)")}:
            db.execute("DROP TABLE notes_fts")
            db.execute(
                "CREATE VIRTUAL TABLE notes_fts USING fts5("
                "content, key, content=notes, content_rowid=id)"
            )

        # Heal notes missing the derived key column (server-side fact key)
        for row in db.execute(
            "SELECT id, content FROM notes WHERE key = '' AND TRIM(content) != ''"
        ).fetchall():
            db.execute(
                "UPDATE notes SET key = ? WHERE id = ?",
                (_keyline_of(row["content"]), row["id"]),
            )
        db.commit()

        # Rebuild FTS index from the content table — heals stale or missing
        # entries at every start; the content table is the source of truth.
        # Runs after the key heal so migrated FTS rows carry the keys too.
        db.execute("INSERT INTO notes_fts(notes_fts) VALUES('rebuild')")
        db.commit()

        # Re-embed notes missing from the chunk vector table
        missing = db.execute(
            "SELECT id, content FROM notes WHERE id NOT IN (SELECT note_id FROM note_chunks_map)"
        ).fetchall()
        for row in missing:
            _reembed_note_chunks(db, row["id"], row["content"])
        db.commit()


# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------


_NOTE_SOFT_CHARS = int(os.environ.get("MEMORY_NOTE_SOFT_CHARS", "8000"))
_NOTE_MAX_CHARS = int(os.environ.get("MEMORY_NOTE_MAX_CHARS", "16000"))


def _note_length_violation(content: str) -> dict | None:
    n = len(content)
    if n <= _NOTE_MAX_CHARS:
        return None
    return {
        "error": (
            f"Notiz zu gross: {n:,} Zeichen (Limit {_NOTE_MAX_CHARS:,}, "
            "konfigurierbar via MEMORY_NOTE_MAX_CHARS). "
            "Forschungs-Praxis: Volltext in einer lokalen Datei archivieren und nur die "
            "Kurzversion mit Schlüsselzeile + Datei-Verweis speichern "
            "(https://www.logies.de/memory-server-research.html). Bei bestehenden Notizen: "
            "Volltext erst aus der Notiz holen, Kurzversion per memory_update setzen."
        ),
        "length": n,
        "limit": _NOTE_MAX_CHARS,
    }


def _note_soft_warning(n: int) -> str:
    return (
        f"Notiz {n:,} Zeichen ueber SOFT-Limit {_NOTE_SOFT_CHARS:,} "
        "(MEMORY_NOTE_SOFT_CHARS) — empfohlen: Volltext archivieren, Kurzversion + "
        "Datei-Verweis speichern."
    )


def memory_store(content: str, tags: str = "", source: str = "", created_at: str | None = None) -> dict:
    """
    Store a memory note.

    Parameters
    ----------
    content : str
        The note content / fact to remember.
    tags : str
        Optional comma-separated tags for categorisation.
    source : str
        Optional origin of this information.
    """
    now = created_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    key_val = _keyline_of(content)
    violation = _note_length_violation(content)
    if violation:
        return violation

    with closing(_get_db()) as db:
        cur = db.execute(
            "INSERT INTO notes (content, tags, source, created_at, key, status, last_verified_at, duplicate_of, conflict_with) "
            "VALUES (?, ?, ?, ?, ?, 'active', ?, NULL, '[]')",
            (content, tags, source, now, key_val, now),
        )
        note_id = cur.lastrowid

        # Vector chunks
        _reembed_note_chunks(db, note_id, content)

        # FTS
        db.execute(
            "INSERT INTO notes_fts(rowid, content, key) VALUES (?, ?, ?)",
            (note_id, content, key_val),
        )

        db.commit()

    result = {
        "id": note_id,
        "content": content,
        "tags": tags,
        "source": source,
        "created_at": now,
        "status": "active",
        "last_verified_at": now,
    }
    if len(content) > _NOTE_SOFT_CHARS:
        result["warning"] = _note_soft_warning(len(content))
    return result


def memory_update(note_id: int, content: str | None = None, tags: str | None = None, source: str | None = None) -> dict | None:
    """
    Update an existing memory note in place. Re-embeds when content changes.

    Parameters
    ----------
    note_id : int
        The note ID to update.
    content : str, optional
        New note content (re-embeds vector and updates the FTS index).
    tags : str, optional
        New comma-separated tags.
    source : str, optional
        New origin of this information.
    """
    if content is not None:
        violation = _note_length_violation(content)
        if violation:
            return violation

    with closing(_get_db()) as db:
        row = db.execute(
            "SELECT id, content, tags, source, created_at, key FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
        if row is None:
            return None

        new_content = row["content"] if content is None else content
        new_tags = row["tags"] if tags is None else tags
        new_source = row["source"] if source is None else source
        new_key = _keyline_of(new_content)

        if new_content != row["content"]:
            db.execute(
                "INSERT INTO notes_fts(notes_fts, rowid, content, key) VALUES('delete', ?, ?, ?)",
                (note_id, row["content"], row["key"]),
            )
            db.execute(
                "INSERT INTO notes_fts(rowid, content, key) VALUES (?, ?, ?)",
                (note_id, new_content, new_key),
            )
            _reembed_note_chunks(db, note_id, new_content)

        verified_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        db.execute(
            "UPDATE notes SET content = ?, tags = ?, source = ?, key = ?, status = 'active', "
            "last_verified_at = ?, duplicate_of = NULL, conflict_with = '[]' WHERE id = ?",
            (new_content, new_tags, new_source, new_key, verified_at, note_id),
        )
        db.execute("DELETE FROM memory_flags WHERE note_id = ?", (note_id,))
        db.commit()

    result = {
        "id": note_id,
        "content": new_content,
        "tags": new_tags,
        "source": new_source,
        "created_at": row["created_at"],
        "status": "active",
        "last_verified_at": verified_at,
    }
    if len(new_content) > _NOTE_SOFT_CHARS:
        result["warning"] = _note_soft_warning(len(new_content))
    return result


def memory_search(query: str, k: int = 10, budget_tokens: int = 0) -> list[dict]:
    """
    Search memory using hybrid search (vector + full-text) with RRF fusion.

    Parameters
    ----------
    query : str
        The search query.
    k : int
        Number of results to return (default 10).
    budget_tokens : int
        0 = disabled (default). Above 0: stop after the first notes whose
        combined content reaches this token budget (minimum 3, maximum k) —
        replaces result-count tuning with a context-size budget.
    """
    if k < 1:
        k = 10
    k = min(k, 50)

    expand_terms = _synonym_expansion(query)
    search_text = query + " " + " ".join(expand_terms) if expand_terms else query
    query_emb = _embed(search_text, prefix="query")
    embedding_blob = np.array(query_emb, dtype=np.float32).tobytes()

    with closing(_get_db()) as db:
        # --- Vector search (chunked) — KNN over chunks, then aggregate
        # to note level by minimum distance ---
        chunk_rows = db.execute(
            """
            SELECT rowid, distance
            FROM note_chunks
            WHERE embedding MATCH ?
            ORDER BY distance
            LIMIT ?
            """,
            (embedding_blob, k * 4),
        ).fetchall()

        vec_rows: list[tuple[int, float]] = []
        if chunk_rows:
            placeholders = ",".join("?" for _ in chunk_rows)
            map_rows = db.execute(
                f"""
                SELECT chunk_rowid, note_id
                FROM note_chunks_map
                WHERE chunk_rowid IN ({placeholders})
                """,
                [r["rowid"] for r in chunk_rows],
            ).fetchall()
            chunk_to_note = {r["chunk_rowid"]: r["note_id"] for r in map_rows}
            best: dict[int, tuple[float, int]] = {}
            for r in chunk_rows:
                nid = chunk_to_note.get(r["rowid"])
                if nid is not None and (nid not in best or r["distance"] < best[nid][0]):
                    best[nid] = (r["distance"], r["rowid"])
            vec_rows = sorted(best.items(), key=lambda x: x[1][0])[: int(k * RRF_VEC_DEPTH)]

        # --- FTS5 search ---
        # Quote each whitespace-separated term so FTS5 never interprets
        # query syntax (column:term etc.); OR-join maximises lexical
        # recall — precision comes from the semantic half of the hybrid.
        # Match over the whole table so the key column is searched; the
        # key weight is the fact-key boost (LongMemEval) — the keyline
        # already sits in content too, so key terms count ~(1+w)x, body-only
        # terms keep weight 1.0. Grid 20.9.2026: 3.0 overweights the keyline
        # on vocabulary-gap queries (Runde 3: vector beat hybrid), lower
        # weights recover them; MEMORY_FTS_KEY_WEIGHT tunes it.
        terms = ['"' + t.replace('"', '""') + '"'
                 for t in query.split() + expand_terms]
        fts_rows = []
        if terms:
            fts_rows = db.execute(
                """
                SELECT rowid, bm25(notes_fts, 1.0, ?) AS rank
                FROM notes_fts
                WHERE notes_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (FTS_KEY_WEIGHT, " OR ".join(terms), int(k * RRF_FTS_DEPTH)),
            ).fetchall()

    # --- RRF fusion ---
    K = RRF_K  # RRF constant (MEMORY_RRF_K, default 60)
    scores: dict[int, float] = {}

    for rank, row in enumerate(vec_rows):
        note_id = row[0]
        scores[note_id] = scores.get(note_id, 0.0) + 1.0 / (K + rank + 1)

    for rank, row in enumerate(fts_rows):
        note_id = row[0]
        score = FTS_ARM_WEIGHT / (K + rank + 1)
        if rank == 0:
            score += FTS_TOP_BONUS
        scores[note_id] = scores.get(note_id, 0.0) + score

    if not scores:
        return []

    # Sort by RRF score descending
    ranked = sorted(scores.items(), key=lambda x: -x[1])

    # Fetch full note data (plus the best chunk index per note for snippets)
    with closing(_get_db()) as db:
        placeholders = ",".join("?" for _ in ranked)
        notes = db.execute(
            f"SELECT id, content, tags, source, created_at, status, last_verified_at, "
            f"duplicate_of, conflict_with FROM notes WHERE id IN ({placeholders})",
            [rid for rid, _ in ranked],
        ).fetchall()
        best_chunk_map: dict[int, int] = {}
        best_crids = [v[1] for v in best.values()]
        if best_crids:
            ph = ",".join("?" for _ in best_crids)
            for r in db.execute(
                f"SELECT chunk_rowid, note_id, chunk_idx FROM note_chunks_map WHERE chunk_rowid IN ({ph})",
                best_crids,
            ):
                best_chunk_map[r["note_id"]] = r["chunk_idx"]

    note_map = {n["id"]: dict(n) for n in notes}

    result = []
    for note_id, rrf_score in ranked:
        note = note_map.get(note_id)
        if note:
            note["score"] = round(rrf_score, 4)
            chunk_idx = best_chunk_map.get(note_id)
            if chunk_idx is not None:
                chunks = _chunk_text(note["content"])
                if chunk_idx < len(chunks):
                    note["snippet"] = _snippet_text(chunks[chunk_idx])
            result.append(note)

    result = result[:k]

    # Token-budget stopping (evidence: few notes, ~2k-token budget)
    if budget_tokens > 0:
        picked: list[dict] = []
        total = 0
        for note in result:
            picked.append(note)
            total += _count_tokens(note["content"])
            if len(picked) >= 3 and total >= budget_tokens:
                break
        if picked:
            picked[0]["budget_tokens_used"] = total
        result = picked

    return result


def memory_get(note_id: int) -> dict | None:
    """
    Retrieve a single memory note by ID.

    Parameters
    ----------
    note_id : int
        The note ID.
    """
    with closing(_get_db()) as db:
        row = db.execute(
            "SELECT id, content, tags, source, created_at, status, last_verified_at, "
            "duplicate_of, conflict_with FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
        if row is None:
            return None
        note = dict(row)
        flags = db.execute(
            "SELECT kind, peer_note_id, detail, detected_at FROM memory_flags "
            "WHERE note_id = ? ORDER BY kind, peer_note_id",
            (note_id,),
        ).fetchall()
    try:
        note["conflict_with"] = json.loads(note.get("conflict_with") or "[]")
    except Exception:
        note["conflict_with"] = []
    note["flags"] = [dict(flag) for flag in flags]
    return note


def memory_recent(limit: int = 20) -> list[dict]:
    """
    Return the most recently stored memory notes.

    Parameters
    ----------
    limit : int
        Maximum number of notes to return (default 20).
    """
    if limit < 1:
        limit = 20
    with closing(_get_db()) as db:
        rows = db.execute(
            "SELECT id, content, tags, source, created_at, status, last_verified_at, "
            "duplicate_of, conflict_with FROM notes ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def memory_delete(note_id: int) -> bool:
    """
    Delete a memory note and its associated vector/FTS entries.

    Parameters
    ----------
    note_id : int
        The note ID to delete.
    """
    with closing(_get_db()) as db:
        row = db.execute("SELECT content, key FROM notes WHERE id = ?", (note_id,)).fetchone()
        if row is None:
            return False
        # External-content FTS: the index must be updated with the old
        # content BEFORE the content row disappears
        db.execute(
            "INSERT INTO notes_fts(notes_fts, rowid, content, key) VALUES('delete', ?, ?, ?)",
            (note_id, row["content"], row["key"]),
        )
        db.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        db.execute(
            "DELETE FROM note_chunks WHERE rowid IN "
            "(SELECT chunk_rowid FROM note_chunks_map WHERE note_id = ?)",
            (note_id,),
        )
        db.execute("DELETE FROM note_chunks_map WHERE note_id = ?", (note_id,))
        db.commit()
    return True


def memory_status() -> dict:
    """Return database statistics — total notes, chunk-vector coverage, FTS count.

    vector_entries/chunk_entries report the ACTIVE chunked store (note_chunks):
    passage vectors, so the count exceeds total_notes. embedded_notes is the
    number of distinct notes carrying at least one chunk vector — coverage is
    embedded_notes / total_notes. legacy_fullnote_vectors reported the
    pre-chunking notes_vec store (August 2026 era); that legacy store was
    removed on 2026-11-18 (feedback card #470), so it reports 0.
    """
    with closing(_get_db()) as db:
        total = db.execute("SELECT COUNT(*) AS c FROM notes").fetchone()["c"]
        legacy_vec = 0
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='notes_vec'"
        ).fetchone():
            legacy_vec = db.execute("SELECT COUNT(*) AS c FROM notes_vec").fetchone()["c"]
        chunk_count = db.execute("SELECT COUNT(*) AS c FROM note_chunks").fetchone()["c"]
        embedded = db.execute(
            "SELECT COUNT(DISTINCT note_id) AS c FROM note_chunks_map"
        ).fetchone()["c"]
        fts_count = db.execute("SELECT COUNT(*) AS c FROM notes_fts").fetchone()["c"]
        status_counts = {
            row["status"] or "active": row["c"]
            for row in db.execute(
                "SELECT status, COUNT(*) AS c FROM notes GROUP BY status"
            )
        }
        flags_by_kind = {
            row["kind"]: row["c"]
            for row in db.execute(
                "SELECT kind, COUNT(*) AS c FROM memory_flags GROUP BY kind"
            )
        }
        last_maintenance = None
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_maintenance_runs'"
        ).fetchone():
            run = db.execute(
                "SELECT run_at, duration_ms, notes_scanned, flagged_notes, flags_total, details "
                "FROM memory_maintenance_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if run is not None:
                last_maintenance = dict(run)
                try:
                    last_maintenance["details"] = json.loads(last_maintenance.get("details") or "{}")
                except Exception:
                    last_maintenance["details"] = {}
        return {
            "total_notes": total,
            "embedded_notes": embedded,
            "vector_entries": chunk_count,
            "chunk_entries": chunk_count,
            "fts_entries": fts_count,
            "legacy_fullnote_vectors": legacy_vec,
            "status_counts": status_counts,
            "flagged_notes": status_counts.get("flagged", 0),
            "flags_by_kind": flags_by_kind,
            "last_maintenance": last_maintenance,
            "db_path": str(DB_PATH),
        }

def memory_find(text: str, tags_any: list[str] | None = None, limit: int = 5) -> list[dict]:
    """Find notes whose content contains text (case-insensitive), optionally filtered by tags."""
    needle = (text or "").strip()
    if not needle:
        return []
    like = "%" + needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    clauses = ["content LIKE ? ESCAPE '\\'"]
    params: list = [like]
    for tag in tags_any or []:
        clauses.append("tags LIKE ?")
        params.append(f"%{tag}%")
    where = " AND ".join(clauses)
    with closing(_get_db()) as db:
        rows = db.execute(
            f"SELECT id, content, tags, source, created_at, status, last_verified_at, "
            f"duplicate_of, conflict_with FROM notes WHERE {where} "
            "ORDER BY LENGTH(content) ASC, id DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def memory_find_exact(content: str) -> dict | None:
    """Return an existing note with identical trimmed content, if any."""
    with closing(_get_db()) as db:
        row = db.execute(
            "SELECT id, content, tags, source, created_at, status, last_verified_at, "
            "duplicate_of, conflict_with FROM notes "
            "WHERE TRIM(content) = TRIM(?) LIMIT 1",
            (content,),
        ).fetchone()
    return dict(row) if row else None


def _tag_list(tags: str) -> list[str]:
    return [t.strip() for t in (tags or "").split(",") if t.strip()]


def memory_search_filtered(
    query: str,
    k: int = 10,
    budget_tokens: int = 0,
    target: str | None = None,
    project: str | None = None,
    category: str | None = None,
) -> list[dict]:
    """Hybrid search with exact tag filters (target:<t>, project:<p>, category:<c>)."""
    required = []
    if target:
        required.append(f"target:{target}")
    if project:
        required.append(f"project:{project}")
    if category:
        required.append(f"category:{category}")
    if not required:
        return memory_search(query, k=k, budget_tokens=budget_tokens)
    if k < 1:
        k = 10
    results = memory_search(query, k=50, budget_tokens=0)
    picked = []
    for note in results:
        tags = _tag_list(note.get("tags", ""))
        if all(req in tags for req in required):
            picked.append(note)
        if len(picked) >= k:
            break
    if budget_tokens > 0:
        budgeted = []
        total = 0
        for note in picked:
            budgeted.append(note)
            total += _count_tokens(note["content"])
            if len(budgeted) >= 3 and total >= budget_tokens:
                break
        if budgeted:
            budgeted[0]["budget_tokens_used"] = total
        picked = budgeted
    return picked


def _dispatch(request: dict) -> object:
    op = request.get("op")
    if op == "index_sessions":
        return _session_index.scan_sessions(session_file=request.get("session_file"))
    if op == "run_maintenance":
        return _maintenance.run_maintenance(db_path=DB_PATH)
    if op == "status":
        return memory_status()
    if op == "store":
        return memory_store(
            content=request["content"],
            tags=request.get("tags", ""),
            source=request.get("source", ""),
            created_at=request.get("created_at"),
        )
    if op == "update":
        return memory_update(
            int(request["note_id"]),
            content=request.get("content"),
            tags=request.get("tags"),
            source=request.get("source"),
        )
    if op == "search":
        return memory_search_filtered(
            request["query"],
            k=int(request.get("k", 10)),
            budget_tokens=int(request.get("budget_tokens", 0)),
            target=request.get("target"),
            project=request.get("project"),
            category=request.get("category"),
        )
    if op == "get":
        return memory_get(int(request["note_id"]))
    if op == "recent":
        return memory_recent(int(request.get("limit", 20)))
    if op == "delete":
        return memory_delete(int(request["note_id"]))
    if op == "find":
        return memory_find(
            request.get("text", ""),
            tags_any=request.get("tags_any"),
            limit=int(request.get("limit", 5)),
        )
    if op == "find_exact":
        return memory_find_exact(request.get("content", ""))
    raise ValueError(f"unknown op: {op}")


def _handle_line(request_id, request) -> dict:
    try:
        result = _dispatch(request)
        return {"id": request_id, "result": result}
    except Exception as exc:
        return {"id": request_id, "error": str(exc)}


def worker_main() -> None:
    _init_db()
    _ensure_embedder()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except Exception as exc:
            print(json.dumps({"id": None, "error": f"bad request: {exc}"}), flush=True)
            continue
        response = _handle_line(request.get("id"), request)
        print(json.dumps(response, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------------------
# Shared daemon (one model + DB per user, many Pi sessions)
# ---------------------------------------------------------------------------
_dispatch_lock = threading.Lock()


def _socket_live(path: Path) -> bool:
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(0.3)
    try:
        probe.connect(str(path))
        return True
    except OSError:
        return False
    finally:
        probe.close()


def _serve_connection(conn: socket.socket) -> None:
    try:
        reader = conn.makefile("rb")
        for raw in reader:
            line = raw.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except Exception as exc:
                response = {"id": None, "error": f"bad request: {exc}"}
            else:
                with _dispatch_lock:
                    response = _handle_line(request.get("id"), request)
            payload = (json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8")
            try:
                conn.sendall(payload)
            except OSError:
                break
    except OSError:
        pass
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _session_scanner_loop(stop_event: threading.Event) -> None:
    while True:
        try:
            _session_index.scan_sessions()
        except Exception as exc:
            print(f"session indexer error: {exc}", file=sys.stderr, flush=True)
        if stop_event.wait(_session_index.scan_interval_seconds()):
            return


def _maintenance_loop(stop_event: threading.Event) -> None:
    while True:
        try:
            _maintenance.run_maintenance(db_path=DB_PATH)
        except Exception as exc:
            print(f"memory maintenance error: {exc}", file=sys.stderr, flush=True)
        if stop_event.wait(_maintenance.interval_seconds()):
            return


def daemon_main() -> None:
    SOCKET_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(str(SOCKET_PATH) + ".lock")
    with open(lock_path, "w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if _socket_live(SOCKET_PATH):
                # Another daemon already serves this socket.
                return
            try:
                SOCKET_PATH.unlink()
            except FileNotFoundError:
                pass
            _init_db()
            _ensure_embedder()
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                server.bind(str(SOCKET_PATH))
            except OSError:
                # Lost a startup race; another daemon bound first.
                server.close()
                return
            os.chmod(SOCKET_PATH, 0o600)
            server.listen(16)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    stop_scanner = threading.Event()
    threading.Thread(
        target=_session_scanner_loop,
        args=(stop_scanner,),
        name="session-indexer",
        daemon=True,
    ).start()
    threading.Thread(
        target=_maintenance_loop,
        args=(stop_scanner,),
        name="memory-maintenance",
        daemon=True,
    ).start()

    def _shutdown(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    try:
        while True:
            conn, _ = server.accept()
            threading.Thread(
                target=_serve_connection, args=(conn,), daemon=True
            ).start()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        stop_scanner.set()
        server.close()
        try:
            SOCKET_PATH.unlink()
        except OSError:
            pass


def main() -> None:
    if "--worker" in sys.argv:
        worker_main()
        return
    if "--daemon" in sys.argv:
        daemon_main()
        return
    if "--index-sessions" in sys.argv:
        print(json.dumps(_session_index.scan_sessions(), ensure_ascii=False))
        return
    if "--reindex-sessions" in sys.argv:
        print(json.dumps(_session_index.reindex_all(), ensure_ascii=False))
        return
    if "--maintenance" in sys.argv:
        print(json.dumps(_maintenance.run_maintenance(db_path=DB_PATH), ensure_ascii=False))
        return
    print(
        "usage: memory_engine.py --worker | --daemon | --index-sessions | --reindex-sessions | --maintenance",
        file=sys.stderr,
    )
    raise SystemExit(2)


if __name__ == "__main__":
    main()
