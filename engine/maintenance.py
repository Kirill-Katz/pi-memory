#!/usr/bin/env python3
"""Memory maintenance sweep: mark suspicious notes in the database.

Runs periodically in the shared daemon (and on demand via the
``run_maintenance`` op or ``memory_engine.py --maintenance``). It never edits
or deletes note content — it only writes flags:

- ``duplicate`` / ``near_duplicate`` — pairwise cosine similarity of note
  embeddings (chunk vectors averaged per note).
- ``contradiction`` — heuristic checks on similar pairs: polarity/negation
  mismatch, known antonym pairs, differing literal values (numbers/versions,
  ``--flags``, paths).
- ``superseded`` — older note of a similar but different pair when a newer
  similar note exists.
- ``stale`` — ``last_verified_at`` older than the target's TTL
  (``PI_MEMORY_TTL_DAYS``, default: user=365,memory=90,project=30,failure=90).
- ``missing_path`` — a ``~/...``, ``/Users/...``, ``/home/...`` or ``/opt/...``
  path mentioned in the note no longer exists.

Results are stored in ``memory_flags`` + ``memory_maintenance_runs`` and
summarised on ``notes`` (``status`` = active|flagged, ``duplicate_of``,
``conflict_with``). The full flag list is replaced on every run.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import sqlite_vec

MAINT_LOCK = threading.Lock()

DEFAULT_TTL_DAYS = {
    "user": 365,
    "memory": 90,
    "project": 30,
    "failure": 90,
}
DEFAULT_DUPLICATE_THRESHOLD = 0.95
DEFAULT_NEAR_DUPLICATE_THRESHOLD = 0.87
DEFAULT_CONFLICT_THRESHOLD = 0.72
DEFAULT_CONFLICT_MIN_JACCARD = 0.55
DEFAULT_INTERVAL_MS = 1_800_000  # 30 minutes

NEGATION_RE = re.compile(
    r"\b(?:not|never|no longer|do not|don't|dont|doesn't|does not|"
    r"shouldn't|should not|avoid|disable[ds]?|skip|without|instead of|"
    r"remove[ds]?|stop|reject(?:s|ed|ing)?|refuse[sd]?|cannot|can't|won't|"
    r"unsupported|nicht|kein[e]?|nie|vermeide[nt]?|nicht mehr|"
    r"не|никогда|нельзя)\b",
    re.IGNORECASE | re.UNICODE,
)

ANTONYM_PAIRS = [
    (r"\buse\b", r"\bavoid\b"),
    (r"\benable[ds]?\b", r"\bdisable[ds]?\b"),
    (r"\bworks?\b|\bworking\b", r"\bbroken\b"),
    (r"\balways\b", r"\bnever\b"),
    (r"\ballow(?:s|ed)?\b", r"\bforbid(?:s|den)?\b"),
    (r"\btrue\b", r"\bfalse\b"),
    (r"\bincrease\b", r"\bdecrease\b"),
    (r"\bstart\b", r"\bstop\b"),
    (r"\bkeep\b", r"\bremove\b"),
]

SPECIFIC_TOKEN_RE = re.compile(
    r"--[A-Za-z0-9][A-Za-z0-9-]*"
    r"|(?<![\w.])\d+(?:\.\d+){0,3}(?![\w.])"
    r"|(?:~|/(?:Users|home|opt|etc|var|usr|tmp|private))(?:/[A-Za-z0-9_.-]+)+",
    re.UNICODE,
)

PATH_RE = re.compile(
    r"(?<![\w/])(~(?:/[A-Za-z0-9_.-]+)+|/(?:Users|home|opt)/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)",
    re.UNICODE,
)

TARGET_RE = re.compile(r"(?:^|,)\s*target:([A-Za-z0-9_-]+)")

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_flags (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id     INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    kind        TEXT    NOT NULL,
    peer_note_id INTEGER,
    detail      TEXT    NOT NULL DEFAULT '',
    detected_at TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_flags_note ON memory_flags(note_id);
CREATE INDEX IF NOT EXISTS idx_memory_flags_kind ON memory_flags(kind);
CREATE TABLE IF NOT EXISTS memory_maintenance_runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at        TEXT    NOT NULL,
    duration_ms   REAL    NOT NULL,
    notes_scanned INTEGER NOT NULL,
    flagged_notes INTEGER NOT NULL,
    flags_total   INTEGER NOT NULL,
    details       TEXT    NOT NULL DEFAULT '{}'
);
"""


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def interval_seconds() -> float:
    raw = os.environ.get("PI_MEMORY_MAINTENANCE_INTERVAL_MS", str(DEFAULT_INTERVAL_MS))
    try:
        return max(0.05, float(raw) / 1000.0)
    except ValueError:
        return DEFAULT_INTERVAL_MS / 1000.0


def thresholds() -> tuple[float, float, float]:
    return (
        _env_float("PI_MEMORY_DUPLICATE_THRESHOLD", DEFAULT_DUPLICATE_THRESHOLD),
        _env_float("PI_MEMORY_NEAR_DUPLICATE_THRESHOLD", DEFAULT_NEAR_DUPLICATE_THRESHOLD),
        _env_float("PI_MEMORY_CONFLICT_THRESHOLD", DEFAULT_CONFLICT_THRESHOLD),
    )


def ttl_days() -> dict[str, int]:
    values = dict(DEFAULT_TTL_DAYS)
    raw = os.environ.get("PI_MEMORY_TTL_DAYS", "")
    for part in raw.split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        key, value = part.split("=", 1)
        try:
            values[key.strip()] = int(value.strip())
        except ValueError:
            continue
    return values


def default_db_path() -> Path:
    root = Path(os.environ.get("PI_MEMORY_DIR", str(Path.home() / ".pi" / "agent" / "memory")))
    return Path(os.environ.get("MEMORY_DB_PATH", str(root / "memory.db")))


def ensure_schema(db: sqlite3.Connection) -> None:
    columns = {row[1] for row in db.execute("PRAGMA table_info(notes)")}
    additions = [
        ("status", "TEXT NOT NULL DEFAULT 'active'"),
        ("last_verified_at", "TEXT"),
        ("duplicate_of", "INTEGER"),
        ("conflict_with", "TEXT NOT NULL DEFAULT '[]'"),
    ]
    for name, ddl in additions:
        if name not in columns:
            db.execute(f"ALTER TABLE notes ADD COLUMN {name} {ddl}")
    db.execute(
        "UPDATE notes SET last_verified_at = created_at "
        "WHERE last_verified_at IS NULL OR last_verified_at = ''"
    )
    db.executescript(SCHEMA)


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(db_path), timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout = 30000")
    db.execute("PRAGMA foreign_keys = ON")
    try:
        db.enable_load_extension(True)
        sqlite_vec.load(db)
    except Exception:
        pass
    try:
        db.execute("PRAGMA journal_mode = WAL")
    except sqlite3.OperationalError:
        pass
    return db


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _target_of(tags: str) -> str:
    match = TARGET_RE.search(tags or "")
    return match.group(1) if match else "memory"


def _note_vectors(db: sqlite3.Connection) -> dict[int, np.ndarray]:
    rows = db.execute(
        "SELECT m.note_id, c.embedding FROM note_chunks c "
        "JOIN note_chunks_map m ON m.chunk_rowid = c.rowid"
    ).fetchall()
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    for row in rows:
        blob = bytes(row["embedding"])
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.shape[0] != 384:
            continue
        note_id = row["note_id"]
        if note_id in sums:
            sums[note_id] = sums[note_id] + vec
            counts[note_id] += 1
        else:
            sums[note_id] = vec.copy()
            counts[note_id] = 1
    vectors: dict[int, np.ndarray] = {}
    for note_id, total in sums.items():
        avg = total / max(1, counts[note_id])
        norm = float(np.linalg.norm(avg))
        if norm > 1e-9:
            vectors[note_id] = (avg / norm).astype(np.float32)
    return vectors


def _word_set(content: str) -> set[str]:
    return {token.lower() for token in re.findall(r"[A-Za-z0-9]+", content)}


def _conflict_reasons(content_a: str, content_b: str) -> list[str]:
    reasons: list[str] = []
    neg_a = bool(NEGATION_RE.search(content_a))
    neg_b = bool(NEGATION_RE.search(content_b))
    if neg_a != neg_b:
        side = "A" if neg_a else "B"
        reasons.append(f"negation/polarity differs (negation cue only in note {side})")
    for pat_a, pat_b in ANTONYM_PAIRS:
        a_a = bool(re.search(pat_a, content_a, re.IGNORECASE))
        a_b = bool(re.search(pat_b, content_a, re.IGNORECASE))
        b_a = bool(re.search(pat_a, content_b, re.IGNORECASE))
        b_b = bool(re.search(pat_b, content_b, re.IGNORECASE))
        if (a_a and b_b and not (a_b and b_a)) or (a_b and b_a and not (a_a and b_b)):
            reasons.append(f"opposite terms present ({pat_a} vs {pat_b})")
            break
    tokens_a = {token.lower() for token in SPECIFIC_TOKEN_RE.findall(content_a)}
    tokens_b = {token.lower() for token in SPECIFIC_TOKEN_RE.findall(content_b)}
    if tokens_a and tokens_b and tokens_a != tokens_b:
        only_a = sorted(tokens_a - tokens_b)
        only_b = sorted(tokens_b - tokens_a)
        reasons.append(f"differing values: {only_a[:3]} vs {only_b[:3]}")
    return reasons


def _missing_paths(content: str) -> list[str]:
    missing: list[str] = []
    seen: set[str] = set()
    text = content or ""
    for match in PATH_RE.finditer(text):
        raw = match.group(1).rstrip(".,;:)]}'\"`")
        if not raw or raw in seen:
            continue
        seen.add(raw)
        if any(char in raw for char in "{}<>$*?"):
            continue
        # A path segment containing spaces (e.g. "~/Library/Application
        # Support/...") is cut short by the no-space regex. Skip those
        # ambiguous prefixes instead of reporting false missing paths.
        following = text[match.end() :]
        if re.match(r"\s+[A-Z0-9]", following):
            continue
        path = Path(os.path.expanduser(raw))
        if not path.exists():
            missing.append(raw)
    return missing


def run_maintenance(
    db_path: Path | None = None,
    now: datetime | None = None,
    ttl: dict[str, int] | None = None,
) -> dict:
    """Run one maintenance sweep, replacing memory_flags and updating notes."""
    path = Path(db_path) if db_path else default_db_path()
    dup_threshold, near_threshold, conflict_threshold = thresholds()
    ttl_map = dict(ttl_days())
    if ttl:
        ttl_map.update(ttl)
    started = time.time()
    now_dt = now or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_dt = now_dt.astimezone(timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    with MAINT_LOCK:
        db = _connect(path)
        try:
            ensure_schema(db)
            notes = [
                dict(row)
                for row in db.execute(
                    "SELECT id, content, tags, created_at, last_verified_at FROM notes ORDER BY id"
                )
            ]
            by_id = {note["id"]: note for note in notes}
            flags: list[tuple[int, str, int | None, str, str]] = []
            duplicate_best: dict[int, tuple[float, int]] = {}
            conflict_peers: dict[int, set[int]] = {}
            duplicate_pairs = 0
            near_pairs = 0
            contradiction_pairs = 0
            superseded_notes: set[int] = set()

            vectors = _note_vectors(db)
            vector_ids = [nid for nid in by_id if nid in vectors]
            if len(vector_ids) >= 2:
                raw = np.stack([vectors[nid] for nid in vector_ids]).astype(np.float64)
                raw_norms = np.linalg.norm(raw, axis=1, keepdims=True)
                raw_unit = np.divide(raw, raw_norms, out=np.zeros_like(raw), where=raw_norms > 1e-9)
                # E5 embeddings have a high common baseline (~0.82 cosine for
                # unrelated notes). Center by the corpus mean before comparing.
                matrix = raw - raw.mean(axis=0)
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                centered_unit = np.divide(
                    matrix, norms, out=np.zeros_like(matrix), where=norms > 1e-9
                )
                # Degenerate tiny/identical corpora collapse to zero vectors;
                # fall back to raw unit vectors for those rows.
                zero_rows = norms[:, 0] <= 1e-9
                if np.any(zero_rows):
                    centered_unit[zero_rows] = raw_unit[zero_rows]
                sim = centered_unit @ centered_unit.T
                for i in range(len(vector_ids)):
                    for j in range(i + 1, len(vector_ids)):
                        score = float(sim[i, j])
                        if score < min(near_threshold, conflict_threshold):
                            continue
                        a_id = vector_ids[i]
                        b_id = vector_ids[j]
                        a = by_id[a_id]
                        b = by_id[b_id]
                        if score >= near_threshold:
                            if score >= dup_threshold:
                                duplicate_pairs += 1
                                detail = f"cosine {score:.3f}"
                                flags.append((a_id, "duplicate", b_id, detail, now_iso))
                                flags.append((b_id, "duplicate", a_id, detail, now_iso))
                                for nid, peer in ((a_id, b_id), (b_id, a_id)):
                                    prev = duplicate_best.get(nid)
                                    if prev is None or score > prev[0] or (score == prev[0] and peer < prev[1]):
                                        duplicate_best[nid] = (score, peer)
                            else:
                                near_pairs += 1
                                detail = f"cosine {score:.3f}"
                                flags.append((a_id, "near_duplicate", b_id, detail, now_iso))
                                flags.append((b_id, "near_duplicate", a_id, detail, now_iso))

                        contents_differ = a["content"].strip() != b["content"].strip()
                        conflict_reasons: list[str] = []
                        if contents_differ and score >= conflict_threshold:
                            words_a = _word_set(a["content"])
                            words_b = _word_set(b["content"])
                            union = words_a | words_b
                            jaccard = len(words_a & words_b) / len(union) if union else 0.0
                            if jaccard >= DEFAULT_CONFLICT_MIN_JACCARD:
                                conflict_reasons = _conflict_reasons(a["content"], b["content"])
                        if conflict_reasons:
                            contradiction_pairs += 1
                            detail = "; ".join(conflict_reasons)
                            flags.append((a_id, "contradiction", b_id, detail, now_iso))
                            flags.append((b_id, "contradiction", a_id, detail, now_iso))
                            conflict_peers.setdefault(a_id, set()).add(b_id)
                            conflict_peers.setdefault(b_id, set()).add(a_id)

                        if contents_differ and (score >= near_threshold or conflict_reasons):
                            a_dt = _parse_dt(a["created_at"])
                            b_dt = _parse_dt(b["created_at"])
                            if a_dt and b_dt and a_dt != b_dt:
                                older, newer = (a, b) if a_dt < b_dt else (b, a)
                                superseded_notes.add(older["id"])
                                flags.append(
                                    (
                                        older["id"],
                                        "superseded",
                                        newer["id"],
                                        f"newer similar note #{newer['id']} created {newer['created_at']}",
                                        now_iso,
                                    )
                                )
                                conflict_peers.setdefault(older["id"], set()).add(newer["id"])

            stale_notes: set[int] = set()
            missing_path_notes: set[int] = set()
            for note in notes:
                note_id = note["id"]
                verified_at = _parse_dt(note["last_verified_at"] or note["created_at"])
                if verified_at is not None:
                    target = _target_of(note["tags"])
                    days = int(ttl_map.get(target, ttl_map.get("memory", 90)))
                    if now_dt - verified_at > timedelta(days=days):
                        stale_notes.add(note_id)
                        flags.append(
                            (
                                note_id,
                                "stale",
                                None,
                                f"last verified {note['last_verified_at'] or note['created_at']}; "
                                f"older than {days}d TTL for target:{target}",
                                now_iso,
                            )
                        )
                for missing_path in _missing_paths(note["content"]):
                    missing_path_notes.add(note_id)
                    flags.append(
                        (
                            note_id,
                            "missing_path",
                            None,
                            f"path does not exist: {missing_path}",
                            now_iso,
                        )
                    )

            unique_flags: list[tuple[int, str, int | None, str, str]] = []
            seen_flags: set[tuple] = set()
            for flag in flags:
                if flag not in seen_flags:
                    seen_flags.add(flag)
                    unique_flags.append(flag)

            flags_by_kind: dict[str, int] = {}
            for flag in unique_flags:
                flags_by_kind[flag[1]] = flags_by_kind.get(flag[1], 0) + 1
            flagged_ids = {flag[0] for flag in unique_flags}

            with db:
                db.execute("DELETE FROM memory_flags")
                db.executemany(
                    "INSERT INTO memory_flags (note_id, kind, peer_note_id, detail, detected_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    unique_flags,
                )
                updates = []
                for note in notes:
                    note_id = note["id"]
                    status = "flagged" if note_id in flagged_ids else "active"
                    dup_peer = duplicate_best.get(note_id)
                    duplicate_of = dup_peer[1] if dup_peer else None
                    conflict_list = sorted(conflict_peers.get(note_id, set()))
                    conflict_with = json.dumps(conflict_list, separators=(",", ":"))
                    updates.append((status, duplicate_of, conflict_with, note_id))
                db.executemany(
                    "UPDATE notes SET status = ?, duplicate_of = ?, conflict_with = ? WHERE id = ?",
                    updates,
                )
                duration_ms = round((time.time() - started) * 1000, 1)
                stats = {
                    "run_at": now_iso,
                    "duration_ms": duration_ms,
                    "notes_scanned": len(notes),
                    "flagged_notes": len(flagged_ids),
                    "flags_total": len(unique_flags),
                    "flags_by_kind": flags_by_kind,
                    "duplicate_pairs": duplicate_pairs,
                    "near_duplicate_pairs": near_pairs,
                    "contradiction_pairs": contradiction_pairs,
                    "superseded_notes": len(superseded_notes),
                    "stale_notes": len(stale_notes),
                    "missing_path_notes": len(missing_path_notes),
                }
                db.execute(
                    "INSERT INTO memory_maintenance_runs "
                    "(run_at, duration_ms, notes_scanned, flagged_notes, flags_total, details) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        now_iso,
                        duration_ms,
                        len(notes),
                        len(flagged_ids),
                        len(unique_flags),
                        json.dumps(stats, separators=(",", ":")),
                    ),
                )
            return stats
        finally:
            db.close()
