#!/usr/bin/env python3
"""Index Pi session transcripts into sessions.db for ``session_search``.

Sessions are stored by Pi as append-only JSON-lines files under
``~/.pi/agent/sessions/**/*.jsonl``. This module keeps the SQLite mirror
(``~/.pi/agent/memory/sessions.db``: ``sessions``, ``messages``,
``session_files`` + ``message_fts`` FTS5) up to date.

Indexing is incremental: ``session_files.projection`` records the byte offset
that has been processed (plus a hash of the session header line so replaced
files are detected) and only newly appended complete lines are read. Files that
were truncated/rewritten, or indexed by an older schema-less indexer, are
re-indexed from scratch. ``reindex_all()`` rebuilds the mirror from every
transcript on disk.

Standalone usage (from ``memory_engine.py``):
    memory_engine.py --index-sessions     # incremental scan
    memory_engine.py --reindex-sessions   # full rebuild from all transcripts
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

PROJECTION_V = 2
SCAN_LOCK = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    cwd TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    message_count INTEGER DEFAULT 0
  );
CREATE TABLE IF NOT EXISTS session_files (
    path TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    size INTEGER NOT NULL,
    mtime_ms INTEGER NOT NULL,
    projection TEXT NOT NULL DEFAULT '[]',
    indexed_at TEXT NOT NULL
  );
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    custom_type TEXT,
    tool_calls TEXT
  );
CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id);
CREATE INDEX IF NOT EXISTS idx_messages_timestamp ON messages(timestamp);
CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project);
CREATE INDEX IF NOT EXISTS idx_sessions_started_at ON sessions(started_at);
CREATE INDEX IF NOT EXISTS idx_session_files_session_id ON session_files(session_id);
CREATE VIRTUAL TABLE IF NOT EXISTS message_fts USING fts5(
    content,
    content='messages',
    content_rowid='rowid',
    tokenize='trigram'
  );
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO message_fts(rowid, content) VALUES (new.rowid, new.content);
  END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO message_fts(message_fts, rowid, content) VALUES ('delete', old.rowid, old.content);
  END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
    INSERT INTO message_fts(message_fts, rowid, content) VALUES ('delete', old.rowid, old.content);
    INSERT INTO message_fts(rowid, content) VALUES (new.rowid, new.content);
  END;
"""


def sessions_dir() -> Path:
    return Path(os.environ.get("PI_MEMORY_SESSIONS_DIR", str(Path.home() / ".pi" / "agent" / "sessions")))


def sessions_db_path() -> Path:
    explicit = os.environ.get("PI_MEMORY_SESSIONS_DB")
    if explicit:
        return Path(explicit)
    root = os.environ.get("PI_MEMORY_DIR", str(Path.home() / ".pi" / "agent" / "memory"))
    return Path(root) / "sessions.db"


def scan_interval_seconds() -> float:
    raw = os.environ.get("PI_MEMORY_SESSION_SCAN_MS", "30000")
    try:
        return max(0.05, float(raw) / 1000.0)
    except ValueError:
        return 30.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.OperationalError:
        pass
    conn.executescript(SCHEMA)
    return conn


def _extract_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts).strip()
    return ""


def _tool_names_json(content: object) -> str | None:
    if not isinstance(content, list):
        return None
    names = [
        block.get("name")
        for block in content
        if isinstance(block, dict) and block.get("type") == "toolCall"
    ]
    if not names:
        return None
    return json.dumps(names, separators=(",", ":"), ensure_ascii=False)


def _fallback_session_id(path: Path) -> str:
    stem = path.stem
    if "_" in stem:
        candidate = stem.split("_", 1)[1]
        if candidate:
            return candidate
    return hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:16]


def _project_for(cwd: str, path: Path) -> str:
    cleaned = cwd.rstrip("/")
    if cleaned:
        name = os.path.basename(cleaned)
        if name:
            return name
    # Fallback for transcripts without cwd: decode the encoded directory name
    # (sessions/<encoded-cwd>/... or sessions/<encoded-cwd>/<parent>/.../run-0).
    try:
        rel = path.relative_to(sessions_dir())
        top = rel.parts[0]
        stripped = top.strip("-")
        return stripped.rsplit("-", 1)[-1] if stripped else ""
    except Exception:
        return ""


def _iter_json_lines(path: Path, start_offset: int = 0):
    """Yield (object_or_None, new_offset) for complete lines from start_offset.

    Stops before a trailing partial line (a writer may still be appending it).
    Blank/malformed complete lines yield None so callers still advance the
    byte offset past them.
    """
    with open(path, "rb") as handle:
        handle.seek(start_offset)
        offset = start_offset
        while True:
            raw = handle.readline()
            if not raw or not raw.endswith(b"\n"):
                break
            offset += len(raw)
            stripped = raw.strip()
            if not stripped:
                yield None, offset
                continue
            try:
                yield json.loads(stripped), offset
            except Exception:
                yield None, offset


def _read_head(path: Path):
    """Return (sha1_of_header_line, parsed_header) or (None, None)."""
    try:
        with open(path, "rb") as handle:
            line = handle.readline()
    except OSError:
        return None, None
    if not line.endswith(b"\n"):
        return None, None
    try:
        header = json.loads(line.strip())
    except Exception:
        return None, None
    if not isinstance(header, dict) or header.get("type") != "session":
        return None, None
    return hashlib.sha1(line).hexdigest(), header


def _message_row(entry: dict, session_id: str, path: Path):
    if entry.get("type") != "message":
        return None
    message = entry.get("message") or {}
    role = message.get("role")
    if role not in ("user", "assistant"):
        return None
    text = _extract_text(message.get("content"))
    if not text:
        return None
    timestamp = entry.get("timestamp") or message.get("timestamp") or ""
    entry_id = entry.get("id")
    if entry_id:
        message_id = f"{session_id}:{entry_id}"
    else:
        digest = hashlib.sha1(
            f"{role}\0{timestamp}\0{text}".encode("utf-8")
        ).hexdigest()[:16]
        message_id = f"{session_id}:{digest}"
    return {
        "id": message_id,
        "session_id": session_id,
        "role": role,
        "content": text,
        "timestamp": str(timestamp),
        "custom_type": None,
        "tool_calls": _tool_names_json(message.get("content")),
    }


def _insert_messages(conn: sqlite3.Connection, rows: list[dict]) -> int:
    if not rows:
        return 0
    conn.executemany(
        """
        INSERT OR IGNORE INTO messages (id, session_id, role, content, timestamp, custom_type, tool_calls)
        VALUES (:id, :session_id, :role, :content, :timestamp, :custom_type, :tool_calls)
        """,
        rows,
    )
    return len(rows)


def _sync_session_stats(conn: sqlite3.Connection, session_id: str) -> None:
    row = conn.execute(
        "SELECT COUNT(*), MAX(timestamp) FROM messages WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    count = int(row[0] or 0)
    ended_at = row[1]
    conn.execute(
        "UPDATE sessions SET message_count = ?, ended_at = ? WHERE id = ?",
        (count, ended_at, session_id),
    )


def _upsert_session_file(
    conn: sqlite3.Connection,
    path: Path,
    session_id: str,
    offset: int,
    mtime_ms: int,
    head_hash: str,
    indexed_at: str,
) -> None:
    projection = json.dumps(
        {"v": PROJECTION_V, "offset": offset, "head": head_hash},
        separators=(",", ":"),
    )
    conn.execute(
        """
        INSERT INTO session_files (path, session_id, size, mtime_ms, projection, indexed_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(path) DO UPDATE SET
            session_id = excluded.session_id,
            size = excluded.size,
            mtime_ms = excluded.mtime_ms,
            projection = excluded.projection,
            indexed_at = excluded.indexed_at
        """,
        (str(path), session_id, offset, mtime_ms, projection, indexed_at),
    )


def _index_file_full(conn: sqlite3.Connection, path: Path) -> tuple[int, bool]:
    """Full (re)parse of one session file. Returns (messages_written, indexed?)."""
    head_hash, header = _read_head(path)
    if header is None:
        return 0, False
    session_id = str(header.get("id") or _fallback_session_id(path))
    cwd = str(header.get("cwd") or "")
    project = _project_for(cwd, path)
    started_at = str(header.get("timestamp") or "")

    rows = []
    offset = 0
    first_message_ts = ""
    for entry, new_offset in _iter_json_lines(path, 0):
        offset = new_offset
        if entry is None:
            continue
        if not started_at and entry.get("type") == "session":
            started_at = str(entry.get("timestamp") or "")
        row = _message_row(entry, session_id, path)
        if row is not None:
            rows.append(row)
            if not first_message_ts:
                first_message_ts = row["timestamp"]

    stat = path.stat()
    indexed_at = _now_iso()
    # A different transcript path may have owned this session id before
    # (moved/renamed file). Re-own it under the current path.
    conn.execute(
        "DELETE FROM session_files WHERE session_id = ? AND path <> ?",
        (session_id, str(path)),
    )
    conn.execute(
        """
        INSERT INTO sessions (id, project, cwd, started_at, ended_at, message_count)
        VALUES (?, ?, ?, ?, NULL, 0)
        ON CONFLICT(id) DO UPDATE SET
            project = excluded.project,
            cwd = excluded.cwd,
            started_at = excluded.started_at
        """,
        (session_id, project, cwd, started_at or first_message_ts),
    )
    conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    written = _insert_messages(conn, rows)
    _sync_session_stats(conn, session_id)
    _upsert_session_file(
        conn,
        path,
        session_id,
        offset,
        int(stat.st_mtime * 1000),
        head_hash,
        indexed_at,
    )
    return written, True


def _index_file_incremental(
    conn: sqlite3.Connection,
    path: Path,
    session_id: str,
    offset: int,
    head_hash: str,
) -> int:
    rows = []
    new_offset = offset
    for entry, cursor in _iter_json_lines(path, offset):
        new_offset = cursor
        if entry is None:
            continue
        row = _message_row(entry, session_id, path)
        if row is not None:
            rows.append(row)
    written = _insert_messages(conn, rows)
    stat = path.stat()
    _sync_session_stats(conn, session_id)
    _upsert_session_file(
        conn,
        path,
        session_id,
        new_offset,
        int(stat.st_mtime * 1000),
        head_hash,
        _now_iso(),
    )
    return written


def _parse_projection(raw: str) -> dict:
    try:
        value = json.loads(raw)
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def discover_session_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    found = []
    for path in root.rglob("*.jsonl"):
        if "subagent-artifacts" in path.parts:
            continue
        found.append(path)
    return sorted(found)


def scan_sessions(
    session_file: str | None = None,
    db_path: Path | None = None,
    sessions_dir_path: Path | None = None,
) -> dict:
    """Incrementally index new/changed Pi transcripts into sessions.db.

    Args:
        session_file: if given, only consider this transcript path (fast path
            used by extension lifecycle hooks); otherwise walk all transcripts.
    """
    with SCAN_LOCK:
        root = Path(sessions_dir_path) if sessions_dir_path else sessions_dir()
        db_file = Path(db_path) if db_path else sessions_db_path()
        if session_file is not None:
            candidates = [Path(session_file)]
        else:
            candidates = discover_session_files(root)

        stats = {
            "files_scanned": 0,
            "files_indexed": 0,
            "files_updated": 0,
            "files_skipped": 0,
            "files_removed": 0,
            "messages_added": 0,
        }
        conn = _connect(db_file)
        try:
            with conn:
                existing = {
                    row[0]: {
                        "session_id": row[1],
                        "size": int(row[2]),
                        "mtime_ms": int(row[3]),
                        "projection": _parse_projection(row[4] or ""),
                    }
                    for row in conn.execute(
                        "SELECT path, session_id, size, mtime_ms, projection FROM session_files"
                    )
                }
                session_ids = {row[0] for row in conn.execute("SELECT id FROM sessions")}
                for path in candidates:
                    stats["files_scanned"] += 1
                    try:
                        stat = path.stat()
                    except OSError:
                        continue
                    head_hash, header = _read_head(path)
                    if header is None:
                        continue
                    row = existing.get(str(path))
                    if row is not None:
                        projection = row["projection"]
                        if (
                            projection.get("v") == PROJECTION_V
                            and stat.st_size == row["size"]
                            and int(stat.st_mtime * 1000) == row["mtime_ms"]
                        ):
                            stats["files_skipped"] += 1
                            continue
                        offset = projection.get("offset")
                        if (
                            projection.get("v") == PROJECTION_V
                            and isinstance(offset, int)
                            and 0 <= offset <= stat.st_size
                            and projection.get("head") == head_hash
                            and row["session_id"] in session_ids
                        ):
                            written = _index_file_incremental(
                                conn, path, row["session_id"], offset, head_hash
                            )
                            stats["files_updated"] += 1
                            stats["messages_added"] += written
                            continue
                    new_session_id = str(header.get("id") or _fallback_session_id(path))
                    if row is not None and row["session_id"] != new_session_id:
                        old_session_id = row["session_id"]
                        conn.execute("DELETE FROM messages WHERE session_id = ?", (old_session_id,))
                        conn.execute("DELETE FROM sessions WHERE id = ?", (old_session_id,))
                        session_ids.discard(old_session_id)
                    written, indexed = _index_file_full(conn, path)
                    if indexed:
                        stats["files_indexed"] += 1
                        stats["messages_added"] += written
                        session_ids.add(new_session_id)

                if session_file is None:
                    current_paths = {str(path) for path in candidates}
                    for stale_path, row in existing.items():
                        if stale_path in current_paths:
                            continue
                        session_id = row["session_id"]
                        still_owned = conn.execute(
                            "SELECT 1 FROM session_files WHERE session_id = ? AND path <> ? LIMIT 1",
                            (session_id, stale_path),
                        ).fetchone()
                        if not still_owned:
                            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
                        conn.execute("DELETE FROM session_files WHERE path = ?", (stale_path,))
                        stats["files_removed"] += 1
            stats["sessions_total"] = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            stats["messages_total"] = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            return stats
        finally:
            conn.close()


def reindex_all(
    db_path: Path | None = None,
    sessions_dir_path: Path | None = None,
) -> dict:
    """Drop the transcript mirror and rebuild it from every transcript on disk."""
    with SCAN_LOCK:
        root = Path(sessions_dir_path) if sessions_dir_path else sessions_dir()
        db_file = Path(db_path) if db_path else sessions_db_path()
        conn = _connect(db_file)
        try:
            with conn:
                conn.execute("DELETE FROM messages")
                conn.execute("DELETE FROM session_files")
                conn.execute("DELETE FROM sessions")
            stats = scan_sessions(db_path=db_file, sessions_dir_path=root)
            return stats
        finally:
            conn.close()
