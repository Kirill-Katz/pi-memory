"""Tests for automatic Pi transcript indexing into sessions.db."""

from __future__ import annotations

import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import session_index  # noqa: E402


def _line(entry: dict) -> str:
    return json.dumps(entry, separators=(",", ":"), ensure_ascii=False) + "\n"


def _header(session_id: str, cwd: str = "/Users/me/projects/demo", timestamp: str = "2026-01-01T00:00:00.000Z") -> dict:
    return {"type": "session", "version": 3, "id": session_id, "timestamp": timestamp, "cwd": cwd}


def _message(entry_id: str, role: str, content, timestamp: str) -> dict:
    return {
        "type": "message",
        "id": entry_id,
        "parentId": None,
        "timestamp": timestamp,
        "message": {"role": role, "content": content},
    }


class SessionIndexTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="pi-session-index-test-")
        self.tmp = Path(self._tmp.name)
        self.sessions_dir = self.tmp / "sessions"
        self.db_path = self.tmp / "sessions.db"
        self.project_dir = self.sessions_dir / "--Users-me-projects-demo--"
        self.project_dir.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def write_session(self, name: str, entries: list[dict], raw_extra: str = "") -> Path:
        path = self.project_dir / name
        path.write_text("".join(_line(entry) for entry in entries) + raw_extra)
        return path

    def scan(self, **kwargs) -> dict:
        return session_index.scan_sessions(
            db_path=self.db_path, sessions_dir_path=self.sessions_dir, **kwargs
        )

    def query(self, sql: str, params=()):
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def test_full_index_extracts_messages_metadata_and_fts(self):
        path = self.write_session(
            "2026-01-01T00-00-00-000Z_s1.jsonl",
            [
                _header("s1"),
                _message("11111111", "user", "hello world", "2026-01-01T00:00:01.000Z"),
                _message(
                    "22222222",
                    "assistant",
                    [
                        {"type": "thinking", "thinking": "hidden"},
                        {"type": "text", "text": "working on it"},
                        {"type": "toolCall", "id": "call1", "name": "bash", "arguments": {}},
                        {"type": "toolCall", "id": "call2", "name": "read", "arguments": {}},
                        {"type": "text", "text": "done"},
                    ],
                    "2026-01-02T00:00:02.000Z",
                ),
                _message(
                    "33333333",
                    "assistant",
                    [{"type": "toolCall", "id": "call3", "name": "bash", "arguments": {}}],
                    "2026-01-03T00:00:03.000Z",
                ),
                {
                    "type": "message",
                    "id": "44444444",
                    "timestamp": "2026-01-04T00:00:04.000Z",
                    "message": {"role": "toolResult", "content": "ignored"},
                },
                {"type": "custom_message", "id": "55555555", "content": "ignored custom"},
                _message(
                    "66666666",
                    "user",
                    [
                        {"type": "image", "data": "x"},
                        {"type": "text", "text": "second q"},
                    ],
                    "2026-01-05T00:00:05.000Z",
                ),
            ],
            raw_extra="{malformed json}\n\n",
        )

        stats = self.scan()
        self.assertEqual(stats["files_scanned"], 1)
        self.assertEqual(stats["files_indexed"], 1)
        self.assertEqual(stats["messages_added"], 3)

        session = self.query(
            "SELECT id, project, cwd, started_at, ended_at, message_count FROM sessions"
        )
        self.assertEqual(
            session,
            [
                (
                    "s1",
                    "demo",
                    "/Users/me/projects/demo",
                    "2026-01-01T00:00:00.000Z",
                    "2026-01-05T00:00:05.000Z",
                    3,
                )
            ],
        )

        messages = self.query(
            "SELECT id, role, content, timestamp, tool_calls FROM messages ORDER BY timestamp"
        )
        self.assertEqual(
            messages,
            [
                ("s1:11111111", "user", "hello world", "2026-01-01T00:00:01.000Z", None),
                (
                    "s1:22222222",
                    "assistant",
                    "working on it\ndone",
                    "2026-01-02T00:00:02.000Z",
                    '["bash","read"]',
                ),
                ("s1:66666666", "user", "second q", "2026-01-05T00:00:05.000Z", None),
            ],
        )

        # FTS5 triggers populated message_fts (trigram tokenizer).
        hits = self.query(
            "SELECT m.id FROM message_fts f JOIN messages m ON m.rowid = f.rowid "
            "WHERE message_fts MATCH ?",
            ("working",),
        )
        self.assertEqual(hits, [("s1:22222222",)])

        file_row = self.query("SELECT path, session_id, size, projection FROM session_files")
        self.assertEqual(len(file_row), 1)
        self.assertEqual(file_row[0][0], str(path))
        self.assertEqual(file_row[0][1], "s1")
        self.assertEqual(file_row[0][2], path.stat().st_size)
        projection = json.loads(file_row[0][3])
        self.assertEqual(projection["v"], 2)
        self.assertEqual(projection["offset"], path.stat().st_size)

    def test_incremental_append_handles_partial_lines_and_skips_unchanged(self):
        path = self.write_session(
            "2026-01-01T00-00-00-000Z_s1.jsonl",
            [_header("s1"), _message("11111111", "user", "first", "2026-01-01T00:00:01.000Z")],
        )
        first = self.scan()
        self.assertEqual(first["messages_added"], 1)

        second_entry = _message("22222222", "assistant", "second", "2026-01-01T00:00:02.000Z")
        partial_entry = _message("33333333", "user", "third", "2026-01-01T00:00:03.000Z")
        partial_text = _line(partial_entry)
        with open(path, "a") as handle:
            handle.write(_line(second_entry))
            handle.write(partial_text[:25])  # writer mid-append, no newline yet

        second = self.scan()
        self.assertEqual(second["files_updated"], 1)
        self.assertEqual(second["messages_added"], 1)
        self.assertEqual(self.query("SELECT COUNT(*) FROM messages")[0][0], 2)

        with open(path, "a") as handle:
            handle.write(partial_text[25:])
        third = self.scan()
        self.assertEqual(third["files_updated"], 1)
        self.assertEqual(third["messages_added"], 1)
        self.assertEqual(self.query("SELECT COUNT(*) FROM messages")[0][0], 3)

        fourth = self.scan()
        self.assertEqual(fourth["files_skipped"], 1)
        self.assertEqual(fourth["messages_added"], 0)
        self.assertEqual(fourth["files_indexed"], 0)
        self.assertEqual(fourth["files_updated"], 0)

        rows = self.query("SELECT id, content FROM messages ORDER BY timestamp")
        self.assertEqual(
            rows,
            [
                ("s1:11111111", "first"),
                ("s1:22222222", "second"),
                ("s1:33333333", "third"),
            ],
        )

    def test_rewritten_file_with_new_header_replaces_old_session(self):
        path = self.write_session(
            "2026-01-01T00-00-00-000Z_s1.jsonl",
            [
                _header("s1"),
                _message("11111111", "user", "old one", "2026-01-01T00:00:01.000Z"),
                _message("22222222", "assistant", "old two", "2026-01-01T00:00:02.000Z"),
            ],
        )
        self.assertEqual(self.scan()["messages_added"], 2)

        # Replace the file (truncate/rewrite) with a different session header.
        path.write_text(
            _line(_header("s2"))
            + _line(_message("33333333", "user", "new content", "2026-02-01T00:00:01.000Z"))
        )
        stats = self.scan()
        self.assertEqual(stats["files_indexed"], 1)
        self.assertEqual(
            self.query("SELECT id FROM sessions"),
            [("s2",)],
        )
        self.assertEqual(
            self.query("SELECT id, content FROM messages"),
            [("s2:33333333", "new content")],
        )

    def test_rewritten_same_header_and_truncated_file_is_reparsed(self):
        path = self.write_session(
            "2026-01-01T00-00-00-000Z_s1.jsonl",
            [
                _header("s1"),
                _message("11111111", "user", "one", "2026-01-01T00:00:01.000Z"),
                _message("22222222", "assistant", "two", "2026-01-01T00:00:02.000Z"),
            ],
        )
        self.scan()
        path.write_text(
            _line(_header("s1"))
            + _line(_message("33333333", "user", "short", "2026-01-01T00:00:03.000Z"))
        )
        stats = self.scan()
        self.assertEqual(stats["files_indexed"], 1)
        self.assertEqual(
            self.query("SELECT id, content FROM messages"),
            [("s1:33333333", "short")],
        )
        self.assertEqual(self.query("SELECT message_count FROM sessions")[0][0], 1)

    def test_moved_file_reowns_session_without_duplicate(self):
        old_path = self.write_session(
            "2026-01-01T00-00-00-000Z_s1.jsonl",
            [_header("s1"), _message("11111111", "user", "hi", "2026-01-01T00:00:01.000Z")],
        )
        self.scan()
        new_path = self.project_dir / "renamed_s1.jsonl"
        old_path.rename(new_path)
        stats = self.scan()
        self.assertEqual(stats["files_removed"], 1)
        self.assertEqual(self.query("SELECT COUNT(*) FROM sessions")[0][0], 1)
        self.assertEqual(self.query("SELECT COUNT(*) FROM messages")[0][0], 1)
        self.assertEqual(
            self.query("SELECT path FROM session_files"),
            [(str(new_path),)],
        )

    def test_run0_sessions_included_and_subagent_artifacts_excluded(self):
        self.write_session(
            "2026-01-01T00-00-00-000Z_parent.jsonl",
            [_header("parent"), _message("aaaa1111", "user", "parent msg", "2026-01-01T00:00:01.000Z")],
        )
        run_dir = self.project_dir / "parent" / "abc123" / "run-0"
        run_dir.mkdir(parents=True)
        (run_dir / "session.jsonl").write_text(
            _line(_header("subrun", cwd="/Users/me/projects/demo"))
            + _line(_message("bbbb2222", "user", "subagent msg", "2026-01-01T00:00:02.000Z"))
        )
        artifacts = self.project_dir / "parent" / "subagent-artifacts"
        artifacts.mkdir(parents=True)
        (artifacts / "abc_transcript.jsonl").write_text(
            _line(_header("artifact", cwd="/Users/me/projects/demo"))
            + _line(_message("cccc3333", "user", "artifact msg", "2026-01-01T00:00:03.000Z"))
        )

        stats = self.scan()
        self.assertEqual(stats["files_indexed"], 2)
        self.assertEqual(
            self.query("SELECT id FROM sessions ORDER BY id"),
            [("parent",), ("subrun",)],
        )
        self.assertEqual(self.query("SELECT COUNT(*) FROM messages")[0][0], 2)

    def test_reindex_all_rebuilds_from_disk_and_prunes_deleted_files(self):
        first = self.write_session(
            "2026-01-01T00-00-00-000Z_s1.jsonl",
            [_header("s1"), _message("11111111", "user", "keep me", "2026-01-01T00:00:01.000Z")],
        )
        second = self.write_session(
            "2026-01-01T00-00-00-000Z_s2.jsonl",
            [_header("s2"), _message("22222222", "user", "delete me", "2026-01-01T00:00:02.000Z")],
        )
        self.scan()
        second.unlink()
        self.write_session(
            "2026-01-01T00-00-00-000Z_s3.jsonl",
            [_header("s3"), _message("33333333", "user", "new one", "2026-01-01T00:00:03.000Z")],
        )

        stats = session_index.reindex_all(
            db_path=self.db_path, sessions_dir_path=self.sessions_dir
        )
        self.assertEqual(stats["files_indexed"], 2)
        self.assertGreater(stats["messages_total"], 0)
        self.assertEqual(
            self.query("SELECT id FROM sessions ORDER BY id"),
            [("s1",), ("s3",)],
        )
        self.assertEqual(
            self.query("SELECT id FROM messages ORDER BY timestamp"),
            [("s1:11111111",), ("s3:33333333",)],
        )
        # Deleted message was removed from the FTS index by the delete trigger.
        hits = self.query(
            "SELECT rowid FROM message_fts WHERE message_fts MATCH ?", ("delete",)
        )
        self.assertEqual(hits, [])

    def test_legacy_projection_rows_are_migrated_by_full_reparse(self):
        path = self.write_session(
            "2026-01-01T00-00-00-000Z_s1.jsonl",
            [_header("s1"), _message("11111111", "user", "legacy row", "2026-01-01T00:00:01.000Z")],
        )
        self.scan()
        # Simulate an old Hermes-style row: short id, no v2 projection.
        conn = sqlite3.connect(self.db_path)
        with conn:
            conn.execute("DELETE FROM messages")
            conn.execute(
                "INSERT INTO messages (id, session_id, role, content, timestamp, custom_type, tool_calls) "
                "VALUES ('11111111', 's1', 'user', 'legacy row', '2026-01-01T00:00:01.000Z', NULL, NULL)"
            )
            conn.execute(
                "UPDATE session_files SET projection = '[]', size = 0, mtime_ms = 0"
            )
        conn.close()

        stats = self.scan()
        self.assertEqual(stats["files_indexed"], 1)
        self.assertEqual(
            self.query("SELECT id FROM messages"),
            [("s1:11111111",)],
        )
        projection = json.loads(self.query("SELECT projection FROM session_files")[0][0])
        self.assertEqual(projection["v"], 2)


RUNNER_SOURCE = r'''
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("pi_memory_engine", os.environ["ENGINE_PATH"])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._ensure_embedder = lambda: None
mod._embed = lambda text, *, prefix="passage": [0.0] * 384
mod._count_tokens = lambda text: len(text.split())
mod.main()
'''


class DaemonScannerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="pi-session-daemon-test-")
        self.tmp = Path(self._tmp.name)
        self.sessions_dir = self.tmp / "sessions"
        self.project_dir = self.sessions_dir / "--proj-demo--"
        self.project_dir.mkdir(parents=True)
        self.memory_dir = self.tmp / "memory"
        self.memory_dir.mkdir()
        self.sessions_db = self.memory_dir / "sessions.db"
        self.socket_path = self.tmp / "engine.sock"
        self.runner = self.tmp / "runner.py"
        self.runner.write_text(RUNNER_SOURCE)
        self.session_file = self.project_dir / "s_daemon.jsonl"
        self.session_file.write_text(
            _line(_header("daemon-session", cwd="/Users/me/projects/demo"))
            + _line(_message("11111111", "user", "scanner picks this up", "2026-01-01T00:00:01.000Z"))
        )
        self.env = os.environ.copy()
        self.env.update(
            {
                "ENGINE_PATH": str(ENGINE_DIR / "memory_engine.py"),
                "PI_MEMORY_DIR": str(self.memory_dir),
                "MEMORY_DB_PATH": str(self.memory_dir / "memory.db"),
                "PI_MEMORY_SOCKET": str(self.socket_path),
                "PI_MEMORY_SESSIONS_DIR": str(self.sessions_dir),
                "PI_MEMORY_SESSIONS_DB": str(self.sessions_db),
                "PI_MEMORY_SESSION_SCAN_MS": "100",
                "PI_MEMORY_MAINTENANCE_INTERVAL_MS": "60000",
                "MEMORY_SYNONYMS": "0",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        self.proc = None

    def tearDown(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self._tmp.cleanup()

    def start_daemon(self):
        self.proc = subprocess.Popen(
            [sys.executable, str(self.runner), "--daemon"],
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 15
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.fail(f"daemon exited with {self.proc.returncode}")
            if self.socket_path.exists():
                return
            time.sleep(0.02)
        self.fail("daemon socket did not appear")

    def wait_for_count(self, sql: str, expected: int, timeout: float = 10.0):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            if self.sessions_db.exists():
                try:
                    conn = sqlite3.connect(self.sessions_db, timeout=1)
                    try:
                        last = conn.execute(sql).fetchone()[0]
                    finally:
                        conn.close()
                    if last == expected:
                        return
                except sqlite3.Error:
                    pass
            time.sleep(0.05)
        self.fail(f"timed out waiting for {sql} == {expected}, last={last}")

    def send_requests(self, requests: list[dict]) -> list[dict]:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(15)
        sock.connect(str(self.socket_path))
        try:
            reader = sock.makefile("rb")
            responses = []
            for request in requests:
                sock.sendall((json.dumps(request) + "\n").encode())
                responses.append(json.loads(reader.readline()))
            return responses
        finally:
            sock.close()

    def test_background_scanner_and_index_sessions_op(self):
        self.start_daemon()
        # The daemon's background scanner picks up the fixture without any op.
        self.wait_for_count("SELECT COUNT(*) FROM messages", 1)

        # index_sessions op triggers an incremental scan immediately.
        with open(self.session_file, "a") as handle:
            handle.write(_line(_message("22222222", "assistant", "op adds this", "2026-01-01T00:00:02.000Z")))
        responses = self.send_requests([{"id": 1, "op": "index_sessions"}])
        result = responses[0]["result"]
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["messages_added"], 1)
        self.assertGreaterEqual(result["messages_total"], 2)

        # Targeted op via hooks (session_file) only scans that file.
        with open(self.session_file, "a") as handle:
            handle.write(_line(_message("33333333", "user", "hook flush", "2026-01-01T00:00:03.000Z")))
        responses = self.send_requests(
            [{"id": 2, "op": "index_sessions", "session_file": str(self.session_file)}]
        )
        result = responses[0]["result"]
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["messages_added"], 1)
        self.assertEqual(result["messages_total"], 3)


class CliFlagsTests(unittest.TestCase):
    def test_cli_index_and_reindex_flags(self):
        with tempfile.TemporaryDirectory(prefix="pi-session-cli-test-") as tmp:
            tmp_path = Path(tmp)
            sessions_dir = tmp_path / "sessions"
            project_dir = sessions_dir / "--proj-demo--"
            project_dir.mkdir(parents=True)
            (project_dir / "s_cli.jsonl").write_text(
                _line(_header("cli-session", cwd="/Users/me/projects/demo"))
                + _line(_message("11111111", "user", "cli note", "2026-01-01T00:00:01.000Z"))
            )
            env = os.environ.copy()
            env.update(
                {
                    "PI_MEMORY_DIR": str(tmp_path / "memory"),
                    "PI_MEMORY_SESSIONS_DIR": str(sessions_dir),
                    "PI_MEMORY_SESSIONS_DB": str(tmp_path / "memory" / "sessions.db"),
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
            )
            for flag in ("--index-sessions", "--reindex-sessions"):
                completed = subprocess.run(
                    [sys.executable, str(ENGINE_DIR / "memory_engine.py"), flag],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                payload = json.loads(completed.stdout.strip().splitlines()[-1])
                self.assertEqual(payload["sessions_total"], 1)
                self.assertEqual(payload["messages_total"], 1)


if __name__ == "__main__":
    unittest.main()
