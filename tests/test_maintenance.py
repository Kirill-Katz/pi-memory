"""Tests for the memory maintenance sweep (flags, TTL, duplicates, conflicts)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import maintenance  # noqa: E402


def _fake_embed(text: str, *, prefix: str = "passage") -> list[float]:
    vec = np.zeros(384, dtype=np.float32)
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        vec[int.from_bytes(digest[:4], "big") % 384] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-9:
        vec[0] = 1.0
        norm = 1.0
    return (vec / norm).tolist()


def _load_engine(tmp_path: Path, name: str = "engine_under_test"):
    os.environ["MEMORY_DB_PATH"] = str(tmp_path / "memory.db")
    os.environ["PI_MEMORY_DIR"] = str(tmp_path)
    os.environ["MEMORY_SYNONYMS"] = "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    spec = importlib.util.spec_from_file_location(name, ENGINE_DIR / "memory_engine.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._embed = _fake_embed
    mod._ensure_embedder = lambda: None
    mod._count_tokens = lambda text: len(text.split())
    mod._count_tokenizer_ = lambda: None
    mod._init_db()
    return mod


class MaintenanceUnitTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="pi-maint-test-")
        self.tmp = Path(self._tmp.name)
        self.mod = _load_engine(self.tmp)
        self.db_path = self.tmp / "memory.db"
        self.now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    def tearDown(self):
        self._tmp.cleanup()

    def store(self, content: str, tags: str, created_at: str) -> int:
        result = self.mod.memory_store(content, tags=tags, source="test", created_at=created_at)
        self.assertIn("id", result)
        return result["id"]

    def run_maint(self) -> dict:
        return maintenance.run_maintenance(db_path=self.db_path, now=self.now)

    def flags_for(self, note_id: int) -> list[tuple[str, int | None, str]]:
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT kind, peer_note_id, detail FROM memory_flags WHERE note_id = ? ORDER BY kind, peer_note_id",
                (note_id,),
            ).fetchall()
        finally:
            conn.close()
        return rows

    def note(self, note_id: int) -> dict:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        finally:
            conn.close()
        return dict(row)

    def test_schema_migration_adds_status_columns_and_backfills_verified_at(self):
        # Old-style DB: notes table without the maintenance columns/tables.
        old_db = self.tmp / "old.db"
        conn = sqlite3.connect(old_db)
        conn.executescript(
            """
            CREATE TABLE notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                key TEXT NOT NULL DEFAULT ''
            );
            INSERT INTO notes (content, tags, source, created_at, key)
            VALUES ('legacy note', 'target:memory', 'import', '2026-01-01T00:00:00Z', 'legacy note');
            """
        )
        conn.commit()
        conn.close()
        conn = sqlite3.connect(old_db)
        maintenance.ensure_schema(conn)
        conn.commit()
        columns = {row[1] for row in conn.execute("PRAGMA table_info(notes)")}
        self.assertTrue({"status", "last_verified_at", "duplicate_of", "conflict_with"} <= columns)
        row = conn.execute(
            "SELECT status, last_verified_at, conflict_with FROM notes"
        ).fetchone()
        self.assertEqual(row, ("active", "2026-01-01T00:00:00Z", "[]"))
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertIn("memory_flags", tables)
        self.assertIn("memory_maintenance_runs", tables)
        conn.close()

    def test_duplicates_near_duplicates_conflicts_and_supersession(self):
        recent = "2026-05-31T00:00:00Z"
        older = "2026-05-20T00:00:00Z"
        base = "always use pnpm to install dependencies in this project workspace repo"
        dup_a = self.store(base, "target:memory,project:demo", recent)
        dup_b = self.store(base, "target:memory,project:demo", "2026-05-30T00:00:00Z")

        conflict_old = self.store(
            "always use pnpm to install dependencies in this project workspace repo daily",
            "target:memory,project:demo",
            older,
        )
        conflict_new = self.store(
            "never use pnpm to install dependencies in this project workspace repo daily",
            "target:memory,project:demo",
            recent,
        )
        value_a = self.store(
            "configure the local development server port 3000 for the project",
            "target:memory,project:demo",
            recent,
        )
        value_b = self.store(
            "configure the local development server port 8080 for the project",
            "target:memory,project:demo",
            recent,
        )
        clean = self.store(
            "prefers concise status updates in chat responses",
            "target:user",
            recent,
        )

        stats = self.run_maint()
        self.assertEqual(stats["notes_scanned"], 7)
        self.assertGreaterEqual(stats["flags_by_kind"].get("duplicate", 0), 2)

        # Exact duplicates are marked both ways with duplicate_of set.
        self.assertIn("duplicate", [kind for kind, _, _ in self.flags_for(dup_a)])
        self.assertIn("duplicate", [kind for kind, _, _ in self.flags_for(dup_b)])
        self.assertEqual(self.note(dup_a)["duplicate_of"], dup_b)
        self.assertEqual(self.note(dup_b)["duplicate_of"], dup_a)
        self.assertEqual(self.note(dup_a)["status"], "flagged")

        # Polarity contradiction between old/new similar notes + supersession
        # of the older note.
        old_flags = self.flags_for(conflict_old)
        new_flags = self.flags_for(conflict_new)
        self.assertTrue(any(kind == "contradiction" and peer == conflict_new for kind, peer, _ in old_flags))
        self.assertTrue(any(kind == "contradiction" and peer == conflict_old for kind, peer, _ in new_flags))
        self.assertTrue(any(kind == "superseded" and peer == conflict_new for kind, peer, _ in old_flags))
        old_detail = [detail for kind, _, detail in old_flags if kind == "contradiction"][0]
        self.assertIn("negation", old_detail)

        # Differing literal values (port numbers) are marked as contradictions.
        value_flags = self.flags_for(value_a)
        self.assertIn("contradiction", [kind for kind, _, _ in value_flags])
        detail = [d for k, _, d in value_flags if k == "contradiction"][0]
        self.assertIn("differing values", detail)
        self.assertIn("3000", detail)
        self.assertIn("8080", detail)

        # Clean unrelated note has no flags and stays active.
        self.assertEqual(self.flags_for(clean), [])
        self.assertEqual(self.note(clean)["status"], "active")
        self.assertEqual(self.note(clean)["conflict_with"], "[]")

    def test_ttl_staleness_by_target(self):
        now = self.now
        project_old = (now - timedelta(days=40)).strftime("%Y-%m-%dT%H:%M:%SZ")
        user_old = (now - timedelta(days=40)).strftime("%Y-%m-%dT%H:%M:%SZ")
        memory_old = (now - timedelta(days=100)).strftime("%Y-%m-%dT%H:%M:%SZ")

        project_note = self.store("project status older than ttl", "target:project", project_old)
        user_note = self.store("user preference older than 40 days", "target:user", user_old)
        memory_note = self.store("memory note older than memory ttl", "target:memory", memory_old)

        stats = self.run_maint()
        self.assertEqual(stats["stale_notes"], 2)
        self.assertTrue(any(k == "stale" for k, _, _ in self.flags_for(project_note)))
        self.assertFalse(any(k == "stale" for k, _, _ in self.flags_for(user_note)))
        self.assertTrue(any(k == "stale" for k, _, _ in self.flags_for(memory_note)))
        detail = [d for k, _, d in self.flags_for(project_note) if k == "stale"][0]
        self.assertIn("target:project", detail)
        self.assertIn("30d TTL", detail)

    def test_ttl_env_override(self):
        old = (self.now - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        note_id = self.store("project note ten days old", "target:project", old)
        previous = os.environ.get("PI_MEMORY_TTL_DAYS")
        os.environ["PI_MEMORY_TTL_DAYS"] = "project=5"
        try:
            stats = self.run_maint()
        finally:
            if previous is None:
                os.environ.pop("PI_MEMORY_TTL_DAYS", None)
            else:
                os.environ["PI_MEMORY_TTL_DAYS"] = previous
        self.assertEqual(stats["stale_notes"], 1)
        self.assertTrue(any(k == "stale" for k, _, _ in self.flags_for(note_id)))

    def test_missing_path_validator(self):
        recent = "2026-05-31T00:00:00Z"
        missing = "/Users/chirilcat/definitely-not-a-real-path-xyz/filename.txt"
        bad = self.store(
            f"artifacts live at {missing} and are cleaned up",
            "target:memory",
            recent,
        )
        good = self.store(
            "home directory is ~/ and exists on this machine",
            "target:memory",
            recent,
        )
        stats = self.run_maint()
        self.assertEqual(stats["missing_path_notes"], 1)
        bad_flags = self.flags_for(bad)
        self.assertTrue(any(k == "missing_path" and missing in d for k, _, d in bad_flags))
        self.assertFalse(any(k == "missing_path" for k, _, _ in self.flags_for(good)))

    def test_update_clears_flags_and_refreshes_verified_at(self):
        recent = "2026-05-31T00:00:00Z"
        content = "always use pnpm to install dependencies in this project workspace repo"
        first = self.store(content, "target:memory", recent)
        second = self.store(content, "target:memory", recent)
        self.run_maint()
        self.assertEqual(self.note(first)["status"], "flagged")
        self.assertTrue(self.flags_for(first))

        updated = self.mod.memory_update(first, content="completely unique replacement note about apples")
        self.assertIsNotNone(updated)
        self.assertEqual(updated["status"], "active")
        fresh = self.note(first)
        self.assertEqual(fresh["status"], "active")
        self.assertIsNone(fresh["duplicate_of"])
        self.assertEqual(fresh["conflict_with"], "[]")
        self.assertEqual(self.flags_for(first), [])
        # last_verified_at is now (not the old created_at).
        self.assertNotEqual(fresh["last_verified_at"], recent)
        # Second note still has its old duplicate flag until the next sweep.
        self.assertEqual(self.note(second)["status"], "flagged")
        self.run_maint()
        self.assertEqual(self.note(second)["status"], "active")

    def test_repeated_runs_are_idempotent_and_status_exposes_counts(self):
        recent = "2026-05-31T00:00:00Z"
        content = "always use pnpm to install dependencies in this project workspace repo"
        self.store(content, "target:memory", recent)
        self.store(content, "target:memory", recent)
        stats_first = self.run_maint()
        flags_first = self.flags_for(1)
        stats_second = self.run_maint()
        flags_second = self.flags_for(1)
        self.assertEqual(flags_first, flags_second)
        self.assertEqual(stats_first["flags_by_kind"], stats_second["flags_by_kind"])
        self.assertEqual(self.flags_for(1), flags_first)

        runs = sqlite3.connect(self.db_path).execute(
            "SELECT COUNT(*) FROM memory_maintenance_runs"
        ).fetchone()[0]
        self.assertEqual(runs, 2)

        status = self.mod.memory_status()
        self.assertIn("status_counts", status)
        self.assertGreaterEqual(status["flagged_notes"], 2)
        self.assertGreaterEqual(status["flags_by_kind"].get("duplicate", 0), 2)
        self.assertIsNotNone(status["last_maintenance"])
        self.assertEqual(status["last_maintenance"]["details"]["notes_scanned"], 2)

        note_get = self.mod.memory_get(1)
        self.assertEqual(note_get["status"], "flagged")
        self.assertTrue(note_get["flags"])
        self.assertIn("duplicate", {f["kind"] for f in note_get["flags"]})
        self.assertEqual(note_get["duplicate_of"], 2)


RUNNER_SOURCE = r"""
import hashlib, importlib.util, os, re, sys
import numpy as np

spec = importlib.util.spec_from_file_location("pi_memory_engine", os.environ["ENGINE_PATH"])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._ensure_embedder = lambda: None

def fake_embed(text, *, prefix="passage"):
    vec = np.zeros(384, dtype=np.float32)
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        vec[int.from_bytes(digest[:4], "big") % 384] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-9:
        vec[0] = 1.0
        norm = 1.0
    return (vec / norm).tolist()

mod._embed = fake_embed
mod._count_tokens = lambda text: len(text.split())
mod.main()
"""


class MaintenanceDaemonIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="pi-maint-daemon-test-")
        self.tmp = Path(self._tmp.name)
        self.memory_dir = self.tmp / "memory"
        self.memory_dir.mkdir()
        self.memory_db = self.memory_dir / "memory.db"
        self.socket_path = self.tmp / "engine.sock"
        self.runner = self.tmp / "runner.py"
        self.runner.write_text(RUNNER_SOURCE)
        self.sessions_dir = self.tmp / "sessions"
        self.sessions_dir.mkdir()
        self.env = os.environ.copy()
        self.env.update(
            {
                "ENGINE_PATH": str(ENGINE_DIR / "memory_engine.py"),
                "PI_MEMORY_DIR": str(self.memory_dir),
                "MEMORY_DB_PATH": str(self.memory_db),
                "PI_MEMORY_SOCKET": str(self.socket_path),
                "PI_MEMORY_SESSIONS_DIR": str(self.sessions_dir),
                "PI_MEMORY_SESSIONS_DB": str(self.memory_dir / "sessions.db"),
                "PI_MEMORY_SESSION_SCAN_MS": "60000",
                "PI_MEMORY_MAINTENANCE_INTERVAL_MS": "150",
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

    def send(self, requests: list[dict]) -> list[dict]:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(15)
        sock.connect(str(self.socket_path))
        try:
            reader = sock.makefile("rb")
            out = []
            for request in requests:
                sock.sendall((json.dumps(request) + "\n").encode())
                out.append(json.loads(reader.readline()))
            return out
        finally:
            sock.close()

    def test_background_job_marks_notes_and_run_maintenance_op(self):
        self.proc = subprocess.Popen(
            [sys.executable, str(self.runner), "--daemon"],
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 15
        while time.time() < deadline and not self.socket_path.exists():
            if self.proc.poll() is not None:
                self.fail(f"daemon exited {self.proc.returncode}")
            time.sleep(0.02)
        self.assertTrue(self.socket_path.exists())

        content = "always use pnpm to install dependencies in this project workspace repo"
        responses = self.send(
            [
                {"id": 1, "op": "store", "content": content, "tags": "target:memory", "created_at": "2026-05-31T00:00:00Z"},
                {"id": 2, "op": "store", "content": content, "tags": "target:memory", "created_at": "2026-05-31T00:00:00Z"},
            ]
        )
        self.assertEqual([r["id"] for r in responses], [1, 2])

        # The background maintenance thread runs every 150ms and flags them.
        deadline = time.time() + 10
        flagged = 0
        while time.time() < deadline:
            conn = sqlite3.connect(self.memory_db, timeout=1)
            try:
                flagged = conn.execute(
                    "SELECT COUNT(*) FROM notes WHERE status = 'flagged'"
                ).fetchone()[0]
            except sqlite3.Error:
                flagged = 0
            finally:
                conn.close()
            if flagged >= 2:
                break
            time.sleep(0.05)
        self.assertGreaterEqual(flagged, 2)

        responses = self.send([{"id": 3, "op": "run_maintenance"}])
        result = responses[0]["result"]
        self.assertEqual(result["notes_scanned"], 2)
        self.assertGreaterEqual(result["flags_by_kind"].get("duplicate", 0), 2)

        status = self.send([{"id": 4, "op": "status"}])[0]["result"]
        self.assertIn("flagged_notes", status)
        self.assertGreaterEqual(status["flagged_notes"], 2)
        self.assertIn("duplicate", status["flags_by_kind"])
        self.assertIsNotNone(status["last_maintenance"])


if __name__ == "__main__":
    unittest.main()
