"""Tests for the shared memory-engine daemon (engine/memory_engine.py --daemon).

The daemon serves the same JSON-lines protocol as the legacy ``--worker``
mode over a Unix domain socket. These tests drive both transports through the
real engine module with a deterministic stub embedder (so no model files are
needed) and assert that the responses are byte-for-byte equivalent, plus the
daemon's socket lifecycle (0600 permissions, singleton, stale socket, cleanup)
and concurrency/multiplexing behaviour.

Run with the engine venv python, e.g.:
    ~/.pi/agent/memory/venv/bin/python -m unittest discover -s tests -p "test_shared_daemon.py"
"""

from __future__ import annotations

import json
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = REPO_ROOT / "engine" / "memory_engine.py"

# Test runner: loads the real engine module, replaces only the embedding
# model + tokenizer helpers with deterministic stubs, then calls main().
# Everything else (dispatch, SQLite schema, FTS, vector tables, protocol
# framing, daemon/worker loops) is the production code under test.
RUNNER_SOURCE = r'''
import hashlib
import importlib.util
import math
import os
import sys

spec = importlib.util.spec_from_file_location("pi_memory_engine", os.environ["ENGINE_PATH"])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def fake_embed(text, *, prefix="passage"):
    digest = hashlib.sha256(f"{prefix}:{text}".encode("utf-8")).digest()
    base = [b / 255.0 - 0.5 for b in digest]
    vec = [base[i % len(base)] for i in range(384)]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]

mod._embed = fake_embed
mod._ensure_embedder = lambda: None
mod._count_tokens = lambda text: len(text.split())

mod.main()
'''


def _bash_requests():
    """A deterministic sequence exercising every op in the protocol."""
    return [
        {"id": 1, "op": "status"},
        {
            "id": 2,
            "op": "store",
            "content": "alpha memory\nsecond line",
            "tags": "target:memory,category:note",
            "source": "unit",
            "created_at": "2026-01-02T03:04:05Z",
        },
        {
            "id": 3,
            "op": "store",
            "content": "beta shared daemon note",
            "tags": "target:project,project:demo",
            "source": "unit",
            "created_at": "2026-01-02T03:04:06Z",
        },
        {
            "id": 4,
            "op": "store",
            "content": "gamma unrelated note",
            "tags": "target:user",
            "source": "unit",
            "created_at": "2026-01-02T03:04:07Z",
        },
        {"id": 5, "op": "get", "note_id": 1},
        {
            "id": 6,
            "op": "update",
            "note_id": 2,
            "content": "beta updated shared daemon note",
            "tags": "target:project,project:demo,important",
        },
        {"id": 7, "op": "recent", "limit": 2},
        {"id": 8, "op": "find", "text": "alpha", "limit": 5},
        {"id": 9, "op": "find_exact", "content": "gamma unrelated note"},
        {"id": 10, "op": "search", "query": "beta shared daemon", "k": 5},
        {"id": 11, "op": "search", "query": "alpha memory", "k": 3, "target": "memory"},
        {"id": 12, "op": "search", "query": "beta daemon", "k": 5, "target": "project"},
        {"id": 13, "op": "delete", "note_id": 3},
        {"id": 14, "op": "get", "note_id": 3},
        {"id": 15, "op": "delete", "note_id": 3},
        {"id": 16, "op": "status"},
    ]


class SharedDaemonTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="pi-memory-daemon-test-")
        self.tmp = Path(self._tmp.name)
        self.runner = self.tmp / "runner.py"
        self.runner.write_text(RUNNER_SOURCE)
        self._procs: list[subprocess.Popen] = []

    def tearDown(self):
        for proc in self._procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        self._tmp.cleanup()

    def _env(self, db_name: str, socket_name: str = "engine.sock") -> dict[str, str]:
        env = os.environ.copy()
        env["ENGINE_PATH"] = str(ENGINE_PATH)
        env["PI_MEMORY_DIR"] = str(self.tmp)
        env["MEMORY_DB_PATH"] = str(self.tmp / db_name)
        env["PI_MEMORY_SOCKET"] = str(self.tmp / socket_name)
        env["PI_MEMORY_SESSIONS_DIR"] = str(self.tmp / "sessions")
        env["PI_MEMORY_SESSION_SCAN_MS"] = "60000"
        env["PI_MEMORY_MAINTENANCE_INTERVAL_MS"] = "60000"
        env["MEMORY_SYNONYMS"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    @staticmethod
    def _payload(requests: list) -> str:
        lines = []
        for request in requests:
            lines.append(request if isinstance(request, str) else json.dumps(request))
        return "".join(line + "\n" for line in lines)

    def run_worker(self, env: dict[str, str], requests: list) -> list[dict]:
        completed = subprocess.run(
            [sys.executable, str(self.runner), "--worker"],
            input=self._payload(requests),
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]

    def start_daemon(self, env: dict[str, str]) -> subprocess.Popen:
        socket_path = Path(env["PI_MEMORY_SOCKET"])
        proc = subprocess.Popen(
            [sys.executable, str(self.runner), "--daemon"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._procs.append(proc)
        deadline = time.time() + 15
        while time.time() < deadline:
            if proc.poll() is not None:
                self.fail(f"daemon exited early with code {proc.returncode}")
            if socket_path.exists():
                probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                probe.settimeout(0.2)
                try:
                    probe.connect(str(socket_path))
                    probe.close()
                    return proc
                except OSError:
                    probe.close()
            time.sleep(0.02)
        self.fail(f"daemon socket {socket_path} did not become ready")

    @staticmethod
    def daemon_requests(socket_path: Path, requests: list) -> list[dict]:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(30)
        sock.connect(str(socket_path))
        try:
            reader = sock.makefile("rb")
            responses = []
            for request in requests:
                line = request if isinstance(request, str) else json.dumps(request)
                sock.sendall((line + "\n").encode("utf-8"))
                raw = reader.readline()
                if not raw:
                    raise AssertionError("daemon closed connection without response")
                responses.append(json.loads(raw))
            return responses
        finally:
            sock.close()


class WorkerAndDaemonParityTests(SharedDaemonTestBase):
    def test_worker_protocol_baseline(self):
        env = self._env("worker.db")
        responses = self.run_worker(env, _bash_requests())
        self.assertEqual([r["id"] for r in responses], list(range(1, 17)))
        self.assertFalse(any("error" in r for r in responses))

        status = responses[0]["result"]
        self.assertEqual(status["total_notes"], 0)
        self.assertEqual(status["db_path"], env["MEMORY_DB_PATH"])

        stored = responses[1]["result"]
        self.assertEqual(stored["id"], 1)
        self.assertEqual(stored["created_at"], "2026-01-02T03:04:05Z")
        self.assertEqual(stored["content"], "alpha memory\nsecond line")

        self.assertEqual(responses[4]["result"]["id"], 1)
        updated = responses[5]["result"]
        self.assertEqual(updated["content"], "beta updated shared daemon note")
        self.assertEqual(updated["tags"], "target:project,project:demo,important")
        self.assertEqual([n["id"] for n in responses[6]["result"]], [3, 2])
        self.assertEqual(responses[7]["result"][0]["id"], 1)
        self.assertEqual(responses[8]["result"]["id"], 3)
        search = responses[9]["result"]
        self.assertTrue(search)
        self.assertIn(2, [n["id"] for n in search])
        self.assertTrue(responses[12]["result"])
        self.assertIsNone(responses[13]["result"])
        self.assertFalse(responses[14]["result"])
        self.assertEqual(responses[15]["result"]["total_notes"], 2)

    def test_daemon_responses_match_worker_responses_exactly(self):
        worker_env = self._env("worker.db")
        worker_responses = self.run_worker(worker_env, _bash_requests())

        daemon_env = self._env("daemon.db")
        self.start_daemon(daemon_env)
        daemon_responses = self.daemon_requests(Path(daemon_env["PI_MEMORY_SOCKET"]), _bash_requests())

        # db_path and wall-clock verification timestamps legitimately differ
        # between the two isolated runs; normalize them before comparing.
        def scrub(value):
            if isinstance(value, dict):
                result = {}
                for key, item in value.items():
                    if key == "last_verified_at" and item:
                        result[key] = "<TS>"
                    elif key == "last_maintenance":
                        # The daemon runs a maintenance sweep on startup; the
                        # legacy worker mode does not. Not part of protocol parity.
                        result[key] = "<MAINT>"
                    else:
                        result[key] = scrub(item)
                return result
            if isinstance(value, list):
                return [scrub(item) for item in value]
            return value

        def normalize(responses, db_path):
            text = json.dumps(responses).replace(db_path, "<DB>")
            return scrub(json.loads(text))

        self.assertEqual(
            normalize(daemon_responses, daemon_env["MEMORY_DB_PATH"]),
            normalize(worker_responses, worker_env["MEMORY_DB_PATH"]),
        )

    def test_errors_and_malformed_requests_match_worker(self):
        cases = [
            {"id": 1, "op": "does_not_exist"},
            {"id": 2, "op": "store"},
            {"id": 3, "op": "get", "note_id": "not-an-int"},
            "not valid json",
            {"id": 4, "op": "search", "query": "x", "k": 1},
        ]

        worker_env = self._env("worker.db")
        worker_responses = self.run_worker(worker_env, cases)

        daemon_env = self._env("daemon.db")
        self.start_daemon(daemon_env)
        daemon_responses = self.daemon_requests(Path(daemon_env["PI_MEMORY_SOCKET"]), cases)

        # The malformed JSON line has id=None in both transports; the error
        # text includes the parser message, which must match too.
        self.assertEqual(len(worker_responses), len(cases))
        self.assertEqual(len(daemon_responses), len(cases))
        for worker_response, daemon_response in zip(worker_responses, daemon_responses):
            self.assertEqual(daemon_response, worker_response)

        self.assertEqual(worker_responses[0]["id"], 1)
        self.assertIn("error", worker_responses[0])
        self.assertIsNone(worker_responses[3]["id"])
        self.assertIn("bad request", worker_responses[3]["error"])


class DaemonTransportTests(SharedDaemonTestBase):
    def test_socket_permissions_framing_and_concurrency(self):
        env = self._env("daemon.db")
        self.start_daemon(env)
        socket_path = Path(env["PI_MEMORY_SOCKET"])

        mode = stat.S_IMODE(socket_path.stat().st_mode)
        self.assertEqual(mode, 0o600)

        # Split one JSON request across multiple writes and batch several
        # requests into one write; responses must stay request-ordered.
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(10)
        sock.connect(str(socket_path))
        reader = sock.makefile("rb")
        first = json.dumps({"id": 1, "op": "store", "content": "framed note", "tags": "", "source": ""})
        for index in range(0, len(first), 7):
            sock.sendall(first[index : index + 7].encode("utf-8"))
            time.sleep(0.01)
        sock.sendall(b"\n")
        batch = (
            json.dumps({"id": 2, "op": "get", "note_id": 1})
            + "\n"
            + json.dumps({"id": 3, "op": "status"})
            + "\n"
        )
        sock.sendall(batch.encode("utf-8"))
        responses = [json.loads(reader.readline()) for _ in range(3)]
        sock.close()
        self.assertEqual([r["id"] for r in responses], [1, 2, 3])
        self.assertEqual(responses[1]["result"]["content"], "framed note")
        self.assertEqual(responses[2]["result"]["total_notes"], 1)

        # Concurrent clients: each connection gets its own responses matching
        # its own request ids, with no cross-talk.
        def client(index: int) -> list[dict]:
            requests = []
            for n in range(3):
                requests.append(
                    {
                        "id": index * 10 + n,
                        "op": "store",
                        "content": f"note {index}-{n}",
                        "tags": "",
                        "source": "",
                        "created_at": f"2026-01-0{index + 1}T00:00:0{n}Z",
                    }
                )
            return self.daemon_requests(socket_path, requests)

        import threading

        results: dict[int, list[dict]] = {}

        def run_client(index: int) -> None:
            results[index] = client(index)

        threads = [threading.Thread(target=run_client, args=(index,)) for index in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for index in range(4):
            responses = results[index]
            self.assertEqual([r["id"] for r in responses], [index * 10, index * 10 + 1, index * 10 + 2])
            for n, response in enumerate(responses):
                self.assertEqual(response["result"]["content"], f"note {index}-{n}")

    def test_singleton_stale_socket_and_sigterm_cleanup(self):
        env = self._env("daemon.db")
        socket_path = Path(env["PI_MEMORY_SOCKET"])
        first = self.start_daemon(env)

        # Second daemon on the same socket must exit cleanly without
        # touching the running one.
        second = subprocess.run(
            [sys.executable, str(self.runner), "--daemon"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIsNone(first.poll())
        status = self.daemon_requests(socket_path, [{"id": 1, "op": "status"}])
        self.assertEqual(status[0]["result"]["total_notes"], 0)

        # SIGTERM exits cleanly and removes the socket file.
        first.send_signal(signal.SIGTERM)
        first.wait(timeout=10)
        self.assertEqual(first.returncode, 0)
        self.assertFalse(socket_path.exists())

        # A stale path (regular file or dead socket) is replaced by a fresh
        # daemon that still serves requests.
        socket_path.write_text("stale")
        restarted = self.start_daemon(env)
        status = self.daemon_requests(socket_path, [{"id": 1, "op": "status"}])
        self.assertEqual(status[0]["result"]["total_notes"], 0)
        restarted.send_signal(signal.SIGTERM)
        restarted.wait(timeout=10)
        self.assertFalse(socket_path.exists())

    def test_worker_mode_usage_and_clean_eof(self):
        usage_runner = self.tmp / "usage_runner.py"
        usage_runner.write_text(
            RUNNER_SOURCE.replace("mod.main()", "sys.argv = [sys.argv[0]]\nmod.main()")
        )
        completed = subprocess.run(
            [sys.executable, str(usage_runner)],
            capture_output=True,
            text=True,
            env=self._env("usage.db"),
            timeout=15,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--worker | --daemon", completed.stderr)

        # Worker with empty stdin exits cleanly (no daemon socket involved).
        env = self._env("worker.db")
        empty = subprocess.run(
            [sys.executable, str(self.runner), "--worker"],
            input="",
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
        )
        self.assertEqual(empty.returncode, 0, empty.stderr)
        self.assertEqual(empty.stdout, "")
        self.assertFalse(Path(env["PI_MEMORY_SOCKET"]).exists())


class RealEngineDaemonIntegrationTests(SharedDaemonTestBase):
    """End-to-end test with the real engine (ONNX model + tokenizer).

    Skipped automatically when the embedding model is not installed locally.
    """

    @staticmethod
    def _model_dir() -> Path | None:
        candidate = Path(
            os.environ.get(
                "MEMORY_TEST_MODEL_DIR",
                str(Path.home() / ".pi" / "agent" / "memory" / "models" / "multilingual-e5-small"),
            )
        )
        if (candidate / "model_quantized.onnx").exists() and (candidate / "tokenizer.json").exists():
            return candidate
        return None

    def test_real_daemon_store_search_and_cleanup(self):
        model_dir = self._model_dir()
        if model_dir is None:
            self.skipTest("real embedding model not installed")
        try:
            import onnxruntime  # noqa: F401
            import sqlite_vec  # noqa: F401
            import tokenizers  # noqa: F401
        except Exception as exc:  # pragma: no cover - environment dependent
            self.skipTest(f"engine dependencies unavailable: {exc}")

        socket_path = self.tmp / "real-engine.sock"
        env = self._env("real.db", socket_name=socket_path.name)
        env["MEMORY_MODEL_DIR"] = str(model_dir)
        proc = subprocess.Popen(
            [sys.executable, str(ENGINE_PATH), "--daemon"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._procs.append(proc)
        deadline = time.time() + 20
        while time.time() < deadline:
            if proc.poll() is not None:
                self.fail(f"real daemon exited early with code {proc.returncode}")
            if socket_path.exists():
                break
            time.sleep(0.05)
        else:
            self.fail("real daemon socket did not appear")
        self.assertEqual(stat.S_IMODE(socket_path.stat().st_mode), 0o600)

        try:
            responses = self.daemon_requests(
                socket_path,
                [
                    {"id": 1, "op": "status"},
                    {
                        "id": 2,
                        "op": "store",
                        "content": "real daemon integration test note about apples",
                        "tags": "target:memory",
                        "source": "test",
                        "created_at": "2026-01-02T03:04:05Z",
                    },
                    {"id": 3, "op": "search", "query": "fruit apples", "k": 3},
                ],
            )
            self.assertEqual(responses[0]["result"]["total_notes"], 0)
            self.assertEqual(responses[1]["result"]["id"], 1)
            self.assertEqual(responses[2]["result"][0]["id"], 1)
        finally:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=15)
        self.assertFalse(socket_path.exists())


if __name__ == "__main__":
    unittest.main()
