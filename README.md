# pi-memory

Persistent memory **Pi extension** for the [pi coding agent](https://pi.dev), built on a local
hybrid SQLite + vector memory engine. Forked from
[Michael-Logies/semantic-memory-mcp](https://github.com/Michael-Logies/semantic-memory-mcp) (MIT).

The Python engine is unchanged from the upstream design (SQLite + FTS5 + sqlite-vec + local
`multilingual-e5-small` ONNX embeddings + Reciprocal Rank Fusion), but instead of running as an MCP
server it serves JSON-lines requests over stdin/stdout to the TypeScript Pi extension.

## What it gives you

- **Native Pi tools mirroring the upstream engine API**: `memory_search`, `memory_store`,
  `memory_get`, `memory_update`, `memory_delete`, `memory_recent`, `memory_status`, plus
  `skill_manage` and `session_search`.
- **Memory policy injected automatically** (`before_agent_start`) with search-first rules, tags,
  and no arbitrary character limits, consolidation sweeps, warnings, or recovery backups.
- Targets: `user`, `memory` (global), `project` (current repo), `failure` (categorized lessons:
  `failure`, `correction`, `insight`, `preference`, `convention`, `tool-quirk`).
- Skills live in Pi's native skills directories (`~/.pi/agent/skills`, `<repo>/.agents/skills`).
- `session_search` queries the existing session index (`sessions.db`).

## Layout

```
engine/memory_engine.py       # SQLite + embeddings + hybrid search + JSON-lines worker/daemon
engine/requirements.txt       # onnxruntime, sqlite-vec, tokenizers, numpy, huggingface_hub
src/index.ts                  # Pi extension (tools, policy)
src/engine-client.ts          # Unix-socket client with daemon auto-start/reconnect
scripts/setup-engine.sh       # creates ~/.pi/agent/memory/venv and downloads the 113 MB model
scripts/import_hermes.py      # one-off migration from pi-hermes-memory files
synonyms.json                 # query-expansion synonyms (copied to ~/.pi/agent/memory/)
MEMORY_KNOWLEDGE.md           # upstream operating rules and research notes (CC0)
```

## Install

```bash
git clone git@github.com:Kirill-Katz/pi-memory.git
cd pi-memory
./scripts/setup-engine.sh
pi install git:github.com/Kirill-Katz/pi-memory
```

Runtime data lives in `~/.pi/agent/memory/`:
`memory.db`, `models/multilingual-e5-small/`, `venv/`, `synonyms.json`, `sessions.db`,
`engine.sock`, `engine-daemon.log`.

Environment overrides: `PI_MEMORY_DIR`, `MEMORY_DB_PATH`, `PI_MEMORY_PYTHON`,
`PI_MEMORY_SOCKET`, `PI_MEMORY_SESSIONS_DB`.

## Shared daemon

All Pi sessions share one memory engine process: the first `memory_*` tool call starts
`engine/memory_engine.py --daemon` detached and binds a `0600` Unix socket at
`~/.pi/agent/memory/engine.sock`. Clients reconnect automatically if the daemon restarts;
`session_shutdown` only closes the client socket. The protocol is the same JSON-lines
format as the legacy `--worker` mode (which is still supported).

## Migrating from pi-hermes-memory

```bash
~/.pi/agent/memory/venv/bin/python scripts/import_hermes.py
```

Parses `§`-delimited entries (with `created=`, `project64=` metadata) from `USER.md`,
`MEMORY.md`, and `failures.md` into tagged notes with original dates, copies global skills to
`~/.pi/agent/skills`, and copies `sessions.db` to `~/.pi/agent/memory/sessions.db`. Idempotent.

## Tools

| Tool | Purpose |
|---|---|
| `memory_search(query, k?, budget_tokens?, target?, project?, category?)` | Hybrid keyword + semantic search; token-budgeted snippets with note ids |
| `memory_get(note_id)` | Full note content |
| `memory_store(content, tags?, source?)` | Store a note (first line is the key line/search anchor) |
| `memory_update(note_id, content?, tags?, source?)` | Update a note in place (re-embeds) |
| `memory_delete(note_id)` | Delete a note |
| `memory_recent(limit?)` | Recent notes (session-end backfill) |
| `memory_status()` | Store statistics |
| `skill_manage(action, ...)` | create / view / patch / update / edit / delete skills |
| `session_search(query, project?, role?, limit?, snippetChars?)` | Search past session messages |

Commands: `/memory-status`.

## Development

```bash
engine/memory_engine.py --worker        # JSON-lines worker (legacy per-session mode)
engine/memory_engine.py --daemon        # shared daemon on ~/.pi/agent/memory/engine.sock
~/.pi/agent/memory/venv/bin/python -m unittest discover -s tests -p "test_shared_daemon.py"
node --test tests/engine-client.test.mjs
python3 -m pytest tests                 # note length guard tests (requires pytest)
```

## License

MIT — original engine © Michael Logies (`semantic-memory-mcp`); Pi extension and fork changes
© Kirill Katz.
