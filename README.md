# pi-memory

Persistent memory **Pi extension** for the [pi coding agent](https://pi.dev), built on a local
hybrid SQLite + vector memory engine. Forked from
[Michael-Logies/semantic-memory-mcp](https://github.com/Michael-Logies/semantic-memory-mcp) (MIT).

The Python engine is unchanged from the upstream design (SQLite + FTS5 + sqlite-vec + local
`multilingual-e5-small` ONNX embeddings + Reciprocal Rank Fusion), but instead of running as an MCP
server it serves JSON-lines requests over stdin/stdout to the TypeScript Pi extension.

## What it gives you

- **Same tool surface as the old Hermes memory extension**: `memory_search`, `memory_add`,
  `memory_replace`, `memory_remove`, `skill_manage`, `session_search`.
- **Memory policy injected automatically** (`before_agent_start`) with search-first rules, tags,
  and no arbitrary character limits, consolidation sweeps, warnings, or recovery backups.
- Targets: `user`, `memory` (global), `project` (current repo), `failure` (categorized lessons:
  `failure`, `correction`, `insight`, `preference`, `convention`, `tool-quirk`).
- Skills live in Pi's native skills directories (`~/.pi/agent/skills`, `<repo>/.agents/skills`).
- `session_search` queries the existing session index (`sessions.db`).

## Layout

```
engine/memory_engine.py       # SQLite + embeddings + hybrid search + JSON-lines worker
engine/requirements.txt       # onnxruntime, sqlite-vec, tokenizers, numpy, huggingface_hub
src/index.ts                  # Pi extension (tools, policy, worker client)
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
`memory.db`, `models/multilingual-e5-small/`, `venv/`, `synonyms.json`, `sessions.db`.

Environment overrides: `PI_MEMORY_DIR`, `MEMORY_DB_PATH`, `PI_MEMORY_PYTHON`,
`PI_MEMORY_SESSIONS_DB`.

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
| `memory_search(query, project?, target?, category?, limit?)` | Hybrid keyword + semantic search |
| `memory_add(target, content, category?, failure_reason?)` | Save one durable entry |
| `memory_replace(target, old_text, content)` | Update the matching entry |
| `memory_remove(target, old_text)` | Remove the matching entry |
| `skill_manage(action, ...)` | create / view / patch / update / edit / delete skills |
| `session_search(query, project?, role?, limit?, snippetChars?)` | Search past session messages |

Commands: `/memory-status`.

## Development

```bash
engine/memory_engine.py --worker        # JSON-lines worker (run with engine venv python)
python3 -m pytest tests                 # note length guard tests
```

## License

MIT — original engine © Michael Logies (`semantic-memory-mcp`); Pi extension and fork changes
© Kirill Katz.
