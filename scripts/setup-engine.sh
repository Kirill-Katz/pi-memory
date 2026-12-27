#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MEM_ROOT="${PI_MEMORY_DIR:-$HOME/.pi/agent/memory}"
mkdir -p "$MEM_ROOT"
if [ ! -x "$MEM_ROOT/venv/bin/python" ]; then
  uv venv --python 3.13 "$MEM_ROOT/venv"
fi
uv pip install --python "$MEM_ROOT/venv/bin/python" -r "$ROOT/engine/requirements.txt"
cp -f "$ROOT/synonyms.json" "$MEM_ROOT/synonyms.json"
"$MEM_ROOT/venv/bin/python" -c "
import os, sys
os.environ.setdefault('MEMORY_DB_PATH', '$MEM_ROOT/memory.db')
sys.path.insert(0, '$ROOT/engine')
import memory_engine
memory_engine._init_db()
memory_engine._ensure_embedder()
print('engine ready:', memory_engine.memory_status()['total_notes'], 'notes')
"
