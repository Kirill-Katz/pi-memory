#!/usr/bin/env python3
"""One-off importer: migrate pi-hermes-memory files into the pi-memory SQLite store."""
from __future__ import annotations

import base64
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

HERMES_DIR = Path(os.environ.get("HERMES_DIR", str(Path.home() / ".pi" / "agent" / "pi-hermes-memory")))
MEMORY_ROOT = Path(os.environ.get("PI_MEMORY_DIR", str(Path.home() / ".pi" / "agent" / "memory")))
DB_PATH = MEMORY_ROOT / "memory.db"

os.environ.setdefault("MEMORY_DB_PATH", str(DB_PATH))

import memory_engine  # noqa: E402

META_RE = re.compile(
    r"^(.*?)\s*<!--\s*created=([^,]+),\s*last=([^,>]+)(?:,\s*project64=([A-Za-z0-9_-]+))?\s*-->\s*$",
    re.S,
)
PROJECT_RE = re.compile(r"project64=([A-Za-z0-9_-]+)")
CATEGORY_RE = re.compile(r"^\[(failure|correction|insight|preference|convention|tool-quirk)\]")


def decode_project(token: str | None) -> str | None:
    if not token:
        return None
    try:
        padded = token + "=" * (-len(token) % 4)
        return base64.urlsafe_b64decode(padded).decode("utf-8").strip() or None
    except Exception:
        return None


def parse_entries(path: Path) -> list[dict]:
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8")
    chunks = re.split(r"(?m)^§\s*$", raw)
    entries = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        match = META_RE.match(chunk)
        if match:
            content = match.group(1).strip()
            created = match.group(2).strip()
            project = decode_project(match.group(4))
        else:
            project_match = PROJECT_RE.search(chunk)
            content = re.sub(r"\s*<!--.*?-->\s*$", "", chunk, flags=re.S).strip()
            created = "2026-01-01"
            project = decode_project(project_match.group(1) if project_match else None)
        if content:
            entries.append({"content": content, "created": created, "project": project})
    return entries


def created_iso(created: str) -> str:
    date = created[:10]
    if re.match(r"^\d{4}-\d{2}-\d{2}$", date):
        return f"{date}T00:00:00Z"
    return "2026-01-01T00:00:00Z"


def migrate_memories(stats: dict) -> None:
    targets = [
        ("USER.md", "user"),
        ("MEMORY.md", "memory"),
        ("failures.md", "failure"),
    ]
    for filename, target in targets:
        for entry in parse_entries(HERMES_DIR / filename):
            content = entry["content"]
            if memory_engine.memory_find_exact(content):
                stats["skipped"] += 1
                continue
            tags = [f"target:{target}"]
            if target == "failure":
                category_match = CATEGORY_RE.match(content)
                category = category_match.group(1) if category_match else "failure"
                tags.append(f"category:{category}")
                if entry["project"]:
                    tags.append(f"project:{entry['project']}")
            elif target == "memory" and entry["project"]:
                tags = ["target:project", f"project:{entry['project']}"]
            elif target == "user":
                pass
            result = memory_engine.memory_store(
                content,
                tags=",".join(tags),
                source=f"hermes-import:{filename}",
                created_at=created_iso(entry["created"]),
            )
            if isinstance(result, dict) and result.get("error"):
                stats["errors"] += 1
                print(f"ERROR {filename}: {result['error']} :: {content[:80]}")
                continue
            stats["imported"] += 1
            stats["by_file"][filename] = stats["by_file"].get(filename, 0) + 1


def migrate_skills() -> int:
    source = HERMES_DIR / "skills"
    dest = Path.home() / ".pi" / "agent" / "skills"
    count = 0
    if not source.exists():
        return 0
    dest.mkdir(parents=True, exist_ok=True)
    for skill_dir in sorted(source.iterdir()):
        if not (skill_dir / "SKILL.md").exists():
            continue
        target_dir = dest / skill_dir.name
        if target_dir.exists():
            continue
        shutil.copytree(skill_dir, target_dir)
        count += 1
    return count


def migrate_sessions_db() -> bool:
    source = HERMES_DIR / "sessions.db"
    dest = MEMORY_ROOT / "sessions.db"
    if not source.exists() or dest.exists():
        return False
    MEMORY_ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    return True


def main() -> None:
    MEMORY_ROOT.mkdir(parents=True, exist_ok=True)
    os.environ["MEMORY_DB_PATH"] = str(DB_PATH)
    memory_engine._init_db()
    memory_engine._ensure_embedder()
    stats = {"imported": 0, "skipped": 0, "errors": 0, "by_file": {}}
    migrate_memories(stats)
    skills = migrate_skills()
    sessions_db = migrate_sessions_db()
    print(f"db: {DB_PATH}")
    print(f"imported: {stats['imported']}, skipped (already present): {stats['skipped']}, errors: {stats['errors']}")
    print(f"by file: {stats['by_file']}")
    print(f"skills copied: {skills}; sessions.db copied: {sessions_db}")
    print(f"total notes now: {memory_engine.memory_status()['total_notes']}")


if __name__ == "__main__":
    main()
