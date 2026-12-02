from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections import defaultdict
from pathlib import Path

from config import RAW
from tag_manager import get_affiliation, _normalise_path

AUDIO_EXT = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
INDEX_DB = RAW.parent / "dataset_index.sqlite3"
_SCHEMA_LOCK = threading.Lock()


def parse_filename_tag(filename: str, max_words: int = 2, remove_numbers: bool = True) -> str:
    """Create a short tag from a filename."""
    max_words = max(1, min(4, int(max_words)))
    stem = Path(str(filename)).stem
    stem = re.sub(r"[_\-.]+", " ", stem)
    tokens = re.findall(r"[A-Za-z0-9]+", stem.lower())
    cleaned = []
    for token in tokens:
        if remove_numbers and token.isdigit():
            continue
        if remove_numbers and re.fullmatch(r"\d+[A-Za-z]?", token) and token[:-1].isdigit():
            continue
        cleaned.append(token)
        if len(cleaned) >= max_words:
            break
    return " ".join(cleaned).strip()


def _read_meta(path: Path) -> dict:
    meta_path = path.with_suffix(".json")
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _safe_db():
    INDEX_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(INDEX_DB), timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    with _SCHEMA_LOCK:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS recordings (
                path TEXT PRIMARY KEY,
                tag_path TEXT NOT NULL,
                affiliation TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                bulk_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                original_name TEXT NOT NULL,
                meta_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_recordings_tag ON recordings(tag_path);
            CREATE INDEX IF NOT EXISTS idx_recordings_batch ON recordings(batch_id);
            CREATE TABLE IF NOT EXISTS state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
    return con


def dataset_index_ready() -> bool:
    if not INDEX_DB.exists():
        return False
    try:
        con = _safe_db()
        row = con.execute("SELECT value FROM state WHERE key='ready'").fetchone()
        con.close()
        return bool(row and row[0] == "1")
    except Exception:
        return False


def rebuild_dataset_index() -> int:
    """Build the persistent SQLite index once. Safe to run in a worker thread."""
    con = _safe_db()
    con.execute("DELETE FROM recordings")
    con.execute("DELETE FROM state")
    con.commit()

    rows = []
    if RAW.exists():
        for path in RAW.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in AUDIO_EXT:
                continue
            meta = _read_meta(path)
            tag_path = str(meta.get("tag_path") or meta.get("final_label") or path.parent.name).strip()
            affiliation = str(meta.get("affiliation") or get_affiliation(tag_path) or "unspecified")
            batch_id = str(meta.get("import_batch_id") or "").strip()
            if not batch_id:
                batch_id = f"legacy::{_normalise_path(tag_path) or path.parent.name}"
            created = str(meta.get("created_at") or "")
            original_name = str(meta.get("original_name") or path.name)
            bulk_name = str(meta.get("bulk_name") or "")
            rows.append((str(path.resolve()), tag_path, affiliation, batch_id, bulk_name, created, original_name, json.dumps(meta, ensure_ascii=False)))
            if len(rows) >= 1000:
                con.executemany(
                    "INSERT OR REPLACE INTO recordings(path,tag_path,affiliation,batch_id,bulk_name,created_at,original_name,meta_json) VALUES (?,?,?,?,?,?,?,?)",
                    rows,
                )
                rows.clear()
                con.commit()
    if rows:
        con.executemany(
            "INSERT OR REPLACE INTO recordings(path,tag_path,affiliation,batch_id,bulk_name,created_at,original_name,meta_json) VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )
    con.execute("INSERT OR REPLACE INTO state(key,value) VALUES('ready','1')")
    con.commit()
    count = con.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]
    con.close()
    return int(count)


def ensure_dataset_index() -> int:
    if dataset_index_ready():
        con = _safe_db()
        count = int(con.execute("SELECT COUNT(*) FROM recordings").fetchone()[0])
        con.close()
        return count
    return rebuild_dataset_index()


def _row_to_record(row) -> dict:
    path = Path(row[0])
    try:
        meta = json.loads(row[7]) if row[7] else {}
    except Exception:
        meta = {}
    return {
        "path": path,
        "meta": meta,
        "tag_path": row[1],
        "affiliation": row[2],
        "batch_id": row[3],
        "bulk_name": row[4],
        "created_at": row[5],
        "original_name": row[6],
    }


def list_dataset_groups(tag_filter: str | None = None) -> list[dict]:
    ensure_dataset_index()
    tag_filter = (tag_filter or "").strip(" /")
    con = _safe_db()
    params = []
    where = ""
    if tag_filter:
        where = " WHERE tag_path = ? OR tag_path LIKE ?"
        params = [tag_filter, tag_filter + "/%"]
    rows = con.execute(
        f"""
        SELECT batch_id, COUNT(*), MIN(created_at),
               GROUP_CONCAT(DISTINCT tag_path),
               GROUP_CONCAT(DISTINCT affiliation),
               MAX(bulk_name)
        FROM recordings{where}
        GROUP BY batch_id
        ORDER BY MIN(created_at), MAX(bulk_name)
        """,
        params,
    ).fetchall()
    con.close()

    out = []
    for batch_id, count, created, tags_text, aff_text, bulk_name in rows:
        tags = sorted([x for x in (tags_text or "").split(",") if x])
        affiliations = sorted([x for x in (aff_text or "").split(",") if x])
        legacy = str(batch_id).startswith("legacy::")
        name = (
            "Existing dataset — " + (tags[0] if tags else "unclassified")
            if legacy
            else (str(bulk_name or batch_id))
        )
        out.append({
            "batch_id": batch_id,
            "name": name,
            "count": int(count),
            "tags": tags,
            "affiliations": affiliations,
            "created_at": created or "",
            "legacy": legacy,
            "items": [],
        })
    return out


def list_group_recordings(batch_id: str, tag_filter: str | None = None) -> list[dict]:
    ensure_dataset_index()
    tag_filter = (tag_filter or "").strip(" /")
    con = _safe_db()
    if tag_filter:
        rows = con.execute(
            "SELECT path,tag_path,affiliation,batch_id,bulk_name,created_at,original_name,meta_json FROM recordings WHERE batch_id=? AND (tag_path=? OR tag_path LIKE ?) ORDER BY path COLLATE NOCASE",
            (batch_id, tag_filter, tag_filter + "/%"),
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT path,tag_path,affiliation,batch_id,bulk_name,created_at,original_name,meta_json FROM recordings WHERE batch_id=? ORDER BY path COLLATE NOCASE",
            (batch_id,),
        ).fetchall()
    con.close()
    return [_row_to_record(row) for row in rows]


def list_dataset_recordings(tag_filter: str | None = None) -> list[dict]:
    """Return finalized recordings quickly from the persistent index."""
    ensure_dataset_index()
    tag_filter = (tag_filter or "").strip(" /")
    con = _safe_db()
    if tag_filter:
        rows = con.execute(
            "SELECT path,tag_path,affiliation,batch_id,bulk_name,created_at,original_name,meta_json FROM recordings WHERE tag_path=? OR tag_path LIKE ? ORDER BY path COLLATE NOCASE",
            (tag_filter, tag_filter + "/%"),
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT path,tag_path,affiliation,batch_id,bulk_name,created_at,original_name,meta_json FROM recordings ORDER BY path COLLATE NOCASE"
        ).fetchall()
    con.close()
    return [_row_to_record(row) for row in rows]


def list_dataset_recordings_matching_mapping(mapping: dict[str, str]) -> list[dict]:
    """Find recordings whose current tag is one of the mapping paths or a descendant."""
    ensure_dataset_index()
    keys = [str(k).strip(" /") for k in mapping or {} if str(k).strip(" /")]
    if not keys:
        return []
    clauses = []
    params = []
    for key in keys:
        clauses.append("(tag_path=? OR tag_path LIKE ?)")
        params.extend([key, key + "/%"])
    con = _safe_db()
    rows = con.execute(
        "SELECT path,tag_path,affiliation,batch_id,bulk_name,created_at,original_name,meta_json FROM recordings WHERE " + " OR ".join(clauses),
        params,
    ).fetchall()
    con.close()
    return [_row_to_record(row) for row in rows]


def upsert_dataset_index_entry(path: Path, meta: dict | None = None) -> None:
    path = Path(path)
    if not path.exists() or path.suffix.lower() not in AUDIO_EXT:
        return
    meta = meta if isinstance(meta, dict) else _read_meta(path)
    tag_path = str(meta.get("tag_path") or meta.get("final_label") or path.parent.name).strip()
    affiliation = str(meta.get("affiliation") or get_affiliation(tag_path) or "unspecified")
    batch_id = str(meta.get("import_batch_id") or "").strip()
    if not batch_id:
        batch_id = f"legacy::{_normalise_path(tag_path) or path.parent.name}"
    con = _safe_db()
    con.execute(
        "INSERT OR REPLACE INTO recordings(path,tag_path,affiliation,batch_id,bulk_name,created_at,original_name,meta_json) VALUES (?,?,?,?,?,?,?,?)",
        (
            str(path.resolve()), tag_path, affiliation, batch_id,
            str(meta.get("bulk_name") or ""), str(meta.get("created_at") or ""),
            str(meta.get("original_name") or path.name), json.dumps(meta, ensure_ascii=False),
        ),
    )
    con.execute("INSERT OR REPLACE INTO state(key,value) VALUES('ready','1')")
    con.commit()
    con.close()


def delete_dataset_index_entry(path: Path) -> None:
    path = Path(path)
    if not INDEX_DB.exists():
        return
    con = _safe_db()
    con.execute("DELETE FROM recordings WHERE path=?", (str(path.resolve()),))
    con.commit()
    con.close()


def update_dataset_index_path(old_path: Path, new_path: Path, meta: dict | None = None) -> None:
    con = _safe_db()
    con.execute("DELETE FROM recordings WHERE path=?", (str(Path(old_path).resolve()),))
    con.commit()
    con.close()
    upsert_dataset_index_entry(Path(new_path), meta=meta)


def group_dataset_recordings(records: list[dict] | None = None, *, tag_filter: str | None = None) -> list[dict]:
    if records is None:
        return list_dataset_groups(tag_filter)
    groups = defaultdict(list)
    for item in records:
        groups[item["batch_id"]].append(item)

    out = []
    for batch_id, items in groups.items():
        tags = sorted({x["tag_path"] for x in items if x.get("tag_path")})
        affiliations = sorted({x["affiliation"] for x in items if x.get("affiliation")})
        created_values = [x["created_at"] for x in items if x.get("created_at")]
        created = min(created_values) if created_values else ""
        legacy = str(batch_id).startswith("legacy::")
        name = "Existing dataset — " + (tags[0] if tags else "unclassified") if legacy else (str(items[0].get("bulk_name") or batch_id))
        out.append({
            "batch_id": batch_id,
            "name": name,
            "count": len(items),
            "tags": tags,
            "affiliations": affiliations,
            "created_at": created,
            "legacy": legacy,
            "items": items,
        })
    out.sort(key=lambda g: (g["legacy"], g["created_at"], g["name"]), reverse=False)
    return out
