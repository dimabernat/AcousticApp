from __future__ import annotations

import json
import re
from pathlib import Path

TAG_FILE = Path(__file__).resolve().parent / "tag_hierarchy.json"

AFFILIATIONS = [
    "unspecified",
    "enemy equipment",
    "friendly equipment",
    "both",
    "civilians",
]

DEFAULT_TAGS = {
    "military_vehicles": {
        "parent": None,
        "affiliation": "unspecified",
    },
    "military_vehicles/tank": {
        "parent": "military_vehicles",
        "affiliation": "unspecified",
    },
    "military_vehicles/tank/t55": {
        "parent": "military_vehicles/tank",
        "affiliation": "unspecified",
    },
    "military_vehicles/tank/abrams": {
        "parent": "military_vehicles/tank",
        "affiliation": "unspecified",
    },
    "guns": {
        "parent": None,
        "affiliation": "unspecified",
    },
    "noise": {
        "parent": None,
        "affiliation": "unspecified",
    },
    "drones": {
        "parent": None,
        "affiliation": "unspecified",
    },
}


def _clean_part(value: str) -> str:
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9 _+&-]+", "", value)
    value = re.sub(r"[ _+&-]+", "_", value).strip("_")
    return value


def _normalise_path(path: str) -> str:
    parts = [_clean_part(p) for p in str(path).split("/") if _clean_part(p)]
    return "/".join(parts)


def _load_raw() -> dict:
    if not TAG_FILE.exists():
        return dict(DEFAULT_TAGS)
    try:
        data = json.loads(TAG_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("tag registry must be an object")
    except Exception:
        data = {}
    merged = dict(DEFAULT_TAGS)
    for key, value in data.items():
        if not isinstance(value, dict):
            value = {}
        merged[str(key)] = {
            "parent": value.get("parent"),
            "affiliation": value.get("affiliation", "unspecified")
            if value.get("affiliation", "unspecified") in AFFILIATIONS
            else "unspecified",
        }
    return merged


def _save(data: dict) -> None:
    TAG_FILE.parent.mkdir(parents=True, exist_ok=True)
    TAG_FILE.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def ensure_defaults() -> dict:
    data = _load_raw()
    changed = False
    for path, info in DEFAULT_TAGS.items():
        if path not in data:
            data[path] = dict(info)
            changed = True

    # Make existing top-level dataset folders available in Tag Manager too.
    raw_dir = TAG_FILE.parent / "data" / "raw"
    if raw_dir.exists():
        for folder in raw_dir.iterdir():
            if folder.is_dir() and not folder.name.startswith("."):
                path = _normalise_path(folder.name)
                if path and path not in data:
                    data[path] = {"parent": None, "affiliation": "unspecified"}
                    changed = True

    if changed or not TAG_FILE.exists():
        _save(data)
    return data


def get_tag_map() -> dict:
    return ensure_defaults()


def get_tag_paths() -> list[str]:
    return sorted(get_tag_map().keys())


def get_tag_entries() -> list[tuple[str, str]]:
    """Return (canonical_path, display_path) pairs."""
    entries = []
    for path in get_tag_paths():
        display = " > ".join(part.replace("_", " ").title() for part in path.split("/"))
        entries.append((path, display))
    return entries


def get_affiliation(path: str) -> str:
    path = _normalise_path(path)
    return get_tag_map().get(path, {}).get("affiliation", "unspecified")


def save_tag_map(data: dict) -> None:
    """Persist a complete tag map atomically from the caller's staged state."""
    clean = {}
    for raw_path, raw_info in (data or {}).items():
        path = _normalise_path(raw_path)
        if not path:
            continue
        info = raw_info if isinstance(raw_info, dict) else {}
        parent = _normalise_path(info.get("parent")) if info.get("parent") else None
        affiliation = info.get("affiliation", "unspecified")
        if affiliation not in AFFILIATIONS:
            affiliation = "unspecified"
        clean[path] = {"parent": parent, "affiliation": affiliation}
    # Ensure every referenced parent exists and parent relationships are valid.
    for path, info in clean.items():
        if info["parent"] and info["parent"] not in clean:
            raise ValueError(f"Missing parent tag: {info['parent']}")
        if info["parent"] == path:
            raise ValueError(f"Tag cannot be its own parent: {path}")
    _save(clean)


def add_tag_to_map(data: dict, name: str, parent: str | None = None, affiliation: str = "unspecified") -> str:
    name = _clean_part(name)
    if not name:
        raise ValueError("Tag name is empty.")
    parent = _normalise_path(parent) if parent else None
    if parent and parent not in data:
        raise ValueError("Selected parent tag does not exist.")
    path = f"{parent}/{name}" if parent else name
    if path in data:
        raise ValueError("That tag already exists.")
    if affiliation not in AFFILIATIONS:
        affiliation = "unspecified"
    data[path] = {"parent": parent, "affiliation": affiliation}
    return path


def rename_tag_in_map(data: dict, path: str, new_name: str) -> dict[str, str]:
    path = _normalise_path(path)
    if path not in data:
        raise ValueError("Tag does not exist.")
    new_name = _clean_part(new_name)
    if not new_name:
        raise ValueError("Tag name is empty.")
    parent = data[path].get("parent")
    new_path = f"{parent}/{new_name}" if parent else new_name
    if new_path != path and new_path in data:
        raise ValueError("That tag already exists.")
    affected = {}
    for old_path in list(data):
        if old_path == path or old_path.startswith(path + "/"):
            affected[old_path] = new_path + old_path[len(path):]
    old_data = dict(data)
    for old_path in affected:
        data.pop(old_path, None)
    for old_path, replacement in sorted(affected.items(), key=lambda kv: (kv[1].count("/"), kv[1])):
        info = dict(old_data[old_path])
        old_parent = info.get("parent")
        info["parent"] = parent if old_path == path else affected.get(old_parent)
        data[replacement] = info
    return {old: new for old, new in affected.items() if old != new}


def set_tag_affiliation_in_map(data: dict, paths, affiliation: str) -> None:
    if affiliation not in AFFILIATIONS:
        raise ValueError("Invalid affiliation.")
    for raw in paths or []:
        path = _normalise_path(raw)
        if path not in data:
            raise ValueError(f"Tag does not exist: {path}")
        data[path]["affiliation"] = affiliation


def delete_tag_from_map(data: dict, path: str) -> int:
    path = _normalise_path(path)
    if not path or path not in data:
        raise ValueError("Tag does not exist.")
    keys = [k for k in list(data) if k == path or k.startswith(path + "/")]
    for key in keys:
        data.pop(key, None)
    return len(keys)


def move_tags_in_map(data: dict, paths: list[str] | tuple[str, ...], new_parent: str | None = None) -> dict[str, str]:
    selected = []
    for raw in paths or []:
        path = _normalise_path(raw)
        if path and path in data and path not in selected:
            selected.append(path)
    if not selected:
        raise ValueError("Select at least one existing tag.")
    new_parent = _normalise_path(new_parent) if new_parent else None
    if new_parent and new_parent not in data:
        raise ValueError("Target parent tag does not exist.")

    roots = []
    for path in sorted(selected, key=lambda x: (x.count("/"), x)):
        if not any(path == root or path.startswith(root + "/") for root in roots):
            roots.append(path)
    for root in roots:
        if new_parent and (new_parent == root or new_parent.startswith(root + "/")):
            raise ValueError(f"Cannot move '{root}' into itself or one of its sub-tags.")

    affected = {}
    for root in roots:
        base_name = root.split("/")[-1]
        destination = f"{new_parent}/{base_name}" if new_parent else base_name
        for old_path in list(data):
            if old_path == root or old_path.startswith(root + "/"):
                affected[old_path] = destination + old_path[len(root):]

    destinations = list(affected.values())
    if len(destinations) != len(set(destinations)):
        raise ValueError("Two moved tags would end up with the same destination path.")
    affected_old = set(affected)
    for old_path, new_path in affected.items():
        if new_path in data and new_path not in affected_old:
            raise ValueError(f"Destination already exists: '{new_path}'.")

    original = dict(data)
    for old_path in affected_old:
        data.pop(old_path, None)
    for old_path, new_path in sorted(affected.items(), key=lambda kv: (kv[1].count("/"), kv[1])):
        info = dict(original[old_path])
        old_parent = info.get("parent")
        if old_path in roots:
            info["parent"] = new_parent
        else:
            info["parent"] = affected.get(old_parent) if old_parent else None
        data[new_path] = info
    return {old: new for old, new in affected.items() if old != new}


def add_tag(name: str, parent: str | None = None, affiliation: str = "unspecified") -> str:
    data = get_tag_map()
    path = add_tag_to_map(data, name, parent, affiliation)
    _save(data)
    return path

def update_tag(path: str, new_name: str | None = None, affiliation: str | None = None) -> str:
    path = _normalise_path(path)
    data = get_tag_map()
    if path not in data:
        raise ValueError("Tag does not exist.")

    new_path = path
    if new_name is not None:
        new_name = _clean_part(new_name)
        if not new_name:
            raise ValueError("Tag name is empty.")
        parent = data[path].get("parent")
        new_path = f"{parent}/{new_name}" if parent else new_name
        if new_path != path and new_path in data:
            raise ValueError("That tag already exists.")

        descendants = {
            old: info for old, info in data.items()
            if old == path or old.startswith(path + "/")
        }
        for old in sorted(descendants, key=len):
            info = dict(data.pop(old))
            replacement = new_path + old[len(path):]
            parent_old = info.get("parent")
            if old == path:
                parent_new = data.get(replacement, {}).get("parent")
                parent_new = parent_new if parent_new is not None else parent
            else:
                parent_new = new_path + str(parent_old)[len(path):]
            info["parent"] = parent_new
            data[replacement] = info
        path = new_path

    if affiliation is not None:
        if affiliation not in AFFILIATIONS:
            raise ValueError("Invalid affiliation.")
        data[path]["affiliation"] = affiliation

    _save(data)
    return path



def move_tags(paths: list[str] | tuple[str, ...], new_parent: str | None = None) -> dict[str, str]:
    data = get_tag_map()
    mapping = move_tags_in_map(data, paths, new_parent)
    _save(data)
    return mapping

def move_tag(path: str, new_parent: str | None = None) -> str:
    """Move one tag subtree and return its new root path."""
    mapping = move_tags([path], new_parent=new_parent)
    old = _normalise_path(path)
    return mapping.get(old, old)


def delete_tag(path: str) -> int:
    data = get_tag_map()
    count = delete_tag_from_map(data, path)
    _save(data)
    return count

def ensure_tag_path(path: str, affiliation: str = "unspecified") -> str:
    """Create any missing ancestors for a canonical tag path and return it."""
    path = _normalise_path(path)
    if not path:
        raise ValueError("Tag path is empty.")
    if affiliation not in AFFILIATIONS:
        affiliation = "unspecified"
    data = get_tag_map()
    parts = path.split("/")
    parent = None
    built = []
    for part in parts:
        built.append(part)
        current = "/".join(built)
        if current not in data:
            data[current] = {"parent": parent, "affiliation": affiliation if current == path else "unspecified"}
        elif current == path and affiliation != "unspecified":
            data[current]["affiliation"] = affiliation
        parent = current
    _save(data)
    return path
