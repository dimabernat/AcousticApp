from pathlib import Path
from datetime import datetime
import json
import re
import shutil
import soundfile as sf
import librosa
import numpy as np

from config import SAMPLE_RATE, RECORDINGS, RAW, PENDING


def _safe_label(label):
    label = label.strip().lower()
    label = label.replace("/", "_").replace("\\", "_")
    label = re.sub(r"[^a-z0-9 _+&-]+", "", label)
    label = re.sub(r"[ _+&-]+", "_", label).strip("_")
    return label


def _display_label(label):
    return label.strip().lower()


def save_clip(audio, category, confidence, source="mic"):
    return save_pending_clip(
        audio,
        predictions=[{"label": category, "confidence": float(confidence)}],
        source=source,
    )


def save_pending_clip(audio, predictions, source="mic", target_label=None, affiliation=None, original_name=None, import_batch_id=None, parsed_tag=None):
    """Save a detected clip plus predictions into the human-review queue."""
    PENDING.mkdir(parents=True, exist_ok=True)
    RECORDINGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    best = target_label or (predictions[0]["label"] if predictions else "unknown")
    best_safe = _safe_label(best) or "unknown"
    suffix = f"_{_safe_label(original_name)[:50]}" if original_name else ""
    path = PENDING / f"{stamp}_{source}_{best_safe}{suffix}.wav"
    sf.write(path, np.asarray(audio), SAMPLE_RATE)

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "predictions": [
            {"label": str(p["label"]), "confidence": float(p["confidence"])}
            for p in predictions
        ],
        "reviewed": False,
        "labels": [],
        "target_label": str(target_label).strip() if target_label else None,
        "tag_path": str(target_label).strip() if target_label else None,
        "affiliation": affiliation or "unspecified",
        "imported": False,
        "original_name": original_name,
        "import_batch_id": import_batch_id,
        "parsed_tag": parsed_tag or (str(target_label).strip() if target_label else None),
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def import_audio_to_pending(source_path, target_label=None, affiliation="unspecified", import_batch_id=None, parsed_tag=None, original_name=None, bulk_name=None):
    """Import one external audio file into Pending review."""
    source_path = Path(source_path)
    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(str(source_path))

    audio, rate = sf.read(str(source_path), dtype="float32", always_2d=False)
    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)

    PENDING.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tag = _safe_label(target_label or parsed_tag or "unlabeled") or "unlabeled"
    stem = _safe_label(original_name or source_path.stem)[:60] or "imported"
    dest = PENDING / f"{stamp}_import_{stem}_{tag}.wav"
    sf.write(dest, audio, SAMPLE_RATE)

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": "import",
        "predictions": [],
        "reviewed": False,
        "labels": [],
        "target_label": target_label or parsed_tag or None,
        "tag_path": target_label or parsed_tag or None,
        "parsed_tag": parsed_tag or target_label or None,
        "affiliation": affiliation if affiliation else "unspecified",
        "imported": True,
        "original_name": original_name or source_path.name,
        "original_path": str(source_path),
        "original_sample_rate": int(rate),
        "import_batch_id": import_batch_id,
        "bulk_name": bulk_name,
    }
    dest.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return dest


def save_imported_audio_direct(source_path, target_label, affiliation="unspecified", import_batch_id=None, parsed_tag=None, original_name=None, bulk_name=None):
    """Import one external audio file directly into RAW under its selected tag."""
    if not target_label:
        raise ValueError("Choose or derive a tag before saving imported audio.")
    source_path = Path(source_path)
    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(str(source_path))

    audio, rate = sf.read(str(source_path), dtype="float32", always_2d=False)
    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)

    safe_tag = _safe_label(target_label) or "unlabeled"
    folder = RAW / safe_tag
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    stem = _safe_label(original_name or source_path.stem)[:60] or "imported"
    destination = folder / f"{stamp}_import_{stem}.wav"
    if destination.exists():
        destination = folder / f"{stamp}_{stem}.wav"
    sf.write(destination, audio, SAMPLE_RATE)
    destination.with_suffix(".json").write_text(
        json.dumps({
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "source": "import",
            "tag_path": target_label,
            "affiliation": affiliation or "unspecified",
            "labels": [target_label],
            "target_label": target_label,
            "parsed_tag": parsed_tag or target_label,
            "original_name": original_name or source_path.name,
            "original_path": str(source_path),
            "original_sample_rate": int(rate),
            "import_batch_id": import_batch_id,
            "bulk_name": bulk_name,
            "imported": True,
            "reviewed": True,
        }, indent=2),
        encoding="utf-8",
    )
    return destination


def list_pending_clips():
    PENDING.mkdir(parents=True, exist_ok=True)
    return sorted(PENDING.glob("*.wav"))


def read_pending_metadata(path):
    path = Path(path)
    meta_path = path.with_suffix(".json")
    if not meta_path.exists():
        return {"predictions": [], "reviewed": False, "labels": []}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {"predictions": [], "reviewed": False, "labels": []}


def finalize_pending_clip(path, labels, affiliation=None):
    """Move a reviewed clip into data/raw/<safe-tag>/ and preserve metadata."""
    path = Path(path)
    labels = [str(x).strip() for x in labels if str(x).strip()]
    if not labels:
        raise ValueError("At least one label is required.")

    safe_labels = [_safe_label(x) for x in labels]
    safe_labels = [x for x in safe_labels if x]
    if not safe_labels:
        raise ValueError("The selected labels are invalid.")

    combined = "_".join(sorted(dict.fromkeys(safe_labels)))
    folder = RAW / combined
    folder.mkdir(parents=True, exist_ok=True)

    destination = folder / path.name
    if destination.exists():
        destination = folder / f"{path.stem}_copy{path.suffix}"
    shutil.move(str(path), str(destination))

    old_meta = path.with_suffix(".json")
    if old_meta.exists():
        meta = read_pending_metadata(path)
        meta["reviewed"] = True
        meta["labels"] = labels
        meta["final_label"] = combined
        if len(labels) == 1:
            meta["tag_path"] = labels[0]
        if affiliation:
            meta["affiliation"] = affiliation
        destination.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        old_meta.unlink(missing_ok=True)

    return destination, combined


def delete_pending_clip(path):
    path = Path(path)
    path.unlink(missing_ok=True)
    path.with_suffix(".json").unlink(missing_ok=True)


def save_labeled_recording(audio, label, affiliation=None):
    safe = _safe_label(label)
    if not safe:
        raise ValueError("Please enter a valid label.")
    folder = RAW / safe
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = folder / f"{stamp}.wav"
    sf.write(path, audio, SAMPLE_RATE)
    path.with_suffix(".json").write_text(
        json.dumps({"tag_path": label, "labels": [label], "affiliation": affiliation or "unspecified"}, indent=2),
        encoding="utf-8",
    )
    return path, safe


def read_recording_metadata(path):
    path = Path(path)
    meta_path = path.with_suffix(".json")
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def update_dataset_recording(path, tag_path=None, affiliation=None):
    """Move/update one finalized dataset recording and keep metadata synchronized."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    meta = read_recording_metadata(path)
    tag_path = str(tag_path or meta.get("tag_path") or path.parent.name).strip()
    if not tag_path:
        raise ValueError("Tag is empty.")
    safe_tag = _safe_label(tag_path)
    if not safe_tag:
        raise ValueError("Tag is invalid.")

    target_dir = RAW / safe_tag
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / path.name
    if dest.resolve() != path.resolve() and dest.exists():
        dest = target_dir / f"{path.stem}_edited{path.suffix}"
    if dest.resolve() != path.resolve():
        shutil.move(str(path), str(dest))
        old_meta = path.with_suffix(".json")
        if old_meta.exists():
            old_meta.unlink(missing_ok=True)
    meta["tag_path"] = tag_path
    meta["final_label"] = safe_tag
    meta["labels"] = [tag_path]
    if affiliation is not None:
        meta["affiliation"] = affiliation or "unspecified"
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dest


def delete_dataset_recording(path):
    path = Path(path)
    path.unlink(missing_ok=True)
    path.with_suffix(".json").unlink(missing_ok=True)
