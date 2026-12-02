from pathlib import Path

SAMPLE_RATE = 16000
CHANNELS = 1
WINDOW_SECONDS = 2.0
HOP_SECONDS = 0.5
RECORD_SECONDS = 5.0

# Detection/save threshold. Change this in the UI.
DEFAULT_THRESHOLD = 0.80
ALERT_COOLDOWN_SECONDS = 4.0
AUTO_COLLECTION_COOLDOWN_SECONDS = 4.0

ROOT = Path(__file__).resolve().parent
RECORDINGS = ROOT / "recordings"
DATA = ROOT / "data"
RAW = DATA / "raw"
LABELED = DATA / "labeled"
PENDING = DATA / "For human confirm"
TEST = DATA / "test"
MODEL_PATH = ROOT / "models" / "audio_model.pt"
FEEDBACK_CSV = ROOT / "feedback.csv"

DEFAULT_CATEGORIES = [
    "drone", "helicopter", "aircraft", "airplane_propeller", "jet",
    "car", "motorcycle", "truck_bus", "train", "human", "animal",
    "machinery", "nature", "other",
]

def get_categories():
    """Return built-in categories, tag-registry paths, and existing raw folders."""
    categories = list(DEFAULT_CATEGORIES)
    try:
        from tag_manager import get_tag_paths
        categories.extend(x for x in get_tag_paths() if x not in categories)
    except Exception:
        pass
    if RAW.exists():
        try:
            from tag_manager import get_tag_paths, _clean_part
            safe_tag_folders = {
                _clean_part(path.replace("/", "_"))
                for path in get_tag_paths()
            }
        except Exception:
            safe_tag_folders = set()
        for folder in RAW.iterdir():
            if (folder.is_dir() and folder.name not in categories
                    and folder.name not in safe_tag_folders
                    and not folder.name.startswith(".")):
                categories.append(folder.name)
    return categories

CATEGORIES = get_categories()
