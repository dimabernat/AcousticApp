import csv
from datetime import datetime
from pathlib import Path
from config import FEEDBACK_CSV

FIELDS = ["timestamp", "clip", "predicted", "confidence", "human_label", "notes"]

def save_feedback(clip, predicted, confidence, human_label, notes=""):
    exists = FEEDBACK_CSV.exists()
    with FEEDBACK_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "clip": str(clip),
            "predicted": predicted,
            "confidence": confidence,
            "human_label": human_label,
            "notes": notes,
        })
