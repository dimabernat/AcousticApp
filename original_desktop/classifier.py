import numpy as np
import librosa
import torch
import torch.nn as nn
from config import MODEL_PATH, SAMPLE_RATE, get_categories

class SmallAudioCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))

class Classifier:
    def __init__(self):
        self.model = None
        self.ready = False
        self.categories = get_categories()
        if MODEL_PATH.exists():
            try:
                checkpoint = torch.load(MODEL_PATH, map_location="cpu")
                self.categories = checkpoint.get("categories", self.categories)
                self.model = SmallAudioCNN(len(self.categories))
                self.model.load_state_dict(checkpoint["model"])
                self.model.eval()
                self.ready = True
            except Exception as e:
                print(f"Could not load model: {e}")
                self.model = None
                self.ready = False

    def features(self, audio):
        mel = librosa.feature.melspectrogram(
            y=audio, sr=SAMPLE_RATE, n_fft=1024, hop_length=256,
            n_mels=64, fmin=20, fmax=SAMPLE_RATE // 2
        )
        x = librosa.power_to_db(mel, ref=np.max)
        x = (x - x.mean()) / (x.std() + 1e-6)
        return torch.tensor(x, dtype=torch.float32)[None, None, :, :]

    def predict_candidates(self, audio, top_k=5):
        """Return the best model candidates for human review."""
        if not self.ready:
            rms = float(np.sqrt(np.mean(audio**2) + 1e-12))
            return [
                {"label": "other", "confidence": 0.01}
            ], {"status": "NO_TRAINED_MODEL", "rms": rms, "probabilities": []}

        with torch.no_grad():
            logits = self.model(self.features(audio))
            probs = torch.softmax(logits, dim=1)[0]

        k = min(top_k, len(self.categories))
        values, indices = torch.topk(probs, k=k)
        candidates = [
            {"label": self.categories[int(idx)], "confidence": float(value)}
            for value, idx in zip(values, indices)
        ]
        return candidates, {
            "status": "OK",
            "probabilities": probs.tolist(),
        }

    def predict(self, audio):
        candidates, meta = self.predict_candidates(audio, top_k=1)
        best = candidates[0]
        return best["label"], best["confidence"], meta
