"""Export both recovered PyTorch CNN checkpoints to Android ONNX assets.

Run from the Android project root:
    python model_conversion/export_models.py

Required packages (install in the same Python environment that can load the .pt files):
    pip install onnx onnxruntime

PyTorch is also required. The checkpoints are never modified.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "model_conversion" / "checkpoints"
ASSETS = ROOT / "app" / "src" / "main" / "assets"


class SmallAudioCNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


def load_checkpoint(path: Path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # compatibility with older PyTorch
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model" not in checkpoint or "categories" not in checkpoint:
        raise RuntimeError(f"{path.name}: expected checkpoint keys 'model' and 'categories'")
    categories = [str(x) for x in checkpoint["categories"]]
    model = SmallAudioCNN(len(categories))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model, categories


def export_one(checkpoint_name: str, output_name: str):
    checkpoint_path = CHECKPOINTS / checkpoint_name
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    model, categories = load_checkpoint(checkpoint_path)
    output_path = ASSETS / output_name
    # The production input is exactly 2 seconds at 16 kHz. With centered
    # n_fft=1024 and hop=256, librosa produces 126 frames.
    dummy = torch.zeros((1, 1, 64, 126), dtype=torch.float32)
    kwargs = dict(
        input_names=["mel"], output_names=["logits"],
        opset_version=17, do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, dummy, str(output_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(output_path), **kwargs)
    print(f"Exported {checkpoint_name} -> {output_path.relative_to(ROOT)}")
    print("Labels (checkpoint order):", categories)
    return categories, model, output_path


def main():
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(
            "Missing ONNX export/validation packages. Run:\n"
            "  python -m pip install onnx onnxruntime\n"
            "Then run this script again."
        ) from exc

    ASSETS.mkdir(parents=True, exist_ok=True)
    primary_labels, primary_model, primary_path = export_one(
        "audio_model.pt", "audio_model.onnx"
    )
    secondary_labels, secondary_model, secondary_path = export_one(
        "audio_model - Copy.pt", "audio_model_copy.onnx"
    )

    # Verify exported logits against PyTorch on a deterministic input.
    rng = np.random.default_rng(20261202)
    test_input = rng.normal(0.0, 0.5, size=(1, 1, 64, 126)).astype(np.float32)
    for model, path in ((primary_model, primary_path), (secondary_model, secondary_path)):
        onnx.checker.check_model(onnx.load(str(path)))
        with torch.no_grad():
            expected = model(torch.from_numpy(test_input)).cpu().numpy()
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        actual = session.run(["logits"], {"mel": test_input})[0]
        max_error = float(np.max(np.abs(expected - actual)))
        print(f"Parity check {path.name}: max absolute logit error = {max_error:.8g}")
        if not np.allclose(expected, actual, rtol=1e-4, atol=1e-5):
            raise RuntimeError(f"ONNX parity check failed for {path.name}")

    labels = {"ai1": primary_labels, "ai2": secondary_labels}
    labels_path = ASSETS / "model_labels.json"
    labels_path.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"Wrote {labels_path.relative_to(ROOT)}")
    print("Both ONNX models passed the PyTorch-vs-ONNX output check.")
    print("The .pt checkpoints remain unchanged in model_conversion/checkpoints.")


if __name__ == "__main__":
    main()
