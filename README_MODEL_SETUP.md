# Connect the two desktop CNN models to Android

This project preserves the original desktop app's two model slots:

- AI 1 (primary): `audio_model.pt` → `audio_model.onnx`
- AI 2 (second opinion): `audio_model - Copy.pt` → `audio_model_copy.onnx`
- AI 3 remains reserved, as in the desktop application.

## 1. Keep the original `.pt` checkpoints

The two original files are preserved in `model_conversion/checkpoints/`. Do not rename, overwrite, or delete them. Android does not load `.pt` files directly; it loads the ONNX exports.

## 2. Export the two ONNX assets (one-time step)

Open a terminal in the Android project root (the folder containing `settings.gradle.kts`). Use the same Python installation that can load your original `.pt` files. Install the export/validation packages:

```powershell
python -m pip install onnx onnxruntime
```

Then run:

```powershell
python model_conversion\export_models.py
```

The script reads the two `.pt` checkpoints, exports both ONNX models into `app/src/main/assets/`, writes `model_labels.json` using the exact category order saved inside each checkpoint, and checks that ONNX logits match PyTorch logits on a deterministic test input. It does not modify the original `.pt` files.

After a successful run, these three files should exist:

```text
app/src/main/assets/audio_model.onnx
app/src/main/assets/audio_model_copy.onnx
app/src/main/assets/model_labels.json
```

## 3. Open and run in Android Studio

Open the project root in Android Studio and let Gradle sync. Build and install on the Samsung phone. The app loads both models from its assets, then begins classification after it has collected the first complete two-second microphone window. It evaluates a new window every 0.5 seconds when the inference worker is free.

## Model input parity

The Android preprocessing port follows `original_desktop/classifier.py`:

- 16 kHz mono float PCM
- 2.0-second window (32,000 samples)
- `n_fft=1024`, `hop_length=256`, `n_mels=64`, `fmin=20`, `fmax=8000`
- centered periodic Hann STFT, Slaney mel scale and area normalization
- power mel → dB relative to max, `top_db=80`
- per-window standardization `(x - mean) / (std + 1e-6)`

The resulting tensor shape is `[1, 1, 64, 126]`. Category names and order are read from the checkpoint metadata; in particular, `human` and `drone_human` remain distinct model labels, and the desktop typo `naute` is preserved rather than silently corrected.

## Important validation note

The ONNX export script performs a PyTorch-vs-ONNX output parity check. That verifies model conversion, not Android microphone preprocessing parity or real-world detection accuracy. Before relying on detections, compare Android and Python outputs for the same WAV clips. The UI calls outputs **scores**, not calibrated probabilities.

## Checks performed while preparing this source update

- Both supplied `.pt` checkpoints load strictly into the original desktop CNN architecture (7 output classes each).
- The Kotlin mel feature implementation was compiled independently and compared against the installed Librosa 0.11.0 implementation on a two-second 440 Hz test tone; maximum absolute feature difference was approximately `4.8e-7`.
- The ONNX export itself still needs to be run in your Python environment because this build environment has no `onnx` / `onnxruntime` export packages and cannot download them. The included script performs the PyTorch-vs-ONNX check on your machine.
- A full Android Gradle build and Samsung-device test have not yet been run in this environment.
