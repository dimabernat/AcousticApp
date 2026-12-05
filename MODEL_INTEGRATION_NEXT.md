# Dual model integration status

## Original desktop arrangement
The desktop UI defines AI 1 as the primary detector, AI 2 as a second-opinion detector, and AI 3 as a reserved future drone-type classifier. This Android update preserves those slots; AI 3 is not enabled.

## Supplied checkpoint metadata
- `audio_model.pt`: `drone`, `human`, `nature`, `naute`, `not_drone`, `other`, `song`
- `audio_model - Copy.pt`: `drone`, `drone_human`, `nature`, `naute`, `not_drone`, `other`, `song`

The original category strings and order are preserved. Do not merge `human` and `drone_human` or silently correct `naute`.

## Android integration added
- `DualAudioClassifier.kt`: loads `audio_model.onnx` and `audio_model_copy.onnx`, executes both on the same feature tensor and retains per-model top candidates.
- `LibrosaMelPreprocessor.kt`: ports the desktop preprocessing parameters and tensor layout.
- `MainActivity.kt`: builds 2-second PCM windows from the microphone stream and schedules a new classification every 0.5 seconds; UI shows both outputs and disagreements.
- `model_conversion/export_models.py`: exports both `.pt` checkpoints and writes the exact labels to `app/src/main/assets/model_labels.json`; it validates PyTorch-vs-ONNX logits.

## One-time user action still required
Run from the Android project root on Windows, in the Python environment that can load the checkpoints:

```powershell
python -m pip install onnx onnxruntime
python model_conversion\export_models.py
```

This creates the two ONNX assets and the labels JSON. Do not delete the original `.pt` files.

## Validation still outstanding
The Kotlin feature extractor was compiled and compared to Librosa 0.11.0 on a two-second 440 Hz test tone; maximum absolute difference was about `4.8e-7`. The checkpoints load strictly in the recovered desktop CNN class. The ONNX exporter has not been executed in this preparation environment because `onnx` and `onnxruntime` could not be installed here. Android Gradle compilation, on-device ONNX execution and parity against real WAV files remain to be tested.
