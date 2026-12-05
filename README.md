# Drone Acoustic Detector — Android dual-AI source update

Native Android application source based on the recovered desktop Python project.

## Included now
- Kotlin + Jetpack Compose interface.
- Android `AudioRecord` microphone capture at 16 kHz, mono, PCM16.
- 100 ms capture frames, live RMS / peak / dBFS, 1024-point FFT spectrum and strongest-bin Hz.
- Two-second evidence WAV save, playback, share/export and human `drone` / `not_drone` feedback.
- **AI 1 primary + AI 2 second-opinion integration code** using ONNX Runtime Android.
- Android implementation of the desktop Librosa 64-band mel preprocessing.
- Two original PyTorch checkpoints in `model_conversion/checkpoints/` and a Windows-friendly ONNX export/validation script.
- The UI displays the two AI results separately and flags disagreements. AI scores are not presented as calibrated probabilities.

AI 3 remains reserved, matching the original desktop program.

## Important: one-time model export before building the app

The `.pt` files are the originals and must be kept. Android loads ONNX copies, so run the included exporter once:

```powershell
python -m pip install onnx onnxruntime
python model_conversion\export_models.py
```

Run those commands from this project root, using the Python environment that can load the provided checkpoints. The script writes:

- `app/src/main/assets/audio_model.onnx`
- `app/src/main/assets/audio_model_copy.onnx`
- `app/src/main/assets/model_labels.json`

It also checks both ONNX exports against PyTorch on a deterministic input. Full instructions are in [README_MODEL_SETUP.md](README_MODEL_SETUP.md).

## Open in Android Studio

1. Open this folder (the one containing `settings.gradle.kts`) in Android Studio.
2. Let Gradle sync and download dependencies.
3. Connect the Samsung phone with Developer options and USB debugging enabled.
4. Accept the debugging prompt and press Run.
5. Grant microphone permission. The app starts classifying after its first complete two-second audio window; later windows are evaluated every 0.5 seconds when the inference worker is free.

A Gradle wrapper is not bundled. Android Studio can import the Gradle project using its configured Gradle installation. The ONNX Runtime Android dependency is already declared in `app/build.gradle.kts`.

## Current boundaries / validation

- Capture stops when the Activity leaves the foreground. A foreground microphone service for background monitoring is still a separate stage.
- The ONNX export must be run on the user's Windows machine; ONNX packages were unavailable in the preparation environment.
- The Kotlin mel preprocessor was compiled independently and compared against Librosa 0.11.0 on a two-second test tone (maximum absolute feature difference about `4.8e-7`).
- The Python checkpoint loader was tested against both supplied checkpoints, and both load strictly into the original `SmallAudioCNN` with seven outputs.
- A complete Android Gradle build, actual ONNX inference on Android, and Samsung microphone test have not yet been run. Do not treat model output as validated detection accuracy until comparison on representative WAV files is completed.

The original desktop source is preserved in `original_desktop/`.

## Automatic drone-event alerts and recordings (new)
- The live detector raises a one-time on-screen flash and configurable vibration when the `drone` class crosses the found threshold.
- A separate lost threshold plus a configurable confirmation delay avoids immediately ending an event when scores briefly dip. The default lost delay is 5 seconds.
- Every detected event is automatically saved as WAV, including configurable pre-roll and post-roll audio (defaults: 2 seconds before and 2 seconds after the event closes).
- The recordings view lists saved events, plays them, and displays the strongest FFT frequency measured at detection time.
- Playing an event pauses live search. Returning from the recordings view resumes search only if it had been running before playback and the auto-resume setting is enabled.
- Settings are persisted locally and include found/lost thresholds, lost delay, pre/post-roll, found/lost vibration, found flash, and playback auto-resume.

The displayed Hz value is the strongest FFT bin at the moment the event was first detected; it is not a calibrated drone rotor frequency measurement. Model scores are still softmax scores, not calibrated probabilities. Test threshold settings against representative recordings before relying on alerts.
