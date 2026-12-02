# Drone Acoustic Detector — Android foundation

This is the first native Android application foundation built from the recovered desktop project.

## Current implementation (Stage 2 foundation)
- Kotlin + Jetpack Compose UI.
- Runtime microphone permission request.
- Native Android `AudioRecord` capture.
- 16 kHz, mono, PCM 16-bit audio.
- 200 ms frame processing.
- Live RMS, peak, dBFS and captured-duration display.
- Explicit stop on leaving the foreground. This is intentional until the microphone foreground service is added and validated.

## Not implemented yet
- No AI classification is enabled. The recovered archive does not contain the referenced PyTorch checkpoint (`models/audio_model.pt`).
- No drone confidence or alert is fabricated.
- No background monitoring, recording library, playback, history, feedback or dataset manager in this first foundation.

## Build on Windows 10
1. Install Android Studio (current stable) and Android SDK Platform 35.
2. Install JDK 17 (Android Studio's bundled JBR 17 is suitable).
3. Open this folder in Android Studio.
4. Allow Gradle sync to download dependencies.
5. Connect the Samsung phone with Developer options and USB debugging enabled.
6. Accept the phone's debugging prompt, then press Run.

A Gradle wrapper is not bundled in this initial handoff because Gradle is not installed in the generation environment. Android Studio can sync/build the imported Gradle project using its configured Gradle installation. Once Gradle 8.9 is installed and on PATH, build with:
```powershell
gradle :app:assembleDebug
```
The generated APK will be at `app\build\outputs\apk\debug\app-debug.apk`.

## Architecture direction
- `audio/`: device capture and audio frame metrics.
- `domain/`: future detection/classification contracts.
- `data/`: future recording, feedback and dataset persistence.
- `inference/`: future ONNX Runtime adapter.
- `ui/`: Compose screens.

The original Python desktop project is included separately in `original_desktop/` in the delivery ZIP as a source backup. The Android project does not modify it.

## Important technical compatibility note
The desktop model uses a PyTorch CNN with a 64-bin Librosa mel spectrogram:
- sample rate: 16,000 Hz
- FFT: 1,024
- hop length: 256
- mel bins: 64
- dB conversion and per-spectrogram standardization
- CNN: Conv2d 1→16, 16→32, 32→64, adaptive average pool, linear classifier

A reliable ONNX port requires the original checkpoint and its exact `categories` metadata. The Android implementation must reproduce the same feature extraction and tensor dimensions before its output can be trusted.
