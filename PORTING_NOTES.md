# Desktop-to-Android porting notes

## Preserve from the desktop implementation
- Label strings and tag hierarchy: retain canonical label text and hierarchy metadata.
- Detector framing: 16 kHz, mono, 2.0 s windows, 0.5 s hop.
- Feature extraction: Librosa mel spectrogram, 64 mel bins, FFT 1024, hop 256, power-to-dB and per-window standardization.
- Human-in-the-loop: keep pending/unreviewed clips separate from confirmed training data.
- Collection modes: distinguish alert-and-review from continuous automatic collection.
- Session archive: retain complete session audio and event metadata where configured.
- Relative signal trend: preserve the distinction between increasing/decreasing signal level and calibrated distance.

## Android translation choices
- `sounddevice.InputStream` -> Android `AudioRecord`.
- Tkinter -> Jetpack Compose.
- Python CSV/JSON/SQLite storage -> Android app-private files plus Room/SQLite when persistence is implemented.
- pygame/Windows beep -> Android notification/audio feedback.
- PyTorch checkpoint -> ONNX Runtime only after export and numerical parity validation.

## Critical model port requirement
The desktop classifier loads `checkpoint["model"]` into `SmallAudioCNN` and reads `checkpoint["categories"]`. The checkpoint is not present in the archive. We must recover the exact checkpoint or train a new one from a verified dataset before conversion. ONNX output order must exactly match the original category list. Android preprocessing must match Python's Librosa implementation, including centering/padding, mel filter convention, power-to-dB reference, and normalization.

## Stage 2 boundary
The current app intentionally stops microphone capture when the Activity leaves the foreground. Background operation requires a microphone foreground service with the appropriate Android service declaration, runtime permission flow, notification channel and lifecycle handling. It should be added as a separate tested stage rather than silently running a long-lived worker from an Activity.
