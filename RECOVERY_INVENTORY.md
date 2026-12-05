# Verified recovery inventory

## Archive
- Supplied archive: `drone_acoustic_detector.zip` (the attachment available in this conversation)
- Extracted successfully.
- 20 archive entries; 18 non-empty entries and 2 zero-byte entries (`0`, `1`).
- No nested RAR archive was required.

## Recovered source
- `app.py` — 8,707 lines; Tkinter desktop application; 191 methods.
- `audio.py` — SoundDevice microphone streams, software processing and level metrics.
- `classifier.py` — PyTorch `SmallAudioCNN` and Librosa mel-spectrogram inference.
- `config.py` — 16 kHz mono, 2.0-second window, 0.5-second hop, default threshold 0.80.
- `recorder.py` — WAV recording, pending-review metadata, importing, finalizing, deletion.
- `dataset_manager.py` — SQLite dataset index and grouping.
- `feedback.py` — CSV feedback append.
- `tag_manager.py` — hierarchical tag operations.
- `wave_editor.py` — Tkinter waveform editor.
- `alerts.py` — desktop alert sound.
- `ai_model_settings.json`, `batch_ai_settings.json`, `tag_hierarchy.json`
- `feedback.csv` — 3,834 feedback records. The clip column points to `J:\\Repository\\drone_acoustic_detector\\...` Windows paths; the referenced WAV files are not included in this archive.
- `README.md`, `MERGED_FEATURES.txt`, `requirements.txt`, `acoustic_detector_error.log`.

## Verified behavior in source
- Regular detector reads 2-second windows with a 0.5-second hop.
- It supports one or two separate input devices.
- It applies gain, optional high-pass processing and optional noise gating.
- It calculates top-k class predictions and confidence from a single-class softmax model.
- Normal mode can save a pending clip and pause for human review.
- Automatic collection can continue and save qualifying event clips.
- Operator mode writes full-session microphone WAV audio when configured, writes event clips, and stores JSONL event metadata.
- Relative loudness trend is estimated from recent RMS/dB history and labeled likely closer/farther/stationary. It is not calibrated absolute range.
- Human review and feedback are implemented in the desktop app.
- Dataset import, hierarchical tags, bulk dataset management, session replay and waveform editing are represented in source.

## Actual category definitions
Built-in `config.py` labels:
`drone, helicopter, aircraft, airplane_propeller, jet, car, motorcycle, truck_bus, train, human, animal, machinery, nature, other`

Additional labels in `tag_hierarchy.json` include `not_drone`, `drone_human`, `mic1_drone`, `mic1_not`, and many non-acoustic taxonomy tags. Do not collapse these into a new label set without an explicit migration.

Feedback CSV label counts:
- `not_drone`: 3,187
- `drone`: 492
- `song`: 28
- `t55`: 22
- `t55_am2`: 22
- `human`: 21
- Remaining labels: 62 records across multiple labels

## Model checkpoints recovered after the desktop archive
- Primary checkpoint `audio_model.pt` was later supplied separately and is preserved in `model_conversion/checkpoints/`.
- Secondary checkpoint `audio_model - Copy.pt` was later supplied separately and is preserved in `model_conversion/checkpoints/`.
- Both load strictly into the recovered `SmallAudioCNN` architecture and contain seven classes each.
- AI 3 drone-specific checkpoint remains absent / reserved.
- `data/` audio dataset directories and WAV recordings absent.
- `scripts/build_dataset.py` and `scripts/train_model.py` referenced by the UI/README absent.
- The supplied desktop archive itself contained no Android project or ONNX model. This Android project now includes dual-model ONNX integration source and an exporter; ONNX assets are generated locally by running the included script.
- Two zero-byte entries named `0` and `1` have no usable content.

## Dependencies listed by source
`numpy`, `scipy`, `sounddevice`, `soundfile`, `librosa`, `scikit-learn`, `pandas`, `matplotlib`, `torch`, `pygame`.

The archive does not include a lockfile or pinned exact versions; `requirements.txt` specifies minimum versions.

## Validation limitations
- Python source files were syntax-compiled locally.
- Android SDK/Gradle are not installed in this build environment, so a real APK build and Samsung-device microphone test could not be performed here.
