# Acoustic Detector — Laptop MVP

Real-time audio classification prototype designed to grow into a multi-microphone acoustic detector and dataset collection tool.

## What it does

- Detects/classifies audio into configurable categories.
- Supports one or two input microphones.
- Shows a live waveform and RMS/peak levels.
- Uses a configurable detection confidence threshold (default: **80%**).
- In normal monitoring mode, can **stop listening immediately after an alert** and wait for human review.
- Automatically resumes listening after the alert is resolved.
- Has an **Automatic Collection** mode that runs for a selected duration and saves every qualifying detection without waiting for a human between detections.
- Stores model candidate predictions and confidence values with every automatically collected clip.
- Provides a **Review & Label** queue where recordings can be played and assigned one or multiple labels.
- Moves human-confirmed recordings from `data/For human confirm/` into `data/raw/<label>/`.
- For multiple labels, a combined dataset label is created, e.g. selecting `human` + `car` creates `data/raw/human_car/`.
- Keeps feedback in `feedback.csv`.
- Includes dataset indexing, testing, and model-training scripts.

## Detection workflow

### Normal monitoring

1. Press **START**.
2. The model evaluates the microphone windows.
3. When the best prediction reaches the confidence threshold, the clip is saved to `data/For human confirm/`.
4. With **Pause after an alert and wait for my review** enabled (the default), microphone streams are stopped immediately.
5. The Review & Label window opens.
6. Play the recording and select the correct label(s).
7. Confirming the label moves the recording into the dataset and automatically resumes monitoring.

This prevents new alerts from accumulating while the previous alert is unresolved.

### Automatic collection

1. Set the confidence threshold, for example **80%**.
2. Choose a duration: 10 minutes, 30 minutes, 1 hour, 4 hours, or Until stopped.
3. Press **START AUTO COLLECTION**.
4. The detector continues listening for the selected period.
5. Qualifying clips are saved automatically into `data/For human confirm/`.
6. It does not pause for each detection; you can review the collected queue afterward.

A short save cooldown is used to avoid saving the same sustained sound on every 0.5-second analysis window.

## Confidence and multiple predictions

The classifier is currently a single-class softmax model, so its primary prediction is the highest-probability class. For human review, the app stores the top five candidates.

Example:

    human  87%
    car    76%
    dog    12%

The reviewer can select both **human** and **car** if both are present. The clip is then stored under the combined label `human_car`.

The confidence threshold controls **automatic saving**, not the information shown to the reviewer.

## Folder workflow

    data/
    ├── For human confirm/     # automatically collected, not yet trusted
    │   ├── ...wav
    │   └── ...json            # model predictions/confidence metadata
    └── raw/
        ├── human/
        ├── car/
        ├── human_car/
        └── ...

Only human-confirmed recordings are moved into `data/raw/`.

## Categories

drone, helicopter, aircraft, airplane_propeller, jet, car, motorcycle, truck_bus, train,
human, animal, machinery, nature, other

Any additional folders created under `data/raw/` are picked up as custom categories.

## Install

Python 3.10+ recommended.

Windows:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Linux/macOS:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run

    python app.py

The first launch lists available audio devices. Select microphone IDs in the UI.

For two microphones, they should ideally be exposed by the OS as independent input devices.
For accurate localization later, synchronized hardware is strongly recommended.

## Dataset workflow

1. Run the detector in Automatic Collection mode.
2. Open **REVIEW PENDING**.
3. Play each recording.
4. Select the correct label(s) and confirm.
5. Run:

    python scripts/build_dataset.py

6. Train the model with:

    python scripts/train_model.py

7. Test the resulting dataset/model with the supplied test script.

## Important

The included baseline classifier is a small PyTorch CNN prototype, NOT a trained drone-recognition neural network.
For reliable real-world detection, collect a sufficiently large and representative labeled dataset and retrain the model.

The automatic collection workflow is intended to accelerate dataset creation; human confirmation remains the final labeling step.

## Bulk import / dataset management

The import workflow can turn filenames into short tags automatically. For example:

`engine_00_interior_2896.wav` → `engine interior`

For each import, choose 1–4 maximum words per tag and whether numeric-only tokens are removed. You can also choose a parent tag and an affiliation (enemy equipment, friendly equipment, both, civilians, or unspecified).

Every import action gets a bulk ID/name. Files can be sent to `data/For human confirm/` so the existing Pending review can be used, or saved directly to the dataset.

`DATASET MANAGER` groups finalized recordings by import bulk. It supports playing a whole bulk, selecting multiple recordings, applying a new tag path and affiliation in bulk, creating missing hierarchy paths automatically, deleting selected recordings, and editing individual recordings. Existing recordings that were created before the bulk system are shown as legacy groups.

Hierarchical examples supported by the tag registry include:

`Military Vehicles > Tank > T55`

`Military Vehicles > Tank > Abrams`

`Military Vehicles > Tank > KV220 Engine`

`Military Vehicles > Tank > KV220 Shooting`

The training index keeps the full canonical `tag_path` from metadata so the hierarchy is not lost when the filesystem uses safe flattened folder names.

## New Data Manager / Wave Editor controls

The Data Manager is the main finalized-audio workspace. Tag Manager double-clicking opens the Data Manager filtered to the selected tag and all of its sub-tags.

The Data Manager now includes PLAY, PLAY ALL, PAUSE, RESUME, STOP, EDIT/RE-TAG, WAVE EDIT, DELETE, and REFRESH. Recordings are numbered, with quick action columns for play, re-tag, waveform edit, and delete.

Starting PLAY or PLAY ALL first stops the currently running playback queue so the pygame mixer is not overlapped by another worker.

WAVE EDIT opens a VLC/CapCut-style single-file editor with a waveform timeline, duration, playhead progress, click/drag seek, start/end selection, trim-to-selection, delete-selection, undo/redo, SAVE AS COPY, and REPLACE ORIGINAL.
