import os
import subprocess
import sys
import threading
import time
import tempfile
import json
import shutil
import math
import traceback
import uuid
import re
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
import numpy as np
import sounddevice as sd
import soundfile as sf

from config import (
    SAMPLE_RATE, WINDOW_SECONDS, HOP_SECONDS, DEFAULT_THRESHOLD,
    ALERT_COOLDOWN_SECONDS, AUTO_COLLECTION_COOLDOWN_SECONDS,
    RECORD_SECONDS, get_categories, PENDING, RAW, MODEL_PATH
)
from audio import MicStream, list_input_devices, process_audio, level_metrics
from classifier import Classifier
from recorder import (
    save_pending_clip, save_labeled_recording, list_pending_clips,
    read_pending_metadata, finalize_pending_clip, delete_pending_clip,
)
from alerts import alert
from feedback import save_feedback
from tag_manager import (
    AFFILIATIONS, add_tag, delete_tag, get_affiliation, get_tag_entries,
    get_tag_map, update_tag, ensure_tag_path, move_tags, save_tag_map,
    add_tag_to_map, set_tag_affiliation_in_map, delete_tag_from_map,
    move_tags_in_map, rename_tag_in_map,
)
from dataset_manager import (
    parse_filename_tag, list_dataset_recordings, group_dataset_recordings,
    list_dataset_groups, list_group_recordings, list_dataset_recordings_matching_mapping,
    dataset_index_ready, ensure_dataset_index,
)
from wave_editor import open_wave_editor


REVIEW_PAGE_SIZE = 40


class App:
    def __init__(self, root):
        self.root = root
        root.title("Acoustic Detector — Laptop MVP")
        self.root.report_callback_exception = self._report_callback_exception
        self._install_thread_exception_handler()
        root.geometry("1050x760")
        root.minsize(720, 500)

        self.classifier = Classifier()
        # Multi-AI model slots:
        # AI 1 = existing V27 primary detector; AI 2 = second opinion;
        # AI 3 = reserved model trained later for drone type/subtype.
        self.classifier_2 = None
        self.drone_classifier = None
        self._ai_model_settings_cache = None
        self._ai_model_load_lock = threading.RLock()
        self.ai_model_paths = {"primary": Path(MODEL_PATH), "secondary": None, "drone": None}
        self.ai_model_status_var = tk.StringVar(value="AI 1: loading…  •  AI 2: not configured  •  AI 3 Drone: reserved")
        self._load_saved_ai_models()
        self.running = False
        self.worker = None
        self.collection_mode = None  # "manual" or "auto"
        self.auto_deadline = None
        self.auto_saved_count = 0
        self.awaiting_review = False
        self.resume_after_review = False
        self.review_window = None
        self.review_play_all_button = None
        self.review_play_all_status = None
        self.playback_volume = tk.DoubleVar(value=400.0)
        self.main_model_var = tk.StringVar(value="")
        self._playback_lock = threading.RLock()
        self._playback_paused = False
        self._playback_mode = None
        self._playback_current_path = None
        self._playback_temp = None
        self._play_all_thread = None
        self._play_all_stop = threading.Event()
        self._play_all_paused = threading.Event()
 
        self.play_all_window = None
        self.play_all_toggle_button = None
        self.play_all_status = None

        # Operator View / session archive
        self.sessions_dir = Path(__file__).resolve().parent / "sessions"
        self.operator_window = None
        self.operator_radar = None
        self.operator_model_var = tk.StringVar(value="")
        self.operator_model_info_var = tk.StringVar(value="Model: not loaded")
        self.operator_status_var = tk.StringVar(value="Ready — start scan")
        self.operator_session_var = tk.StringVar(value="No active session")
        self.operator_watch_summary_var = tk.StringVar(value="Alerts: not configured")
        self.operator_alert_volume = tk.DoubleVar(value=65.0)
        self.operator_alert_enabled = tk.BooleanVar(value=True)
        self.operator_record_session = tk.BooleanVar(value=True)
        self.operator_save_event_clips = tk.BooleanVar(value=True)
        self.operator_unknown_alert = tk.BooleanVar(value=True)
        self.operator_threshold = tk.DoubleVar(value=0.75)
        self.operator_unknown_threshold = tk.DoubleVar(value=0.50)
        self.operator_target_timeout = tk.DoubleVar(value=4.0)
        self.operator_alert_repeat = tk.DoubleVar(value=3.0)
        self.operator_pulse_interval = tk.DoubleVar(value=2.0)
        self.operator_watch_labels = set("drone helicopter aircraft airplane_propeller jet".split())
        self._operator_model_map = {}
        self._operator_targets = {}
        self._operator_target_counter = 0
        self._operator_lock = threading.Lock()
        self._operator_pulse_at = 0.0
        self._operator_last_heartbeat = 0.0
        self._operator_next_pulse = 0.0
        self._operator_hitboxes = {}
        self._operator_session_dir = None
        self._operator_last_session_dir = None
        self._operator_session_id = None
        self._operator_session_start = None
        self._operator_session_writer_a = None
        self._operator_session_writer_b = None
        self._operator_event_count = 0
        self._operator_unknown_count = 0
        self._operator_confidence_sum = 0.0
        self._operator_distinct_targets = 0
        self._operator_event_log = None
        self._operator_error = None
        self._operator_alert_sound_active = False

        # Operator drone continuity / confirmation recording.
        self.operator_reacquire_window = tk.DoubleVar(value=120.0)
        self.operator_confirmed_drone = tk.BooleanVar(value=False)
        self.operator_auto_record_drone = tk.BooleanVar(value=False)
        self.operator_auto_record_drone_threshold = tk.DoubleVar(value=0.95)
        self.operator_drone_stop_threshold = tk.DoubleVar(value=0.70)
        self.operator_drone_stop_grace = tk.DoubleVar(value=2.0)
        self._operator_drone_recording = False
        self._operator_drone_writer = None
        self._operator_drone_path = None
        self._operator_drone_sensor_index = None
        self._operator_drone_below_since = None
        self._operator_drone_started_reason = None
        self._operator_drone_armed = False
        self._operator_drone_last_saved_path = None

        self._target_play_thread = None
        self._target_play_stop = threading.Event()

        # Operator View UI state.
        self.operator_all_detected_button = None
        self.operator_session_alert_button = None
        self.operator_mic_canvas_a = None
        self.operator_mic_canvas_b = None
        self.operator_mic_peak_a = tk.DoubleVar(value=0.0)
        self.operator_mic_peak_b = tk.DoubleVar(value=0.0)
        self.operator_mic_text_a = tk.StringVar(value="Mic A: waiting for audio")
        self.operator_mic_text_b = tk.StringVar(value="Mic B: inactive")
        self.operator_top_heard_var = tk.StringVar(value="AI currently hears: waiting for analysis")
        self.operator_event_var = tk.StringVar(value="No events yet")

        # Session replay state.
        self._operator_replay = None
        self._replay_audio_temp = None
        self._replay_playing = False
        self._replay_position = 0.0
        self._replay_started_clock = 0.0
        self._replay_update_job = None
        self._replay_window = None
        self._replay_slider_updating = False
        self._replay_timeline = None
        self._replay_time_var = tk.StringVar(value="00:00 / 00:00")

        self.last_clip = None
        self.last_prediction = None
        self.last_confidence = 0
        self.last_alert_time = 0
        self.recording = False

        # Prevent stale background callbacks from reopening Review after the user
        # has explicitly started a new listening session.
        self._listen_generation = 0
        self.pause_only_on_drone = tk.BooleanVar(value=True)
        self._meter_a_level = 0.0
        self._meter_b_level = 0.0
        self.regular_ai_hears_var = tk.StringVar(value="AI hears: waiting for analysis")
        self.regular_motion_var = tk.StringVar(value="Relative motion: not estimated")
        self.regular_range_var = tk.StringVar(value="Range: not calibrated — relative trend only")
        self._regular_signal_history = []

        self.devices = list_input_devices()
        names = [f"{i}: {name}" for i, name, _, _ in self.devices]
        if not names:
            names = ["No input devices found"]

        self.mic_a = tk.StringVar(value=names[0])
        self.mic_b = tk.StringVar(value=names[0])
        self.threshold = tk.DoubleVar(value=DEFAULT_THRESHOLD)
        self.gain_a = tk.DoubleVar(value=1.0)
        self.gain_b = tk.DoubleVar(value=1.0)
        self.high_pass = tk.BooleanVar(value=True)
        self.noise_gate = tk.BooleanVar(value=False)
        self.pause_after_detection = tk.BooleanVar(value=True)
        self.auto_duration = tk.StringVar(value="1 hour")

        # Optional focus listening.
        categories = get_categories()
        self.focus_enabled = tk.BooleanVar(value=False)
        self.focus_choice = tk.StringVar(value=categories[0] if categories else "other")
        self.focus_custom = tk.StringVar(value="")
        self.focus_display = None

        self.status = tk.StringVar(value="Ready — press START to monitor")
        self.pred = tk.StringVar(value="—")
        self.conf = tk.StringVar(value="Confidence: —")
        self.level_a = tk.StringVar(value="Mic A: —")
        self.level_b = tk.StringVar(value="Mic B: —")
        self.mode = tk.StringVar(value="One microphone")
        self.pending_count = tk.StringVar(value="Pending review: 0")

        # Batch AI review settings are persisted separately from the main model/settings.
        self._batch_ai_settings_cache = None
        self._batch_ai_window = None

        self.wave_a = np.zeros(80, dtype=np.float32)
        self.wave_b = np.zeros(80, dtype=np.float32)

        self.build(names)
        self.refresh_pending_count()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _install_thread_exception_handler(self):
        try:
            def thread_hook(args):
                self._report_exception(
                    "Background thread error",
                    args.exc_type, args.exc_value, args.exc_traceback,
                )
            threading.excepthook = thread_hook
        except Exception:
            pass

    def _report_callback_exception(self, exc_type, exc_value, exc_traceback):
        self._report_exception("Application error", exc_type, exc_value, exc_traceback)

    def _report_exception(self, title, exc_type, exc_value, exc_traceback):
        try:
            details = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
            summary = f"{exc_type.__name__}: {exc_value}"
            win_code = getattr(exc_value, "winerror", None)
            if win_code is not None:
                summary += f"\nWindows error number: {win_code}"

            log_path = Path(__file__).resolve().parent / "acoustic_detector_error.log"
            try:
                with log_path.open("a", encoding="utf-8") as f:
                    f.write("\n" + "=" * 80 + "\n")
                    f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
                    f.write(summary + "\n\n" + details)
            except Exception:
                pass

            def show():
                try:
                    dialog = tk.Toplevel(self.root)
                    dialog.title(title)
                    self._fit_toplevel_to_screen(dialog, 900, 560, min_width=680, min_height=420)
                    ttk.Label(dialog, text=summary, font=("Arial", 11, "bold"), justify="left").pack(
                        fill="x", padx=12, pady=(12, 6)
                    )
                    frame = ttk.Frame(dialog)
                    frame.pack(fill="both", expand=True, padx=12, pady=6)
                    text_box = tk.Text(frame, wrap="none")
                    sy = ttk.Scrollbar(frame, orient="vertical", command=text_box.yview)
                    text_box.configure(yscrollcommand=sy.set)
                    text_box.grid(row=0, column=0, sticky="nsew")
                    sy.grid(row=0, column=1, sticky="ns")
                    frame.rowconfigure(0, weight=1)
                    frame.columnconfigure(0, weight=1)
                    text_box.insert("1.0", details + f"\n\nLog file: {log_path}")
                    text_box.configure(state="disabled")
                    ttk.Button(dialog, text="CLOSE", command=dialog.destroy).pack(pady=(0, 12))
                except Exception:
                    try:
                        messagebox.showerror(title, summary)
                    except Exception:
                        pass

            try:
                if self.root.winfo_exists():
                    self.root.after(0, show)
            except Exception:
                pass
        except Exception:
            pass

    def _refresh_focus_display(self):
        try:
            if not self.focus_enabled.get():
                text = "Focus listening: OFF"
            else:
                choice = self.focus_choice.get().strip()
                if choice == "New label...":
                    custom = self.focus_custom.get().strip()
                    text = f"Focus listening: {custom}" if custom else "Focus listening: ON — no tag selected"
                elif choice:
                    text = f"Focus listening: {choice}"
                else:
                    text = "Focus listening: ON — no tag selected"
            if self.focus_display is not None:
                self.focus_display.config(text=text)
        except Exception:
            pass

    def _get_focus_label(self):
        if not self.focus_enabled.get():
            return None
        choice = self.focus_choice.get().strip()
        if choice == "New label...":
            return self.focus_custom.get().strip() or None
        return choice or None

    def _focus_confidence(self, label, candidates):
        for item in candidates:
            if str(item.get("label", "")).strip().lower() == str(label).strip().lower():
                return float(item.get("confidence", 0.0))
        return 0.0

    def _best_prediction(self, meta):
        preds = meta.get("predictions", []) or []
        valid = [p for p in preds if str(p.get("label", "")).strip()]
        if not valid:
            return None, 0.0
        best = max(valid, key=lambda p: float(p.get("confidence", 0)))
        return str(best.get("label", "")).strip(), float(best.get("confidence", 0))

    def _delete_pending_path(self, path, win, refresh):
        try:
            if not messagebox.askyesno("Delete recording",
                                       "Delete this pending recording permanently?", parent=win):
                return
            path = Path(path)
            if not path.exists():
                refresh()
                return

            self._stop_play_all()
            self.stop_playback()
            thread = self._play_all_thread
            if thread and thread.is_alive():
                thread.join(timeout=3.0)
            time.sleep(0.15)

            last_error = None
            for _attempt in range(20):
                try:
                    delete_pending_clip(path)
                    last_error = None
                    break
                except FileNotFoundError:
                    last_error = None
                    break
                except PermissionError as e:
                    last_error = e
                    time.sleep(0.15)
                except OSError as e:
                    last_error = e
                    if getattr(e, "winerror", None) in (32, 33) or getattr(e, "errno", None) in (13, 16):
                        time.sleep(0.15)
                        continue
                    break

            if last_error is not None:
                self._report_exception("Delete error", type(last_error), last_error,
                                       last_error.__traceback__)
                return
            refresh()
        except Exception as e:
            self._report_exception("Delete button error", type(e), e, e.__traceback__)

    def auto_resolve_all(self, parent=None):
        files = list_pending_clips()
        if not files:
            self.refresh_pending_count()
            messagebox.showinfo("Auto resolve", "There are no recordings waiting for human confirmation.",
                                parent=parent or self.root)
            return

        dialog = tk.Toplevel(parent or self.root)
        dialog.title("Auto Resolve All Pending Recordings")
        self._fit_toplevel_to_screen(dialog, 560, 300, min_width=480, min_height=260)
        dialog.minsize(440, 240)
        dialog.transient(parent or self.root)
        dialog.grab_set()

        ttk.Label(dialog, text=f"Resolve all {len(files):,} pending recordings",
                  font=("Arial", 13, "bold")).pack(pady=(18, 8))

        use_top = tk.BooleanVar(value=True)
        ttk.Checkbutton(dialog, text="Use each recording's own top prediction (recommended)",
                        variable=use_top).pack(pady=(0, 6))

        categories = get_categories()
        choice = tk.StringVar(value=categories[0] if categories else "other")
        custom = tk.StringVar()
        row = ttk.Frame(dialog)
        row.pack(fill="x", padx=20)
        ttk.Label(row, text="Or one label for all:").pack(side="left", padx=(0, 6))
        ttk.Combobox(row, textvariable=choice, values=categories + ["New label..."],
                     state="readonly", width=22).pack(side="left", padx=(0, 8))
        ttk.Entry(row, textvariable=custom, width=18).pack(side="left")

        progress = ttk.Progressbar(dialog, mode="determinate", maximum=max(1, len(files)))
        progress.pack(fill="x", padx=20, pady=(12, 4))
        status = tk.StringVar(value="Ready")
        ttk.Label(dialog, textvariable=status, anchor="w").pack(fill="x", padx=20)

        buttons = ttk.Frame(dialog)
        buttons.pack(pady=14)
        start_btn = ttk.Button(buttons, text="AUTO RESOLVE ALL")
        start_btn.pack(side="left", padx=6)
        ttk.Button(buttons, text="CANCEL", command=dialog.destroy).pack(side="left", padx=6)

        def fixed_label():
            selected = choice.get().strip()
            return custom.get().strip() if selected == "New label..." else selected

        def start_worker():
            chosen = None if use_top.get() else fixed_label()
            if not use_top.get() and not chosen:
                messagebox.showwarning("Label required", "Choose a tag or enable the top-prediction option.",
                                       parent=dialog)
                return
            self._stop_play_all()
            self.stop_playback()
            start_btn.config(state="disabled")
            total = len(files)

            def worker():
                saved, errors = 0, []
                for index, path in enumerate(files, start=1):
                    try:
                        path = Path(path)
                        if not path.exists():
                            continue
                        meta = read_pending_metadata(path)
                        label = chosen
                        confidence = 0.0
                        if label is None:
                            label, confidence = self._best_prediction(meta)
                            target_label = str(meta.get("target_label") or "").strip()
                            if target_label:
                                label = target_label
                        if not label:
                            errors.append(f"{path.name}: no predicted label")
                            continue
                        destination, saved_label = finalize_pending_clip(path, [label])
                        preds = meta.get("predictions", []) or []
                        predicted = ", ".join(str(x.get("label", "")) for x in preds)
                        try:
                            save_feedback(destination, predicted, confidence, saved_label,
                                          notes="auto-resolved-all")
                        except Exception as fe:
                            errors.append(f"{path.name}: feedback log error: {fe}")
                        saved += 1
                    except Exception as e:
                        errors.append(f"{Path(path).name}: {type(e).__name__}: {e}")

                    if index == total or index % 25 == 0:
                        self.root.after(0, lambda i=index, s=saved, n=len(errors): (
                            progress.configure(value=i),
                            status.set(f"Processed {i:,}/{total:,} — saved {s:,} — errors {n:,}"),
                        ))

                def finished():
                    self.refresh_pending_count()
                    try:
                        dialog.grab_release()
                    except Exception:
                        pass
                    dialog.destroy()
                    msg = f"Auto-resolved {saved:,} recording(s)."
                    if errors:
                        msg += f"\n\n{len(errors):,} item(s) had errors."
                    messagebox.showinfo("Auto resolve complete", msg, parent=parent or self.root)
                    if self.review_window is not None:
                        try:
                            if self.review_window.winfo_exists():
                                self.review_window.destroy()
                        except Exception:
                            pass
                        self.review_window = None
                        self.review_play_all_status = None
                        self.review_play_all_button = None

                self.root.after(0, finished)

            threading.Thread(target=worker, daemon=True).start()

        start_btn.config(command=start_worker)

    def _tag_ui_entries(self):
        """Return canonical tag paths plus display labels for UI selectors."""
        entries = list(get_tag_entries())
        known = {path for path, _ in entries}
        for category in get_categories():
            if category == "New label..." or category in known:
                continue
            display = " > ".join(part.replace("_", " ").title() for part in category.split("/"))
            entries.append((category, display))
        return sorted(entries, key=lambda x: x[1].lower())

    def _format_tag_display(self, path):
        if not path:
            return ""
        return " > ".join(part.replace("_", " ").title() for part in str(path).split("/"))

    def open_import_audio(self):
        """Bulk-import workflow: derive short tags from filenames, then review/finalize in bulk."""
        if self.running or self.recording:
            messagebox.showinfo(
                "Stop first",
                "Stop monitoring/recording before importing audio.",
            )
            return

        win = tk.Toplevel(self.root)
        win.title("Import Audio — Build Organized Bulk")
        win.geometry("1050x720")
        win.minsize(900, 620)
        win.transient(self.root)
        self._fit_toplevel_to_screen(win, 1050, 720, min_width=700, min_height=500)
        body, _canvas, _vbar, _hbar = self._make_scrollable_body(win, min_width=980)

        selected_paths = []
        preview_rows = []
        row_map = {}
        batch_id = f"import_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

        max_words_var = tk.IntVar(value=2)
        remove_numbers_var = tk.BooleanVar(value=True)
        affiliation_var = tk.StringVar(value="unspecified")
        parent_display_var = tk.StringVar(value="No parent / root tags")
        bulk_name_var = tk.StringVar(value=f"Import {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        fallback_var = tk.StringVar(value="unlabeled")
        selection_text = tk.StringVar(value="No files selected")
        status_var = tk.StringVar(value="Choose files or a folder. The filename will be turned into a short tag.")
        summary_var = tk.StringVar(value="No preview yet")

        ttk.Label(body, text="Import & organize audio", font=("Arial", 16, "bold")).pack(anchor="w", padx=16, pady=(14, 4))
        ttk.Label(
            win,
            text=("Example: engine_00_interior_2896.wav → engine interior. "
                  "Choose 1–4 words per tag for this import. Numeric-only tokens are removed. "
                  "All files from this action become one manageable bulk.") ,
            wraplength=980,
        ).pack(anchor="w", padx=16, pady=(0, 12))

        pick = ttk.Frame(body)
        pick.pack(fill="x", padx=16, pady=5)
        ttk.Button(pick, text="CHOOSE FILES", command=lambda: choose_files()).pack(side="left", padx=(0, 8))
        ttk.Button(pick, text="CHOOSE FOLDER (RECURSIVE)", command=lambda: choose_folder()).pack(side="left", padx=(0, 10))
        ttk.Label(pick, textvariable=selection_text).pack(side="left", fill="x", expand=True)

        options = ttk.LabelFrame(body, text="How to build the tags for this import")
        options.pack(fill="x", padx=16, pady=10)
        ttk.Label(options, text="Maximum words per tag").grid(row=0, column=0, padx=10, pady=8, sticky="w")
        ttk.Combobox(options, textvariable=max_words_var, values=[1, 2, 3, 4], state="readonly", width=6).grid(row=0, column=1, padx=4, pady=8, sticky="w")
        ttk.Checkbutton(options, text="Remove numeric-only tokens (00, 2896, etc.)", variable=remove_numbers_var).grid(row=0, column=2, columnspan=2, padx=10, pady=8, sticky="w")
        ttk.Label(options, text="Parent tag").grid(row=1, column=0, padx=10, pady=8, sticky="w")
        parent_entries = [("", "No parent / root tags")] + self._tag_ui_entries()
        parent_display_to_path = {display: path for path, display in parent_entries if path}
        parent_combo = ttk.Combobox(options, textvariable=parent_display_var,
                                    values=[d for _, d in parent_entries], state="readonly", width=42)
        parent_combo.grid(row=1, column=1, columnspan=2, padx=4, pady=8, sticky="w")
        ttk.Label(options, text="Fallback tag").grid(row=1, column=3, padx=10, pady=8, sticky="e")
        ttk.Entry(options, textvariable=fallback_var, width=22).grid(row=1, column=4, padx=10, pady=8, sticky="w")
        ttk.Label(options, text="Affiliation").grid(row=2, column=0, padx=10, pady=8, sticky="w")
        ttk.Combobox(options, textvariable=affiliation_var, values=AFFILIATIONS, state="readonly", width=24).grid(row=2, column=1, padx=4, pady=8, sticky="w")
        ttk.Label(options, text="Bulk name").grid(row=2, column=2, padx=10, pady=8, sticky="e")
        ttk.Entry(options, textvariable=bulk_name_var, width=36).grid(row=2, column=3, columnspan=2, padx=10, pady=8, sticky="w")
        ttk.Button(options, text="UPDATE PREVIEW", command=lambda: build_preview()).grid(row=3, column=0, padx=10, pady=(3, 10), sticky="w")

        preview = ttk.LabelFrame(body, text="Predicted organization — same tags are grouped together")
        preview.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        tree = ttk.Treeview(preview, columns=("count", "tag", "aff", "examples"), show="headings")
        for col, title, width in (("count", "Count", 70), ("tag", "Proposed tag", 300), ("aff", "Affiliation", 150), ("examples", "Example source names", 440)):
            tree.heading(col, text=title)
            tree.column(col, width=width, anchor="w")
        sy = ttk.Scrollbar(preview, orient="vertical", command=tree.yview)
        sx = ttk.Scrollbar(preview, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        tree.grid(row=0, column=0, sticky="nsew")
        sy.grid(row=0, column=1, sticky="ns")
        sx.grid(row=1, column=0, sticky="ew")
        preview.rowconfigure(0, weight=1)
        preview.columnconfigure(0, weight=1)

        ttk.Label(body, textvariable=summary_var, anchor="w").pack(fill="x", padx=16, pady=(0, 2))
        ttk.Label(body, textvariable=status_var, anchor="w").pack(fill="x", padx=16, pady=(0, 8))
        progress = ttk.Progressbar(win, mode="determinate")
        progress.pack(fill="x", padx=16, pady=(0, 10))

        action_row = ttk.Frame(body)
        action_row.pack(pady=(0, 14))

        def choose_files():
            nonlocal selected_paths
            paths = filedialog.askopenfilenames(
                parent=win,
                title="Select audio files",
                filetypes=[("Audio files", "*.wav *.flac *.ogg *.aiff *.aif"), ("All files", "*.*")],
            )
            if paths:
                selected_paths = [Path(x) for x in paths]
                selection_text.set(f"Selected {len(selected_paths):,} file(s)")
                build_preview()

        def choose_folder():
            nonlocal selected_paths
            folder = filedialog.askdirectory(parent=win, title="Select audio folder")
            if not folder:
                return
            root = Path(folder)
            supported = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
            selected_paths = sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in supported], key=lambda p: str(p).lower())
            selection_text.set(f"Found {len(selected_paths):,} supported audio file(s) in {root.name}")
            build_preview()

        def current_parent():
            return parent_display_to_path.get(parent_display_var.get().strip(), "").strip() or None

        def build_preview():
            tree.delete(*tree.get_children())
            row_map.clear()
            preview_rows.clear()
            if not selected_paths:
                summary_var.set("No files selected")
                status_var.set("Choose files or a folder.")
                return
            groups = {}
            parent = current_parent()
            affiliation = affiliation_var.get() or "unspecified"
            max_words = int(max_words_var.get())
            remove_numbers = bool(remove_numbers_var.get())
            fallback = fallback_var.get().strip() or "unlabeled"
            for path in selected_paths:
                derived = parse_filename_tag(path.name, max_words=max_words, remove_numbers=remove_numbers) or fallback
                target = f"{parent}/{derived}" if parent else derived
                groups.setdefault(target, []).append(path)
                preview_rows.append({"path": path, "parsed_tag": derived, "target": target})
            for target, paths in sorted(groups.items(), key=lambda x: x[0].lower()):
                examples = ", ".join(p.name[:40] for p in paths[:4])
                item = tree.insert("", "end", values=(len(paths), self._format_tag_display(target), affiliation, examples))
                row_map[item] = target
            summary_var.set(f"{len(selected_paths):,} files → {len(groups):,} tag group(s) in bulk '{bulk_name_var.get().strip() or batch_id}'")
            status_var.set("Preview ready. Import to Pending to use the existing review screen, or save directly to the dataset.")

        def run_import(direct):
            if not preview_rows:
                build_preview()
            if not preview_rows:
                messagebox.showwarning("Nothing to import", "Choose files/folder and build a preview first.", parent=win)
                return
            affiliation = affiliation_var.get() or "unspecified"
            bulk_name = bulk_name_var.get().strip() or batch_id
            actions = list(preview_rows)
            progress.configure(maximum=max(1, len(actions)), value=0)
            for child in action_row.winfo_children():
                child.configure(state="disabled")
            status_var.set("Starting bulk import...")

            def worker():
                errors = []
                success = 0
                from recorder import import_audio_to_pending, save_imported_audio_direct
                for i, item in enumerate(actions, start=1):
                    source = item["path"]
                    try:
                        ensure_tag_path(item["target"], affiliation=affiliation)
                        if direct:
                            save_imported_audio_direct(
                                source, item["target"], affiliation,
                                import_batch_id=batch_id,
                                parsed_tag=item["parsed_tag"],
                                original_name=source.name,
                                bulk_name=bulk_name,
                            )
                        else:
                            import_audio_to_pending(
                                source, item["target"], affiliation,
                                import_batch_id=batch_id,
                                parsed_tag=item["parsed_tag"],
                                original_name=source.name,
                                bulk_name=bulk_name,
                            )
                        success += 1
                    except Exception as e:
                        errors.append(f"{source.name}: {type(e).__name__}: {e}")
                    self.root.after(0, lambda i=i, ok=success, err=len(errors): (
                        progress.configure(value=i),
                        status_var.set(f"Imported {i:,}/{len(actions):,} — success {ok:,} — errors {err:,}")
                    ))

                def finished():
                    self.refresh_pending_count()
                    msg = (f"Imported {success:,} recording(s) into Pending."
                           if not direct else f"Imported {success:,} recording(s) directly into the dataset.")
                    status_var.set(msg)
                    if errors:
                        self._show_import_errors(errors, parent=win)
                    else:
                        messagebox.showinfo("Bulk import complete", msg, parent=win)
                    for child in action_row.winfo_children():
                        child.configure(state="normal")

                self.root.after(0, finished)

            threading.Thread(target=worker, daemon=True).start()

        ttk.Button(action_row, text="IMPORT ALL TO PENDING", command=lambda: run_import(False)).pack(side="left", padx=5)
        ttk.Button(action_row, text="IMPORT & SAVE DIRECTLY", command=lambda: run_import(True)).pack(side="left", padx=5)
        ttk.Button(action_row, text="OPEN DATASET MANAGER", command=self.open_dataset_manager).pack(side="left", padx=5)
        ttk.Button(action_row, text="CLOSE", command=win.destroy).pack(side="left", padx=5)

        # Changing any parsing option should be able to rebuild the preview immediately.
        parent_combo.bind("<<ComboboxSelected>>", lambda _e: build_preview())
        max_words_var.trace_add("write", lambda *_: build_preview())
        remove_numbers_var.trace_add("write", lambda *_: build_preview())
        affiliation_var.trace_add("write", lambda *_: build_preview())

    def _show_import_errors(self, errors, parent=None):
        dialog = tk.Toplevel(parent or self.root)
        dialog.title(f"Import errors ({len(errors):,})")
        self._fit_toplevel_to_screen(dialog, 850, 500, min_width=640, min_height=380)
        text = tk.Text(dialog, wrap="none")
        scroll = ttk.Scrollbar(dialog, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=10)
        scroll.pack(side="right", fill="y", padx=(0, 10), pady=10)
        text.insert("1.0", "\n".join(errors))
        text.configure(state="disabled")
        ttk.Button(dialog, text="CLOSE", command=dialog.destroy).pack(pady=(0, 10))

    def open_dataset_manager(self, tag_filter=None):
        """Single, indexed workspace for finalized audio bulks.

        The database is indexed in the background and recordings are rendered in pages so
        opening a very large dataset no longer blocks Tkinter or creates thousands of widgets.
        """
        tag_filter = (tag_filter or "").strip(" /")
        if getattr(self, "dataset_manager_window", None) is not None:
            try:
                if self.dataset_manager_window.winfo_exists():
                    existing_filter = getattr(self, "dataset_manager_filter", "")
                    if existing_filter == tag_filter:
                        self.dataset_manager_window.lift()
                        self.dataset_manager_window.focus_force()
                        return
                    self.dataset_manager_window.destroy()
            except Exception:
                pass
            self.dataset_manager_window = None

        win = tk.Toplevel(self.root)
        self.dataset_manager_window = win
        self.dataset_manager_filter = tag_filter
        title_suffix = f" — {self._format_tag_display(tag_filter)}" if tag_filter else ""
        win.title(f"Data Manager — Audio Library{title_suffix}")
        self._fit_toplevel_to_screen(win, 1520, 860, min_width=1050, min_height=620)
        win.minsize(1050, 620)
        win.transient(self.root)
        try:
            win.state("zoomed")
        except Exception:
            pass
        body, _canvas, _vbar, _hbar = self._make_scrollable_body(win, min_width=1050)

        groups_frame = ttk.LabelFrame(
            body,
            text=(f"Audio bulks in {self._format_tag_display(tag_filter)} + sub-tags" if tag_filter else "Audio bulks"),
        )
        groups_frame.pack(side="left", fill="y", padx=(12, 6), pady=12)
        groups_frame.configure(width=330)
        groups_frame.pack_propagate(False)

        details = ttk.Frame(body)
        details.pack(side="left", fill="both", expand=True, padx=(6, 12), pady=12)

        bulk_tree = ttk.Treeview(groups_frame, columns=("count", "tags"), show="tree headings", selectmode="browse")
        bulk_tree.heading("#0", text="Bulk")
        bulk_tree.heading("count", text="Count")
        bulk_tree.heading("tags", text="Tags")
        bulk_tree.column("#0", width=170, anchor="w")
        bulk_tree.column("count", width=60, anchor="center")
        bulk_tree.column("tags", width=190, anchor="w")
        bsy = ttk.Scrollbar(groups_frame, orient="vertical", command=bulk_tree.yview)
        bulk_tree.configure(yscrollcommand=bsy.set)
        bulk_tree.pack(side="left", fill="both", expand=True)
        bsy.pack(side="right", fill="y")

        top = ttk.Frame(details)
        top.pack(fill="x", pady=(0, 8))
        bulk_title = tk.StringVar(value="Loading dataset index...")
        bulk_summary = tk.StringVar(value="")
        ttk.Label(top, textvariable=bulk_title, font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(top, textvariable=bulk_summary, wraplength=900).pack(anchor="w", pady=(2, 0))

        files_frame = ttk.LabelFrame(details, text="Recordings — numbered; icon columns for quick actions")
        files_frame.pack(fill="both", expand=True)
        file_tree = ttk.Treeview(
            files_frame,
            columns=("name", "tag", "affiliation", "original", "play", "edit", "wave", "delete"),
            show="headings",
            selectmode="extended",
        )
        headings = {
            "name": "Recording", "tag": "Tag path", "affiliation": "Affiliation", "original": "Original filename",
            "play": "▶", "edit": "✎", "wave": "∿", "delete": "×",
        }
        widths = {
            "name": 285, "tag": 280, "affiliation": 145, "original": 310,
            "play": 42, "edit": 42, "wave": 42, "delete": 42,
        }
        for col, title in headings.items():
            file_tree.heading(col, text=title)
            file_tree.column(col, width=widths[col], anchor="center" if col in ("play", "edit", "wave", "delete") else "w")
        fsy = ttk.Scrollbar(files_frame, orient="vertical", command=file_tree.yview)
        fsx = ttk.Scrollbar(files_frame, orient="horizontal", command=file_tree.xview)
        file_tree.configure(yscrollcommand=fsy.set, xscrollcommand=fsx.set)
        file_tree.grid(row=0, column=0, sticky="nsew")
        fsy.grid(row=0, column=1, sticky="ns")
        fsx.grid(row=1, column=0, sticky="ew")
        files_frame.rowconfigure(0, weight=1)
        files_frame.columnconfigure(0, weight=1)

        editor = ttk.LabelFrame(details, text="Edit / re-tag selected recording(s)")
        editor.pack(fill="x", pady=8)
        target_display_var = tk.StringVar(value="")
        target_custom_var = tk.StringVar(value="")
        affiliation_var = tk.StringVar(value="unspecified")
        tag_entries = self._tag_ui_entries()
        tag_display_to_path = {display: path for path, display in tag_entries}
        ttk.Label(editor, text="Tag").grid(row=0, column=0, padx=8, pady=7, sticky="w")
        tag_combo = ttk.Combobox(
            editor, textvariable=target_display_var,
            values=[d for _, d in tag_entries] + ["Custom path..."], state="readonly", width=42,
        )
        tag_combo.grid(row=0, column=1, padx=8, pady=7, sticky="w")
        ttk.Label(editor, text="Custom path").grid(row=0, column=2, padx=8, pady=7, sticky="e")
        ttk.Entry(editor, textvariable=target_custom_var, width=34).grid(row=0, column=3, padx=8, pady=7, sticky="w")
        ttk.Label(editor, text="Affiliation").grid(row=1, column=0, padx=8, pady=7, sticky="w")
        ttk.Combobox(editor, textvariable=affiliation_var, values=AFFILIATIONS, state="readonly", width=20).grid(row=1, column=1, padx=8, pady=7, sticky="w")

        pager = ttk.Frame(details)
        pager.pack(fill="x", pady=(0, 4))
        page_var = tk.StringVar(value="Page 0 / 0")
        ttk.Button(pager, text="◀ PREV PAGE", command=lambda: change_page(-1)).pack(side="left", padx=3)
        ttk.Button(pager, text="NEXT PAGE ▶", command=lambda: change_page(1)).pack(side="left", padx=3)
        ttk.Label(pager, textvariable=page_var).pack(side="left", padx=10)
        ttk.Label(pager, text="200 recordings per page to keep large datasets responsive.", foreground="#555").pack(side="right", padx=5)

        toolbar1 = ttk.Frame(details)
        toolbar1.pack(fill="x", pady=(0, 3))
        toolbar2 = ttk.Frame(details)
        toolbar2.pack(fill="x", pady=(0, 3))
        status_var = tk.StringVar(value="Starting...")
        playing_var = tk.StringVar(value="Not playing")
        ttk.Label(toolbar1, textvariable=playing_var).pack(side="left", fill="x", expand=True)
        ttk.Button(toolbar1, text="SELECT PAGE", command=lambda: file_tree.selection_set(file_tree.get_children())).pack(side="left", padx=3)
        ttk.Button(toolbar1, text="PLAY", command=lambda: play_selected_one()).pack(side="left", padx=3)
        ttk.Button(toolbar1, text="PLAY ALL", command=lambda: play_all()).pack(side="left", padx=3)
        ttk.Button(toolbar1, text="⏸ PAUSE", command=self.pause_playback).pack(side="left", padx=3)
        ttk.Button(toolbar1, text="↻ RESUME", command=self.resume_playback).pack(side="left", padx=3)
        ttk.Button(toolbar1, text="■ STOP", command=lambda: stop_current_playback()).pack(side="left", padx=3)

        toolbar2_buttons = ttk.Frame(toolbar2)
        toolbar2_buttons.pack(side="left")
        ttk.Button(toolbar2_buttons, text="EDIT / RE-TAG", command=lambda: apply_changes()).pack(side="left", padx=3)
        ttk.Button(toolbar2_buttons, text="∿ WAVE EDIT", command=lambda: wave_edit_selected()).pack(side="left", padx=3)
        ttk.Button(toolbar2_buttons, text="× DELETE", command=lambda: delete_selected()).pack(side="left", padx=3)
        ttk.Button(toolbar2_buttons, text="TAG MANAGER", command=self.open_tag_manager).pack(side="left", padx=3)
        ttk.Button(toolbar2_buttons, text="REFRESH", command=lambda: refresh()).pack(side="left", padx=3)
        ttk.Label(toolbar2, textvariable=status_var, foreground="#555").pack(side="left", padx=12, fill="x", expand=True)
        ttk.Label(toolbar2, text="Tip: use the horizontal bar under Recordings when columns extend past the window.", foreground="#555").pack(side="left", padx=8)

        state = {
            "groups": [], "group": None, "group_records": [], "item_map": {},
            "page": 0, "page_size": 200, "load_token": 0, "group_token": 0,
            "play_thread": None, "play_token": 0,
        }
        stop_play = threading.Event()

        def close():
            state["play_token"] += 1
            stop_play.set()
            self.stop_playback()
            thread = state.get("play_thread")
            if thread and thread.is_alive() and threading.current_thread() is not thread:
                thread.join(timeout=0.5)
            try:
                if win.winfo_exists():
                    win.destroy()
            except Exception:
                pass
            self.dataset_manager_window = None

        ttk.Button(toolbar2, text="CLOSE", command=close).pack(side="right", padx=3)
        win.protocol("WM_DELETE_WINDOW", close)

        def safe_after(fn):
            try:
                if win.winfo_exists():
                    win.after(0, fn)
            except Exception:
                pass

        def selected_tag():
            display = target_display_var.get().strip()
            if display == "Custom path...":
                return target_custom_var.get().strip()
            return tag_display_to_path.get(display, "")

        def render_page():
            group = state.get("group")
            records = state.get("group_records", [])
            file_tree.delete(*file_tree.get_children())
            state["item_map"] = {}
            if not group:
                page_var.set("Page 0 / 0")
                return
            total = len(records)
            pages = max(1, math.ceil(total / state["page_size"]))
            state["page"] = max(0, min(state["page"], pages - 1))
            start = state["page"] * state["page_size"]
            end = min(total, start + state["page_size"])
            for idx, record in enumerate(records[start:end], start=start + 1):
                p = Path(record["path"])
                item = file_tree.insert("", "end", values=(
                    f"{idx}. {p.name}", self._format_tag_display(record["tag_path"]),
                    record["affiliation"], record["original_name"], "▶", "✎", "∿", "×",
                ))
                state["item_map"][item] = record
            page_var.set(f"Page {state['page'] + 1} / {pages}   •   {total:,} recording(s)")
            status_var.set(f"Showing {start + 1:,}–{end:,} of {total:,}.")

        def change_page(delta):
            total = len(state.get("group_records", []))
            pages = max(1, math.ceil(total / state["page_size"]))
            state["page"] = max(0, min(state["page"] + int(delta), pages - 1))
            render_page()

        def refresh():
            state["load_token"] += 1
            token = state["load_token"]
            state["group_token"] += 1
            previous = state.get("group", {}).get("batch_id") if state.get("group") else None
            bulk_tree.delete(*bulk_tree.get_children())
            state["groups"] = []
            state["group"] = None
            state["group_records"] = []
            state["item_map"] = {}
            file_tree.delete(*file_tree.get_children())
            bulk_title.set("Loading dataset index…")
            bulk_summary.set("The first load builds a persistent index. Later opens are much faster.")
            status_var.set("Loading dataset in background…")

            def worker():
                try:
                    count = ensure_dataset_index()
                    groups = list_dataset_groups(tag_filter)
                    safe_after(lambda: finish_groups(token, groups, count, previous))
                except Exception as exc:
                    err = str(exc)
                    safe_after(lambda: messagebox.showerror("Dataset load failed", err, parent=win))
                    safe_after(lambda: status_var.set("Dataset load failed."))

            threading.Thread(target=worker, daemon=True).start()

        def finish_groups(token, groups, count, previous):
            if token != state["load_token"]:
                return
            state["groups"] = groups
            state["group_items"] = {}
            for group in groups:
                tags_text = ", ".join(self._format_tag_display(x) for x in group["tags"][:3])
                if len(group["tags"]) > 3:
                    tags_text += f" +{len(group['tags']) - 3}"
                item = bulk_tree.insert("", "end", values=(group["count"], tags_text), text=group["name"])
                state["group_items"][item] = group
            target_item = next((item for item, group in state["group_items"].items() if group["batch_id"] == previous), None)
            if target_item is None and state["group_items"]:
                target_item = next(iter(state["group_items"]))
            if target_item:
                bulk_tree.selection_set(target_item)
                bulk_tree.see(target_item)
                load_group(state["group_items"][target_item])
            else:
                bulk_title.set("No recordings in this view")
                bulk_summary.set(
                    f"No finalized recordings found in {self._format_tag_display(tag_filter)} or its sub-tags." if tag_filter else "No finalized recordings yet."
                )
                status_var.set(f"Dataset ready • {count:,} indexed recording(s).")

        def load_group(group):
            state["group"] = group
            state["page"] = 0
            state["group_token"] += 1
            token = state["group_token"]
            file_tree.delete(*file_tree.get_children())
            state["item_map"] = {}
            bulk_title.set(group["name"])
            aff_text = ", ".join(group["affiliations"]) or "unspecified"
            scope = f" • Filter: {self._format_tag_display(tag_filter)} + sub-tags" if tag_filter else ""
            bulk_summary.set(f"{group['count']:,} recording(s) • {len(group['tags']):,} tag group(s) • affiliation: {aff_text}{scope}")
            status_var.set("Loading selected bulk…")

            def worker():
                try:
                    records = list_group_recordings(group["batch_id"], tag_filter)
                    safe_after(lambda: finish_group_records(token, group, records))
                except Exception as exc:
                    err = str(exc)
                    safe_after(lambda: messagebox.showerror("Bulk load failed", err, parent=win))

            threading.Thread(target=worker, daemon=True).start()

        def finish_group_records(token, group, records):
            if token != state["group_token"]:
                return
            state["group_records"] = records
            render_page()

        def on_bulk_select(_e=None):
            sel = bulk_tree.selection()
            if not sel:
                return
            group = state.get("group_items", {}).get(sel[0])
            if group:
                load_group(group)

        def on_files_select(_e=None):
            sel = file_tree.selection()
            if not sel:
                return
            record = state["item_map"].get(sel[0])
            if not record:
                return
            tag = record["tag_path"]
            display = next((d for p, d in tag_entries if p == tag), None)
            if display:
                target_display_var.set(display)
                target_custom_var.set("")
            else:
                target_display_var.set("Custom path...")
                target_custom_var.set(tag)
            affiliation_var.set(record["affiliation"] or "unspecified")
            status_var.set(f"Selected {len(sel):,} recording(s).")

        def apply_changes():
            sel = file_tree.selection()
            if not sel:
                messagebox.showwarning("Nothing selected", "Select one or more recordings first.", parent=win)
                return
            target = selected_tag()
            if not target:
                messagebox.showwarning("Tag required", "Choose an existing tag or enter a custom tag path.", parent=win)
                return
            affiliation = affiliation_var.get() or "unspecified"
            records = [state["item_map"].get(x) for x in sel]
            records = [r for r in records if r]
            status_var.set("Applying recording edits…")

            def worker():
                try:
                    ensure_tag_path(target, affiliation=affiliation)
                    from recorder import update_dataset_recording
                    changed = 0
                    errors = []
                    for record in records:
                        try:
                            update_dataset_recording(record["path"], target, affiliation)
                            changed += 1
                        except Exception as exc:
                            errors.append(f"{Path(record['path']).name}: {exc}")
                    safe_after(lambda: finish_recording_edit(changed, errors))
                except Exception as exc:
                    err = str(exc)
                    safe_after(lambda: messagebox.showerror("Bulk edit failed", err, parent=win))
                    safe_after(lambda: status_var.set("Bulk edit failed."))

            threading.Thread(target=worker, daemon=True).start()

        def finish_recording_edit(changed, errors):
            if errors:
                self._show_import_errors(errors, parent=win)
            status_var.set(f"Updated {changed:,} recording(s).")
            refresh()

        def delete_selected():
            sel = file_tree.selection()
            if not sel:
                messagebox.showwarning("Nothing selected", "Select recordings to delete.", parent=win)
                return
            if not messagebox.askyesno("Delete recordings", f"Permanently delete {len(sel):,} selected recording(s)?", parent=win):
                return
            stop_current_playback()
            from recorder import delete_dataset_recording
            records = [state["item_map"].get(x) for x in sel]
            records = [r for r in records if r]
            status_var.set("Deleting selected recordings…")

            def worker():
                errors, deleted = [], 0
                for record in records:
                    try:
                        delete_dataset_recording(record["path"])
                        deleted += 1
                    except Exception as exc:
                        errors.append(f"{Path(record['path']).name}: {exc}")
                safe_after(lambda: finish_delete(deleted, errors))

            threading.Thread(target=worker, daemon=True).start()

        def finish_delete(deleted, errors):
            if errors:
                self._show_import_errors(errors, parent=win)
            status_var.set(f"Deleted {deleted:,} recording(s).")
            refresh()

        def get_selected_records():
            return [state["item_map"][x] for x in file_tree.selection() if x in state["item_map"]]

        def stop_current_playback():
            state["play_token"] += 1
            stop_play.set()
            self.stop_playback()
            playing_var.set("Not playing")
            status_var.set("Playback stopped.")

        def start_paths(paths):
            paths = [Path(p) for p in paths if Path(p).exists()]
            if not paths:
                messagebox.showinfo("Playback", "No recordings are available.", parent=win)
                return
            old_thread = state.get("play_thread")
            state["play_token"] += 1
            my_token = state["play_token"]
            stop_play.set()
            self.stop_playback()
            if old_thread and old_thread.is_alive() and threading.current_thread() is not old_thread:
                old_thread.join(timeout=0.5)
            stop_play.clear()

            def worker():
                temp_paths = []
                try:
                    import pygame
                    gain_percent = float(self.playback_volume.get())
                    total = len(paths)
                    with self._playback_lock:
                        self._playback_mode = "dataset_all" if total > 1 else "dataset_single"
                    for index, path in enumerate(paths, start=1):
                        if stop_play.is_set() or state["play_token"] != my_token or not path.exists():
                            break
                        tmp = self._make_amplified_copy(path, gain_percent)
                        temp_paths.append(tmp)
                        self._playback_temp = tmp
                        with self._playback_lock:
                            self._playback_current_path = path
                            self._playback_paused = False
                        pygame.mixer.init()
                        pygame.mixer.music.load(tmp)
                        pygame.mixer.music.set_volume(1.0)
                        pygame.mixer.music.play()
                        safe_after(lambda i=index, n=total, name=path.name: playing_var.set(f"Playing {i}/{n}: {name}"))
                        while stop_play.is_set() is False and state["play_token"] == my_token and pygame.mixer.music.get_busy():
                            time.sleep(0.05)
                        if state["play_token"] != my_token or stop_play.is_set():
                            break
                        self._pygame_stop()
                        try:
                            Path(tmp).unlink(missing_ok=True)
                        except Exception:
                            pass
                        if self._playback_temp == tmp:
                            self._playback_temp = None
                    safe_after(lambda: status_var.set("Playback finished / stopped."))
                except Exception as exc:
                    err = str(exc)
                    if state["play_token"] == my_token:
                        safe_after(lambda msg=err: messagebox.showerror("Dataset playback error", msg, parent=win))
                finally:
                    if state["play_token"] == my_token:
                        self._pygame_stop()
                        with self._playback_lock:
                            self._playback_mode = None
                            self._playback_paused = False
                            self._playback_current_path = None
                        if self._playback_temp:
                            try:
                                Path(self._playback_temp).unlink(missing_ok=True)
                            except Exception:
                                pass
                            self._playback_temp = None
                        safe_after(lambda: playing_var.set("Not playing"))
                    for tmp in temp_paths:
                        try:
                            Path(tmp).unlink(missing_ok=True)
                        except Exception:
                            pass

            state["play_thread"] = threading.Thread(target=worker, daemon=True)
            state["play_thread"].start()

        def play_selected_one():
            selected = get_selected_records()
            if not selected:
                messagebox.showwarning("Nothing selected", "Select a recording first.", parent=win)
                return
            start_paths([selected[0]["path"]])

        def play_all():
            selected = get_selected_records()
            if selected:
                start_paths([r["path"] for r in selected])
                return
            group = state.get("group")
            if group and state.get("group_records"):
                start_paths([x["path"] for x in state["group_records"]])
                return
            messagebox.showinfo("Play all", "Select a bulk or one or more recordings first.", parent=win)

        def wave_edit_record(record):
            if not record:
                return
            stop_current_playback()
            def saved(_path):
                safe_after(refresh)
            open_wave_editor(win, self, record["path"], on_saved=saved)

        def wave_edit_selected():
            selected = get_selected_records()
            if not selected:
                messagebox.showwarning("Nothing selected", "Select one recording for Wave Edit.", parent=win)
                return
            if len(selected) > 1:
                messagebox.showinfo("Wave Edit", "Wave Edit opens one recording at a time.", parent=win)
                return
            wave_edit_record(selected[0])

        def retag_one(record):
            for item, current in state["item_map"].items():
                if current["path"] == record["path"]:
                    file_tree.selection_set(item)
                    file_tree.focus(item)
                    on_files_select()
                    break

        def file_action_click(event):
            row = file_tree.identify_row(event.y)
            col = file_tree.identify_column(event.x)
            action_map = {"#5": "play", "#6": "edit", "#7": "wave", "#8": "delete"}
            action = action_map.get(col)
            if not row or not action:
                return
            file_tree.selection_set(row)
            file_tree.focus(row)
            record = state["item_map"].get(row)
            if not record:
                return
            if action == "play":
                start_paths([record["path"]])
            elif action == "edit":
                retag_one(record)
            elif action == "wave":
                wave_edit_record(record)
            elif action == "delete":
                if messagebox.askyesno("Delete recording", f"Delete {Path(record['path']).name}?", parent=win):
                    stop_current_playback()
                    from recorder import delete_dataset_recording
                    try:
                        delete_dataset_recording(record["path"])
                        status_var.set(f"Deleted: {Path(record['path']).name}")
                        refresh()
                    except Exception as exc:
                        messagebox.showerror("Delete failed", str(exc), parent=win)
            return "break"

        bulk_tree.bind("<<TreeviewSelect>>", on_bulk_select)
        bulk_tree.bind("<Double-1>", lambda _e: play_all())
        file_tree.bind("<<TreeviewSelect>>", on_files_select)
        file_tree.bind("<Button-1>", file_action_click, add="+")
        file_tree.bind("<Double-1>", lambda _e: play_selected_one())
        tag_combo.bind("<<ComboboxSelected>>", lambda _e: target_custom_var.set("") if target_display_var.get() != "Custom path..." else None)

        refresh()

    def open_tag_manager(self):
        """Hierarchical tag editor with staged changes, undo/redo and visual drag/drop."""
        win = tk.Toplevel(self.root)
        win.title("Tag Manager — Categories, Sub-tags & Move")
        self._fit_toplevel_to_screen(win, 1180, 800, min_width=820, min_height=520)
        win.minsize(940, 600)
        win.transient(self.root)
        try:
            win.state("zoomed")
        except Exception:
            pass
        body, _canvas, _vbar, _hbar = self._make_scrollable_body(win, min_width=820)

        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True, padx=(14, 7), pady=14)

        # The selected-tag controls used to extend below the visible window on
        # high-DPI/small screens. Keep the whole editor reachable with a scrollbar.
        right_host = ttk.Frame(body, width=360)
        right_host.pack(side="right", fill="y", padx=(7, 14), pady=14)
        right_host.pack_propagate(False)
        right_canvas = tk.Canvas(right_host, highlightthickness=0, borderwidth=0)
        right_scroll = ttk.Scrollbar(right_host, orient="vertical", command=right_canvas.yview)
        right_canvas.configure(yscrollcommand=right_scroll.set)
        right_scroll.pack(side="right", fill="y")
        right_canvas.pack(side="left", fill="both", expand=True)
        right = ttk.LabelFrame(right_canvas, text="Selected tag(s)", width=330)
        right_window_id = right_canvas.create_window((0, 0), window=right, anchor="nw")

        def resize_right_panel(_event=None):
            try:
                right_canvas.configure(scrollregion=right_canvas.bbox("all"))
                right_canvas.itemconfigure(right_window_id, width=max(315, right_canvas.winfo_width() - 2))
            except Exception:
                pass

        right.bind("<Configure>", resize_right_panel)
        right_canvas.bind("<Configure>", resize_right_panel)
        def right_wheel(event):
            try:
                right_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            except Exception:
                pass
        right_canvas.bind("<MouseWheel>", right_wheel, add="+")

        topbar = ttk.Frame(left)
        topbar.pack(fill="x", pady=(0, 8))
        ttk.Label(topbar, text="Changes are staged — nothing is permanent until CONFIRM CHANGES.", foreground="#6b4e00").pack(side="left")

        tree = ttk.Treeview(left, columns=("affiliation",), show="tree headings", selectmode="extended")
        tree.heading("#0", text="Tag hierarchy")
        tree.heading("affiliation", text="Affiliation")
        tree.column("#0", width=500)
        tree.column("affiliation", width=180)
        scroll = ttk.Scrollbar(left, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        drag_indicator_var = tk.StringVar(value="DRAG: select tag(s), then drag onto a tag or ROOT.")
        drag_indicator = tk.Label(left, textvariable=drag_indicator_var, anchor="w", relief="groove", padx=8, pady=5)
        drag_indicator.pack(fill="x", pady=(7, 0))

        hint = ttk.Label(
            left,
            text="Mouse/Shift-click/Ctrl-click to select multiple tags. Drag shows the target while moving. Drop on a tag to make the selection its children; drop on empty space for ROOT.",
            wraplength=700, foreground="#555",
        )
        hint.pack(anchor="w", pady=(7, 0))

        name_var = tk.StringVar()
        affiliation_var = tk.StringVar(value="unspecified")
        selection_var = tk.StringVar(value="No tag selected")
        status_var = tk.StringVar(value="Ready")
        ttk.Label(right, textvariable=selection_var, wraplength=290, font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=12, pady=(14, 10))
        ttk.Label(right, text="Tag name").pack(anchor="w", padx=12, pady=(0, 4))
        ttk.Entry(right, textvariable=name_var, width=30).pack(padx=12, pady=(0, 10))
        ttk.Label(right, text="Affiliation").pack(anchor="w", padx=12, pady=(4, 4))
        ttk.Combobox(right, textvariable=affiliation_var, values=AFFILIATIONS, state="readonly", width=27).pack(padx=12, pady=(0, 12))

        committed_data = deepcopy(get_tag_map())
        working_data = deepcopy(committed_data)
        pending_path_map = {p: p for p in committed_data}
        undo_stack = []
        redo_stack = []
        item_to_path = {}
        path_to_item = {}
        drag_state = {
            "item": None,
            "moved": False,
            "start_x": 0,
            "start_y": 0,
            "target_item": None,
            "selected_paths": [],
        }

        def is_dirty():
            return working_data != committed_data

        def update_action_states():
            dirty = is_dirty()
            undo_btn.configure(state="normal" if undo_stack else "disabled")
            redo_btn.configure(state="normal" if redo_stack else "disabled")
            confirm_btn.configure(state="normal" if dirty else "disabled")
            cancel_btn.configure(state="normal" if dirty else "disabled")

        def snapshot():
            undo_stack.append((deepcopy(working_data), deepcopy(pending_path_map)))
            if len(undo_stack) > 40:
                undo_stack.pop(0)
            redo_stack.clear()

        def restore_snapshot(snapshot_value):
            nonlocal working_data, pending_path_map
            data, mapping = snapshot_value
            working_data = deepcopy(data)
            pending_path_map = deepcopy(mapping)
            populate()
            update_action_states()

        def selected_values():
            return [item_to_path[x] for x in tree.selection() if x in item_to_path]

        def populate(select_paths=None):
            tree.delete(*tree.get_children())
            item_to_path.clear()
            path_to_item.clear()
            nodes = {}
            for path in sorted(working_data.keys(), key=lambda x: (x.count("/"), x)):
                parent = working_data[path].get("parent")
                parent_item = nodes.get(parent, "")
                item = tree.insert(
                    parent_item, "end",
                    text=path.split("/")[-1].replace("_", " ").title(),
                    values=(working_data[path].get("affiliation", "unspecified"),), open=True,
                )
                nodes[path] = item
                item_to_path[item] = path
                path_to_item[path] = item
            if select_paths:
                valid = [path_to_item[p] for p in select_paths if p in path_to_item]
                if valid:
                    tree.selection_set(valid)
                    tree.see(valid[0])
            choose_selected()
            update_action_states()

        def choose_selected(_event=None):
            paths = selected_values()
            if not paths:
                selection_var.set("No tag selected")
                name_var.set("")
                affiliation_var.set("unspecified")
                return
            if len(paths) == 1:
                path = paths[0]
                selection_var.set(self._format_tag_display(path))
                name_var.set(path.split("/")[-1].replace("_", " ").title())
                affiliation_var.set(working_data.get(path, {}).get("affiliation", "unspecified"))
                status_var.set("1 tag selected. Edit, move, or drag it.")
            else:
                selection_var.set(f"{len(paths)} tags selected")
                name_var.set("")
                first_aff = working_data.get(paths[0], {}).get("affiliation", "unspecified")
                affiliation_var.set(first_aff if all(working_data.get(p, {}).get("affiliation", "unspecified") == first_aff for p in paths) else "unspecified")
                status_var.set(f"{len(paths)} tags selected. Move or drag them together.")

        def add_root():
            try:
                snapshot()
                path = add_tag_to_map(working_data, name_var.get(), None, affiliation_var.get())
                populate([path])
                status_var.set(f"Staged new root tag: {self._format_tag_display(path)}")
            except Exception as exc:
                if undo_stack:
                    undo_stack.pop()
                messagebox.showerror("Add tag", str(exc), parent=win)
                update_action_states()

        def add_child():
            paths = selected_values()
            if len(paths) != 1:
                messagebox.showwarning("Select one parent", "Select exactly one existing tag first.", parent=win)
                return
            try:
                snapshot()
                path = add_tag_to_map(working_data, name_var.get(), paths[0], affiliation_var.get())
                populate([path])
                status_var.set(f"Staged new sub-tag: {self._format_tag_display(path)}")
            except Exception as exc:
                if undo_stack:
                    undo_stack.pop()
                messagebox.showerror("Add sub-tag", str(exc), parent=win)
                update_action_states()

        def rename_selected():
            paths = selected_values()
            if len(paths) != 1:
                messagebox.showwarning("Select one tag", "Select exactly one tag to rename.", parent=win)
                return
            try:
                snapshot()
                mapping = rename_tag_in_map(working_data, paths[0], name_var.get())
                for original, current in list(pending_path_map.items()):
                    pending_path_map[original] = mapping.get(current, current)
                new_path = mapping.get(paths[0], paths[0])
                populate([new_path])
                status_var.set(f"Staged rename: {self._format_tag_display(new_path)}")
            except Exception as exc:
                undo_stack.pop()
                messagebox.showerror("Rename tag", str(exc), parent=win)
                update_action_states()

        def set_affiliation():
            paths = selected_values()
            if not paths:
                messagebox.showwarning("Select tag", "Select one or more tags first.", parent=win)
                return
            try:
                snapshot()
                set_tag_affiliation_in_map(working_data, paths, affiliation_var.get())
                populate(paths)
                status_var.set(f"Staged affiliation update for {len(paths)} tag(s).")
            except Exception as exc:
                undo_stack.pop()
                messagebox.showerror("Update tag", str(exc), parent=win)
                update_action_states()

        def remove_selected():
            paths = selected_values()
            if not paths:
                messagebox.showwarning("Select tag", "Select one or more tags first.", parent=win)
                return
            roots = []
            for path in sorted(paths, key=lambda x: (x.count("/"), x)):
                if not any(path == root or path.startswith(root + "/") for root in roots):
                    roots.append(path)
            snapshot()
            try:
                total = sum(delete_tag_from_map(working_data, path) for path in roots)
                populate()
                status_var.set(f"Staged deletion of {total} tag node(s). Recordings are not deleted.")
            except Exception as exc:
                undo_stack.pop()
                messagebox.showerror("Delete tag", str(exc), parent=win)
                update_action_states()

        def compose_pending_mapping(mapping):
            for original, current in list(pending_path_map.items()):
                pending_path_map[original] = mapping.get(current, current)

        def stage_move(new_parent, paths=None):
            # Capture the selection explicitly. This is important for drag/drop because
            # Tkinter's Treeview class binding can change the visual selection during B1
            # before ButtonRelease is processed.
            paths = list(paths) if paths is not None else selected_values()
            if not paths:
                messagebox.showwarning("Select tag", "Select one or more tags first.", parent=win)
                return
            snapshot()
            try:
                mapping = move_tags_in_map(working_data, paths, new_parent)
                compose_pending_mapping(mapping)
                new_roots = []
                roots = []
                for path in sorted(paths, key=lambda x: (x.count("/"), x)):
                    if not any(path == root or path.startswith(root + "/") for root in roots):
                        roots.append(path)
                for root in roots:
                    if root in mapping:
                        new_roots.append(mapping[root])
                populate(new_roots)
                status_var.set(f"Staged move of {len(roots)} tag(s). Drop was instant; changes are pending confirmation.")
            except Exception as exc:
                if undo_stack:
                    undo_stack.pop()
                messagebox.showerror("Move tags", str(exc), parent=win)
                update_action_states()

        def choose_move_target():
            # Freeze the selected paths before opening the modal dialog.
            paths = list(selected_values())
            if not paths:
                messagebox.showwarning("Select tag", "Select one or more tags first.", parent=win)
                return
            dlg = tk.Toplevel(win)
            dlg.title("Move Tag(s)")
            self._fit_toplevel_to_screen(dlg, 580, 320, min_width=480, min_height=260)
            dlg.minsize(440, 240)
            dlg.transient(win)
            dlg.grab_set()
            ttk.Label(dlg, text=f"Move {len(paths)} selected tag(s) to:", font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=16, pady=(16, 8))
            target_var = tk.StringVar(value="<ROOT>")
            path_choices = {" > ".join(x.replace("_", " ").title() for x in p.split("/")): p for p in working_data}
            values = ["<ROOT>"] + [d for d, p in path_choices.items() if p not in paths and not any(p == x or p.startswith(x + "/") for x in paths)]
            combo = ttk.Combobox(dlg, textvariable=target_var, values=values, state="readonly", width=60)
            combo.pack(fill="x", padx=16, pady=8)
            ttk.Label(dlg, text="Choose ROOT or any valid existing tag. This only stages the change.", foreground="#555").pack(anchor="w", padx=16, pady=(2, 12))
            actions = ttk.Frame(dlg); actions.pack(fill="x", padx=16, pady=8)
            def do_move():
                choice = target_var.get().strip()
                parent = None if choice == "<ROOT>" else path_choices.get(choice)
                if choice != "<ROOT>" and not parent:
                    messagebox.showerror("Move tags", "Invalid destination tag.", parent=dlg)
                    return
                dlg.destroy()
                stage_move(parent, paths=paths)
            ttk.Button(actions, text="STAGE MOVE", command=do_move).pack(side="right", padx=4)
            ttk.Button(actions, text="CANCEL", command=dlg.destroy).pack(side="right", padx=4)

        def undo():
            if not undo_stack:
                return
            redo_stack.append((deepcopy(working_data), deepcopy(pending_path_map)))
            restore_snapshot(undo_stack.pop())
            status_var.set("Undid last staged change.")

        def redo():
            if not redo_stack:
                return
            undo_stack.append((deepcopy(working_data), deepcopy(pending_path_map)))
            restore_snapshot(redo_stack.pop())
            status_var.set("Redid staged change.")

        def sync_dataset_moves(mapping):
            if not mapping:
                return 0, []
            from recorder import update_dataset_recording
            try:
                records = list_dataset_recordings_matching_mapping(mapping)
            except Exception:
                records = list_dataset_recordings()
            changed, errors = 0, []
            for record in records:
                old_tag = str(record.get("tag_path") or "").strip(" /")
                candidates = [k for k in mapping if old_tag == k or old_tag.startswith(k + "/")]
                if not candidates:
                    continue
                old_root = max(candidates, key=len)
                new_tag = mapping[old_root] + old_tag[len(old_root):]
                try:
                    update_dataset_recording(record["path"], new_tag, record.get("affiliation") or "unspecified")
                    changed += 1
                except Exception as exc:
                    errors.append(f"{Path(record['path']).name}: {exc}")
            return changed, errors

        def confirm_changes():
            if not is_dirty():
                status_var.set("No pending changes.")
                return
            save_copy = deepcopy(working_data)
            mapping = {old: current for old, current in pending_path_map.items() if old != current and current in working_data}
            try:
                save_tag_map(save_copy)
            except Exception as exc:
                messagebox.showerror("Confirm changes", str(exc), parent=win)
                return
            nonlocal committed_data
            committed_data = deepcopy(save_copy)
            undo_stack.clear(); redo_stack.clear()
            update_action_states()
            status_var.set("Tag changes saved. Updating existing recording paths in background…")
            def worker():
                changed, errors = sync_dataset_moves(mapping)
                def finish():
                    msg = f"Confirmed changes. Updated {changed:,} existing recording(s)."
                    status_var.set(msg)
                    if errors:
                        self._show_import_errors(["Some recordings could not be synchronized:"] + errors, parent=win)
                try:
                    win.after(0, finish)
                except Exception:
                    pass
            threading.Thread(target=worker, daemon=True).start()

        def cancel_changes():
            nonlocal working_data, pending_path_map
            working_data = deepcopy(committed_data)
            pending_path_map = {p: p for p in committed_data}
            undo_stack.clear(); redo_stack.clear()
            populate()
            status_var.set("Pending changes discarded.")

        def close():
            if is_dirty():
                answer = messagebox.askyesnocancel(
                    "Unconfirmed tag changes",
                    "You have staged tag changes.\n\nYes = CONFIRM CHANGES\nNo = discard changes\nCancel = keep editing",
                    parent=win,
                )
                if answer is None:
                    return
                if answer:
                    confirm_changes()
                    # Keep the window open so the background synchronization status can be seen.
                    return
            try:
                win.destroy()
            except Exception:
                pass

        def begin_drag(event):
            item = tree.identify_row(event.y)
            current = selected_values()
            clicked_path = item_to_path.get(item) if item else None
            # Capture the complete selection BEFORE Tkinter's built-in Treeview mouse
            # binding can collapse a multi-selection to the clicked row.
            if clicked_path and clicked_path in current:
                drag_paths = list(current)
            elif clicked_path:
                drag_paths = [clicked_path]
            else:
                drag_paths = list(current)
            drag_state["item"] = item or None
            drag_state["moved"] = False
            drag_state["start_x"] = event.x
            drag_state["start_y"] = event.y
            drag_state["target_item"] = None
            drag_state["selected_paths"] = drag_paths
            tree.tag_configure("drop_target", background="#dbeafe")
            tree.configure(cursor="hand2")

        def clear_drag_target():
            old = drag_state.get("target_item")
            if old and tree.exists(old):
                tree.item(old, tags=())
            drag_state["target_item"] = None

        def drag_motion(event):
            dx = abs(event.x - drag_state.get("start_x", event.x))
            dy = abs(event.y - drag_state.get("start_y", event.y))
            if dx + dy < 8:
                return
            drag_state["moved"] = True
            clear_drag_target()
            item = tree.identify_row(event.y)
            if not item:
                drag_indicator_var.set(f"DRAGGING {len(drag_state.get("selected_paths") or []) or 1} TAG(S) → ROOT (release here)")
                return
            target = item_to_path.get(item)
            if target:
                tree.item(item, tags=("drop_target",))
                drag_state["target_item"] = item
                count = len(drag_state.get("selected_paths") or []) or 1
                drag_indicator_var.set(f"DRAGGING {count} TAG(S) → {self._format_tag_display(target)}")

        def end_drag(event):
            was_drag = drag_state.get("moved")
            target_item = tree.identify_row(event.y)
            new_parent = item_to_path.get(target_item) if target_item else None
            clear_drag_target()
            tree.configure(cursor="")
            drag_paths = list(drag_state.get("selected_paths") or [])
            drag_state["item"] = None
            drag_state["moved"] = False
            drag_state["selected_paths"] = []
            drag_indicator_var.set("DRAG: select tag(s), then drag onto a tag or ROOT.")
            if was_drag and drag_paths:
                stage_move(new_parent, paths=drag_paths)

        tree.bind("<<TreeviewSelect>>", choose_selected)
        tree.bind("<ButtonPress-1>", begin_drag, add="+")
        tree.bind("<B1-Motion>", drag_motion, add="+")
        tree.bind("<ButtonRelease-1>", end_drag, add="+")

        buttons = ttk.Frame(right)
        buttons.pack(fill="x", padx=12, pady=8)
        ttk.Button(buttons, text="ADD ROOT TAG", command=add_root).pack(fill="x", pady=3)
        ttk.Button(buttons, text="ADD SUB-TAG", command=add_child).pack(fill="x", pady=3)
        ttk.Button(buttons, text="RENAME TAG", command=rename_selected).pack(fill="x", pady=3)
        ttk.Button(buttons, text="SET AFFILIATION", command=set_affiliation).pack(fill="x", pady=3)
        ttk.Button(buttons, text="MOVE TAG(S)...", command=choose_move_target).pack(fill="x", pady=(8, 3))
        ttk.Button(
            buttons, text="OPEN AUDIO IN DATA MANAGER",
            command=lambda: self.open_dataset_manager(selected_values()[0]) if len(selected_values()) == 1 else messagebox.showwarning(
                "Select one tag", "Select exactly one tag to open its audio.", parent=win,
            ),
        ).pack(fill="x", pady=3)
        ttk.Button(buttons, text="DELETE TAG + CHILDREN", command=remove_selected).pack(fill="x", pady=3)

        ttk.Separator(buttons).pack(fill="x", pady=10)
        undo_btn = ttk.Button(buttons, text="↶ UNDO", command=undo, state="disabled"); undo_btn.pack(fill="x", pady=3)
        redo_btn = ttk.Button(buttons, text="↷ REDO", command=redo, state="disabled"); redo_btn.pack(fill="x", pady=3)
        confirm_btn = ttk.Button(buttons, text="✓ CONFIRM CHANGES", command=confirm_changes, state="disabled"); confirm_btn.pack(fill="x", pady=3)
        cancel_btn = ttk.Button(buttons, text="CANCEL CHANGES", command=cancel_changes, state="disabled"); cancel_btn.pack(fill="x", pady=3)

        ttk.Label(right, textvariable=status_var, wraplength=290, foreground="#555").pack(anchor="w", padx=12, pady=(12, 8))
        ttk.Button(buttons, text="CLOSE", command=close).pack(fill="x", pady=(14, 3))

        populate()

    def build(self, names):
        pad = {"padx": 10, "pady": 6}
        body, _canvas, _vbar, _hbar = self._make_scrollable_body(self.root, min_width=980)

        ttk.Label(body, text="ACOUSTIC DETECTOR", font=("Arial", 20, "bold")).pack(pady=10)
        ttk.Label(
            body,
            text="Live monitoring, automatic collection, and human-confirmed dataset labeling",
        ).pack()

        settings_bar = ttk.Frame(body)
        settings_bar.pack(fill="x", **pad)
        ttk.Button(
            settings_bar, text="⚙ SETTINGS — Microphones & Audio",
            command=self.open_settings
        ).pack(side="left")
        ttk.Label(
            settings_bar,
            text="Configure input devices, gain, mic mode, and audio enhancement"
        ).pack(side="left", padx=10)

        live = ttk.LabelFrame(body, text="Live microphone level")
        live.pack(fill="x", **pad)
        meter_row = ttk.Frame(live)
        meter_row.pack(fill="x", padx=12, pady=(10, 8))

        meter_a_frame = ttk.Frame(meter_row)
        meter_a_frame.pack(side="left", padx=(0, 28))
        ttk.Label(meter_a_frame, text="MIC A", font=("Segoe UI", 10, "bold")).pack()
        self.canvas_a = tk.Canvas(
            meter_a_frame, width=74, height=210, background="#161616",
            highlightthickness=1, highlightbackground="#555555"
        )
        self.canvas_a.pack(pady=(4, 3))
        ttk.Label(meter_a_frame, textvariable=self.level_a).pack()

        meter_b_frame = ttk.Frame(meter_row)
        meter_b_frame.pack(side="left", padx=(0, 28))
        ttk.Label(meter_b_frame, text="MIC B", font=("Segoe UI", 10, "bold")).pack()
        self.canvas_b = tk.Canvas(
            meter_b_frame, width=74, height=210, background="#161616",
            highlightthickness=1, highlightbackground="#555555"
        )
        self.canvas_b.pack(pady=(4, 3))
        ttk.Label(meter_b_frame, textvariable=self.level_b).pack()

        ttk.Label(
            meter_row,
            text="Level rises bottom → top. Green = quieter, yellow = louder, red = very loud / clipping risk.",
            foreground="#555", wraplength=560, justify="left"
        ).pack(side="left", anchor="n", padx=(4, 12), pady=18)

        cfg = ttk.LabelFrame(body, text="Detection & automatic collection")
        cfg.pack(fill="x", **pad)

        ttk.Label(cfg, text="Confidence threshold").grid(row=0, column=0, **pad)
        ttk.Scale(cfg, from_=0.10, to=0.99, variable=self.threshold,
                  orient="horizontal", length=330).grid(row=0, column=1, **pad)
        ttk.Label(cfg, textvariable=self._threshold_label()).grid(row=0, column=2, **pad)

        # --- Focus listening ------------------------------------------------
        ttk.Checkbutton(
            cfg, text="Focus listening on this label",
            variable=self.focus_enabled, command=self._refresh_focus_display,
        ).grid(row=1, column=0, sticky="w", **pad)

        focus_options = get_categories() + ["New label..."]
        focus_combo = ttk.Combobox(cfg, textvariable=self.focus_choice,
                                   values=focus_options, state="readonly", width=22)
        focus_combo.grid(row=1, column=1, sticky="w", **pad)
        focus_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_focus_display())

        ttk.Entry(cfg, textvariable=self.focus_custom, width=22).grid(row=1, column=2, sticky="w", **pad)
        self.focus_custom.trace_add("write", lambda *_: self._refresh_focus_display())
        ttk.Label(cfg, text="Custom label (only for New label...)").grid(row=1, column=3, sticky="w", **pad)
        self.focus_display = ttk.Label(cfg, text="Focus listening: OFF", width=30, anchor="w")
        self.focus_display.grid(row=1, column=4, sticky="w", padx=6, pady=6)
        # --------------------------------------------------------------------

        ttk.Checkbutton(cfg, text="Pause after an alert and wait for my review",
                        variable=self.pause_after_detection).grid(
            row=2, column=0, columnspan=3, sticky="w", **pad)
        ttk.Checkbutton(
            cfg, text="Regular Listen: pause/review only for DRONE (unless Focus Listening is enabled)",
            variable=self.pause_only_on_drone
        ).grid(row=2, column=3, columnspan=2, sticky="w", **pad)

        ttk.Label(cfg, text="Automatic collection duration").grid(row=3, column=0, sticky="w", **pad)
        ttk.Combobox(cfg, textvariable=self.auto_duration,
                     values=["10 minutes", "30 minutes", "1 hour", "4 hours", "Until stopped"],
                     state="readonly", width=20).grid(row=3, column=1, sticky="w", **pad)

        ttk.Button(cfg, text="START AUTO COLLECTION", command=self.start_auto_collection).grid(
            row=3, column=2, padx=6, pady=6)
        ttk.Button(cfg, text="REVIEW PENDING", command=self.open_review).grid(
            row=3, column=3, padx=6, pady=6)
        ttk.Button(cfg, text="AUTO RESOLVE ALL", command=self.auto_resolve_all).grid(
            row=3, column=4, padx=6, pady=6)
        ttk.Button(cfg, text="IMPORT AUDIO", command=self.open_import_audio).grid(
            row=4, column=0, padx=6, pady=6, sticky="w")
        ttk.Button(cfg, text="TAG MANAGER", command=self.open_tag_manager).grid(
            row=4, column=1, padx=6, pady=6, sticky="w")
        ttk.Button(cfg, text="DATASET MANAGER", command=self.open_dataset_manager).grid(
            row=4, column=2, padx=6, pady=6, sticky="w")
        ttk.Label(cfg, textvariable=self.pending_count).grid(
            row=4, column=3, columnspan=2, padx=6, pady=(2, 6), sticky="w")

        ttk.Separator(cfg, orient="horizontal").grid(row=5, column=0, columnspan=5, sticky="ew", padx=10, pady=5)
        ttk.Label(cfg, text="Dataset / model training").grid(row=6, column=0, sticky="w", **pad)
        ttk.Button(cfg, text="BUILD DATASET", command=self.build_dataset).grid(row=6, column=1, padx=6, pady=6)
        ttk.Button(cfg, text="TRAIN MODEL", command=self.train_model).grid(row=6, column=2, padx=6, pady=6)
        ttk.Button(cfg, text="BUILD + TRAIN", command=self.build_and_train).grid(row=6, column=3, padx=6, pady=6)
        ttk.Button(cfg, text="OPEN TRAINING DATA", command=self.open_data_folder).grid(row=6, column=4, padx=6, pady=6)

        result = ttk.LabelFrame(body, text="Live result")
        result.pack(fill="x", **pad)
        ttk.Label(result, textvariable=self.pred, font=("Arial", 26, "bold")).pack(pady=5)
        ttk.Label(result, textvariable=self.conf, font=("Arial", 16)).pack()
        ttk.Label(result, textvariable=self.regular_ai_hears_var, font=("Segoe UI", 11, "bold"), wraplength=950, justify="left").pack(
            anchor="w", padx=12, pady=(4, 2)
        )
        ttk.Label(result, textvariable=self.regular_motion_var, font=("Segoe UI", 11, "bold")).pack(
            anchor="w", padx=12, pady=(2, 0)
        )
        ttk.Label(result, textvariable=self.regular_range_var, foreground="#555", wraplength=950).pack(
            anchor="w", padx=12, pady=(0, 5)
        )
        ttk.Label(result, textvariable=self.status).pack(pady=5)

        buttons = ttk.Frame(body)
        buttons.pack(pady=10)
        ttk.Button(buttons, text="START", command=self.start).grid(row=0, column=0, padx=5)
        ttk.Button(buttons, text="STOP", command=self.stop).grid(row=0, column=1, padx=5)
        ttk.Button(buttons, text="🎙 Record sample", command=self.record_sample).grid(row=0, column=2, padx=5)
        ttk.Button(buttons, text="▶ Play last alert", command=self.play_last).grid(row=0, column=3, padx=5)
        ttk.Button(buttons, text="📁 Open pending folder", command=self.open_pending_folder).grid(row=0, column=4, padx=5)
        ttk.Button(buttons, text="📂 Open data folder", command=self.open_data_folder).grid(row=0, column=5, padx=5)
        ttk.Button(buttons, text="🖥 OPERATOR VIEW", command=self.open_operator_view).grid(
            row=1, column=0, columnspan=3, padx=5, pady=(8, 0))
        ttk.Button(buttons, text="🗂 SESSIONS", command=self.open_sessions).grid(
            row=1, column=3, columnspan=3, padx=5, pady=(8, 0))

        bottom_settings = ttk.Frame(body)
        bottom_settings.pack(fill="x", padx=20, pady=(0, 8))
        ttk.Button(bottom_settings, text="⚙ SETTINGS", command=self.open_settings).pack(side="left")
        ttk.Button(bottom_settings, text="🤖 AI MODELS (2 + DRONE)", command=self.open_ai_models_manager).pack(side="left", padx=8)
        ttk.Label(bottom_settings, text="Playback volume, microphones, audio cleanup and AI model selection").pack(
            side="left", padx=10
        )

        self.model_label = ttk.Label(
            body,
            text="Training model: " + ("LOADED" if self.classifier.ready
                                       else "NOT LOADED — collect/train data first")
        )
        self.model_label.pack(pady=(8, 2))
        ttk.Label(body, textvariable=self.ai_model_status_var, wraplength=900, foreground="#555").pack(pady=(0, 8))
        self._refresh_focus_display()

    # ------------------------------------------------------------------
    # Multi-AI model management
    # ------------------------------------------------------------------
    def _ai_model_settings_path(self):
        return Path(__file__).resolve().parent / "ai_model_settings.json"

    def _ai_model_default_settings(self):
        return {"primary_model": str(Path(MODEL_PATH)), "secondary_model": "", "drone_model": ""}

    def _load_ai_model_settings(self):
        if isinstance(self._ai_model_settings_cache, dict):
            return dict(self._ai_model_settings_cache)
        data = self._ai_model_default_settings()
        try:
            path = self._ai_model_settings_path()
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(saved, dict): data.update(saved)
        except Exception:
            pass
        self._ai_model_settings_cache = dict(data)
        return dict(data)

    def _save_ai_model_settings(self, settings):
        data = self._ai_model_default_settings()
        data.update(settings or {})
        self._ai_model_settings_cache = dict(data)
        try:
            self._ai_model_settings_path().write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass
        return data

    def _available_ai_model_paths(self):
        model_dir = Path(MODEL_PATH).parent
        model_dir.mkdir(parents=True, exist_ok=True)
        paths = sorted(
            [p for p in model_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pt", ".pth"}],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        settings = self._load_ai_model_settings()
        for raw in (settings.get("primary_model"), settings.get("secondary_model"), settings.get("drone_model")):
            if raw:
                p = Path(str(raw))
                if p.exists() and p.is_file() and p.suffix.lower() in {".pt", ".pth"} and p not in paths:
                    paths.append(p)
        if Path(MODEL_PATH).exists() and Path(MODEL_PATH) not in paths:
            paths.insert(0, Path(MODEL_PATH))
        return paths

    @staticmethod
    def _ai_model_display(path):
        p = Path(path)
        try:
            stamp = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            return f"{p.name}  |  build {stamp}"
        except Exception:
            return p.name

    def _instantiate_classifier_from_path(self, path):
        path = Path(path)
        if not path.exists(): raise FileNotFoundError(str(path))
        with self._ai_model_load_lock:
            import classifier as classifier_module
            previous_path = classifier_module.MODEL_PATH
            classifier_module.MODEL_PATH = path
            try:
                loaded = Classifier()
            finally:
                classifier_module.MODEL_PATH = previous_path
        if not loaded.ready:
            raise RuntimeError(f"The model could not be loaded from:\n{path}")
        return loaded

    def _set_ai_model_slot(self, slot, path, save=True, quiet=False):
        slot = str(slot).strip().lower()
        if slot not in {"primary", "secondary", "drone"}: raise ValueError(f"Unknown AI slot: {slot}")
        if path in (None, "", "None"):
            if slot == "secondary": self.classifier_2 = None
            elif slot == "drone": self.drone_classifier = None
            self.ai_model_paths[slot] = None
        else:
            loaded = self._instantiate_classifier_from_path(path)
            self.ai_model_paths[slot] = Path(path)
            if slot == "primary": self.classifier = loaded
            elif slot == "secondary": self.classifier_2 = loaded
            else: self.drone_classifier = loaded
        if save:
            self._save_ai_model_settings({
                "primary_model": str(self.ai_model_paths.get("primary") or ""),
                "secondary_model": str(self.ai_model_paths.get("secondary") or ""),
                "drone_model": str(self.ai_model_paths.get("drone") or ""),
            })
        self._update_ai_model_status()
        if not quiet: self.status.set(f"Loaded {slot} AI model")
        return True

    def _load_saved_ai_models(self):
        settings = self._load_ai_model_settings()
        primary = str(settings.get("primary_model") or "").strip()
        if primary and Path(primary).exists() and Path(primary).resolve() != Path(MODEL_PATH).resolve():
            try: self._set_ai_model_slot("primary", Path(primary), save=False, quiet=True)
            except Exception: self.ai_model_paths["primary"] = Path(MODEL_PATH)
        else:
            self.ai_model_paths["primary"] = Path(MODEL_PATH)
        secondary = str(settings.get("secondary_model") or "").strip()
        if secondary and Path(secondary).exists():
            try: self._set_ai_model_slot("secondary", Path(secondary), save=False, quiet=True)
            except Exception: self.classifier_2 = None; self.ai_model_paths["secondary"] = None
        else:
            self.classifier_2 = None; self.ai_model_paths["secondary"] = None
        drone = str(settings.get("drone_model") or "").strip()
        if drone and Path(drone).exists():
            try: self._set_ai_model_slot("drone", Path(drone), save=False, quiet=True)
            except Exception: self.drone_classifier = None; self.ai_model_paths["drone"] = None
        else:
            self.drone_classifier = None; self.ai_model_paths["drone"] = None
        self._update_ai_model_status()

    def _update_ai_model_status(self):
        def state(label, model, path):
            if model is None: return f"{label}: not loaded"
            return f"{label}: {Path(path).name} ✓" if path else f"{label}: loaded ✓"
        self.ai_model_status_var.set("  •  ".join([
            state("AI 1", self.classifier, self.ai_model_paths.get("primary")),
            state("AI 2", self.classifier_2, self.ai_model_paths.get("secondary")),
            (state("AI 3 Drone", self.drone_classifier, self.ai_model_paths.get("drone")) + " (reserved)") if self.drone_classifier is not None else "AI 3 Drone: reserved / not configured",
        ]))

    def _predict_candidates_for_classifier(self, classifier_obj, audio, normalized_pass=False):
        if classifier_obj is None or not getattr(classifier_obj, "ready", False): return []
        data = np.asarray(audio, dtype=np.float32).reshape(-1)
        if data.size < 2: return []
        if normalized_pass:
            peak = float(np.percentile(np.abs(data), 99.5)) if data.size else 0.0
            gain = min(50.0, max(1.0, 0.75 / max(peak, 1e-6)))
            data = np.clip(data * gain, -1.0, 1.0).astype(np.float32)
        try:
            result = classifier_obj.predict_candidates(data, top_k=min(5, max(1, len(getattr(classifier_obj, "categories", [])))))
            candidates = result[0] if isinstance(result, tuple) and len(result) >= 1 else result
            out=[]
            for item in candidates or []:
                if not isinstance(item, dict): continue
                label=str(item.get("label","other")).strip() or "other"
                try: confidence=float(item.get("confidence",0.0))
                except Exception: confidence=0.0
                out.append({"label":label,"confidence":max(0.0,min(1.0,confidence))})
            return out
        except Exception:
            return []

    def _predict_ai_findings(self, audio, normalized_pass=False):
        findings=[]
        for name, model, path in (
            ("AI 1", self.classifier, self.ai_model_paths.get("primary")),
            ("AI 2", self.classifier_2, self.ai_model_paths.get("secondary")),
        ):
            candidates=self._predict_candidates_for_classifier(model,audio,normalized_pass=normalized_pass)
            top=candidates[0] if candidates else {"label":"unknown","confidence":0.0}
            findings.append({"model":name,"model_path":str(path) if path else "","ready":bool(model is not None and getattr(model,"ready",False)),"label":str(top.get("label","unknown")),"confidence":float(top.get("confidence",0.0)),"candidates":candidates})
        return findings

    @staticmethod
    def _format_ai_findings(findings):
        parts=[]
        for item in findings or []:
            if not item.get("ready"): continue
            parts.append(f"{item.get('model','AI')}: {item.get('label','unknown')} {float(item.get('confidence',0.0)):.0%}")
        return "  •  ".join(parts) if parts else "AI: no classification"

    def open_ai_models_manager(self):
        win=tk.Toplevel(self.root)
        win.title("AI Models — 2 Detector Models + Reserved Drone-Type Model")
        self._fit_toplevel_to_screen(win,980,720,min_width=760,min_height=560)
        self._add_window_controls(win,win,"AI MODELS")
        body,*_=self._make_scrollable_body(win,min_width=900)
        settings=self._load_ai_model_settings()
        paths=self._available_ai_model_paths()
        display_to_path={self._ai_model_display(p):p for p in paths}
        options=list(display_to_path.keys()) or ["No .pt/.pth models found"]
        ttk.Label(body,text="AI model configuration",font=("Segoe UI",17,"bold")).pack(anchor="w",padx=14,pady=(14,6))
        ttk.Label(body,text="AI 1 keeps the V27 detector. AI 2 runs alongside it as a second opinion. AI 3 is reserved for a future drone-type/subtype model.",wraplength=840,foreground="#555").pack(anchor="w",padx=14,pady=(0,12))
        vars_={}
        for slot,title,raw,required in [
            ("primary","AI 1 — Primary detector",settings.get("primary_model",str(MODEL_PATH)),True),
            ("secondary","AI 2 — Second detector / second opinion",settings.get("secondary_model",""),False),
            ("drone","AI 3 — Drone-type classifier (reserved)",settings.get("drone_model",""),False),
        ]:
            box=ttk.LabelFrame(body,text=title); box.pack(fill="x",padx=14,pady=7)
            var=tk.StringVar(); vars_[slot]=var
            raw=str(raw or "").strip()
            if raw:
                pp=Path(raw); var.set(self._ai_model_display(pp) if pp.exists() else raw)
            elif slot!="primary": var.set("(not configured)")
            ttk.Combobox(box,textvariable=var,values=options,state="readonly",width=78).pack(fill="x",padx=10,pady=(10,5))
            info="Required" if required else ("Optional" if slot=="secondary" else "Optional now — used later for drone subtype/type")
            ttk.Label(box,text=info,foreground="#555").pack(anchor="w",padx=10,pady=(0,5))
            row=ttk.Frame(box); row.pack(fill="x",padx=10,pady=(0,10))
            def browse(v=var, s=slot):
                chosen=filedialog.askopenfilename(title=f"Select {s} AI model",filetypes=[("PyTorch models","*.pt *.pth"),("All files","*.*")],parent=win)
                if chosen:
                    pp=Path(chosen); disp=self._ai_model_display(pp); display_to_path[disp]=pp; v.set(disp)
            ttk.Button(row,text="BROWSE…",command=browse).pack(side="left",padx=(0,6))
            if slot!="primary": ttk.Button(row,text="CLEAR",command=lambda v=var:v.set("(not configured)")).pack(side="left",padx=6)
        status=tk.StringVar(value=self.ai_model_status_var.get())
        ttk.Label(body,textvariable=status,wraplength=840,foreground="#555").pack(anchor="w",padx=14,pady=(8,4))
        def selected(slot):
            value=vars_[slot].get().strip()
            if not value or value=="(not configured)" or value.startswith("No .pt"): return None
            return display_to_path.get(value) or Path(value)
        def apply_all():
            try:
                primary=selected("primary")
                if primary is None:
                    messagebox.showwarning("AI 1 required","Choose a primary detector model for AI 1.",parent=win); return
                self._set_ai_model_slot("primary",primary,save=False,quiet=True)
                self._set_ai_model_slot("secondary",selected("secondary"),save=False,quiet=True)
                self._set_ai_model_slot("drone",selected("drone"),save=False,quiet=True)
                self._save_ai_model_settings({"primary_model":str(primary),"secondary_model":str(self.ai_model_paths.get("secondary") or ""),"drone_model":str(self.ai_model_paths.get("drone") or "")})
                self._update_ai_model_status(); status.set(self.ai_model_status_var.get())
                self.model_label.config(text="Training model: " + ("LOADED" if self.classifier.ready else "NOT LOADED"))
                messagebox.showinfo("AI models","AI 1 + AI 2 are now configured. AI 3 is reserved for the future drone-type classifier.",parent=win)
            except Exception as exc:
                messagebox.showerror("AI model load error",str(exc),parent=win)
        row=ttk.Frame(body); row.pack(fill="x",padx=14,pady=14)
        ttk.Button(row,text="LOAD / APPLY ALL",command=apply_all).pack(side="left",padx=(0,6))
        ttk.Button(row,text="OPEN MODELS FOLDER",command=lambda:self._open_folder(Path(MODEL_PATH).parent)).pack(side="left",padx=6)
        ttk.Button(row,text="CLOSE",command=win.destroy).pack(side="right")
        return win

    def open_settings(self):
        """Open microphone and audio-enhancement settings in a separate window."""
        try:
            if getattr(self, "settings_window", None) is not None:
                if self.settings_window.winfo_exists():
                    self.settings_window.lift()
                    self.settings_window.focus_force()
                    return
        except Exception:
            self.settings_window = None

        win = tk.Toplevel(self.root)
        self.settings_window = win
        win.title("Settings — Microphones & Audio")
        self._fit_toplevel_to_screen(win, 820, 760, min_width=700, min_height=520)
        win.minsize(700, 520)
        win.transient(self.root)

        body, _canvas, _vbar, _hbar = self._make_scrollable_body(win, min_width=760)

        outer = ttk.Frame(body, padding=14)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer, text="Microphones", font=("Arial", 14, "bold")
        ).pack(anchor="w", pady=(0, 8))

        mic_frame = ttk.LabelFrame(outer, text="Input devices")
        mic_frame.pack(fill="x", pady=(0, 14))
        mic_frame.columnconfigure(1, weight=1)

        ttk.Label(mic_frame, text="Microphone A").grid(
            row=0, column=0, sticky="w", padx=10, pady=8
        )
        ttk.Combobox(
            mic_frame, textvariable=self.mic_a, values=self.devices and [
                f"{i}: {name}" for i, name, _, _ in self.devices
            ] or ["No input devices found"], width=55
        ).grid(row=0, column=1, sticky="ew", padx=10, pady=8)
        ttk.Label(mic_frame, text="Gain").grid(
            row=0, column=2, sticky="w", padx=(6, 2), pady=8
        )
        ttk.Scale(
            mic_frame, from_=0.1, to=4.0, variable=self.gain_a,
            orient="horizontal", length=150
        ).grid(row=0, column=3, padx=6, pady=8)
        ttk.Label(mic_frame, textvariable=self._gain_label(self.gain_a)).grid(
            row=0, column=4, padx=(0, 10), pady=8
        )

        ttk.Label(mic_frame, text="Microphone B").grid(
            row=1, column=0, sticky="w", padx=10, pady=8
        )
        ttk.Combobox(
            mic_frame, textvariable=self.mic_b, values=self.devices and [
                f"{i}: {name}" for i, name, _, _ in self.devices
            ] or ["No input devices found"], width=55
        ).grid(row=1, column=1, sticky="ew", padx=10, pady=8)
        ttk.Label(mic_frame, text="Gain").grid(
            row=1, column=2, sticky="w", padx=(6, 2), pady=8
        )
        ttk.Scale(
            mic_frame, from_=0.1, to=4.0, variable=self.gain_b,
            orient="horizontal", length=150
        ).grid(row=1, column=3, padx=6, pady=8)
        ttk.Label(mic_frame, textvariable=self._gain_label(self.gain_b)).grid(
            row=1, column=4, padx=(0, 10), pady=8
        )

        ttk.Label(mic_frame, text="Microphone mode").grid(
            row=2, column=0, sticky="w", padx=10, pady=8
        )
        ttk.Combobox(
            mic_frame, textvariable=self.mode,
            values=["One microphone", "Two microphones"],
            state="readonly", width=30
        ).grid(row=2, column=1, sticky="w", padx=10, pady=8)

        effects = ttk.LabelFrame(outer, text="Audio enhancement (software)")
        effects.pack(fill="x", pady=(0, 14))
        ttk.Checkbutton(
            effects, text="High-pass filter — reduces low-frequency rumble/DC",
            variable=self.high_pass
        ).pack(anchor="w", padx=12, pady=(10, 6))
        ttk.Checkbutton(
            effects, text="Noise gate — reduces very quiet background noise",
            variable=self.noise_gate
        ).pack(anchor="w", padx=12, pady=(0, 10))

        alerts = ttk.LabelFrame(outer, text="Regular Listen alerts")
        alerts.pack(fill="x", pady=(0, 14))
        ttk.Checkbutton(
            alerts,
            text="Pause / open Review only for DRONE when no Focus Listening label is selected",
            variable=self.pause_only_on_drone
        ).pack(anchor="w", padx=12, pady=(10, 4))
        ttk.Label(
            alerts,
            text="Turn this off when you want Regular Listen to pause/review other detected classes too.",
            foreground="#555", wraplength=760
        ).pack(anchor="w", padx=12, pady=(0, 10))

        ttk.Label(
            outer,
            text="Changes apply to the next audio-processing pass; no restart is required.",
            wraplength=760
        ).pack(anchor="w", pady=(0, 10))

        playback = ttk.LabelFrame(outer, text="Playback")
        playback.pack(fill="x", pady=(0, 12))
        ttk.Label(playback, text="Global playback volume (0–800%)").pack(side="left", padx=(12, 6), pady=10)
        ttk.Scale(playback, from_=0, to=800, variable=self.playback_volume,
                  orient="horizontal", length=360).pack(side="left", padx=8, pady=10)
        playback_label = ttk.Label(playback, text=f"{self.playback_volume.get():.0f}%", width=6)
        playback_label.pack(side="left", padx=(4, 12), pady=10)
        self.playback_volume.trace_add(
            "write", lambda *_: playback_label.config(text=f"{self.playback_volume.get():.0f}%")
            if playback_label.winfo_exists() else None
        )

        model_box = ttk.LabelFrame(outer, text="AI model")
        model_box.pack(fill="x", pady=(0, 12))
        model_options = self._operator_model_options()
        current_display = None
        for display_name, model_path in self._operator_model_map.items():
            if Path(model_path) == Path(MODEL_PATH):
                current_display = display_name
                break
        if current_display is None and model_options and model_options[0] != "No .pt model files found":
            current_display = model_options[0]
        self.main_model_var.set(current_display or "No .pt model files found")

        model_combo = ttk.Combobox(
            model_box, textvariable=self.main_model_var, values=model_options,
            state="readonly", width=70
        )
        model_combo.pack(fill="x", padx=10, pady=(10, 6))
        model_info_var = tk.StringVar(
            value=self._model_info(self._operator_model_map.get(self.main_model_var.get(), MODEL_PATH))
        )
        ttk.Label(model_box, textvariable=model_info_var, wraplength=760).pack(
            anchor="w", padx=10, pady=(0, 7)
        )
        model_buttons = ttk.Frame(model_box)
        model_buttons.pack(fill="x", padx=10, pady=(0, 10))

        def reload_model_options():
            options = self._operator_model_options()
            model_combo["values"] = options
            current = next(
                (d for d, p in self._operator_model_map.items() if Path(p) == Path(MODEL_PATH)),
                options[0] if options else "No .pt model files found"
            )
            self.main_model_var.set(current)
            model_info_var.set(self._model_info(self._operator_model_map.get(current, MODEL_PATH)))

        def load_selected_model():
            display = self.main_model_var.get().strip()
            path = self._operator_model_map.get(display)
            if path is None:
                messagebox.showinfo("No model", "No trained .pt/.pth model is available yet.", parent=win)
                return
            if self._load_operator_model(display):
                model_info_var.set(self._model_info(path))
                self.main_model_var.set(display)

        ttk.Button(model_buttons, text="LOAD SELECTED MODEL", command=load_selected_model).pack(side="left", padx=(0, 6))
        ttk.Button(model_buttons, text="REFRESH MODEL LIST", command=reload_model_options).pack(side="left", padx=6)
        ttk.Button(model_buttons, text="OPEN MODELS FOLDER",
                   command=lambda: self._open_folder(Path(MODEL_PATH).parent)).pack(side="left", padx=6)

        training_note = (
            "Training does NOT clear your current training data. BUILD DATASET only rebuilds the index, and TRAIN MODEL"
            " trains from the data that currently exists. Keep useful recordings; remove/re-tag only the examples you"
            " intentionally do not want in the next model."
        )
        ttk.Label(model_box, text=training_note, wraplength=760, foreground="#555").pack(
            anchor="w", padx=10, pady=(0, 8)
        )
        training_buttons = ttk.Frame(model_box)
        training_buttons.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(training_buttons, text="BUILD DATASET", command=self.build_dataset).pack(side="left", padx=(0, 5))
        ttk.Button(training_buttons, text="TRAIN MODEL", command=self.train_model).pack(side="left", padx=5)
        ttk.Button(training_buttons, text="BUILD + TRAIN", command=self.build_and_train).pack(side="left", padx=5)

        ttk.Button(outer, text="CLOSE", command=win.destroy).pack(anchor="e")
        win.protocol("WM_DELETE_WINDOW", win.destroy)

    def _gain_label(self, var):
        label = tk.StringVar(value=f"{var.get():.1f}×")

        def update(*_):
            label.set(f"{var.get():.1f}×")

        var.trace_add("write", update)
        return label

    def _threshold_label(self):
        label = tk.StringVar(value=f"{self.threshold.get():.0%}")

        def update(*_):
            label.set(f"{self.threshold.get():.0%}")

        self.threshold.trace_add("write", update)
        return label

    def _make_scrollable_body(self, win, min_width=0):
        """Create a two-axis scrollable body with robust wheel routing.

        Works for Toplevels, Frames, Notebook tabs and nested panes. Shift+wheel scrolls
        horizontally. The newest matching nested scroll region wins.
        """
        host = ttk.Frame(win)
        host.pack(fill="both", expand=True)
        canvas = tk.Canvas(host, highlightthickness=0, borderwidth=0)
        vbar = ttk.Scrollbar(host, orient="vertical", command=canvas.yview)
        hbar = ttk.Scrollbar(host, orient="horizontal", command=canvas.xview)
        inner = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)

        def refresh_region(_event=None):
            try:
                bbox = canvas.bbox("all")
                if bbox:
                    canvas.configure(scrollregion=bbox)
                viewport = max(1, canvas.winfo_width() - 2)
                required = max(int(min_width or 0), int(inner.winfo_reqwidth()))
                canvas.itemconfigure(window_id, width=max(viewport, required))
            except tk.TclError:
                pass

        inner.bind("<Configure>", refresh_region)
        canvas.bind("<Configure>", refresh_region)
        canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="ew")
        host.rowconfigure(0, weight=1)
        host.columnconfigure(0, weight=1)

        if not hasattr(self, "_acoustic_scroll_canvases"):
            self._acoustic_scroll_canvases = []
        try:
            top_key = str(win.winfo_toplevel())
        except Exception:
            top_key = str(win)
        entry = {"top": top_key, "canvas": canvas}
        self._acoustic_scroll_canvases.append(entry)

        def cleanup(_event=None):
            try:
                self._acoustic_scroll_canvases = [
                    item for item in getattr(self, "_acoustic_scroll_canvases", [])
                    if item.get("canvas") is not canvas
                ]
            except Exception:
                pass
        try:
            win.bind("<Destroy>", cleanup, add="+")
        except Exception:
            pass

        if not getattr(self, "_acoustic_global_scroll_handler", False):
            def global_wheel(event):
                try:
                    widget = event.widget
                    top = widget.winfo_toplevel()
                    top_key2 = str(top)
                    owner = None
                    widget_path = str(widget)
                    for item in reversed(getattr(self, "_acoustic_scroll_canvases", [])):
                        if item.get("top") != top_key2:
                            continue
                        c = item.get("canvas")
                        if c is None:
                            continue
                        canvas_path = str(c)
                        if widget_path == canvas_path or widget_path.startswith(canvas_path + "."):
                            owner = c
                            break
                    if owner is None:
                        return
                    delta = int(event.delta / 120) if getattr(event, "delta", 0) else 0
                    if delta == 0:
                        num = getattr(event, "num", None)
                        delta = -1 if num == 4 else 1 if num == 5 else 0
                    if event.state & 0x0001:
                        owner.xview_scroll(-delta, "units")
                    else:
                        owner.yview_scroll(-delta, "units")
                    return "break"
                except Exception:
                    return
            self.root.bind_all("<MouseWheel>", global_wheel, add="+")
            self.root.bind_all("<Shift-MouseWheel>", global_wheel, add="+")
            self.root.bind_all("<Button-4>", global_wheel, add="+")
            self.root.bind_all("<Button-5>", global_wheel, add="+")
            self._acoustic_global_scroll_handler = True

        return inner, canvas, vbar, hbar

    @staticmethod
    def _fit_toplevel_to_screen(win, width, height, min_width=520, min_height=420):
        try:
            sw = max(800, int(win.winfo_screenwidth()))
            sh = max(600, int(win.winfo_screenheight()))
            w = min(int(width), max(int(min_width), int(sw * 0.92)))
            h = min(int(height), max(int(min_height), int(sh * 0.88)))
            w = min(w, sw - 20)
            h = min(h, sh - 60)
            x = max(0, (sw - w) // 2)
            y = max(0, (sh - h) // 2)
            win.geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            win.geometry(f"{int(width)}x{int(height)}")

    def _add_window_controls(self, win, parent, title_text=None):
        bar = ttk.Frame(parent)
        bar.pack(fill="x", padx=8, pady=(6, 2))
        if title_text:
            ttk.Label(bar, text=title_text, font=("Segoe UI", 12, "bold")).pack(side="left")
        actions = ttk.Frame(bar)
        actions.pack(side="right")
        min_btn = ttk.Button(actions, text="— MINIMIZE", command=lambda: win.iconify())
        min_btn.pack(side="left", padx=2)
        try:
            min_btn.configure(takefocus=False)
        except Exception:
            pass
        def toggle_maximize():
            try:
                if win.state() == "zoomed":
                    win.state("normal")
                    self._fit_toplevel_to_screen(win, 1240, 820, min_width=900, min_height=560)
                else:
                    win.state("zoomed")
            except Exception:
                self._fit_toplevel_to_screen(win, 1240, 820, min_width=900, min_height=560)
        max_btn = ttk.Button(actions, text="□ MAXIMIZE / RESTORE", command=toggle_maximize)
        max_btn.pack(side="left", padx=2)
        try:
            max_btn.configure(takefocus=False)
        except Exception:
            pass
        return bar

    def draw_level_meter(self, canvas, level):
        """Draw a bottom-to-top audio meter with a green→yellow→red level ramp."""
        try:
            canvas.delete("all")
            w = max(48, int(canvas.winfo_width()))
            h = max(120, int(canvas.winfo_height()))
            level = max(0.0, min(1.0, float(level)))
            segments = 24
            gap = 2
            pad_x = 12
            pad_y = 10
            bar_h = max(2, (h - (pad_y * 2) - (segments - 1) * gap) / segments)
            usable_w = max(10, w - pad_x * 2)
            lit = int(round(level * segments))
            for i in range(segments):
                y0 = h - pad_y - (i + 1) * bar_h - i * gap
                y1 = y0 + bar_h
                # Color is driven by level position: lower green, middle yellow, upper red.
                if i < int(segments * 0.58):
                    fill = "#34c759"
                elif i < int(segments * 0.82):
                    fill = "#ffd60a"
                else:
                    fill = "#ff3b30"
                if i >= lit:
                    fill = "#2a2a2a"
                canvas.create_rectangle(
                    pad_x, y0, pad_x + usable_w, y1,
                    fill=fill, outline=""
                )
            # Top labels and a thin current-level marker make the exact level easier to read.
            marker_y = h - pad_y - level * (h - 2 * pad_y)
            canvas.create_line(pad_x - 4, marker_y, pad_x + usable_w + 4, marker_y, fill="white", width=2)
            canvas.create_text(w / 2, h - 1, text="0", fill="#aaa", anchor="s")
            canvas.create_text(w / 2, 1, text="100", fill="#aaa", anchor="n")
        except Exception:
            pass

    def update_live(self, audio_a, audio_b):
        rms_a, peak_a = level_metrics(audio_a)
        # A lightly smoothed visual value avoids a jittery meter while keeping loud transients visible.
        target_a = max(float(peak_a), min(1.0, float(rms_a) * 3.0))
        self._meter_a_level = 0.62 * self._meter_a_level + 0.38 * target_a

        if audio_b is not None:
            rms_b, peak_b = level_metrics(audio_b)
            target_b = max(float(peak_b), min(1.0, float(rms_b) * 3.0))
        else:
            rms_b, peak_b = 0.0, 0.0
            target_b = 0.0
        self._meter_b_level = 0.62 * self._meter_b_level + 0.38 * target_b

        self.level_a.set(
            f"RMS {rms_a:.3f}   Peak {peak_a:.3f}"
            + ("   • signal" if peak_a > 0.01 else "   • very quiet / check mic")
        )
        self.level_b.set(
            f"RMS {rms_b:.3f}   Peak {peak_b:.3f}"
            + ("   • signal" if audio_b is not None and peak_b > 0.01 else "   • inactive / very quiet")
        )

        self.draw_level_meter(self.canvas_a, self._meter_a_level)
        self.draw_level_meter(self.canvas_b, self._meter_b_level if audio_b is not None else 0.0)

        if self.operator_window is not None:
            self.operator_mic_peak_a.set(max(0.0, min(1.0, float(peak_a))))
            self.operator_mic_text_a.set(f"Mic A   RMS {rms_a:.3f}   Peak {peak_a:.3f}")
            self.operator_mic_peak_b.set(max(0.0, min(1.0, float(peak_b))))
            self.operator_mic_text_b.set(
                f"Mic B   RMS {rms_b:.3f}   Peak {peak_b:.3f}"
                if audio_b is not None else "Mic B   inactive"
            )
            self._draw_operator_sound_shower()

    def refresh_pending_count(self):
        self.pending_count.set(f"Pending review: {len(list_pending_clips())}")

    def _duration_seconds(self):
        value = self.auto_duration.get()
        return {
            "10 minutes": 10 * 60,
            "30 minutes": 30 * 60,
            "1 hour": 60 * 60,
            "4 hours": 4 * 60 * 60,
            "Until stopped": None,
        }.get(value, 60 * 60)

    def record_sample(self):
        if self.recording or self.running:
            messagebox.showinfo(
                "Stop monitoring first",
                "Stop live monitoring before recording a manually labeled sample."
            )
            return
        try:
            device = self.parse_device(self.mic_a.get())
        except Exception:
            messagebox.showerror("Recording error", "Please select a valid Microphone A.")
            return

        self.recording = True
        self.status.set(f"Recording for {RECORD_SECONDS:.0f} seconds...")
        threading.Thread(
            target=self._record_sample_worker, args=(device,), daemon=True
        ).start()

    def _record_sample_worker(self, device):
        try:
            audio = sd.rec(
                int(RECORD_SECONDS * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=device,
            )
            sd.wait()
            audio = np.asarray(audio).reshape(-1)
            audio = process_audio(
                audio, self.gain_a.get(), self.high_pass.get(), self.noise_gate.get()
            )
            self.root.after(0, lambda: self.choose_recording_label(audio))
        except Exception as e:
            error_text = str(e)
            self.root.after(0, lambda msg=error_text: messagebox.showerror("Recording error", msg))
            self.root.after(0, lambda: self.status.set("Ready"))
        finally:
            self.recording = False

    def choose_recording_label(self, audio):
        dialog = tk.Toplevel(self.root)
        dialog.title("Label recording")
        dialog.transient(self.root)
        dialog.grab_set()
        self._fit_toplevel_to_screen(dialog, 520, 300, min_width=420, min_height=260)
        dialog.minsize(400, 240)
        dialog.resizable(True, True)

        ttk.Label(
            dialog, text="What is in this recording?",
            font=("Arial", 13, "bold")
        ).pack(padx=20, pady=(18, 8))
        ttk.Label(
            dialog, text="Pick an existing label or create a new one."
        ).pack(padx=20, pady=(0, 12))

        categories = get_categories()
        options = categories + ["New label..."]
        choice = tk.StringVar(value=categories[0] if categories else "other")
        combo = ttk.Combobox(
            dialog, textvariable=choice, values=options,
            state="readonly", width=30
        )
        combo.pack(padx=20, pady=5)

        ttk.Label(
            dialog, text="New label (only needed for 'New label...')"
        ).pack(padx=20, pady=(10, 3))
        custom = tk.StringVar()
        ttk.Entry(dialog, textvariable=custom, width=33).pack(padx=20, pady=5)

        def save():
            selected = choice.get().strip()
            label = custom.get().strip() if selected == "New label..." else selected
            if not label:
                messagebox.showwarning(
                    "Missing label",
                    "Please choose a label or type a new one.",
                    parent=dialog,
                )
                return
            try:
                path, saved_label = save_labeled_recording(audio, label)
                dialog.destroy()
                self.status.set(f"Saved sample as '{saved_label}'")
                self.model_label.config(
                    text="Training model: NOT LOADED / needs retraining after new data"
                )
                messagebox.showinfo(
                    "Recording saved", f"Saved to:\n{path}", parent=self.root
                )
            except Exception as e:
                messagebox.showerror("Save error", str(e), parent=dialog)

        buttons = ttk.Frame(dialog)
        buttons.pack(pady=15)
        ttk.Button(buttons, text="Save", command=save).pack(side="left", padx=5)
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="left", padx=5)

    def parse_device(self, text):
        return int(text.split(":", 1)[0])

    def start(self):
        if self.running:
            return
        # START is an explicit user command to resume normal listening. Do not reopen
        # an old Review window or let an older background save callback do it later.
        self._listen_generation += 1
        if self.awaiting_review:
            self.awaiting_review = False
            self.resume_after_review = False
            self.status.set("Starting normal listening — previous alert remains in Pending.")
        try:
            if self.review_window is not None and self.review_window.winfo_exists():
                self._close_review_window()
        except Exception:
            pass
        self._start_worker("manual", None)

    def start_auto_collection(self):
        if self.running:
            messagebox.showinfo("Already running", "Stop the current monitoring session first.")
            return
        if self.awaiting_review:
            messagebox.showinfo(
                "Review required",
                "Resolve the current alert before starting automatic collection."
            )
            return

        duration = self._duration_seconds()
        self.auto_saved_count = 0
        self._start_worker("auto", duration)

    def _start_worker(self, mode, duration):
        # New worker/session: invalidate callbacks belonging to older workers.
        self._listen_generation += 1
        self.collection_mode = mode
        self.auto_deadline = None if duration is None else time.time() + float(duration)
        self.running = True
        if mode == "auto":
            focus = self._get_focus_label()
            self.status.set(
                f"Automatic collection focused on '{focus}' at {self.threshold.get():.0%} threshold..."
                if focus else
                f"Automatic collection running at {self.threshold.get():.0%} threshold..."
            )
        elif mode == "manual":
            self.status.set("Monitoring...")
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()

    def stop(self):
        # Invalidate queued UI callbacks from the stopped worker.
        self._listen_generation += 1
        self.running = False
        self.collection_mode = None
        self.auto_deadline = None
        if not self.awaiting_review:
            self.status.set("Stopped")

    def loop(self):
        streams = []
        mode = self.collection_mode
        try:
            ids = [self.parse_device(self.mic_a.get())]
            if self.mode.get() == "Two microphones":
                b = self.parse_device(self.mic_b.get())
                if b == ids[0]:
                    raise RuntimeError("Choose two different input devices.")
                ids.append(b)

            streams = [MicStream(i, SAMPLE_RATE, 1) for i in ids]
            for s in streams:
                s.start()

            samples = int(SAMPLE_RATE * WINDOW_SECONDS)
            while self.running and self.collection_mode == mode:
                if mode == "auto" and self.auto_deadline is not None:
                    if time.time() >= self.auto_deadline:
                        self.running = False
                        self.collection_mode = None
                        self.root.after(0, self._auto_collection_finished)
                        break

                raw_clips = [s.read(samples) for s in streams]
                clips = [
                    process_audio(
                        raw_clips[i],
                        self.gain_a.get() if i == 0 else self.gain_b.get(),
                        self.high_pass.get(), self.noise_gate.get(),
                    )
                    for i in range(len(raw_clips))
                ]

                audio_b = clips[1] if len(clips) > 1 else None
                self.root.after(0, self.update_live, clips[0], audio_b)

                predictions = [
                    self.classifier.predict_candidates(x, top_k=len(self.classifier.categories))
                    for x in clips
                ]
                best_i = max(range(len(predictions)),
                             key=lambda i: predictions[i][0][0]["confidence"])
                candidates, meta = predictions[best_i]
                best = candidates[0]
                detected_category = best["label"]
                detected_confidence = best["confidence"]
                audio = clips[best_i]
                ai_findings = self._predict_ai_findings(audio, normalized_pass=False)

                now = time.time()

                if mode == "operator" and self.classifier.ready:
                    self._update_confirmed_drone_recording(clips, predictions, best_i, now)

                if mode == "operator":
                    self.root.after(0, self.update_result, detected_category,
                                    detected_confidence, meta, candidates, None, None, ai_findings)
                    self._record_operator_session_audio(clips)
                    self._operator_analyze_chunk(audio, candidates, detected_category,
                                                 detected_confidence, best_i, now, ai_findings)
                    time.sleep(HOP_SECONDS)
                    continue

                # ---- focus listening -------------------------------------
                focus_label = self._get_focus_label()
                if focus_label:
                    known = focus_label.lower() in [str(c).lower() for c in self.classifier.categories]
                    if known:
                        focus_confidence = self._focus_confidence(focus_label, candidates)
                        accepted = focus_confidence >= self.threshold.get()
                        result_category = focus_label
                        result_confidence = focus_confidence
                    else:
                        accepted = detected_confidence >= self.threshold.get()
                        result_category = focus_label
                        result_confidence = detected_confidence
                else:
                    accepted = detected_confidence >= self.threshold.get()
                    result_category = detected_category
                    result_confidence = detected_confidence
                # ----------------------------------------------------------

                motion_text, signal_db = self._update_regular_motion(audio, now)
                generation = self._listen_generation
                self.root.after(0, self.update_result, result_category,
                                result_confidence, meta, candidates, motion_text, signal_db, ai_findings)

                cooldown = (
                    AUTO_COLLECTION_COOLDOWN_SECONDS
                    if mode == "auto"
                    else ALERT_COOLDOWN_SECONDS
                )

                if (
                    self.classifier.ready
                    and accepted
                    and now - self.last_alert_time >= cooldown
                ):
                    # In Regular Listen the default safety gate is Drone-only unless
                    # Focus Listening has explicitly selected another label.
                    review_allowed = (
                        not self.pause_only_on_drone.get()
                        or bool(focus_label)
                        or str(result_category).strip().lower() == "drone"
                    )
                    if mode == "manual" and self.pause_after_detection.get() and not review_allowed:
                        time.sleep(HOP_SECONDS)
                        continue

                    self.last_alert_time = now
                    source = f"mic{best_i + 1}"
                    generation = self._listen_generation

                    self._save_pending_in_background(
                        audio=audio,
                        candidates=candidates,
                        source=source,
                        focus_label=focus_label,
                        mode=mode,
                        category=result_category,
                        confidence=result_confidence,
                        generation=generation,
                    )

                    if mode == "auto":
                        pass

                    elif self.pause_after_detection.get():
                        self.running = False
                        self.collection_mode = None
                        self.awaiting_review = True
                        self.resume_after_review = True
                        self.status.set(
                            f"Saving alert: {result_category} "
                            f"({result_confidence:.1%})..."
                        )

                    else:
                        self.root.after(
                            0,
                            lambda c=result_category, g=generation: self._manual_alert_beep(c, g)
                        )

                time.sleep(HOP_SECONDS)
        except Exception as e:
            error_text = str(e)
            self.root.after(0, lambda msg=error_text: messagebox.showerror("Audio error", msg))
            self.root.after(0, self.stop)
        finally:
            for s in streams:
                s.stop()
            if mode == "operator":
                self._finish_operator_session()

    def _save_pending_in_background(
        self,
        audio,
        candidates,
        source,
        focus_label,
        mode,
        category,
        confidence,
        generation=None,
    ):
        captured_generation = self._listen_generation if generation is None else int(generation)
        def worker():
            try:
                # Save the clip without blocking the microphone loop.
                if focus_label:
                    try:
                        path = save_pending_clip(
                            audio,
                            candidates,
                            source,
                            target_label=focus_label,
                        )
                    except TypeError as exc:
                        if "target_label" not in str(exc):
                            raise

                        path = save_pending_clip(
                            audio,
                            candidates,
                            source,
                        )

                        # Keep the focus label in the metadata when the
                        # older recorder.py does not support target_label.
                        try:
                            meta_path = Path(path).with_suffix(".json")
                            stored = read_pending_metadata(path)
                            stored["target_label"] = focus_label
                            meta_path.write_text(
                                json.dumps(stored, indent=2),
                                encoding="utf-8",
                            )
                        except Exception:
                            pass
                else:
                    path = save_pending_clip(
                        audio,
                        candidates,
                        source,
                    )

                def finished():
                    self.last_clip = path
                    self.last_prediction = category
                    self.last_confidence = confidence

                    if mode == "auto":
                        self.auto_saved_count += 1
                        self._auto_saved(category, confidence)
                    elif captured_generation == self._listen_generation:
                        # Only the currently active listening generation may open Review.
                        self._manual_alert_found(path, category, confidence)
                    else:
                        self.refresh_pending_count()

                self.root.after(0, finished)

            except Exception as e:
                def failed():
                    self._report_exception(
                        "Background save error",
                        type(e),
                        e,
                        e.__traceback__,
                    )

                    if mode == "manual":
                        self.awaiting_review = False
                        self.resume_after_review = False
                        self.status.set(
                            "Recording save failed — monitoring stopped."
                        )

                self.root.after(0, failed)

        threading.Thread(
            target=worker,
            daemon=True,
        ).start()

    def _manual_alert_beep(self, category, generation):
        """Play a Regular Listen alert only if it still belongs to the active session."""
        if generation != self._listen_generation or not self.running or self.collection_mode != "manual":
            return
        alert(f"{category} detected")

    def _manual_alert_found(self, path, category, confidence):
        if not path or not Path(path).exists():
            return
        self.status.set(
            f"Alert paused listening: {category} ({confidence:.1%}). Resolve it to continue."
        )
        self.refresh_pending_count()
        self.open_review(focus_path=path, resume_when_done=True)

    def _auto_saved(self, category, confidence):
        self.status.set(
            f"Auto-saved: {category} ({confidence:.1%}) — "
            f"{self.auto_saved_count} clip(s) waiting for review."
        )
        self.refresh_pending_count()

    def _auto_collection_finished(self):
        self.status.set(
            f"Automatic collection finished — {self.auto_saved_count} clip(s) saved for review."
        )
        self.refresh_pending_count()

    def _update_regular_motion(self, audio, now):
        """Estimate relative loudness trend only; absolute distance is not calibrated."""
        try:
            arr = np.asarray(audio, dtype=np.float32)
            rms = float(np.sqrt(np.mean(np.square(arr))) + 1e-12)
            db = 20.0 * math.log10(rms)
        except Exception:
            return "Relative motion: not estimated", None
        self._regular_signal_history.append((float(now), db))
        self._regular_signal_history = self._regular_signal_history[-8:]
        history = self._regular_signal_history
        if len(history) < 3:
            motion = "Relative motion: gathering signal history"
        else:
            t0, d0 = history[0]
            t1, d1 = history[-1]
            dt = max(0.25, t1 - t0)
            slope = (d1 - d0) / dt
            if slope > 0.9:
                motion = "Relative motion: likely CLOSER"
            elif slope < -0.9:
                motion = "Relative motion: likely FARTHER"
            else:
                motion = "Relative motion: likely STATIONARY"
        return motion, db

    def update_result(self, category, confidence, meta, candidates=None, motion_text=None, signal_db=None, ai_findings=None):
        self.pred.set(str(category).upper())
        self.conf.set(f"Primary confidence: {confidence:.1%}")
        if ai_findings is not None:
            formatted=self._format_ai_findings(ai_findings)
            self.regular_ai_hears_var.set("AI FINDINGS  |  " + formatted)
            self.operator_top_heard_var.set("AI CURRENTLY HEARS\n" + formatted)
        elif candidates is not None:
            try:
                top=[]
                for i,item in enumerate(candidates[:3],1):
                    if isinstance(item,dict): top.append(f"{i}. {str(item.get('label','unknown'))} {float(item.get('confidence',0.0)):.0%}")
                self.regular_ai_hears_var.set("AI HEARS   " + "   •   ".join(top) if top else "AI hears: no classification")
            except Exception:
                pass
        if motion_text: self.regular_motion_var.set(motion_text)
        self.regular_range_var.set("Range: NOT CALIBRATED — showing relative signal trend, not meters")
        if meta.get("status") == "NO_TRAINED_MODEL":
            self.status.set("Listening — no trained model yet. The waveform and levels should still work.")
        elif self.running and self.collection_mode == "auto":
            focus=self._get_focus_label()
            self.status.set(
                f"Automatic collection focused on '{focus}' at {self.threshold.get():.0%} threshold..."
                if focus else f"Automatic collection running at {self.threshold.get():.0%} threshold..."
            )
        elif self.running and self.collection_mode == "manual":
            self.status.set("Listening")

    def stop_playback(self):
        """Stop playback completely and cancel any Play All worker."""
        self._play_all_stop.set()
        with self._playback_lock:
            self._playback_paused = False
            self._playback_mode = None
            self._playback_current_path = None
        self._pygame_stop()
        if self._playback_temp:
            try:
                Path(self._playback_temp).unlink(missing_ok=True)
            except Exception:
                pass
            self._playback_temp = None
        self._update_playback_status("Not playing")


    def _make_amplified_copy(self, path, gain_percent=None):
        """Create a temporary WAV with 0–800% linear gain."""
        audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
        percent = float(self.playback_volume.get() if gain_percent is None else gain_percent)
        gain = max(0.0, min(8.0, percent / 100.0))
        audio = np.clip(audio * gain, -1.0, 1.0)
        fd, tmp = tempfile.mkstemp(prefix="acoustic_play_", suffix=".wav")
        os.close(fd)
        sf.write(tmp, audio, rate)
        return tmp


    def play_audio(self, path):
        path = Path(path)
        if not path.exists():
            messagebox.showinfo("No clip", "That recording no longer exists.")
            return
        try:
            self.stop_playback()
            import pygame
            tmp = self._make_amplified_copy(path)
            self._playback_temp = tmp
            pygame.mixer.init()
            pygame.mixer.music.load(tmp)
            pygame.mixer.music.set_volume(1.0)
            pygame.mixer.music.play()
            with self._playback_lock:
                self._playback_mode = "single"
                self._playback_current_path = path
                self._playback_paused = False
            self._update_playback_status(f"Playing: {path.name}")
        except Exception as e:
            messagebox.showerror("Playback error", str(e))


    def _pygame_stop(self):
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
                if hasattr(pygame.mixer.music, "unload"):
                    pygame.mixer.music.unload()
                pygame.mixer.quit()
        except Exception:
            pass

    def _update_playback_status(self, text):
        """Show the currently playing/paused recording in the review window."""
        def update():
            label = getattr(self, "review_play_all_status", None)
            try:
                if label is not None and label.winfo_exists():
                    label.config(text=text)
            except Exception:
                pass
        try:
            self.root.after(0, update)
        except Exception:
            pass

    def pause_playback(self):
        """Pause the current sound without advancing the queue."""
        with self._playback_lock:
            if self._playback_mode is None:
                return
            self._playback_paused = True
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.pause()
        except Exception:
            pass
        with self._playback_lock:
            path = self._playback_current_path
        if path:
            self._update_playback_status(f"Paused: {Path(path).name}")

    def resume_playback(self):
        """Resume the exact current sound, or play the selected clip if stopped."""
        with self._playback_lock:
            mode = self._playback_mode
            paused = self._playback_paused
            path = self._playback_current_path
            if paused:
                self._playback_paused = False
        if mode is not None and paused:
            try:
                import pygame
                if pygame.mixer.get_init():
                    pygame.mixer.music.unpause()
                    self._update_playback_status(f"Playing: {Path(path).name}")
                    return
            except Exception:
                pass
        if path:
            self.play_audio(path)

    def play_last(self):
        if not self.last_clip:
            messagebox.showinfo("No clip", "No alert clip has been saved yet.")
            return
        self.play_audio(self.last_clip)

    def _review_predictions(self, meta):
        """Return the top 3 AI predictions at or above 20% confidence."""
        predictions = meta.get("predictions", []) or []
        valid = []
        for item in predictions:
            try:
                label = str(item.get("label", "")).strip()
                confidence = float(item.get("confidence", 0.0))
            except Exception:
                continue
            if label and confidence >= 0.20:
                valid.append({"label": label, "confidence": confidence})
        valid.sort(key=lambda x: x["confidence"], reverse=True)
        return valid[:3]

    def _candidate_text(self, meta):
        predictions = self._review_predictions(meta)
        if not predictions:
            return "No AI predictions at or above 20% confidence"
        return "   ".join(
            f"{p['label']}: {float(p['confidence']):.1%}"
            for p in predictions
        )

    def _process_review_audio(self, audio, rate, start_s, end_s, noise_start_s, noise_end_s,
                              denoise_strength, high_pass_hz, low_pass_hz, normalize):
        """Trim + optional filter + stationary-noise reduction for a review clip."""
        from scipy.signal import butter, sosfiltfilt, stft, istft

        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        duration = len(arr) / float(rate) if rate else 0.0
        start_s = max(0.0, min(float(start_s), duration))
        end_s = max(start_s + (1.0 / max(1, rate)), min(float(end_s), duration))
        start_i = max(0, min(len(arr), int(round(start_s * rate))))
        end_i = max(start_i + 1, min(len(arr), int(round(end_s * rate))))
        segment = arr[start_i:end_i].copy()

        # Remove DC first.
        if len(segment):
            segment -= float(np.mean(segment))

        def apply_filter(x, cutoff, kind):
            cutoff = float(cutoff)
            nyq = rate * 0.5
            if cutoff <= 1.0 or cutoff >= nyq - 1.0:
                return x
            sos = butter(4, cutoff / nyq, btype=kind, output="sos")
            try:
                return sosfiltfilt(sos, x).astype(np.float32)
            except Exception:
                return x

        if float(high_pass_hz) > 0:
            segment = apply_filter(segment, high_pass_hz, "highpass")
        if float(low_pass_hz) > 0 and float(low_pass_hz) > float(high_pass_hz) + 5:
            segment = apply_filter(segment, low_pass_hz, "lowpass")

        strength = max(0.0, min(1.0, float(denoise_strength)))
        if strength > 0.001 and len(segment) >= 1024:
            noise_start_s = max(0.0, min(float(noise_start_s), duration))
            noise_end_s = max(noise_start_s + (1.0 / max(1, rate)), min(float(noise_end_s), duration))
            ns = max(0, min(len(arr), int(round(noise_start_s * rate))))
            ne = max(ns + 1, min(len(arr), int(round(noise_end_s * rate))))
            noise = arr[ns:ne].copy()
            if len(noise) >= 256:
                nperseg = min(2048, max(256, 2 ** int(np.floor(np.log2(len(segment))))))
                nperseg = min(nperseg, len(segment), len(noise))
                nperseg = max(256, nperseg) if min(len(segment), len(noise)) >= 256 else min(len(segment), len(noise))
                if nperseg >= 256:
                    noverlap = nperseg // 2
                    freqs, _, Z = stft(segment, fs=rate, nperseg=nperseg, noverlap=noverlap, boundary="zeros")
                    _, _, Zn = stft(noise, fs=rate, nperseg=nperseg, noverlap=noverlap, boundary="zeros")
                    noise_mag = np.median(np.abs(Zn), axis=1) + 1e-6
                    mag = np.abs(Z)
                    clean_mag = np.maximum(mag - strength * noise_mag[:, None], mag * (1.0 - 0.92 * strength))
                    Z_clean = clean_mag * np.exp(1j * np.angle(Z))
                    _, cleaned = istft(Z_clean, fs=rate, nperseg=nperseg, noverlap=noverlap)
                    cleaned = np.asarray(cleaned, dtype=np.float32)
                    if len(cleaned) >= len(segment):
                        segment = cleaned[:len(segment)]
                    else:
                        segment = np.pad(cleaned, (0, len(segment) - len(cleaned)))

        if normalize and len(segment):
            peak = float(np.max(np.abs(segment)))
            if peak > 1e-7:
                segment = segment * (0.95 / peak)
        return np.clip(segment, -1.0, 1.0).astype(np.float32)

    def _editor_target_labels(self):
        labels = []
        try:
            labels.extend(str(x).strip() for x in sorted(self.operator_watch_labels) if str(x).strip())
        except Exception:
            pass
        try:
            focus = self._get_focus_label()
            if focus and focus not in labels:
                labels.insert(0, focus)
        except Exception:
            pass
        known = {str(x).strip().lower() for x in getattr(self.classifier, "categories", [])}
        filtered = [x for x in labels if not known or x.lower() in known]
        return filtered or labels

    def _review_ai_drone_confidence(self, audio, rate):
        """Return model-estimated drone confidence for one audio segment, or 0 if unavailable."""
        try:
            if not self.classifier.ready:
                return 0.0
            result = self.classifier.predict_candidates(np.asarray(audio, dtype=np.float32), top_k=len(self.classifier.categories))
            candidates = result[0] if isinstance(result, tuple) and len(result) >= 1 else result
            return self._drone_candidate_confidence(candidates)
        except Exception:
            return 0.0

    def _editor_predict_candidates(self, audio, rate=None, normalized_pass=False):
        return self._predict_candidates_for_classifier(self.classifier,audio,normalized_pass=normalized_pass)

    @staticmethod
    def _merge_editor_ai_segments(segments, hop_seconds):
        """Merge adjacent AI windows with the same usable label/state."""
        if not segments:
            return []
        merged = []
        for item in sorted(segments, key=lambda x: float(x.get("start", 0.0))):
            item = dict(item)
            if not merged:
                merged.append(item)
                continue
            prev = merged[-1]
            same = (
                str(prev.get("label", "")) == str(item.get("label", ""))
                and str(prev.get("state", "")) == str(item.get("state", ""))
                and float(item.get("start", 0.0)) <= float(prev.get("end", 0.0)) + hop_seconds * 1.55
            )
            if same:
                prev["end"] = max(float(prev.get("end", 0.0)), float(item.get("end", 0.0)))
                prev["max_conf"] = max(float(prev.get("max_conf", 0.0)), float(item.get("max_conf", 0.0)))
                prev["mean_conf"] = (float(prev.get("mean_conf", 0.0)) + float(item.get("mean_conf", 0.0))) / 2.0
                prev["windows"] = int(prev.get("windows", 1)) + int(item.get("windows", 1))
                if float(item.get("second_conf", 0.0)) > float(prev.get("second_conf", 0.0)):
                    prev["second_label"] = item.get("second_label", "")
                    prev["second_conf"] = item.get("second_conf", 0.0)
            else:
                merged.append(item)
        return merged

    def _analyze_editor_recording_ai(self, arr, rate, status_var, analysis_state, timeline_canvas, summary_var, on_complete=None):
        """Scan an entire editor recording with overlapping windows and build a sound-event timeline."""
        if not self.classifier.ready:
            messagebox.showinfo(
                "AI recording analysis",
                "No trained model is loaded. Train or load a model first.",
                parent=self.root,
            )
            return
        if len(arr) < 2:
            return
        if analysis_state.get("working"):
            return

        window = max(0.5, float(WINDOW_SECONDS))
        hop = max(0.15, float(HOP_SECONDS))
        # Long recordings are still analyzable, but cap the number of windows so the editor stays responsive.
        max_windows = 260
        duration = len(arr) / float(rate)
        window_samples = max(2, int(round(window * rate)))
        hop_samples = max(1, int(round(hop * rate)))
        starts = list(range(0, max(1, len(arr) - window_samples + 1), hop_samples))
        tail_start = max(0, len(arr) - window_samples)
        if not starts or starts[-1] != tail_start:
            starts.append(tail_start)
        if len(starts) > max_windows:
            stride = max(1, int(math.ceil(len(starts) / float(max_windows))))
            starts = starts[::stride]
            if starts[-1] != tail_start:
                starts.append(tail_start)

        analysis_state["working"] = True
        status_var.set(f"AI analyzing {len(starts)} sections…")
        timeline_canvas.delete("all")

        def worker():
            windows = []
            try:
                for index, start_sample in enumerate(starts, start=1):
                    segment = np.asarray(arr[start_sample:start_sample + window_samples], dtype=np.float32)
                    if len(segment) < window_samples:
                        segment = np.pad(segment, (0, window_samples - len(segment)))
                    rms = float(np.sqrt(np.mean(np.square(segment))) + 1e-12)
                    candidates = self._editor_predict_candidates(segment, rate, normalized_pass=False)
                    # Very quiet sections get a second analysis-only pass with gain normalization.
                    normalized_candidates = []
                    p995 = float(np.percentile(np.abs(segment), 99.5)) if len(segment) else 0.0
                    if p995 < 0.03:
                        normalized_candidates = self._editor_predict_candidates(segment, rate, normalized_pass=True)
                        if normalized_candidates:
                            merged = {}
                            for item in candidates + normalized_candidates:
                                key = item["label"]
                                merged[key] = max(float(item["confidence"]), float(merged.get(key, 0.0)))
                            candidates = sorted(
                                ({"label": k, "confidence": v} for k, v in merged.items()),
                                key=lambda x: x["confidence"], reverse=True
                            )[:5]
                    if not candidates:
                        candidates = [{"label": "unknown", "confidence": 0.0}]
                    top = candidates[0]
                    second = candidates[1] if len(candidates) > 1 else {"label": "", "confidence": 0.0}
                    top_conf = float(top.get("confidence", 0.0))
                    second_conf = float(second.get("confidence", 0.0))
                    margin = top_conf - second_conf
                    # Conservative quality states: only confident sections become training suggestions.
                    if top_conf >= 0.65 and margin >= 0.12:
                        state = "confident"
                    elif top_conf >= 0.45:
                        state = "mixed"
                    else:
                        state = "background"
                    s = start_sample / float(rate)
                    e = min(duration, (start_sample + window_samples) / float(rate))
                    # Timeline contribution is the hop interval, not the overlapping window duration.
                    contribution_end = min(duration, s + hop)
                    windows.append({
                        "start": s,
                        "end": max(s, contribution_end),
                        "window_end": e,
                        "label": str(top.get("label", "unknown")),
                        "max_conf": top_conf,
                        "mean_conf": top_conf,
                        "second_label": str(second.get("label", "")),
                        "second_conf": second_conf,
                        "margin": margin,
                        "state": state,
                        "rms": rms,
                        "windows": 1,
                        "top_candidates": candidates[:3],
                    })
                    if index == len(starts) or index % 10 == 0:
                        self.root.after(0, lambda i=index, total=len(starts): status_var.set(f"AI analyzing {i}/{total} sections…"))

                merged = self._merge_editor_ai_segments(windows, hop)
                labels = {}
                total_time = max(duration, 1e-9)
                for item in merged:
                    contribution = max(0.0, float(item["end"]) - float(item["start"]))
                    key = str(item.get("label", "unknown"))
                    labels.setdefault(key, {"time": 0.0, "max_conf": 0.0, "segments": 0})
                    labels[key]["time"] += contribution
                    labels[key]["max_conf"] = max(labels[key]["max_conf"], float(item.get("max_conf", 0.0)))
                    labels[key]["segments"] += 1
                # A compact list of target-like segments: confident non-background windows.
                confident = [x for x in merged if x.get("state") == "confident"]
                uncertain = [x for x in merged if x.get("state") == "mixed"]
                background = [x for x in merged if x.get("state") == "background"]
                primary_label = max(labels.items(), key=lambda kv: kv[1]["time"])[0] if labels else "unknown"
                target_time = sum(max(0.0, float(x["end"]) - float(x["start"])) for x in confident)
                background_time = sum(max(0.0, float(x["end"]) - float(x["start"])) for x in background)
                uncertain_time = sum(max(0.0, float(x["end"]) - float(x["start"])) for x in uncertain)

                result = {
                    "windows": windows,
                    "segments": merged,
                    "labels": labels,
                    "primary_label": primary_label,
                    "confident": confident,
                    "mixed": uncertain,
                    "background": background,
                    "target_coverage": min(1.0, target_time / total_time),
                    "background_coverage": min(1.0, background_time / total_time),
                    "mixed_coverage": min(1.0, uncertain_time / total_time),
                    "duration": duration,
                    "window_seconds": window,
                    "hop_seconds": hop,
                }

                def apply():
                    analysis_state["result"] = result
                    analysis_state["working"] = False
                    draw_ai_timeline = analysis_state.get("draw_timeline")
                    if draw_ai_timeline:
                        draw_ai_timeline()
                    summary_var.set(
                        f"AI: {len(merged)} sound region(s) • primary = {primary_label} • "
                        f"confident {result['target_coverage']:.0%} • mixed {result['mixed_coverage']:.0%} • background {result['background_coverage']:.0%}"
                    )
                    status_var.set(
                        f"AI analysis complete • {len(confident)} confident region(s), "
                        f"{len(uncertain)} mixed, {len(background)} background. Click a region to load it into KEEP markers."
                    )
                    callback = on_complete or analysis_state.get("on_complete")
                    if callable(callback):
                        try:
                            callback()
                        except Exception as cb_exc:
                            self._report_exception("AI completion callback error", type(cb_exc), cb_exc, cb_exc.__traceback__)
                self.root.after(0, apply)
            except Exception as exc:
                def failed():
                    analysis_state["working"] = False
                    status_var.set("AI analysis failed.")
                    self._report_exception("AI recording analysis error", type(exc), exc, exc.__traceback__)
                self.root.after(0, failed)

        threading.Thread(target=worker, daemon=True).start()

    def _suggest_review_markers_with_ai(self, arr, rate, duration, start_var, end_var, noise_start_var, noise_end_var, status_var, draw_wave):
        """Suggest KEEP/NOISE regions using target labels from Operator Settings."""
        if not self.classifier.ready:
            status_var.set("AI suggestion unavailable — no trained model is loaded.")
            return
        target_labels = self._editor_target_labels()
        if not target_labels:
            status_var.set("AI suggestion unavailable — select target classes in Operator Settings.")
            return
        target_norm = {x.lower(): x for x in target_labels}
        window = max(0.5, float(WINDOW_SECONDS))
        hop = max(0.25, float(HOP_SECONDS))
        window_samples = max(2, int(round(window * rate)))
        hop_samples = max(1, int(round(hop * rate)))
        starts = list(range(0, max(1, len(arr) - window_samples + 1), hop_samples))
        tail = max(0, len(arr) - window_samples)
        if not starts or starts[-1] != tail:
            starts.append(tail)
        starts = starts[:120]
        status_var.set(f"AI is looking for: {', '.join(target_labels)} • scanning {len(starts)} sections…")

        def score_target(candidates):
            best = {"label": "", "confidence": 0.0}
            for item in candidates or []:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("label", "")).strip()
                try:
                    conf = float(item.get("confidence", 0.0))
                except Exception:
                    conf = 0.0
                if label.lower() in target_norm and conf > best["confidence"]:
                    best = {"label": target_norm[label.lower()], "confidence": max(0.0, min(1.0, conf))}
            return best

        def worker():
            scored = []
            try:
                for i in starts:
                    seg = np.asarray(arr[i:i + window_samples], dtype=np.float32)
                    if len(seg) < window_samples:
                        seg = np.pad(seg, (0, window_samples - len(seg)))
                    candidates = self._editor_predict_candidates(seg, rate, normalized_pass=False)
                    best = score_target(candidates)
                    p995 = float(np.percentile(np.abs(seg), 99.5)) if len(seg) else 0.0
                    if p995 < 0.03:
                        norm_best = score_target(self._editor_predict_candidates(seg, rate, normalized_pass=True))
                        if norm_best["confidence"] > best["confidence"]:
                            best = norm_best
                    scored.append({
                        "start": i / rate,
                        "end": min(duration, (i + window_samples) / rate),
                        "conf": float(best["confidence"]),
                        "label": best["label"],
                        "rms": float(np.sqrt(np.mean(np.square(seg))) + 1e-12),
                    })
                if not scored:
                    self.root.after(0, lambda: status_var.set("AI could not evaluate the recording."))
                    return
                best = max(scored, key=lambda x: x["conf"])
                if best["conf"] < 0.55:
                    self.root.after(0, lambda: status_var.set(
                        f"AI found no strong {', '.join(target_labels)} region (best {best['label'] or 'none'} {best['conf']:.1%})."
                    ))
                    return
                pool = [x for x in scored if x["conf"] >= max(0.55, best["conf"] * 0.72)]
                selected = [best]
                for item in pool:
                    if item is best:
                        continue
                    if abs(item["start"] - best["start"]) <= window * 2.4:
                        selected.append(item)
                keep_start = min(x["start"] for x in selected)
                keep_end = max(x["end"] for x in selected)
                if keep_end - keep_start > max(5.0, duration * 0.75):
                    keep_start, keep_end = best["start"], best["end"]
                audible_floor = max(1e-7, float(np.percentile([x["rms"] for x in scored], 20)))
                noise_pool = [x for x in scored if x["rms"] >= audible_floor and x["conf"] <= 0.30]
                if not noise_pool:
                    noise_pool = sorted(scored, key=lambda x: (x["conf"], -x["rms"]))[:max(1, min(5, len(scored)))]
                noise = min(noise_pool, key=lambda x: (x["conf"], -x["rms"]))

                def apply():
                    start_var.set(max(0.0, min(duration, keep_start)))
                    end_var.set(max(start_var.get() + 1.0 / max(1, rate), min(duration, keep_end)))
                    noise_start_var.set(max(0.0, min(duration, noise["start"])))
                    noise_end_var.set(max(noise_start_var.get() + 1.0 / max(1, rate), min(duration, noise["end"])))
                    draw_wave()
                    status_var.set(
                        f"AI KEEP suggestion: {best['label']} {best['conf']:.1%} • {start_var.get():.2f}–{end_var.get():.2f}s • "
                        f"targets: {', '.join(target_labels)} • noise sample {noise_start_var.get():.2f}–{noise_end_var.get():.2f}s"
                    )
                self.root.after(0, apply)
            except Exception as exc:
                self.root.after(0, lambda err=exc: self._report_exception("AI marker suggestion error", type(err), err, err.__traceback__))

        threading.Thread(target=worker, daemon=True).start()

    def open_pending_wave_editor(self, path, parent=None, on_saved=None):
        """Open pending audio in a shared tabbed editor window.

        Multiple recordings share one editor window. Each tab owns its own
        markers/preview state, and closing one tab cannot destroy the others.
        """
        path = Path(path)
        if not path.exists():
            messagebox.showinfo("Audio editor", "That pending WAV no longer exists.", parent=parent or self.root)
            return

        self._stop_play_all()

        editor = getattr(self, "_pending_editor_window", None)
        notebook = getattr(self, "_pending_editor_notebook", None)
        tabs = getattr(self, "_pending_editor_tabs", {})

        if editor is not None and notebook is not None:
            try:
                if not editor.winfo_exists():
                    editor = None
                    notebook = None
            except Exception:
                editor = None
                notebook = None

        if editor is None or notebook is None:
            editor = tk.Toplevel(parent or self.root)
            editor.title("Audio Editor — tabs")
            self._fit_toplevel_to_screen(editor, 1450, 980, min_width=1050, min_height=720)
            editor.minsize(1050, 720)
            editor.transient(parent or self.root)
            try:
                editor.resizable(True, True)
            except Exception:
                pass
            self._add_window_controls(editor, editor, "AUDIO EDITOR")
            header = ttk.Frame(editor)
            header.pack(fill="x", padx=10, pady=(2, 2))
            ttk.Label(header, text="Each recording opens as a tab. Closing one tab leaves the others open.", foreground="#555").pack(side="left", padx=12)
            notebook = ttk.Notebook(editor)
            notebook.pack(fill="both", expand=True, padx=8, pady=(4, 8))

            self._pending_editor_window = editor
            self._pending_editor_notebook = notebook
            self._pending_editor_tabs = {}
            tabs = self._pending_editor_tabs

            def close_all_editor_tabs():
                try:
                    self.stop_playback()
                except Exception:
                    pass
                for tab_id in list(notebook.tabs()):
                    try:
                        notebook.forget(tab_id)
                    except Exception:
                        pass
                try:
                    editor.destroy()
                except Exception:
                    pass
                self._pending_editor_window = None
                self._pending_editor_notebook = None
                self._pending_editor_tabs = {}

            bottom = ttk.Frame(editor)
            bottom.pack(fill="x", padx=8, pady=(0, 8))
            ttk.Button(bottom, text="CLOSE EDITOR", command=close_all_editor_tabs).pack(side="right")
            editor.protocol("WM_DELETE_WINDOW", close_all_editor_tabs)

        key = str(path.resolve())
        if key in tabs:
            try:
                notebook.select(tabs[key])
                editor.lift()
                editor.focus_force()
                return
            except Exception:
                tabs.pop(key, None)

        tab = ttk.Frame(notebook)
        notebook.add(tab, text=path.name[:42])
        tabs[key] = tab
        notebook.select(tab)
        editor.lift()
        try:
            editor.focus_force()
        except Exception:
            pass

        self._add_pending_wave_editor_tab(path, notebook, tab, on_saved=on_saved, editor_window=editor)

    def _add_pending_wave_editor_tab(self, path, notebook, tab, on_saved=None, editor_window=None):
        path = Path(path)
        if not path.exists():
            messagebox.showinfo("Audio editor", "That pending WAV no longer exists.", parent=editor_window or self.root)
            return
        editor_window = editor_window or getattr(self, "_pending_editor_window", self.root)

        try:
            raw, rate = sf.read(str(path), dtype="float32", always_2d=False)
            arr = np.asarray(raw, dtype=np.float32)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
            arr = arr.reshape(-1)
            if len(arr) < 2:
                raise ValueError("The WAV contains too little audio to edit.")
        except Exception as e:
            self._report_exception("Pending WAV load error", type(e), e, e.__traceback__)
            return

        win = editor_window
        body, _canvas, _vbar, _hbar = self._make_scrollable_body(tab, min_width=1000)

        duration = len(arr) / float(rate)
        start_var = tk.DoubleVar(value=0.0)
        end_var = tk.DoubleVar(value=duration)
        noise_start_var = tk.DoubleVar(value=0.0)
        noise_end_var = tk.DoubleVar(value=min(0.5, duration))
        denoise_var = tk.DoubleVar(value=0.0)
        hp_var = tk.DoubleVar(value=50.0)
        lp_default = min(12000.0, max(1000.0, rate * 0.45))
        lp_var = tk.DoubleVar(value=lp_default)
        normalize_var = tk.BooleanVar(value=False)
        status_var = tk.StringVar(value=f"{duration:.2f}s • {rate:,} Hz • original preserved until you save")

        ai_analysis = {"working": False, "result": None, "draw_timeline": None, "on_complete": None, "auto_started": False}
        ai_summary_var = tk.StringVar(value="AI timeline: not analyzed yet")

        ttk.Label(body, text="Pending Audio Editor", font=("Segoe UI", 16, "bold")).pack(anchor="w", padx=14, pady=(12, 2))
        ttk.Label(body, text=path.name, wraplength=920).pack(anchor="w", padx=14, pady=(0, 8))

        wave_frame = ttk.LabelFrame(body, text="Original waveform")
        wave_frame.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        canvas = tk.Canvas(wave_frame, height=170, background="black", highlightthickness=0)
        canvas.pack(fill="both", expand=True, padx=8, pady=8)

        ai_frame = ttk.LabelFrame(body, text="AI sound-event timeline")
        ai_frame.pack(fill="x", padx=14, pady=(0, 10))
        ai_canvas = tk.Canvas(ai_frame, height=88, background="#101315", highlightthickness=0)
        ai_canvas.pack(fill="x", padx=8, pady=(8, 4))
        target_text = ", ".join(self._editor_target_labels()) or "none configured"
        ttk.Label(ai_frame, text=f"AI target classes from settings: {target_text}", foreground="#0a6", wraplength=920).pack(anchor="w", padx=8, pady=(4, 2))
        ttk.Label(ai_frame, textvariable=ai_summary_var, foreground="#555", wraplength=920, justify="left").pack(anchor="w", padx=8, pady=(0, 6))
        ai_legend = ttk.Label(ai_frame, text="Green = AI-confident • Yellow = mixed/uncertain • Gray = background • Click a region to place KEEP markers", foreground="#555")
        ai_legend.pack(anchor="w", padx=8, pady=(0, 7))

        def draw_editor_wave():
            canvas.delete("all")
            w = max(700, canvas.winfo_width())
            h = max(170, canvas.winfo_height())
            timeline_h = 22
            mid = timeline_h + (h - timeline_h) / 2.0
            amp = max(20.0, (h - timeline_h) * 0.40)

            if len(arr) < 2 or duration <= 0:
                return

            # Selection bands first: dark outside the kept interval, and a subtle orange band for the noise profile.
            start_value, end_value, noise_start_value, noise_end_value = _marker_values()
            s = start_value / duration
            e = end_value / duration
            ns = noise_start_value / duration
            ne = noise_end_value / duration
            canvas.create_rectangle(0, timeline_h, w * s, h, fill="#101010", outline="")
            canvas.create_rectangle(w * e, timeline_h, w, h, fill="#101010", outline="")
            canvas.create_rectangle(w * ns, timeline_h, w * ne, h, fill="#3a2410", outline="")

            # Time grid, similar to a video/audio editor timeline.
            tick_count = max(5, min(12, int(math.ceil(duration / 2.0))))
            tick_step = duration / tick_count
            for i in range(tick_count + 1):
                tt = min(duration, i * tick_step)
                x = (tt / duration) * w
                canvas.create_line(x, timeline_h, x, h, fill="#333333", width=1)
                canvas.create_text(x + 2, 2, text=f"{tt:.1f}s", fill="#bdbdbd", anchor="nw", font=("Segoe UI", 8))

            # Draw an amplitude envelope (min/max per bin) rather than a single sampled line.
            # Apply display-only auto-gain so very quiet recordings still show a useful waveform.
            # This NEVER changes the audio saved to disk.
            try:
                p995 = float(np.percentile(np.abs(arr), 99.5))
            except Exception:
                p995 = 0.0
            display_gain = min(100.0, max(1.0, 0.82 / max(p995, 1e-6)))
            display_arr = np.clip(arr * display_gain, -1.0, 1.0)
            bins = max(240, min(1800, int(w * 1.35)))
            samples_per_bin = max(1, int(math.ceil(len(arr) / bins)))
            actual_bins = min(bins, max(1, int(math.ceil(len(arr) / samples_per_bin))))
            for i in range(actual_bins):
                a = i * samples_per_bin
                b = min(len(arr), (i + 1) * samples_per_bin)
                seg = display_arr[a:b]
                if len(seg) == 0:
                    continue
                lo = float(np.min(seg))
                hi = float(np.max(seg))
                x = (i / max(1, actual_bins - 1)) * w
                y0 = mid - hi * amp
                y1 = mid - lo * amp
                # Highlight kept waveform, dimmed waveform outside the selected region.
                inside = s <= (x / w) <= e
                wave_color = "#62d8ff" if inside else "#4b6570"
                canvas.create_line(x, y0, x, y1, fill=wave_color, width=1)

            canvas.create_line(0, mid, w, mid, fill="#505050")
            canvas.create_text(6, timeline_h + 4, text=f"DISPLAY AUTO-GAIN ×{display_gain:.1f}",
                               fill="#9ad7ff", anchor="nw", font=("Segoe UI", 8))

            # Marker lines: white = keep boundaries, orange = noise-profile boundaries.
            canvas.create_line(w * s, timeline_h, w * s, h, fill="white", width=3)
            canvas.create_line(w * e, timeline_h, w * e, h, fill="white", width=3)
            canvas.create_line(w * ns, timeline_h, w * ns, h, fill="orange", width=2, dash=(5, 3))
            canvas.create_line(w * ne, timeline_h, w * ne, h, fill="orange", width=2, dash=(5, 3))

            canvas.create_text(w * s + 4, h - 4, text="KEEP FROM", fill="white", anchor="sw", font=("Segoe UI", 8, "bold"))
            canvas.create_text(w * e - 4, h - 4, text="KEEP TO", fill="white", anchor="se", font=("Segoe UI", 8, "bold"))
            canvas.create_text(w * ns + 4, timeline_h + 4, text="NOISE", fill="orange", anchor="nw", font=("Segoe UI", 8, "bold"))
        def draw_ai_timeline():
            ai_canvas.delete("all")
            result = ai_analysis.get("result") or {}
            segments = result.get("segments", []) or []
            w = max(760, ai_canvas.winfo_width())
            h = max(88, ai_canvas.winfo_height())
            if not segments or duration <= 0:
                ai_canvas.create_text(8, 8, text="Run ANALYZE WHOLE RECORDING to build the AI timeline.", fill="#bdbdbd", anchor="nw", font=("Segoe UI", 9))
                return
            label_colors = {}
            palette = ["#19a974", "#29a3d8", "#a35bd6", "#d58b27", "#d64b7a", "#6aa84f", "#5b78c7", "#be5b8c"]
            for idx, seg in enumerate(segments):
                label = str(seg.get("label", "unknown"))
                state = str(seg.get("state", "background"))
                if label not in label_colors:
                    label_colors[label] = palette[len(label_colors) % len(palette)]
                x0 = max(0.0, min(w, float(seg.get("start", 0.0)) / duration * w))
                x1 = max(x0 + 1.0, min(w, float(seg.get("end", 0.0)) / duration * w))
                if state == "confident":
                    fill = label_colors[label]
                    outline = "#e8fff2"
                elif state == "mixed":
                    fill = "#b89b3b"
                    outline = "#fff2a8"
                else:
                    fill = "#4b555a"
                    outline = "#6c7478"
                tag = f"ai_seg_{idx}"
                ai_canvas.create_rectangle(x0, 30, x1, h - 8, fill=fill, outline=outline, tags=(tag, "ai_segment"))
                width = x1 - x0
                if width >= 42:
                    ai_canvas.create_text((x0 + x1) / 2, 44, text=f"{label}", fill="white", font=("Segoe UI", 8, "bold"), tags=(tag,))
                    if width >= 62:
                        ai_canvas.create_text((x0 + x1) / 2, 60, text=f"{float(seg.get('max_conf', 0.0)):.0%}", fill="white", font=("Segoe UI", 8), tags=(tag,))
            tick_count = max(5, min(12, int(math.ceil(duration / 2.0))))
            for i in range(tick_count + 1):
                tt = min(duration, (duration / tick_count) * i)
                x = tt / duration * w
                ai_canvas.create_line(x, 0, x, h, fill="#303538")
                ai_canvas.create_text(x + 2, 3, text=f"{tt:.1f}s", fill="#bdbdbd", anchor="nw", font=("Segoe UI", 8))

        def on_ai_timeline_click(event):
            result = ai_analysis.get("result") or {}
            segments = result.get("segments", []) or []
            if not segments:
                return
            w = max(1, ai_canvas.winfo_width())
            t = max(0.0, min(duration, float(event.x) / float(w) * duration))
            chosen = None
            for seg in segments:
                if float(seg.get("start", 0.0)) <= t <= float(seg.get("end", 0.0)):
                    chosen = seg
                    break
            if chosen is None:
                chosen = min(segments, key=lambda seg: abs(((float(seg.get("start", 0.0)) + float(seg.get("end", 0.0))) / 2.0) - t))
            s0 = max(0.0, min(duration, float(chosen.get("start", 0.0))))
            e0 = max(s0 + 1.0 / max(1, rate), min(duration, float(chosen.get("window_end", chosen.get("end", s0)))))
            start_var.set(s0)
            end_var.set(e0)
            status_var.set(
                f"AI region selected: {chosen.get('label', 'unknown')} {float(chosen.get('max_conf', 0.0)):.1%} "
                f"• {s0:.2f}–{e0:.2f}s • {chosen.get('state', 'background').upper()}"
            )
            draw_editor_wave()

        ai_analysis["draw_timeline"] = draw_ai_timeline
        ai_canvas.bind("<Configure>", lambda _e: draw_ai_timeline())
        ai_canvas.bind("<Button-1>", on_ai_timeline_click)
        draw_ai_timeline()

        canvas.bind("<Configure>", lambda _e: draw_editor_wave())
        ttk.Label(
            wave_frame,
            text="Timeline: drag markers • CTRL+click places the selected marker and advances • SHIFT+click moves the red playhead • V cycles START → END → NOISE START → NOISE END • SPACE plays/pauses.",
            foreground="#555", wraplength=900, justify="left"
        ).pack(anchor="w", padx=8, pady=(0, 4))
        ttk.Label(
            wave_frame, text="Playback position appears as a red vertical playhead while the WAV is playing.",
            foreground="#777"
        ).pack(anchor="w", padx=8, pady=(0, 8))

        marker_drag = {"name": None}

        def _marker_float(var, default=0.0):
            """Read a Tk marker variable safely, including during intermediate blank states."""
            try:
                value = var.get()
                if value is None:
                    return float(default)
                text = str(value).strip()
                if not text:
                    return float(default)
                return float(text)
            except (TypeError, ValueError, tk.TclError):
                return float(default)

        def _marker_values():
            start_value = max(0.0, min(duration, _marker_float(start_var, 0.0)))
            end_value = max(0.0, min(duration, _marker_float(end_var, duration)))
            noise_start_value = max(0.0, min(duration, _marker_float(noise_start_var, 0.0)))
            noise_end_value = max(0.0, min(duration, _marker_float(noise_end_var, min(0.5, duration))))
            if end_value < start_value:
                end_value = start_value
            if noise_end_value < noise_start_value:
                noise_end_value = noise_start_value
            return start_value, end_value, noise_start_value, noise_end_value

        def x_to_time(x):
            w = max(1, canvas.winfo_width())
            return max(0.0, min(duration, (float(x) / float(w)) * duration))

        def marker_positions():
            w = max(1, canvas.winfo_width())
            start_value, end_value, noise_start_value, noise_end_value = _marker_values()
            return {
                "start": (start_value / duration) * w,
                "end": (end_value / duration) * w,
                "noise_start": (noise_start_value / duration) * w,
                "noise_end": (noise_end_value / duration) * w,
            }

        def choose_nearest_marker(x):
            positions = marker_positions()
            nearest = min(positions, key=lambda k: abs(positions[k] - x))
            if abs(positions[nearest] - x) <= 18:
                return nearest
            return None

        def move_marker(name, value):
            value = max(0.0, min(duration, float(value)))
            start_value, end_value, noise_start_value, noise_end_value = _marker_values()
            min_step = 1.0 / max(1, rate)
            if name == "start":
                start_var.set(min(value, max(0.0, end_value - min_step)))
            elif name == "end":
                end_var.set(max(value, min(duration, start_value + min_step)))
            elif name == "noise_start":
                noise_start_var.set(min(value, max(0.0, noise_end_value - min_step)))
            elif name == "noise_end":
                noise_end_var.set(max(value, min(duration, noise_start_value + min_step)))
            draw_editor_wave()

        marker_cycle = ["start", "end", "noise_start", "noise_end"]

        def cycle_marker_choice(_event=None):
            current = marker_choice.get() if marker_choice.get() in marker_cycle else "start"
            idx = marker_cycle.index(current)
            next_marker = marker_cycle[(idx + 1) % len(marker_cycle)]
            marker_choice.set(next_marker)
            status_var.set(f"Marker selection: {next_marker.replace('_', ' ').upper()} • click/drag or CTRL+click on waveform")
            try:
                canvas.focus_set()
            except Exception:
                pass
            return "break"

        def on_marker_press(event):
            # Normal click: drag the nearest marker, or place the selected marker.
            # CTRL+click: place the current marker at the click position, then advance
            # to the next marker: START → END → NOISE START → NOISE END → START.
            if event.state & 0x0004:
                marker = marker_choice.get() if marker_choice.get() in marker_cycle else "start"
                move_marker(marker, x_to_time(event.x))
                idx = marker_cycle.index(marker)
                next_marker = marker_cycle[(idx + 1) % len(marker_cycle)]
                marker_choice.set(next_marker)
                status_var.set(f"CTRL+click placed {marker.replace('_', ' ').upper()} at {x_to_time(event.x):.2f}s • next: {next_marker.replace('_', ' ').upper()}")
                marker_drag["name"] = None
                canvas.configure(cursor="")
                return "break"

            name = choose_nearest_marker(event.x)
            if name:
                marker_drag["name"] = name
                marker_choice.set(name)
                canvas.configure(cursor="sb_h_double_arrow")
                return
            marker = marker_choice.get()
            marker_drag["name"] = marker
            move_marker(marker, x_to_time(event.x))

        def on_marker_drag(event):
            name = marker_drag.get("name")
            if name:
                move_marker(name, x_to_time(event.x))

        def on_marker_release(_event):
            marker_drag["name"] = None
            canvas.configure(cursor="")

        canvas.bind("<ButtonPress-1>", on_marker_press)
        canvas.bind("<B1-Motion>", on_marker_drag)
        canvas.bind("<ButtonRelease-1>", on_marker_release)
        canvas.configure(takefocus=True)
        win.bind("<KeyPress-v>", cycle_marker_choice, add="+")
        win.bind("<KeyPress-V>", cycle_marker_choice, add="+")
        draw_editor_wave()

        editor_play = {"playing": False, "paused": False, "path": None, "duration": duration, "after": None, "offset": 0.0, "position": 0.0}

        def draw_editor_playhead(position):
            # Red vertical playhead showing the current playback position.
            try:
                c_w = max(1, canvas.winfo_width())
                x = max(0.0, min(1.0, float(position) / max(duration, 1e-9))) * c_w
                canvas.delete("playhead")
                canvas.create_line(x, 22, x, max(23, canvas.winfo_height()), fill="#ff3344", width=3, tags="playhead")
                canvas.create_line(x, 0, x, 22, fill="#ff3344", width=3, tags="playhead")
                canvas.create_text(x + 4 if x < c_w - 70 else x - 4, 2, text=f"PLAY {position:.2f}s",
                                   fill="#ff3344", anchor="nw" if x < c_w - 70 else "ne",
                                   font=("Segoe UI", 8, "bold"), tags="playhead")
            except Exception:
                pass

        def shift_seek(event):
            position = x_to_time(event.x)
            editor_play["position"] = position
            editor_play["offset"] = position
            draw_editor_playhead(position)
            status_var.set(f"Play position set to {position:.2f}s — press SPACE to play/pause")
            return "break"

        canvas.bind("<Shift-Button-1>", shift_seek, add="+")

        def stop_editor_playback_line(reset=False):
            editor_play["playing"] = False
            if editor_play.get("after") is not None:
                try:
                    win.after_cancel(editor_play["after"])
                except Exception:
                    pass
                editor_play["after"] = None
            if reset:
                draw_editor_playhead(0.0)

        def editor_play_path(play_path, length_seconds, label, start_position=0.0):
            stop_editor_playback_line(reset=False)
            try:
                self.stop_playback()
                import pygame
                tmp = self._make_amplified_copy(play_path)
                self._playback_temp = tmp
                pygame.mixer.init()
                pygame.mixer.music.load(str(tmp))
                pygame.mixer.music.set_volume(1.0)
                start_position = max(0.0, min(float(length_seconds), float(start_position)))
                pygame.mixer.music.play(start=start_position)
                with self._playback_lock:
                    self._playback_mode = "editor"
                    self._playback_current_path = Path(play_path)
                    self._playback_paused = False
            except Exception as exc:
                self._report_exception("Editor playback error", type(exc), exc, exc.__traceback__)
                return
            editor_play["playing"] = True
            editor_play["paused"] = False
            editor_play["path"] = Path(play_path)
            editor_play["duration"] = max(0.01, float(length_seconds))
            editor_play["offset"] = start_position
            editor_play["position"] = start_position
            status_var.set(label + (f" from {start_position:.2f}s" if start_position > 0 else ""))
            draw_editor_playhead(start_position)

            def tick():
                if not editor_play["playing"]:
                    return
                pos = editor_play.get("offset", 0.0)
                try:
                    import pygame
                    if pygame.mixer.get_init():
                        pos = editor_play.get("offset", 0.0) + max(0.0, pygame.mixer.music.get_pos() / 1000.0)
                except Exception:
                    pass
                pos = min(editor_play["duration"], pos)
                editor_play["position"] = pos
                draw_editor_playhead(pos)
                if pos >= editor_play["duration"] - 0.02:
                    editor_play["playing"] = False
                    editor_play["paused"] = False
                    editor_play["after"] = None
                    return
                editor_play["after"] = win.after(40, tick)
            tick()

        def toggle_editor_space(_event=None):
            if editor_play.get("playing") and not editor_play.get("paused"):
                self.pause_playback()
                editor_play["paused"] = True
                status_var.set(f"Paused at {editor_play.get('position', 0.0):.2f}s — SPACE to resume")
                return "break"
            if editor_play.get("playing") and editor_play.get("paused"):
                self.resume_playback()
                editor_play["paused"] = False
                status_var.set(f"Playing from {editor_play.get('position', 0.0):.2f}s")
                return "break"
            editor_play_path(path, duration, "Playing original WAV", start_position=float(editor_play.get("position", 0.0)))
            return "break"

        # Space should always control editor playback, even when the last click
        # focused a button such as MAXIMIZE/RESTORE. Bind Space to every editor
        # descendant widget so normal Tk Button class bindings cannot hijack it.
        def _bind_editor_space_recursive(widget):
            try:
                widget.bind("<space>", toggle_editor_space, add="+")
            except Exception:
                pass
            try:
                for child in widget.winfo_children():
                    _bind_editor_space_recursive(child)
            except Exception:
                pass

        controls = ttk.LabelFrame(body, text="Trim + isolate")
        controls.pack(fill="x", padx=14, pady=(0, 10))
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(4, weight=1)

        def add_spin(row, col, label, var, from_, to, increment, fmt="%.2f"):
            ttk.Label(controls, text=label).grid(row=row, column=col, sticky="w", padx=8, pady=5)
            spin = tk.Spinbox(controls, textvariable=var, from_=from_, to=to, increment=increment, width=10, format=fmt)
            spin.grid(row=row, column=col + 1, sticky="w", padx=8, pady=5)
            return spin

        add_spin(0, 0, "Keep from (s)", start_var, 0.0, duration, 0.01)
        add_spin(0, 2, "Keep to (s)", end_var, 0.0, duration, 0.01)
        add_spin(1, 0, "Noise sample from (s)", noise_start_var, 0.0, duration, 0.01)
        add_spin(1, 2, "Noise sample to (s)", noise_end_var, 0.0, duration, 0.01)
        add_spin(2, 0, "High-pass Hz", hp_var, 0.0, max(100.0, rate * 0.49), 10.0, fmt="%.0f")
        add_spin(2, 2, "Low-pass Hz", lp_var, 100.0, max(200.0, rate * 0.49), 100.0, fmt="%.0f")

        ttk.Label(controls, text="Stationary noise reduction").grid(row=3, column=0, sticky="w", padx=8, pady=5)
        denoise_scale = ttk.Scale(controls, from_=0.0, to=1.0, variable=denoise_var, orient="horizontal", length=230)
        denoise_scale.grid(row=3, column=1, sticky="ew", padx=8, pady=5)
        denoise_label = ttk.Label(controls, text=f"{denoise_var.get():.0%}")
        denoise_label.grid(row=3, column=2, sticky="w", padx=8, pady=5)
        denoise_var.trace_add("write", lambda *_: denoise_label.config(text=f"{denoise_var.get():.0%}"))
        ttk.Checkbutton(controls, text="Normalize final level", variable=normalize_var).grid(row=3, column=3, columnspan=2, sticky="w", padx=8, pady=5)

        ttk.Label(controls, text=(
            "Stationary noise reduction estimates the steady background spectrum from the orange region and subtracts part of it. "
            "Normalize final level scales the result so its loudest peak is about -0.45 dBFS (0.95 full scale); it can also raise background noise."
        ), foreground="#555", wraplength=850, justify="left").grid(row=4, column=0, columnspan=5, sticky="w", padx=8, pady=(2, 8))

        marker_choice = tk.StringVar(value="start")
        ttk.Label(controls, text="Click on waveform to place:").grid(row=5, column=0, sticky="w", padx=8, pady=5)
        ttk.Combobox(
            controls, textvariable=marker_choice,
            values=["start", "end", "noise_start", "noise_end"],
            state="readonly", width=18,
        ).grid(row=5, column=1, sticky="w", padx=8, pady=5)
        ttk.Label(controls, text="Or drag the white/orange lines directly.", foreground="#555").grid(row=5, column=2, columnspan=2, sticky="w", padx=8, pady=5)
        ttk.Label(controls, text="Press V to cycle", foreground="#0a6").grid(row=5, column=4, sticky="e", padx=8, pady=5)

        actions = ttk.Frame(body)
        actions.pack(fill="x", padx=14, pady=(0, 8))
        ttk.Button(actions, text="▶ PLAY ORIGINAL", command=lambda: editor_play_path(path, duration, "Playing original WAV")).pack(side="left", padx=(0, 6))
        ttk.Button(
            actions, text="🤖 ANALYZE WHOLE RECORDING",
            command=lambda: self._analyze_editor_recording_ai(arr, rate, status_var, ai_analysis, ai_canvas, ai_summary_var),
        ).pack(side="left", padx=6)
        ttk.Button(
            actions, text="🤖 AI SUGGEST KEEP / NOISE",
            command=lambda: self._suggest_review_markers_with_ai(
                arr, rate, duration, start_var, end_var, noise_start_var, noise_end_var,
                status_var, draw_editor_wave
            ),
        ).pack(side="left", padx=6)

        ttk.Label(
            body,
            text=(
                "ANALYZE WHOLE RECORDING = scans overlapping sections, labels what the AI thinks it hears over time, calculates confident/mixed/background coverage, and builds the timeline. "
                "SAVE AI-CONFIDENT SEGMENTS = saves only regions the AI marked confident as short training samples; the original recording is not changed. "
                "BUILD CLEANUP PREVIEW = processes the selected keep range using the chosen noise reduction/filters/normalization, but saves nothing. "
                "PLAY CLEANED PREVIEW = plays that processed version. "
                "SAVE AS NEW PENDING = writes a second WAV into Pending and leaves the original untouched. "
                "REPLACE PENDING (BACKUP) = replaces the current Pending WAV and keeps a .original backup first."
            ),
            wraplength=920, justify="left", foreground="#555",
        ).pack(anchor="w", padx=14, pady=(0, 8))

        if self.classifier.ready:
            def _auto_editor_analysis():
                if ai_analysis.get("auto_started"):
                    return
                ai_analysis["auto_started"] = True
                self._analyze_editor_recording_ai(
                    arr, rate, status_var, ai_analysis, ai_canvas, ai_summary_var,
                    on_complete=lambda: self._suggest_review_markers_with_ai(
                        arr, rate, duration, start_var, end_var, noise_start_var, noise_end_var,
                        status_var, draw_editor_wave
                    )
                )
            self.root.after(250, _auto_editor_analysis)
        else:
            status_var.set("No trained model loaded. AI timeline will run after a model is loaded and Analyze is pressed.")

        preview_state = {"audio": None, "rate": rate, "temp": None, "working": False}

        def build_processed(on_ready=None):
            if preview_state["working"]:
                return
            params = (
                float(start_var.get()), float(end_var.get()),
                float(noise_start_var.get()), float(noise_end_var.get()),
                float(denoise_var.get()), float(hp_var.get()), float(lp_var.get()),
                bool(normalize_var.get()),
            )
            preview_state["working"] = True
            status_var.set("Processing preview…")
            def worker():
                try:
                    processed = self._process_review_audio(arr, rate, *params)
                    preview_state["audio"] = processed
                    preview_state["rate"] = rate
                    def ready():
                        status_var.set(f"Preview ready • {len(processed) / float(rate):.2f}s")
                        if on_ready is not None:
                            on_ready()
                    self.root.after(0, ready)
                except Exception as e:
                    self.root.after(0, lambda err=e: self._report_exception("Audio processing error", type(err), err, err.__traceback__))
                finally:
                    preview_state["working"] = False
            threading.Thread(target=worker, daemon=True).start()

        def play_processed():
            audio = preview_state.get("audio")
            if audio is None:
                build_processed(on_ready=play_processed)
                return
            try:
                fd, tmp = tempfile.mkstemp(prefix="acoustic_preview_", suffix=".wav")
                os.close(fd)
                sf.write(tmp, audio, rate, subtype="PCM_16")
                preview_state["temp"] = tmp
                editor_play_path(tmp, len(audio) / float(rate), "Playing cleaned preview")
            except Exception as e:
                self._report_exception("Preview playback error", type(e), e, e.__traceback__)

        def save_processed(as_new):
            def save_ready():
                audio = preview_state.get("audio")
                if audio is None:
                    status_var.set("Processed audio is not ready yet.")
                    return
                self.stop_playback()
                try:
                    meta = {}
                    meta_path = path.with_suffix(".json")
                    try:
                        meta = read_pending_metadata(path) or {}
                    except Exception:
                        meta = {}
                    now = datetime.now().isoformat(timespec="seconds")
                    start_value, end_value, noise_start_value, noise_end_value = _marker_values()
                    edit_info = {
                        "edited_at": now,
                        "start_seconds": round(start_value, 3),
                        "end_seconds": round(end_value, 3),
                        "noise_start_seconds": round(noise_start_value, 3),
                        "noise_end_seconds": round(noise_end_value, 3),
                        "denoise_strength": round(float(denoise_var.get()), 3),
                        "high_pass_hz": round(float(hp_var.get()), 1),
                        "low_pass_hz": round(float(lp_var.get()), 1),
                        "normalized": bool(normalize_var.get()),
                    }
                    if as_new:
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        dest = path.with_name(f"{path.stem}_cleaned_{stamp}{path.suffix}")
                        sf.write(str(dest), audio, rate, subtype="PCM_16")
                        meta["edited_from"] = path.name
                        meta["audio_edit"] = edit_info
                        dest.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                        msg = f"Saved new pending copy:\n{dest.name}"
                    else:
                        backup = path.with_suffix(path.suffix + ".original")
                        if not backup.exists():
                            shutil.copy2(path, backup)
                        temp_path = path.with_name(path.stem + f".__edited_{uuid.uuid4().hex}.wav")
                        sf.write(str(temp_path), audio, rate, subtype="PCM_16")
                        os.replace(temp_path, path)
                        meta["audio_edit"] = edit_info
                        meta["original_backup"] = backup.name
                        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                        dest = path
                        msg = f"Updated pending recording. Original backup:\n{backup.name}"

                    status_var.set(msg.splitlines()[0])
                    if on_saved is not None:
                        try:
                            on_saved(dest)
                        except Exception:
                            pass
                    messagebox.showinfo("Audio edit saved", msg, parent=win)
                    if not as_new:
                        win.destroy()
                except Exception as e:
                    self._report_exception("Audio edit save error", type(e), e, e.__traceback__)

            if preview_state.get("audio") is None:
                build_processed(on_ready=save_ready)
            else:
                save_ready()

        def save_ai_segments_to_data():
            result = ai_analysis.get("result") or {}
            target_labels = {x.lower() for x in self._editor_target_labels()}
            segments = [
                x for x in result.get("segments", []) or []
                if x.get("state") == "confident"
                and (not target_labels or str(x.get("label", "")).strip().lower() in target_labels)
            ]
            if not segments:
                messagebox.showinfo("AI segments", "Run AI analysis first and make sure it finds confident segments.", parent=win)
                return
            dialog = tk.Toplevel(win)
            dialog.title("Save AI-confident segments to Data")
            self._fit_toplevel_to_screen(dialog, 560, 420, min_width=480, min_height=340)
            dialog.transient(win)
            ttk.Label(dialog, text=f"AI found {len(segments)} confident region(s).", font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=14, pady=(14, 6))
            mode_var = tk.StringVar(value="ai")
            ttk.Radiobutton(dialog, text="Use each region's AI label", variable=mode_var, value="ai").pack(anchor="w", padx=16, pady=3)
            ttk.Radiobutton(dialog, text="Use one tag for all selected regions", variable=mode_var, value="one").pack(anchor="w", padx=16, pady=3)
            entries = self._tag_ui_entries()
            display_to_path = {d: p for p, d in entries}
            choice_var = tk.StringVar(value=entries[0][1] if entries else "")
            combo = ttk.Combobox(dialog, textvariable=choice_var, values=[d for _, d in entries], state="readonly", width=44)
            combo.pack(anchor="w", padx=16, pady=(3, 10))
            custom_var = tk.StringVar()
            ttk.Label(dialog, text="Custom tag path (optional)").pack(anchor="w", padx=16)
            ttk.Entry(dialog, textvariable=custom_var, width=48).pack(anchor="w", padx=16, pady=(2, 8))
            listbox = tk.Listbox(dialog, height=10, width=78, selectmode="extended")
            listbox.pack(fill="both", expand=True, padx=14, pady=6)
            for idx, seg in enumerate(segments, start=1):
                listbox.insert("end", f"{idx:02d}. {float(seg['start']):6.2f}–{float(seg['end']):6.2f}s  {seg.get('label','unknown'):24s}  {float(seg.get('max_conf',0.0)):.0%}")
            listbox.select_set(0, "end")
            status_save = tk.StringVar(value="All confident regions selected.")
            ttk.Label(dialog, textvariable=status_save, foreground="#555", wraplength=520).pack(anchor="w", padx=14, pady=5)
            buttons = ttk.Frame(dialog)
            buttons.pack(fill="x", padx=14, pady=(4, 14))

            def do_save():
                selected_idx = list(listbox.curselection())
                if not selected_idx:
                    messagebox.showwarning("Nothing selected", "Select at least one AI region.", parent=dialog)
                    return
                one_label = custom_var.get().strip() or display_to_path.get(choice_var.get().strip(), "")
                if mode_var.get() == "one" and not one_label:
                    messagebox.showwarning("Tag required", "Choose a tag or enter a custom tag path.", parent=dialog)
                    return
                try:
                    saved = 0
                    errors = []
                    used_labels = []
                    for idx in selected_idx:
                        seg = segments[idx]
                        s = max(0, int(round(float(seg['start']) * rate)))
                        e = min(len(arr), int(round(float(seg.get('window_end', seg['end'])) * rate)))
                        if e <= s:
                            continue
                        label = one_label if mode_var.get() == "one" else str(seg.get("label", "unknown"))
                        if not label or label == "unknown":
                            errors.append(f"{idx + 1}: no usable AI label")
                            continue
                        try:
                            ensure_tag_path(label, affiliation="unspecified")
                        except Exception:
                            pass
                        audio_segment = np.asarray(arr[s:e], dtype=np.float32)
                        save_labeled_recording(audio_segment, label)
                        used_labels.append(label)
                        saved += 1
                    dialog.destroy()
                    status_var.set(f"Saved {saved} AI-confident segment(s) to Data.")
                    msg = f"Saved {saved} segment(s) to Data."
                    if errors:
                        msg += f"\n\n{len(errors)} segment(s) were skipped."
                    messagebox.showinfo("AI segments saved", msg, parent=win)
                except Exception as exc:
                    self._report_exception("AI segment save error", type(exc), exc, exc.__traceback__)

            ttk.Button(buttons, text="SAVE SELECTED TO DATA", command=do_save).pack(side="left", padx=4)
            ttk.Button(buttons, text="SELECT ALL", command=lambda: listbox.select_set(0, "end")).pack(side="left", padx=4)
            ttk.Button(buttons, text="CLEAR", command=lambda: listbox.selection_clear(0, "end")).pack(side="left", padx=4)
            ttk.Button(buttons, text="CANCEL", command=dialog.destroy).pack(side="right", padx=4)

        ttk.Button(actions, text="💾 SAVE AI-CONFIDENT SEGMENTS", command=save_ai_segments_to_data).pack(side="left", padx=6)
        ttk.Button(actions, text="BUILD CLEANUP PREVIEW", command=build_processed).pack(side="left", padx=6)
        ttk.Button(actions, text="▶ PLAY CLEANED PREVIEW", command=play_processed).pack(side="left", padx=6)
        ttk.Button(actions, text="SAVE AS NEW PENDING", command=lambda: save_processed(True)).pack(side="left", padx=6)
        ttk.Button(actions, text="REPLACE PENDING (BACKUP)", command=lambda: save_processed(False)).pack(side="left", padx=6)
        ttk.Button(actions, text="CLOSE TAB", command=lambda: close_editor()).pack(side="right", padx=6)

        ttk.Label(body, textvariable=status_var, foreground="#555", wraplength=920).pack(anchor="w", padx=14, pady=(0, 10))

        for var in (start_var, end_var, noise_start_var, noise_end_var, hp_var, lp_var):
            var.trace_add("write", lambda *_: draw_editor_wave())
        def close_editor():
            # Closing an inactive tab must not stop playback in another tab.
            try:
                active_path = getattr(self, "_playback_current_path", None)
                if active_path is not None and Path(active_path) == path:
                    self.stop_playback()
            except Exception:
                pass
            tmp = preview_state.get("temp")
            if tmp:
                try:
                    Path(tmp).unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                notebook.forget(tab)
            except Exception:
                pass
            tabs = getattr(self, "_pending_editor_tabs", {})
            tabs.pop(str(path.resolve()), None)
            self._pending_editor_tabs = tabs
            if not notebook.tabs():
                try:
                    win.destroy()
                except Exception:
                    pass
                self._pending_editor_window = None
                self._pending_editor_notebook = None
                self._pending_editor_tabs = {}

    # ------------------------------------------------------------------
    # Batch AI analysis / segmentation for Pending recordings
    # ------------------------------------------------------------------
    def _batch_ai_settings_path(self):
        return Path(__file__).resolve().parent / "batch_ai_settings.json"

    def _batch_ai_default_settings(self):
        return {
            "window_seconds": max(0.5, float(WINDOW_SECONDS)),
            "hop_seconds": max(0.15, float(HOP_SECONDS)),
            "min_target_confidence": 0.50,
            "must_review_below": 0.75,
            "auto_save_confidence": 0.88,
            "margin_required": 0.12,
            "keep_unknown": True,
            "unknown_mandatory": True,
            "sort_mode": "Lowest target confidence first",
            "max_windows_per_file": 260,
            "merge_gap_seconds": max(0.15, float(HOP_SECONDS) * 1.55),
            "save_only_selected_tags": True,
            "run_second_ai": True,
        }

    def _load_batch_ai_settings(self):
        if isinstance(self._batch_ai_settings_cache, dict):
            return dict(self._batch_ai_settings_cache)
        data = self._batch_ai_default_settings()
        try:
            path = self._batch_ai_settings_path()
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    data.update(saved)
        except Exception:
            pass
        self._batch_ai_settings_cache = dict(data)
        return dict(data)

    def _save_batch_ai_settings(self, settings):
        data = self._batch_ai_default_settings()
        data.update(settings or {})
        self._batch_ai_settings_cache = dict(data)
        try:
            self._batch_ai_settings_path().write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass
        return data

    def _batch_ai_target_labels(self, selected_labels=None):
        known = [str(x).strip() for x in getattr(self.classifier, "categories", []) if str(x).strip()]
        if selected_labels:
            wanted = {str(x).strip().lower() for x in selected_labels if str(x).strip()}
            chosen = [x for x in known if x.lower() in wanted]
            return chosen or [str(x).strip() for x in selected_labels if str(x).strip()]
        return self._editor_target_labels() or known

    def _batch_ai_analyze_audio(self, arr, rate, selected_labels, settings):
        """Analyze each overlapping window with AI 1 and optional AI 2."""
        data=np.asarray(arr,dtype=np.float32).reshape(-1); duration=len(data)/float(rate) if rate else 0.0
        if duration<=0.0 or not self.classifier.ready:
            return {"duration":duration,"segments":[],"windows":[],"unknown_windows":[]}
        window=max(0.25,float(settings.get("window_seconds",WINDOW_SECONDS))); hop=max(0.08,float(settings.get("hop_seconds",HOP_SECONDS)))
        max_windows=max(20,int(settings.get("max_windows_per_file",260))); target_labels=self._batch_ai_target_labels(selected_labels); target_norm={x.lower():x for x in target_labels}
        window_samples=max(2,int(round(window*rate))); hop_samples=max(1,int(round(hop*rate))); starts=list(range(0,max(1,len(data)-window_samples+1),hop_samples)); tail=max(0,len(data)-window_samples)
        if not starts or starts[-1]!=tail: starts.append(tail)
        if len(starts)>max_windows:
            stride=max(1,int(math.ceil(len(starts)/float(max_windows)))); starts=starts[::stride]
            if starts[-1]!=tail: starts.append(tail)
        windows=[]; unknown_windows=[]
        run_second=bool(settings.get("run_second_ai",True)) and self.classifier_2 is not None and self.classifier_2.ready
        for start_sample in starts:
            seg=np.asarray(data[start_sample:start_sample+window_samples],dtype=np.float32)
            if len(seg)<window_samples: seg=np.pad(seg,(0,window_samples-len(seg)))
            findings=self._predict_ai_findings(seg,normalized_pass=False)
            # Preserve V27's quiet-audio normalization pass, independently per AI.
            p995=float(np.percentile(np.abs(seg),99.5)) if len(seg) else 0.0
            if p995 < 0.03:
                normalized=self._predict_ai_findings(seg,normalized_pass=True)
                for base,normed in zip(findings,normalized):
                    merged={}
                    for item in (base.get("candidates",[]) + normed.get("candidates",[])):
                        label=str(item.get("label","unknown")); merged[label]=max(float(item.get("confidence",0.0)),float(merged.get(label,0.0)))
                    base["candidates"]=sorted(({"label":k,"confidence":v} for k,v in merged.items()),key=lambda x:x["confidence"],reverse=True)[:5]
                    if base["candidates"]:
                        base["label"]=base["candidates"][0]["label"]; base["confidence"]=base["candidates"][0]["confidence"]
            active=[f for f in findings if f.get("ready") and (run_second or f.get("model")=="AI 1")]
            if not active: active=[f for f in findings if f.get("ready")]
            target_hits=[]
            for finding in active:
                best_target=max((x for x in finding.get("candidates",[]) if str(x.get("label","")).strip().lower() in target_norm),key=lambda x:float(x.get("confidence",0.0)),default=None)
                if best_target: target_hits.append((float(best_target.get("confidence",0.0)),finding,best_target))
            target_conf,winning_target,target_item=max(target_hits,key=lambda x:x[0],default=(0.0,None,None))
            target_label=target_norm.get(str(target_item.get("label","")).strip().lower(),"") if target_item else ""
            winning_general=max(active,key=lambda f:float(f.get("confidence",0.0)),default=None); cands=list(winning_general.get("candidates",[])) if winning_general else []
            top=cands[0] if cands else {"label":"unknown","confidence":0.0}; second=cands[1] if len(cands)>1 else {"label":"","confidence":0.0}
            s=start_sample/float(rate); e=min(duration,(start_sample+window_samples)/float(rate)); contribution_end=min(duration,s+hop)
            row={"start":s,"end":max(s,contribution_end),"window_end":e,"label":str(top.get("label","unknown")),"confidence":float(top.get("confidence",0.0)),"target_label":target_label,"target_confidence":float(target_conf),"second_label":str(second.get("label","")),"second_confidence":float(second.get("confidence",0.0)),"margin":float(top.get("confidence",0.0))-float(second.get("confidence",0.0)),"rms":float(np.sqrt(np.mean(np.square(seg)))+1e-12),"candidates":cands[:5],"winning_model":str(winning_general.get("model","")) if winning_general else "","target_winning_model":str(winning_target.get("model","")) if winning_target else "","ai_findings":findings}
            windows.append(row)
            if target_conf<float(settings.get("min_target_confidence",0.50)): unknown_windows.append(row)
        def merge_rows(rows):
            merged=[]; gap=float(settings.get("merge_gap_seconds",hop*1.55))
            for row in sorted(rows,key=lambda x:float(x["start"])):
                if not merged:
                    item=dict(row); item["end"]=max(float(row["window_end"]),float(row["end"])); item["windows"]=1; merged.append(item); continue
                prev=merged[-1]; same_label=str(prev.get("target_label",""))==str(row.get("target_label","")); close=float(row["start"])<=float(prev["end"])+gap
                if same_label and close and str(row.get("target_label","")):
                    prev["end"]=max(float(prev["end"]),float(row["window_end"])); prev["target_confidence"]=max(float(prev.get("target_confidence",0.0)),float(row.get("target_confidence",0.0))); prev["confidence"]=max(float(prev.get("confidence",0.0)),float(row.get("confidence",0.0))); prev["margin"]=min(float(prev.get("margin",1.0)),float(row.get("margin",1.0))); prev["windows"]+=1
                    if float(row.get("target_confidence",0.0))>=float(prev.get("target_confidence",0.0)): prev["ai_findings"]=row.get("ai_findings",prev.get("ai_findings",[])); prev["target_winning_model"]=row.get("target_winning_model",prev.get("target_winning_model",""))
                else:
                    item=dict(row); item["end"]=max(float(row["window_end"]),float(row["end"])); item["windows"]=1; merged.append(item)
            return merged
        segments=merge_rows([w for w in windows if w.get("target_label") and w.get("target_confidence",0.0)>=float(settings.get("min_target_confidence",0.50))])
        return {"duration":duration,"windows":windows,"segments":segments,"unknown_windows":unknown_windows,"target_labels":target_labels}

    def _batch_ai_save_segment(self, source_path, start_s, end_s, label, batch_dir, status="auto_ready", source_meta=None):
        source_path = Path(source_path)
        raw, rate = sf.read(str(source_path), dtype="float32", always_2d=False)
        data = np.asarray(raw, dtype=np.float32)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        data = data.reshape(-1)
        start_i = max(0, min(len(data), int(round(float(start_s) * rate))))
        end_i = max(start_i + 1, min(len(data), int(round(float(end_s) * rate))))
        clip = data[start_i:end_i]
        label_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(label or "unknown")).strip("._-") or "unknown"
        dest_dir = Path(batch_dir) / status / label_slug
        dest_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        dest = dest_dir / f"segment_{stamp}_{start_s:.2f}-{end_s:.2f}.wav"
        sf.write(str(dest), clip, rate, subtype="PCM_16")
        meta = dict(source_meta or {})
        meta.update({
            "batch_status": status, "tag": label, "source_file": str(source_path),
            "segment_start": float(start_s), "segment_end": float(end_s),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "ai_original_label": label,
        })
        dest.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return dest

    def _batch_ai_settings_dialog(self, parent=None):
        settings = self._load_batch_ai_settings()
        win = tk.Toplevel(parent or self.root)
        win.title("Batch AI Review Settings")
        self._fit_toplevel_to_screen(win, 920, 780, min_width=720, min_height=560)
        self._add_window_controls(win, win, "BATCH AI SETTINGS")
        body, *_ = self._make_scrollable_body(win, min_width=780)
        target_default = set(self._editor_target_labels())
        ttk.Label(body, text="Batch AI review / segmentation", font=("Segoe UI", 16, "bold")).pack(anchor="w", padx=14, pady=(14, 6))
        ttk.Label(body, text="These settings control which parts of Pending recordings become staged training segments and which need human review.", wraplength=760, foreground="#555").pack(anchor="w", padx=14, pady=(0, 10))
        vars_ = {
            "window": tk.DoubleVar(value=float(settings["window_seconds"])), "hop": tk.DoubleVar(value=float(settings["hop_seconds"])),
            "min": tk.DoubleVar(value=float(settings["min_target_confidence"])), "must": tk.DoubleVar(value=float(settings["must_review_below"])),
            "auto": tk.DoubleVar(value=float(settings["auto_save_confidence"])), "margin": tk.DoubleVar(value=float(settings["margin_required"])),
            "max": tk.IntVar(value=int(settings["max_windows_per_file"])), "gap": tk.DoubleVar(value=float(settings["merge_gap_seconds"])),
            "keep_unknown": tk.BooleanVar(value=bool(settings["keep_unknown"])), "unknown_mandatory": tk.BooleanVar(value=bool(settings["unknown_mandatory"])),
        }
        grid=ttk.Frame(body); grid.pack(fill="x", padx=14, pady=6)
        rows=[("Analysis window (s)", "window"), ("Hop (s)", "hop"), ("Minimum target confidence to cut", "min"), ("Below this = mandatory human review", "must"), ("Auto-save threshold", "auto"), ("Minimum top-vs-second margin", "margin"), ("Max windows per file", "max"), ("Merge gap (s)", "gap")]
        for r,(label,key) in enumerate(rows):
            ttk.Label(grid,text=label).grid(row=r,column=0,sticky="w",padx=6,pady=5)
            ttk.Spinbox(grid, from_=0.05, to=9999.0, increment=0.05, textvariable=vars_[key], width=14).grid(row=r,column=1,sticky="w",padx=6,pady=5)
        ttk.Checkbutton(body,text="Keep unknown / below-target segments",variable=vars_["keep_unknown"]).pack(anchor="w",padx=20,pady=4)
        ttk.Checkbutton(body,text="Put unknowns into mandatory human-review folder",variable=vars_["unknown_mandatory"]).pack(anchor="w",padx=20,pady=4)
        run_second_var=tk.BooleanVar(value=bool(settings.get("run_second_ai",True)))
        ttk.Checkbutton(body,text="Run AI 2 alongside AI 1 and store both findings + confidence",variable=run_second_var).pack(anchor="w",padx=20,pady=(8,4))
        ttk.Label(body,text="AI 1 remains the primary detector. AI 2 is a second opinion; AI 3 is reserved for the future drone-type model.",wraplength=760,foreground="#555").pack(anchor="w",padx=14,pady=8)
        buttons=ttk.Frame(body); buttons.pack(fill="x",padx=14,pady=12)
        def save():
            new={"window_seconds":max(.25,float(vars_["window"].get())),"hop_seconds":max(.08,float(vars_["hop"].get())),"min_target_confidence":min(1.0,max(0.0,float(vars_["min"].get()))),"must_review_below":min(1.0,max(0.0,float(vars_["must"].get()))),"auto_save_confidence":min(1.0,max(0.0,float(vars_["auto"].get()))),"margin_required":min(1.0,max(0.0,float(vars_["margin"].get()))),"max_windows_per_file":max(20,int(vars_["max"].get())),"merge_gap_seconds":max(.05,float(vars_["gap"].get())),"keep_unknown":bool(vars_["keep_unknown"].get()),"unknown_mandatory":bool(vars_["unknown_mandatory"].get()),"run_second_ai":bool(run_second_var.get())}
            self._save_batch_ai_settings(new); win.destroy()
        ttk.Button(buttons,text="SAVE SETTINGS",command=save).pack(side="left",padx=4)
        ttk.Button(buttons,text="CLOSE",command=win.destroy).pack(side="left",padx=4)
        return win

    def open_batch_ai_review(self, parent=None):
        if self._batch_ai_window is not None:
            try:
                if self._batch_ai_window.winfo_exists():
                    self._batch_ai_window.lift(); self._batch_ai_window.focus_force(); return
            except Exception:
                self._batch_ai_window = None
        if not self.classifier.ready:
            messagebox.showinfo("Batch AI", "Load or train a model before running batch analysis.", parent=parent or self.root); return
        win = tk.Toplevel(parent or self.root)
        self._batch_ai_window = win
        win.title("Batch AI Review — Pending segmentation")
        self._fit_toplevel_to_screen(win, 1500, 980, min_width=1050, min_height=700)
        self._add_window_controls(win, win, "BATCH AI REVIEW")
        body, *_ = self._make_scrollable_body(win, min_width=1320)
        top = ttk.Frame(body); top.pack(fill="x", padx=12, pady=(10,6))
        settings=self._load_batch_ai_settings()
        allowed=tk.StringVar(value=", ".join(self._editor_target_labels()) or "No target tags configured")
        status_var=tk.StringVar(value="Select target tags, then analyze all Pending recordings.")
        ttk.Label(top,text="AI target tags:",font=("Segoe UI",11,"bold")).pack(side="left")
        ttk.Label(top,textvariable=allowed,wraplength=700).pack(side="left",padx=8)
        ttk.Button(top,text="⚙ REVIEW SETTINGS",command=lambda: self._batch_ai_settings_dialog(win)).pack(side="right",padx=4)
        select_frame=ttk.LabelFrame(body,text="Tags to extract into staged segments")
        select_frame.pack(fill="x",padx=12,pady=6)
        selected_vars=[]
        cats=[str(x) for x in getattr(self.classifier,"categories",[]) if str(x).strip()]
        default_targets=set(self._editor_target_labels())
        cb_grid=ttk.Frame(select_frame); cb_grid.pack(fill="x",padx=8,pady=8)
        for i,lab in enumerate(cats):
            v=tk.BooleanVar(value=lab in default_targets)
            selected_vars.append((lab,v))
            ttk.Checkbutton(cb_grid,text=lab,variable=v).grid(row=i//5,column=i%5,sticky="w",padx=8,pady=3)
        ttk.Button(select_frame,text="SELECT SETTINGS TARGETS",command=lambda:[v.set(l in default_targets) for l,v in selected_vars]).pack(side="left",padx=10,pady=(0,8))
        ttk.Button(select_frame,text="SELECT ALL CLASSES",command=lambda:[v.set(True) for _,v in selected_vars]).pack(side="left",padx=6,pady=(0,8))
        ttk.Button(select_frame,text="CLEAR",command=lambda:[v.set(False) for _,v in selected_vars]).pack(side="left",padx=6,pady=(0,8))

        controls=ttk.Frame(body); controls.pack(fill="x",padx=12,pady=6)
        progress=ttk.Progressbar(controls,mode="determinate"); progress.pack(fill="x",expand=True,side="left",padx=(0,8))
        def selected(): return [lab for lab,v in selected_vars if v.get()]

        stage_root = Path(__file__).resolve().parent / "pending_ai_batches"
        batch_state={"batch_dir":None,"tabs":{},"rows":{},"running":False}
        setattr(win, "_batch_dir", None)
        self._batch_ai_runtime = {"status_vars": {}, "active_key": None}
        notebook=ttk.Notebook(body); notebook.pack(fill="both",expand=True,padx=12,pady=8)
        tab_defs=[("must_review","MUST REVIEW"),("review","REVIEW"),("auto_ready","AUTO READY"),("unknown","UNKNOWN")]
        for key,title in tab_defs:
            tab=ttk.Frame(notebook); notebook.add(tab,text=title); batch_state["tabs"][key]=tab

        list_state={k:{"canvas":None,"frame":None,"checked":set(),"summary":None} for k,_ in tab_defs}
        view_sort_var = tk.StringVar(value="Lowest target confidence first")
        view_min_conf_var = tk.DoubleVar(value=0.0)
        view_sort_frame = ttk.Frame(body)
        view_sort_frame.pack(fill="x", padx=12, pady=(0, 6))
        ttk.Label(view_sort_frame, text="Segment order:").pack(side="left")
        ttk.Combobox(view_sort_frame, textvariable=view_sort_var, state="readonly", width=31,
                     values=["Lowest target confidence first", "Highest target confidence first", "Lowest AI margin first", "Unknown / must-review first"]).pack(side="left", padx=6)
        ttk.Label(view_sort_frame, text="Show confidence ≥").pack(side="left", padx=(14, 4))
        ttk.Spinbox(view_sort_frame, from_=0.0, to=1.0, increment=0.05, textvariable=view_min_conf_var, width=7).pack(side="left")
        ttk.Label(view_sort_frame, text="(0% shows everything)", foreground="#555").pack(side="left", padx=6)

        def render_tab(key):
            tab=batch_state["tabs"][key]
            for c in tab.winfo_children(): c.destroy()
            head=ttk.Frame(tab); head.pack(fill="x",padx=6,pady=5)
            ttk.Label(head,text=key.replace("_"," ").upper(),font=("Segoe UI",12,"bold")).pack(side="left")
            rows_canvas=tk.Canvas(tab,highlightthickness=0); sy=ttk.Scrollbar(tab,orient="vertical",command=rows_canvas.yview); frame=ttk.Frame(rows_canvas)
            frame.bind("<Configure>",lambda _e,c=rows_canvas:c.configure(scrollregion=c.bbox("all"))); rows_canvas.create_window((0,0),window=frame,anchor="nw"); rows_canvas.configure(yscrollcommand=sy.set)
            rows_canvas.pack(side="left",fill="both",expand=True); sy.pack(side="right",fill="y")
            list_state[key]["canvas"]=rows_canvas; list_state[key]["frame"]=frame
            list_state[key]["status_var"] = tk.StringVar(value="Not playing")
            self._batch_ai_runtime.setdefault("status_vars", {})[key] = list_state[key]["status_var"]
            status_row = ttk.Frame(tab)
            status_row.pack(fill="x", padx=6, pady=(2, 4), before=rows_canvas)
            ttk.Label(status_row, text="Now playing:", font=("Segoe UI", 9, "bold")).pack(side="left")
            ttk.Label(status_row, textvariable=list_state[key]["status_var"], width=90).pack(side="left", padx=6)
            bd=batch_state.get("batch_dir")
            if not bd: return
            base=Path(bd)/key
            if not base.exists(): return
            rows=[]
            for pth in base.rglob("*.wav"):
                if not pth.is_file():
                    continue
                meta={}
                try: meta=json.loads(pth.with_suffix('.json').read_text(encoding='utf-8'))
                except Exception: pass
                lab=str(meta.get('final_label') or meta.get('tag') or pth.parent.name)
                conf=float(meta.get('final_confidence',meta.get('target_confidence',0.0)) or 0.0)
                margin=float(meta.get('margin',0.0) or 0.0)
                rows.append((pth,meta,lab,conf,margin))
            min_conf=max(0.0,min(1.0,float(view_min_conf_var.get() or 0.0)))
            rows=[r for r in rows if float(r[3]) >= min_conf or key == "unknown"]
            sort_mode=view_sort_var.get()
            if sort_mode == "Highest target confidence first":
                rows.sort(key=lambda r:(-float(r[3]), r[0].name.lower()))
            elif sort_mode == "Lowest AI margin first":
                rows.sort(key=lambda r:(float(r[4]), float(r[3]), r[0].name.lower()))
            elif sort_mode == "Unknown / must-review first":
                rows.sort(key=lambda r:(0 if key in ("unknown","must_review") else 1, float(r[3]), r[0].name.lower()))
            else:
                rows.sort(key=lambda r:(float(r[3]), r[0].name.lower()))
            files=[r[0] for r in rows]
            for idx,(pth,meta,lab,conf,margin) in enumerate(rows,1):
                row=ttk.Frame(frame); row.pack(fill="x",padx=4,pady=2)
                chk=tk.BooleanVar(value=False); ttk.Checkbutton(row,variable=chk).pack(side='left')
                ttk.Label(row,text=f"{idx}. {pth.name[:42]}",width=48).pack(side='left',padx=4)
                ttk.Label(row,text=f"{lab} {conf:.0%}",width=22).pack(side='left',padx=4)
                findings_text=self._format_ai_findings(meta.get('final_ai_findings') or meta.get('ai_findings') or [])
                ttk.Label(row,text=findings_text,width=62).pack(side='left',padx=4)
                ttk.Button(row,text="▶",width=3,command=lambda p=pth,k=key:self._batch_play_single(p,k)).pack(side='left',padx=1)
                ttk.Button(row,text="✎",width=3,command=lambda p=pth:self.open_pending_wave_editor(p,parent=win,on_saved=lambda _p: render_tab(key))).pack(side='left',padx=1)
                ttk.Button(row,text="💾",width=3,command=lambda p=pth,k=key:self._batch_save_single_to_data(p,win,lambda: render_tab(k))).pack(side='left',padx=1)
                ttk.Button(row,text="🗑",width=3,command=lambda p=pth,k=key:self._batch_delete_single(p,lambda: render_tab(k))).pack(side='left',padx=1)
            toolbar=ttk.Frame(tab); toolbar.pack(fill='x',padx=6,pady=6)
            ttk.Button(toolbar,text="▶ PLAY ALL",command=lambda k=key: self._batch_play_folder(Path(bd)/k,k)).pack(side='left',padx=3)
            ttk.Button(toolbar,text="⏸ PAUSE / RESUME",command=self._toggle_batch_playback).pack(side='left',padx=3)
            ttk.Button(toolbar,text="■ STOP",command=self._stop_batch_playback).pack(side='left',padx=3)
            ttk.Button(toolbar,text="💾 SAVE CHECKED TO DATA",command=lambda k=key:self._batch_save_tab_checked(k,win,render_tab)).pack(side='left',padx=3)
            ttk.Button(toolbar,text="FINAL AI CHECK + AUTO-SAVE ELIGIBLE",command=lambda:self._batch_final_check(Path(bd),win,render_all)).pack(side='left',padx=3)

        def render_all():
            for key,_ in tab_defs: render_tab(key)
        
        def analyze_all():
            tags=selected()
            if not tags:
                messagebox.showwarning("Target tags required","Choose at least one tag to extract.",parent=win); return
            pending=list_pending_clips()
            if not pending:
                messagebox.showinfo("Batch AI","There are no Pending recordings.",parent=win); return
            settings=self._load_batch_ai_settings()
            stamp=datetime.now().strftime("%Y%m%d_%H%M%S")
            bd=stage_root/f"batch_{stamp}"
            batch_state["batch_dir"]=bd
            setattr(win, "_batch_dir", bd)
            (bd/"must_review").mkdir(parents=True,exist_ok=True); (bd/"review").mkdir(parents=True,exist_ok=True); (bd/"auto_ready").mkdir(parents=True,exist_ok=True); (bd/"unknown").mkdir(parents=True,exist_ok=True)
            progress.configure(maximum=len(pending),value=0); status_var.set(f"Analyzing {len(pending):,} Pending recording(s)…")
            batch_state["running"]=True
            def worker():
                errors=[]; created=0; unknown=0
                for i,src in enumerate(pending,1):
                    try:
                        raw,rate=sf.read(str(src),dtype='float32',always_2d=False)
                        arr=np.asarray(raw,dtype=np.float32)
                        if arr.ndim>1: arr=np.mean(arr,axis=1)
                        result=self._batch_ai_analyze_audio(arr,rate,tags,settings)
                        meta=read_pending_metadata(src) if Path(src).with_suffix('.json').exists() else {}
                        for seg in result.get('segments',[]):
                            tc=float(seg.get('target_confidence',0.0)); margin=float(seg.get('margin',0.0))
                            if tc < float(settings.get('min_target_confidence',0.50)): continue
                            if tc >= float(settings.get('auto_save_confidence',0.88)) and margin >= float(settings.get('margin_required',0.12)):
                                bucket='auto_ready'
                            elif tc < float(settings.get('must_review_below',0.75)) or margin < float(settings.get('margin_required',0.12)):
                                bucket='must_review'
                            else:
                                bucket='review'
                            self._batch_ai_save_segment(src,seg['start'],seg['end'],seg['target_label'],bd,bucket,dict(meta, batch_source=str(src), target_confidence=tc, final_confidence=tc, second_label=seg.get('second_label',''), second_confidence=seg.get('second_confidence',0.0), margin=seg.get('margin',0.0), winning_model=seg.get('winning_model',''), target_winning_model=seg.get('target_winning_model',''), candidates=seg.get('candidates',[]), ai_findings=seg.get('ai_findings',[]), final_ai_findings=seg.get('ai_findings',[])))
                            created+=1
                        if bool(settings.get('keep_unknown',True)):
                            for seg in result.get('unknown_windows',[]):
                                if float(seg.get('target_confidence',0.0)) >= 0.05 and float(seg.get('confidence',0.0)) >= float(settings.get('min_target_confidence',0.50))*0.5:
                                    bucket='unknown' if settings.get('unknown_mandatory',True) else 'review'
                                    self._batch_ai_save_segment(src,seg['start'],seg['end'],seg.get('label','unknown'),bd,bucket,dict(meta,batch_source=str(src),final_confidence=float(seg.get('confidence',0.0)), unknown_reason='No selected target reached minimum confidence', candidates=seg.get('candidates',[]), ai_findings=seg.get('ai_findings',[]), final_ai_findings=seg.get('ai_findings',[])))
                                    unknown+=1
                    except Exception as exc:
                        errors.append(f"{Path(src).name}: {type(exc).__name__}: {exc}")
                    self.root.after(0,lambda i=i,s=created,u=unknown,e=len(errors): (progress.configure(value=i),status_var.set(f"Analyzed {i:,}/{len(pending):,} • segments {s:,} • unknown {u:,} • errors {e:,}")))
                def done():
                    batch_state['running']=False; status_var.set(f"Batch complete • {created:,} staged segments • {unknown:,} unknown/must-review • {len(errors):,} errors")
                    render_all()
                    # Immediately run a second AI pass over the newly cut segments, as requested.
                    self._batch_recheck_staged(bd, win, render_all)
                    if errors: self._show_import_errors(errors,parent=win)
                    else: messagebox.showinfo("Batch AI complete",status_var.get()+"\n\nA second AI check is now running over every staged segment.",parent=win)
                self.root.after(0,done)
            threading.Thread(target=worker,daemon=True).start()

        ttk.Button(controls,text="🤖 ANALYZE ALL PENDING",command=analyze_all).pack(side="left",padx=4)
        view_sort_var.trace_add("write", lambda *_: render_all())
        view_min_conf_var.trace_add("write", lambda *_: render_all())
        ttk.Button(controls,text="⚙ SETTINGS",command=lambda:self._batch_ai_settings_dialog(win)).pack(side="left",padx=4)
        ttk.Button(controls,text="REFRESH / RE-RUN AI",command=lambda:(self._batch_recheck_staged(batch_state.get('batch_dir'),win,render_all) if batch_state.get('batch_dir') else render_all())).pack(side="left",padx=4)
        ttk.Button(controls,text="CLOSE",command=win.destroy).pack(side="right",padx=4)
        ttk.Label(body,textvariable=status_var,foreground="#555",wraplength=1100).pack(anchor="w",padx=12,pady=(0,8))
        return win

    def _batch_recheck_staged(self,batch_dir,parent,render_all):
        bd=Path(batch_dir) if batch_dir else None
        if bd is None or not bd.exists() or not self.classifier.ready: return
        files=[p for p in bd.rglob('*.wav') if p.is_file()]
        def worker():
            for pth in files:
                try:
                    raw,rate=sf.read(str(pth),dtype='float32',always_2d=False); arr=np.asarray(raw,dtype=np.float32); arr=np.mean(arr,axis=1) if arr.ndim>1 else arr.reshape(-1)
                    findings=self._predict_ai_findings(arr,False); target_labels=self._batch_ai_target_labels(); selected={x.lower():x for x in target_labels}
                    active=[f for f in findings if f.get('ready')]; target_hits=[]
                    for finding in active:
                        best=max((x for x in finding.get('candidates',[]) if str(x.get('label','')).lower() in selected),key=lambda x:float(x.get('confidence',0.0)),default=None)
                        if best: target_hits.append((float(best.get('confidence',0.0)),finding,best))
                    conf,winning,target=max(target_hits,key=lambda x:x[0],default=(0.0,None,None))
                    general=max(active,key=lambda f:float(f.get('confidence',0.0)),default=None); cands=general.get('candidates',[]) if general else []
                    top=cands[0] if cands else {'label':'unknown','confidence':0.0}; label=selected.get(str(target.get('label','')).lower(),'') if target else ''
                    second=cands[1] if len(cands)>1 else {'label':'','confidence':0.0}; margin=float(top.get('confidence',0.0))-float(second.get('confidence',0.0))
                    meta_path=pth.with_suffix('.json'); meta=json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
                    meta.update({'final_label':label or str(top.get('label','unknown')),'final_confidence':float(conf),'final_candidates':cands[:5],'final_margin':margin,'final_winning_model':str(winning.get('model','')) if winning else '','final_ai_findings':findings,'rechecked_at':datetime.now().isoformat(timespec='seconds')})
                    meta_path.write_text(json.dumps(meta,indent=2),encoding='utf-8')
                except Exception: pass
            self.root.after(0,render_all)
        threading.Thread(target=worker,daemon=True).start()

    def _batch_save_lock_for(self, path):
        locks = getattr(self, "_batch_save_locks", None)
        if locks is None:
            locks = {}
            self._batch_save_locks = locks
        key = str(Path(path).resolve()).lower()
        lock = locks.get(key)
        if lock is None:
            lock = threading.Lock()
            locks[key] = lock
        return lock

    def _batch_save_staged_file_to_data(self, path):
        """Move/copy one staged Batch-AI WAV into RAW safely.

        Returns:
            (status, message) where status is 'saved', 'already_done', or 'error'.
        """
        p = Path(path)
        lock = self._batch_save_lock_for(p)
        with lock:
            # Another save worker may already have consumed this staged file.
            # Treat that as success/already handled instead of raising a noisy error.
            if not p.exists():
                return "already_done", f"Already saved or removed: {p.name}"
            try:
                meta_path = p.with_suffix('.json')
                meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
                label = str(meta.get('final_label') or meta.get('tag') or '').strip()
                if not label:
                    return "error", f"{p.name}: no label available"

                from recorder import save_imported_audio_direct
                ensure_tag_path(label, affiliation=str(meta.get('affiliation') or 'unspecified'))
                save_imported_audio_direct(
                    p, label, str(meta.get('affiliation') or 'unspecified'),
                    import_batch_id=meta.get('batch_id','batch_ai'),
                    parsed_tag=label.split('/')[-1],
                    original_name=p.name,
                    bulk_name='Batch AI staged segment',
                )
                # Only delete the staged source after the dataset copy succeeds.
                p.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
                return "saved", f"Saved: {p.name} → {label}"
            except FileNotFoundError:
                # A concurrent worker may have completed the operation between the
                # existence check and the copy call. Do not turn that into a scary error.
                if not p.exists():
                    return "already_done", f"Already saved or removed: {p.name}"
                return "error", f"{p.name}: source disappeared during save"
            except Exception as exc:
                return "error", f"{p.name}: {type(exc).__name__}: {exc}"

    def _batch_save_single_to_data(self,path,parent,render_all):
        status, message = self._batch_save_staged_file_to_data(path)
        try:
            if render_all is not None:
                self.root.after(0, render_all)
            if status == "error":
                self._batch_set_status(getattr(self, "_batch_ai_runtime", {}).get("active_key"), message)
                # Keep the detailed error in the log/error window, but do not crash the batch UI.
                exc = RuntimeError(message)
                self._report_exception('Batch save error', type(exc), exc, exc.__traceback__)
            elif status == "saved":
                self._batch_set_status(getattr(self, "_batch_ai_runtime", {}).get("active_key"), message)
        except Exception:
            pass
        return status, message

    def _batch_save_tab_checked(self,key,parent,render_all):
        # The staged tabs are intentionally conservative: FINAL AI CHECK + AUTO-SAVE ELIGIBLE
        # is the bulk action because it performs the requested second-pass verification before
        # moving clips into the training dataset. Keep the per-row Save button for human overrides.
        bd = getattr(parent, "_batch_dir", None)
        if bd is None:
            messagebox.showinfo("Batch save", "Use FINAL AI CHECK + AUTO-SAVE ELIGIBLE to bulk-finalize this staged batch.", parent=parent)
            return
        self._batch_final_check(Path(bd), parent, render_all)

    def _batch_delete_single(self,path,render_all):
        try:
            if messagebox.askyesno('Delete staged segment',f'Delete {Path(path).name}?',parent=self._batch_ai_window or self.root):
                Path(path).unlink(missing_ok=True); Path(path).with_suffix('.json').unlink(missing_ok=True); render_all()
        except Exception as exc: self._report_exception('Batch delete error',type(exc),exc,exc.__traceback__)

    def _batch_set_status(self, key, text):
        try:
            state = getattr(self, "_batch_ai_runtime", {}) or {}
            var = state.get("status_vars", {}).get(key)
            if var is not None:
                self.root.after(0, lambda v=var, t=str(text): v.set(t))
        except Exception:
            pass

    def _batch_stop_and_join_playback(self, timeout=1.5):
        """Stop any batch/single playback and wait briefly for its worker to finish."""
        try:
            self._play_all_stop.set()
            self._play_all_paused.clear()
            self._pygame_stop()
            thread = self._play_all_thread
            if thread and thread.is_alive() and threading.current_thread() is not thread:
                thread.join(timeout=timeout)
        except Exception:
            pass
        finally:
            self._play_all_thread = None if not (self._play_all_thread and self._play_all_thread.is_alive()) else self._play_all_thread
            self._play_all_stop.clear()
            self._play_all_paused.clear()
            with self._playback_lock:
                self._playback_paused = False
                self._playback_mode = None
                self._playback_current_path = None

    def _batch_play_single(self, path, key):
        path = Path(path)
        if not path.exists():
            self._batch_set_status(key, "File no longer exists")
            return
        try:
            self._batch_stop_and_join_playback()
            import pygame
            tmp = self._make_amplified_copy(path)
            self._playback_temp = tmp
            pygame.mixer.init()
            pygame.mixer.music.load(str(tmp))
            pygame.mixer.music.set_volume(1.0)
            pygame.mixer.music.play()
            with self._playback_lock:
                self._playback_mode = "batch_single"
                self._playback_current_path = path
                self._playback_paused = False
            self._batch_set_status(key, f"Playing: {path.name}")

            def watcher(my_path=path, my_tmp=tmp, my_key=key):
                try:
                    import pygame as _pygame
                    while True:
                        with self._playback_lock:
                            mode = self._playback_mode
                            current = self._playback_current_path
                            paused = self._playback_paused
                        if mode != "batch_single" or current != my_path:
                            break
                        if not paused and not _pygame.mixer.get_init():
                            break
                        if not paused and not _pygame.mixer.music.get_busy():
                            break
                        time.sleep(0.08)
                except Exception:
                    pass
                finally:
                    if self._playback_current_path == my_path:
                        self._pygame_stop()
                        with self._playback_lock:
                            self._playback_mode = None
                            self._playback_current_path = None
                            self._playback_paused = False
                        if self._playback_temp == my_tmp:
                            try: Path(my_tmp).unlink(missing_ok=True)
                            except Exception: pass
                            self._playback_temp = None
                        self._batch_set_status(my_key, "Finished / stopped")

            threading.Thread(target=watcher, daemon=True).start()
        except Exception as exc:
            self._batch_set_status(key, f"Playback error: {type(exc).__name__}")
            self._report_exception("Batch playback error", type(exc), exc, exc.__traceback__)

    def _toggle_batch_playback(self):
        with self._playback_lock:
            mode = self._playback_mode
            paused = self._playback_paused
        if mode not in {"batch_all", "batch_single"}:
            return
        if paused:
            self.resume_playback()
        else:
            self.pause_playback()

    def _stop_batch_playback(self):
        self._batch_stop_and_join_playback()
        state = getattr(self, "_batch_ai_runtime", {}) or {}
        key = state.get("active_key")
        if key:
            self._batch_set_status(key, "Stopped")

    def _batch_play_folder(self,folder,key):
        """Play only WAVs in the active Batch-AI tab, sequentially, with one safe worker."""
        folder = Path(folder)
        files = sorted([p for p in folder.rglob("*.wav") if p.is_file()], key=lambda p: str(p).lower()) if folder.exists() else []
        if not files:
            self._batch_set_status(key, "No WAV recordings in this tab")
            return

        thread = self._play_all_thread
        if thread and thread.is_alive():
            with self._playback_lock:
                mode = self._playback_mode
                paused = self._playback_paused
            if mode == "batch_all" and paused:
                self.resume_playback()
                self._batch_set_status(key, "Resuming Play All")
            elif mode == "batch_all":
                self.pause_playback()
                self._batch_set_status(key, "Paused")
            else:
                self._batch_stop_and_join_playback()
            return

        self._batch_stop_and_join_playback()
        self._play_all_stop.clear()
        self._play_all_paused.clear()
        gain_percent = float(self.playback_volume.get())
        self._batch_ai_runtime = {"status_vars": getattr(self, "_batch_ai_runtime", {}).get("status_vars", {}), "active_key": key}
        self._batch_set_status(key, f"Starting Play All — {len(files):,} recordings")

        def worker():
            try:
                import pygame
                total = len(files)
                with self._playback_lock:
                    self._playback_mode = "batch_all"
                for index, path in enumerate(files, start=1):
                    path = Path(path)
                    if self._play_all_stop.is_set() or not path.exists():
                        break
                    tmp = self._make_amplified_copy(path, gain_percent)
                    self._playback_temp = tmp
                    with self._playback_lock:
                        self._playback_current_path = path
                        self._playback_paused = False
                    self._batch_set_status(key, f"Playing {index}/{total}: {path.name}")
                    try:
                        pygame.mixer.init()
                        pygame.mixer.music.load(tmp)
                        pygame.mixer.music.set_volume(1.0)
                        pygame.mixer.music.play()
                        while not self._play_all_stop.is_set():
                            with self._playback_lock:
                                paused = self._playback_paused
                            if paused:
                                self._batch_set_status(key, f"Paused {index}/{total}: {path.name}")
                            elif not pygame.mixer.music.get_busy():
                                break
                            time.sleep(0.08)
                    finally:
                        self._pygame_stop()
                        try: Path(tmp).unlink(missing_ok=True)
                        except Exception: pass
                        if self._playback_temp == tmp:
                            self._playback_temp = None
                    if self._play_all_stop.is_set():
                        break
                if self._play_all_stop.is_set():
                    self._batch_set_status(key, "Stopped")
                else:
                    self._batch_set_status(key, f"Finished — {total:,} recordings")
            except Exception as exc:
                self._batch_set_status(key, f"Playback error: {type(exc).__name__}")
                try:
                    self.root.after(0, lambda err=str(exc): messagebox.showerror("Batch Play All error", err, parent=self._batch_ai_window or self.root))
                except Exception:
                    pass
            finally:
                self._pygame_stop()
                with self._playback_lock:
                    self._playback_mode = None
                    self._playback_paused = False
                    self._playback_current_path = None
                if self._playback_temp:
                    try: Path(self._playback_temp).unlink(missing_ok=True)
                    except Exception: pass
                    self._playback_temp = None
                self._play_all_thread = None
                self._play_all_paused.clear()

        thread_obj = threading.Thread(target=worker, daemon=True)
        self._play_all_thread = thread_obj
        thread_obj.start()

    def _batch_final_check(self,batch_dir,parent,render_all):
        bd=Path(batch_dir)
        if bd is None or not bd.exists():
            return
        runtime = getattr(self, "_batch_ai_runtime", None)
        if runtime is None:
            runtime = {}
            self._batch_ai_runtime = runtime
        if runtime.get("final_check_running"):
            try:
                messagebox.showinfo("Batch AI", "A final AI check is already running.", parent=parent)
            except Exception:
                pass
            return
        runtime["final_check_running"] = True
        settings=self._load_batch_ai_settings(); files=[p for p in bd.rglob('*.wav') if p.is_file()]
        def worker():
            moved=0; review=0; unknown=0; errors=[]; already=0
            target_labels=self._batch_ai_target_labels(); target_map={x.lower():x for x in target_labels}
            for pth in files:
                try:
                    # It may have been saved by a row-level Save button while this check
                    # was running. Treat the missing file as already handled.
                    if not pth.exists():
                        already += 1
                        continue
                    raw,rate=sf.read(str(pth),dtype='float32',always_2d=False); arr=np.asarray(raw,dtype=np.float32); arr=np.mean(arr,axis=1) if arr.ndim>1 else arr.reshape(-1)
                    findings=self._predict_ai_findings(arr,False)
                    active=[f for f in findings if f.get('ready')]; target_hits=[]
                    for finding in active:
                        best=max((c for c in finding.get('candidates',[]) if str(c.get('label','')).lower() in target_map),key=lambda c:float(c.get('confidence',0)),default=None)
                        if best: target_hits.append((float(best.get('confidence',0.0)),finding,best))
                    conf,winning,best=max(target_hits,key=lambda x:x[0],default=(0.0,None,None))
                    general=max(active,key=lambda f:float(f.get('confidence',0.0)),default=None); cands=general.get('candidates',[]) if general else []
                    second=cands[1] if len(cands)>1 else {'label':'','confidence':0.0}
                    margin=float(cands[0].get('confidence',0.0))-float(second.get('confidence',0.0)) if cands else 0.0
                    meta_path=pth.with_suffix('.json')
                    meta=json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
                    label=target_map.get(str(best.get('label','')).lower(),'') if best else ''
                    meta.update({'final_label':label or (cands[0]['label'] if cands else 'unknown'),'final_confidence':conf,'final_candidates':cands[:5],'margin':margin,'final_winning_model':str(winning.get('model','')) if winning else '','final_ai_findings':findings,'final_checked_at':datetime.now().isoformat(timespec='seconds')})
                    try:
                        meta_path.write_text(json.dumps(meta,indent=2),encoding='utf-8')
                    except FileNotFoundError:
                        if not pth.exists():
                            already += 1
                            continue
                        raise
                    if label and conf >= float(settings.get('auto_save_confidence',0.88)) and (len(cands)<2 or conf-float(cands[1].get('confidence',0.0))>=float(settings.get('margin_required',0.12))):
                        status, msg = self._batch_save_staged_file_to_data(pth)
                        if status == 'saved': moved += 1
                        elif status == 'already_done': already += 1
                        else: errors.append(msg)
                    elif not label:
                        unknown+=1
                    else:
                        review+=1
                except Exception as exc:
                    errors.append(f"{Path(pth).name}: {type(exc).__name__}: {exc}")
            def done():
                runtime["final_check_running"] = False
                try:
                    render_all()
                    summary = f"Final AI check complete • saved {moved:,} • review {review:,} • unknown {unknown:,} • already handled {already:,}"
                    if errors:
                        summary += f" • errors {len(errors):,}"
                    messagebox.showinfo("Batch AI final check", summary, parent=parent)
                    if errors:
                        self._show_import_errors(errors, parent=parent)
                except Exception:
                    pass
            self.root.after(0, done)
        threading.Thread(target=worker,daemon=True).start()

    def open_review(self, focus_path=None, resume_when_done=False):
        pending = list_pending_clips()
        if not pending:
            self.refresh_pending_count()
            messagebox.showinfo("Review queue", "There are no recordings waiting for human confirmation.")
            if resume_when_done:
                self.awaiting_review = False
                self.resume_after_review = False
                self.start()
            return

        if self.review_window is not None:
            try:
                if self.review_window.winfo_exists():
                    self.review_window.deiconify()
                    self.review_window.lift()
                    return
            except Exception:
                pass

        self.resume_after_review = resume_when_done or self.resume_after_review
        win = tk.Toplevel(self.root)
        self.review_window = win
        win.title("Review & Label — human confirmation")
        self._fit_toplevel_to_screen(win, 1735, 1120, min_width=1100, min_height=760)
        win.minsize(1100, 760)
        try:
            win.resizable(True, True)
        except Exception:
            pass
        win.protocol("WM_DELETE_WINDOW", self._close_review_window)
        self._add_window_controls(win, win, "REVIEW & LABEL")
        body, _canvas, _vbar, _hbar = self._make_scrollable_body(win, min_width=1200)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        state = {"path": None, "page": 0, "files": list(pending),
                 "checked": set(), "selection_anchor": None, "row_vars": {}}

        # ---------------- left: numbered rows ----------------
        left = ttk.LabelFrame(body, text=f"Pending recordings ({len(pending)})")
        left.grid(row=0, column=0, sticky="nsew", padx=(12, 6), pady=12)
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        rows_canvas = tk.Canvas(left, width=470, highlightthickness=0)
        rows_scroll = ttk.Scrollbar(left, orient="vertical", command=rows_canvas.yview)
        rows_frame = ttk.Frame(rows_canvas)
        rows_frame.bind("<Configure>",
                        lambda _e: rows_canvas.configure(scrollregion=rows_canvas.bbox("all")))
        rows_canvas.create_window((0, 0), window=rows_frame, anchor="nw")
        rows_canvas.configure(yscrollcommand=rows_scroll.set)
        rows_canvas.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=8)
        rows_scroll.grid(row=0, column=1, sticky="ns", pady=8)

        def _wheel(event):
            try:
                rows_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            except Exception:
                pass

        pager = ttk.Frame(left)
        pager.grid(row=1, column=0, columnspan=2, sticky="ew", padx=8, pady=(0, 8))
        page_label = ttk.Label(pager, text="")
        prev_btn = ttk.Button(pager, text="◀ PREV")
        next_btn = ttk.Button(pager, text="NEXT ▶")
        prev_btn.pack(side="left")
        next_btn.pack(side="left", padx=6)
        page_label.pack(side="left", padx=10)

        # ---------------- right: details ----------------
        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 12), pady=12)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(3, weight=1)

        header = ttk.Label(right, text="", font=("Arial", 15, "bold"))
        header.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        predictions_label = ttk.Label(right, text="", wraplength=700, justify="left")
        predictions_label.grid(row=1, column=0, sticky="ew", pady=(0, 8))

        ttk.Label(right, text="Choose the correct label(s):").grid(row=2, column=0, sticky="w")
        ttk.Label(right, text="Tip: use the checkbox beside a recording, or Shift-click two recordings to select the whole range.",
                  foreground="#555", wraplength=700).grid(row=2, column=0, sticky="e", padx=(0, 4))

        labels_box = ttk.Frame(right)
        labels_box.grid(row=3, column=0, sticky="nsew")
        labels_box.columnconfigure(0, weight=1)
        labels_box.rowconfigure(0, weight=1)
        checks_canvas = tk.Canvas(labels_box, highlightthickness=0)
        checks_scroll = ttk.Scrollbar(labels_box, orient="vertical", command=checks_canvas.yview)
        checks_frame = ttk.Frame(checks_canvas)
        checks_frame.bind("<Configure>",
                          lambda _e: checks_canvas.configure(scrollregion=checks_canvas.bbox("all")))
        checks_canvas.create_window((0, 0), window=checks_frame, anchor="nw")
        checks_canvas.configure(yscrollcommand=checks_scroll.set)
        checks_canvas.grid(row=0, column=0, sticky="nsew")
        checks_scroll.grid(row=0, column=1, sticky="ns")

        custom_row = ttk.Frame(right)
        custom_row.grid(row=4, column=0, sticky="ew", pady=(8, 4))
        ttk.Label(custom_row, text="Additional label(s), comma-separated:").pack(side="left")
        custom = tk.StringVar()
        ttk.Entry(custom_row, textvariable=custom, width=40).pack(side="left", padx=8, fill="x", expand=True)

        check_vars = []

        tools = ttk.LabelFrame(right, text="Review controls")
        tools.grid(row=5, column=0, sticky="ew", pady=(6, 0))
        row1 = ttk.Frame(tools)
        row1.pack(fill="x", padx=6, pady=(6, 3))
        row2 = ttk.Frame(tools)
        row2.pack(fill="x", padx=6, pady=(3, 6))
        row3 = ttk.Frame(tools)
        row3.pack(fill="x", padx=6, pady=(3, 8))

        # ---------------- logic ----------------
        def selected_labels():
            labels = [label for label, var in check_vars if var.get()]
            for x in custom.get().split(","):
                x = x.strip()
                if x and x not in labels:
                    labels.append(x)
            return labels

        def load_clip(path):
            path = Path(path)
            if path.exists() and path in state["files"]:
                state["selection_anchor"] = state["files"].index(path)
            state["path"] = path
            if not path.exists():
                header.config(text="Recording no longer exists")
                predictions_label.config(text="Refresh the queue to continue.")
                return
            try:
                meta = read_pending_metadata(path) or {}
            except Exception as e:
                meta = {}
                predictions_label.config(
                    text=f"Metadata could not be read ({type(e).__name__}: {e}). The WAV can still be played or edited."
                )

            # Verify the WAV itself here so a bad file is clearly identified instead of failing on click.
            try:
                info = sf.info(str(path))
                audio_note = f"Audio: {info.duration:.2f}s • {info.samplerate:,} Hz • {info.channels} channel(s)"
            except Exception as audio_exc:
                header.config(text=path.name)
                predictions_label.config(
                    text=f"WAV load error: {type(audio_exc).__name__}: {audio_exc}"
                )
                return

            header.config(text=path.name)
            predictions = self._review_predictions(meta)
            if predictions:
                top_label = predictions[0]["label"]
                top_conf = float(predictions[0]["confidence"])
            else:
                top_label, top_conf = "", 0.0
            predictions_label.config(
                text=audio_note + "\n" +
                self._candidate_text(meta) +
                (f"\n\nQuick SAVE tag: {top_label} ({top_conf:.1%})" if top_label
                 else "\n\nQuick SAVE tag: none (no prediction reached 20%)")
            )

            custom.set("")
            check_vars.clear()
            for child in checks_frame.winfo_children():
                child.destroy()

            target_label = str(meta.get("target_label") or "").strip()
            labels = []
            for item in predictions:
                label = str(item.get("label", "")).strip()
                if label and label not in labels:
                    labels.append(label)

            if not labels:
                ttk.Label(
                    checks_frame,
                    text="No AI label reached 20%. Use Additional label(s) below.",
                ).pack(anchor="w", padx=10, pady=6)

            for label in labels:
                var = tk.BooleanVar(value=bool(target_label) and label.lower() == target_label.lower())
                check_vars.append((label, var))
                conf = self._confidence_for(label, predictions)
                text = f"{label}  ({conf:.0%})" if conf is not None else label
                ttk.Checkbutton(checks_frame, text=text, variable=var).pack(anchor="w", padx=10, pady=2)

            render_rows()

        def refresh(select_path=None):
            state["files"] = list_pending_clips()
            valid = {str(Path(p).resolve()).lower() for p in state["files"]}
            state["checked"] = {k for k in state["checked"] if k in valid}
            left.configure(text=f"Pending recordings ({len(state['files'])})")
            self.refresh_pending_count()
            if not state["files"]:
                self._close_review_window()
                if self.resume_after_review:
                    self.resume_after_review = False
                    self.awaiting_review = False
                    self.start()
                return
            target = Path(select_path) if select_path and Path(select_path).exists() else None
            if target is None:
                cur = state["path"]
                target = Path(cur) if cur and Path(cur).exists() else Path(state["files"][0])
            # keep the page containing the target
            try:
                idx = [Path(p) for p in state["files"]].index(Path(target))
                state["page"] = idx // REVIEW_PAGE_SIZE
            except ValueError:
                state["page"] = 0
            load_clip(target)

        def play_row(path):
            self._stop_play_all()
            self.play_audio(path)

        def save_row(path):
            """Quick save: auto-label with the highest-confidence prediction."""
            path = Path(path)
            if not path.exists():
                refresh()
                return
            try:
                meta = read_pending_metadata(path)
                review_predictions = self._review_predictions(meta)
                if not review_predictions:
                    messagebox.showwarning(
                        "No qualifying prediction",
                        "No AI prediction reached the 20% confidence threshold for this recording.",
                        parent=win,
                    )
                    return
                label = review_predictions[0]["label"]
                confidence = float(review_predictions[0]["confidence"])
                target_label = str(meta.get("target_label") or "").strip()
                if target_label:
                    label = target_label
                self._stop_play_all()
                self.stop_playback()
                time.sleep(0.1)
                destination, saved_label = finalize_pending_clip(path, [label])
                preds = meta.get("predictions", []) or []
                predicted = ", ".join(str(x.get("label", "")) for x in preds)
                save_feedback(destination, predicted, confidence, saved_label,
                              notes="quick-top-prediction")
                self.awaiting_review = False
                self.status.set(f"Saved as '{saved_label}' ({confidence:.1%}).")
            except Exception as e:
                self._report_exception("Quick save error", type(e), e, e.__traceback__)
                return
            refresh()

        def toggle_checked(path, value=None):
            key = str(Path(path).resolve()).lower()
            if value is None:
                value = key not in state["checked"]
            if value:
                state["checked"].add(key)
            else:
                state["checked"].discard(key)
            try:
                target = Path(path).resolve()
                state["selection_anchor"] = next(
                    i for i, item in enumerate(state["files"]) if Path(item).resolve() == target
                )
            except StopIteration:
                pass
            refresh_checked_summary()

        def checked_paths():
            keys = state["checked"]
            return [Path(p) for p in state["files"] if str(Path(p).resolve()).lower() in keys and Path(p).exists()]

        def refresh_checked_summary():
            try:
                status_var = self.review_play_all_status
                if status_var is not None and status_var.winfo_exists():
                    status_var.config(text=f"{len(checked_paths()):,} checked")
            except Exception:
                pass

        def shift_select(index):
            files = state["files"]
            anchor_index = state.get("selection_anchor")
            if anchor_index is None:
                anchor_index = index
            lo, hi = sorted((int(anchor_index), int(index)))
            for i in range(lo, hi + 1):
                if i < len(files):
                    state["checked"].add(str(Path(files[i]).resolve()).lower())
            state["selection_anchor"] = index
            render_rows()
            return "break"

        def clear_checked():
            state["checked"].clear()
            render_rows()
            refresh_checked_summary()

        def select_all_pending():
            state["checked"] = {str(Path(p).resolve()).lower() for p in state["files"]}
            render_rows()
            refresh_checked_summary()

        def delete_checked():
            selected = checked_paths()
            if not selected:
                messagebox.showwarning("Nothing checked", "Check one or more pending recordings first.", parent=win)
                return
            if not messagebox.askyesno(
                "Delete checked recordings",
                f"Permanently delete all {len(selected):,} checked recording(s)?\n\nThis cannot be undone.",
                parent=win,
            ):
                return
            self._stop_play_all()
            self.stop_playback()
            deleted = 0
            errors = []
            for item_path in selected:
                try:
                    delete_pending_clip(item_path)
                    deleted += 1
                    state["checked"].discard(str(Path(item_path).resolve()).lower())
                except Exception as exc:
                    errors.append(f"{Path(item_path).name}: {type(exc).__name__}: {exc}")
            refresh()
            refresh_checked_summary()
            msg = f"Deleted {deleted:,} checked recording(s)."
            if errors:
                msg += f"\n\n{len(errors):,} recording(s) could not be deleted."
                self._show_import_errors(errors, parent=win)
            else:
                messagebox.showinfo("Bulk delete complete", msg, parent=win)

        def save_checked_with_tag():
            selected = checked_paths()
            if not selected:
                messagebox.showwarning("Nothing checked", "Check at least one pending recording first.", parent=win)
                return
            self._stop_play_all()
            self.stop_playback()
            dialog = tk.Toplevel(win)
            dialog.title(f"Save {len(selected):,} checked recordings")
            self._fit_toplevel_to_screen(dialog, 620, 230, min_width=500, min_height=190)
            dialog.minsize(460, 170)
            dialog.transient(win)
            ttk.Label(dialog, text=f"Save {len(selected):,} checked recording(s) with one tag",
                      font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=16, pady=(15, 8))
            entries = self._tag_ui_entries()
            display_to_path = {d: p for p, d in entries}
            tag_var = tk.StringVar(value=entries[0][1] if entries else "")
            combo = ttk.Combobox(dialog, textvariable=tag_var, values=[d for _, d in entries] + ["Custom path..."],
                                 state="readonly", width=58)
            combo.pack(fill="x", padx=16, pady=6)
            custom_var = tk.StringVar()
            custom_entry = ttk.Entry(dialog, textvariable=custom_var, width=58)
            custom_entry.pack(fill="x", padx=16, pady=6)
            aff_var = tk.StringVar(value="unspecified")
            aff_row = ttk.Frame(dialog)
            aff_row.pack(fill="x", padx=16, pady=4)
            ttk.Label(aff_row, text="Affiliation").pack(side="left", padx=(0, 7))
            ttk.Combobox(aff_row, textvariable=aff_var, values=AFFILIATIONS, state="readonly", width=20).pack(side="left")

            def chosen_tag():
                display = tag_var.get().strip()
                return custom_var.get().strip() if display == "Custom path..." else display_to_path.get(display, "")

            def do_save():
                tag = chosen_tag()
                if not tag:
                    messagebox.showwarning("Tag required", "Choose a tag or enter a custom path.", parent=dialog)
                    return
                try:
                    ensure_tag_path(tag, affiliation=aff_var.get() or "unspecified")
                    saved, errors = 0, []
                    for item_path in selected:
                        try:
                            meta = read_pending_metadata(item_path)
                            destination, saved_label = finalize_pending_clip(item_path, [tag])
                            preds = meta.get("predictions", []) or []
                            predicted = ", ".join(str(x.get("label", "")) for x in preds)
                            confidence = float(preds[0].get("confidence", 0)) if preds else 0.0
                            save_feedback(destination, predicted, confidence, saved_label, notes="bulk-checked-human-confirmed")
                            saved += 1
                        except Exception as exc:
                            errors.append(f"{item_path.name}: {type(exc).__name__}: {exc}")
                    dialog.destroy()
                    state["checked"].clear()
                    refresh()
                    msg = f"Saved {saved:,} recording(s) as '{tag}'."
                    if errors:
                        msg += f"\n\n{len(errors):,} item(s) failed."
                    if errors:
                        self._show_import_errors(errors, parent=win)
                    else:
                        messagebox.showinfo("Bulk save complete", msg, parent=win)
                except Exception as exc:
                    self._report_exception("Bulk checked save error", type(exc), exc, exc.__traceback__)

            ttk.Button(dialog, text="SAVE CHECKED", command=do_save).pack(side="left", padx=16, pady=12)
            ttk.Button(dialog, text="CANCEL", command=dialog.destroy).pack(side="right", padx=16, pady=12)
            combo.bind("<<ComboboxSelected>>", lambda _e: custom_entry.delete(0, "end") if tag_var.get() != "Custom path..." else None)

        def delete_row(path):
            self._delete_pending_path(path, win, refresh)

        def edit_row(path):
            self.open_pending_wave_editor(path, parent=win, on_saved=lambda edited_path: refresh(select_path=edited_path))

        def confirm_selected():
            path = Path(state["path"]) if state["path"] else None
            if path is None or not path.exists():
                refresh()
                return
            labels = selected_labels()
            if not labels:
                messagebox.showwarning(
                    "Choose a label",
                    "Select at least one label, or use the row SAVE button to use the top prediction.",
                    parent=win)
                return
            try:
                meta = read_pending_metadata(path)
                self._stop_play_all()
                self.stop_playback()
                time.sleep(0.1)
                destination, saved_label = finalize_pending_clip(path, labels)
                preds = meta.get("predictions", []) or []
                predicted = ", ".join(str(x.get("label", "")) for x in preds)
                confidence = float(preds[0].get("confidence", 0)) if preds else 0.0
                save_feedback(destination, predicted, confidence, saved_label, notes="human-confirmed")
                self.awaiting_review = False
                self.status.set(f"Human-confirmed and saved as '{saved_label}'.")
            except Exception as e:
                self._report_exception("Labeling error", type(e), e, e.__traceback__)
                return
            refresh()

        def _stop_play_all_and_wait():
            self._stop_play_all()
            self.stop_playback()
            thread = self._play_all_thread
            if thread and thread.is_alive():
                try:
                    thread.join(timeout=3.0)
                except Exception:
                    pass
            self._pygame_stop()

        def skip():
            files = state["files"]
            if not files:
                return
            try:
                idx = [Path(p) for p in files].index(Path(state["path"]))
            except (ValueError, TypeError):
                idx = -1
            load_clip(files[(idx + 1) % len(files)])

        def next_and_play():
            files = list_pending_clips()
            if not files:
                self._close_review_window()
                return
            try:
                idx = [Path(p) for p in files].index(Path(state["path"]))
            except (ValueError, TypeError):
                idx = -1
            next_path = Path(files[(idx + 1) % len(files)])
            _stop_play_all_and_wait()
            load_clip(next_path)
            self._update_playback_status(f"Playing next: {next_path.name}")
            self.play_audio(next_path)

        def render_rows():
            for child in rows_frame.winfo_children():
                child.destroy()
            state["row_vars"] = {}
            files = state["files"]
            total_pages = max(1, (len(files) + REVIEW_PAGE_SIZE - 1) // REVIEW_PAGE_SIZE)
            state["page"] = max(0, min(state["page"], total_pages - 1))
            start = state["page"] * REVIEW_PAGE_SIZE
            chunk = files[start:start + REVIEW_PAGE_SIZE]
            page_label.config(text=f"Page {state['page'] + 1} / {total_pages}   ({len(files)} total)")

            current = Path(state["path"]) if state["path"] else None
            for offset, p in enumerate(chunk):
                p = Path(p)
                number = start + offset + 1
                try:
                    meta = read_pending_metadata(p)
                    label, conf = self._best_prediction(meta)
                except Exception as exc:
                    label, conf = "metadata error", 0.0
                    # Keep one malformed sidecar from making the whole review queue unusable.
                    state.setdefault("row_errors", {})[str(p)] = f"{type(exc).__name__}: {exc}"
                is_current = current is not None and Path(p) == current

                row = ttk.Frame(rows_frame, relief="solid" if is_current else "flat",
                                borderwidth=1 if is_current else 0)
                row.pack(fill="x", padx=4, pady=2)

                global_index = start + offset
                key = str(p.resolve()).lower()
                checked_var = tk.BooleanVar(value=key in state["checked"])
                state["row_vars"][key] = checked_var
                check = ttk.Checkbutton(
                    row, text="", width=2, variable=checked_var,
                    command=lambda path=p, var=checked_var: toggle_checked(path, var.get())
                )
                check.pack(side="left", padx=(2, 2))
                check.bind("<Shift-Button-1>", lambda _e, i=global_index: shift_select(i))

                text = f"{number}. {p.name[:5]}…"
                if label:
                    text += f"   [{label} {conf:.0%}]"
                btn = ttk.Button(row, text=text, width=31,
                                 command=lambda path=p, i=global_index: load_clip(path))
                btn.pack(side="left", padx=(0, 4))
                btn.bind("<Shift-Button-1>", lambda _e, i=global_index: shift_select(i))
                ttk.Button(row, text="▶", width=3, command=lambda path=p: play_row(path)).pack(side="left", padx=1)
                ttk.Button(row, text="✎", width=3, command=lambda path=p: edit_row(path)).pack(side="left", padx=1)
                ttk.Button(row, text="💾", width=3, command=lambda path=p: save_row(path)).pack(side="left", padx=1)
                ttk.Button(row, text="🗑", width=3, command=lambda path=p: delete_row(path)).pack(side="left", padx=1)

            rows_canvas.yview_moveto(0)
            refresh_checked_summary()

        def change_page(delta):
            state["page"] += delta
            render_rows()

        prev_btn.config(command=lambda: change_page(-1))
        next_btn.config(command=lambda: change_page(1))

        # control buttons
        ttk.Button(row1, text="SELECT ALL PENDING", command=select_all_pending).pack(side="left", padx=(0, 5))
        ttk.Button(row1, text="CLEAR CHECKED", command=clear_checked).pack(side="left", padx=5)
        ttk.Button(row1, text="DELETE CHECKED", command=delete_checked).pack(side="left", padx=5)
        ttk.Button(row1, text="SAVE CHECKED WITH ONE TAG", command=save_checked_with_tag).pack(side="left", padx=5)
        ttk.Button(row1, text="SAVE ALL WITH ONE LABEL",
                   command=lambda: self._save_all_with_label(win, refresh)).pack(side="left", padx=5)
        ttk.Button(row1, text="AUTO RESOLVE ALL",
                   command=lambda: self.auto_resolve_all(parent=win)).pack(side="left", padx=5)
        ttk.Button(row1, text="🤖 BATCH AI ANALYZE ALL",
                   command=lambda: self.open_batch_ai_review(parent=win)).pack(side="left", padx=5)

        self.review_play_all_button = ttk.Button(row2, text="▶ PLAY ALL", command=self._play_all_pending)
        self.review_play_all_button.pack(side="left", padx=(0, 6))
        ttk.Button(row2, text="■ STOP ALL", command=self._stop_play_all).pack(side="left", padx=2)
        self.review_play_all_status = ttk.Label(row2, text=f"{len(checked_paths()):,} checked • volume {self.playback_volume.get():.0f}%", width=46)
        self.review_play_all_status.pack(side="left", padx=8)
        ttk.Label(row2, text="Use Settings for playback volume.", foreground="#555").pack(side="left", padx=6)

        ttk.Button(row3, text="▶ PLAY", width=9,
                   command=lambda: play_row(state["path"])).pack(side="left", padx=(0, 4))
        ttk.Button(row3, text="✎ EDIT AUDIO", width=12,
                   command=lambda: edit_row(state["path"])).pack(side="left", padx=4)
        ttk.Button(row3, text="⏸ PAUSE", width=9,
                   command=self.pause_playback).pack(side="left", padx=4)
        ttk.Button(row3, text="■ STOP", width=9,
                   command=self.stop_playback).pack(side="left", padx=4)
        ttk.Button(row3, text="💾 SAVE TOP TAG & NEXT",
                   command=lambda: save_row(state["path"])).pack(side="left", padx=4)
        ttk.Button(row3, text="✓ SAVE SELECTED LABEL(S)",
                   command=confirm_selected).pack(side="left", padx=4)
        ttk.Button(row3, text="NEXT", command=skip).pack(side="left", padx=4)
        ttk.Button(row3, text="▶ NEXT & PLAY",
                   command=next_and_play).pack(side="left", padx=4)
        ttk.Button(row3, text="🗑 DELETE",
                   command=lambda: delete_row(state["path"])).pack(side="left", padx=4)

        start_path = Path(focus_path) if focus_path and Path(focus_path).exists() else Path(pending[0])
        refresh(select_path=start_path)
        win.lift()

    @staticmethod
    def _confidence_for(label, predictions):
        for p in predictions:
            if p.get("label") == label:
                return float(p.get("confidence", 0))
        return None

    def _select_listbox_clip(self, listbox, files, load_clip):
        selection = listbox.curselection()
        if selection:
            load_clip(files[selection[0]])
    # ------------------------------------------------------------------
    # Operator View / distributed-sensor-style event display
    # ------------------------------------------------------------------
    def _operator_model_options(self):
        self._operator_model_map = {}
        model_dir = MODEL_PATH.parent
        model_dir.mkdir(parents=True, exist_ok=True)
        paths = sorted(
            [p for p in model_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pt", ".pth"}],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if MODEL_PATH.exists() and MODEL_PATH not in paths:
            paths.insert(0, MODEL_PATH)
        options = []
        for path in paths:
            stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            display = f"{path.name}  |  build {stamp}"
            self._operator_model_map[display] = path
            options.append(display)
        return options or ["No .pt model files found"]

    def _model_info(self, path):
        path = Path(path) if path else MODEL_PATH
        if not path.exists():
            return f"Model: {path.name} — file not found"
        stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        try:
            import torch
            checkpoint = torch.load(path, map_location="cpu")
            cats = checkpoint.get("categories", []) if isinstance(checkpoint, dict) else []
            return f"Model: {path.name}  |  build: {stamp}  |  classes: {len(cats)}"
        except Exception:
            return f"Model: {path.name}  |  build: {stamp}"

    def _load_operator_model(self, display_name):
        path = self._operator_model_map.get(display_name)
        if path is None:
            return False
        if self.running:
            messagebox.showinfo("Stop scan first", "Stop the Operator Scan before changing the AI model.")
            return False
        try:
            import classifier as classifier_module
            previous_path = classifier_module.MODEL_PATH
            classifier_module.MODEL_PATH = Path(path)
            try:
                loaded = classifier_module.Classifier()
            finally:
                classifier_module.MODEL_PATH = previous_path
            if not loaded.ready:
                raise RuntimeError(f"The model could not be loaded from:\n{path}")
            self.classifier = loaded
            self.ai_model_paths["primary"] = Path(path)
            self._save_ai_model_settings({
                "primary_model": str(Path(path)),
                "secondary_model": str(self.ai_model_paths.get("secondary") or ""),
                "drone_model": str(self.ai_model_paths.get("drone") or ""),
            })
            self._update_ai_model_status()
            self.operator_model_var.set(display_name)
            self.operator_model_info_var.set(self._model_info(path))
            self.model_label.config(text="Training model: LOADED — " + Path(path).name)
            self.status.set(f"Loaded model: {Path(path).name}")
            return True
        except Exception as e:
            messagebox.showerror("Model load error", str(e), parent=self.operator_window or self.root)
            return False

    def _capture_operator_settings(self):
        watched = sorted(self.operator_watch_labels)
        self._operator_runtime_settings = {
            "watched": watched,
            "threshold": float(self.operator_threshold.get()),
            "unknown_threshold": float(self.operator_unknown_threshold.get()),
            "target_timeout": max(0.5, float(self.operator_target_timeout.get())),
            "alert_repeat": max(0.5, float(self.operator_alert_repeat.get())),
            "pulse_interval": max(0.5, float(self.operator_pulse_interval.get())),
            "reacquire_window": max(5.0, float(self.operator_reacquire_window.get())),
            "alert_volume": max(0.0, min(100.0, float(self.operator_alert_volume.get()))),
            "alert_enabled": bool(self.operator_alert_enabled.get()),
            "record_session": bool(self.operator_record_session.get()),
            "save_event_clips": bool(self.operator_save_event_clips.get()),
            "unknown_alert": bool(self.operator_unknown_alert.get()),
            "auto_record_drone": bool(self.operator_auto_record_drone.get()),
            "auto_record_drone_threshold": max(0.50, min(1.0, float(self.operator_auto_record_drone_threshold.get()))),
            "drone_stop_threshold": max(0.10, min(0.99, float(self.operator_drone_stop_threshold.get()))),
            "drone_stop_grace": max(0.0, float(self.operator_drone_stop_grace.get())),
        }

    def open_operator_view(self, replay_session_dir=None):
        if self.operator_window is not None:
            try:
                if self.operator_window.winfo_exists():
                    self.operator_window.lift()
                    if replay_session_dir:
                        self._start_session_replay(Path(replay_session_dir))
                    return
            except Exception:
                pass

        replay_mode = replay_session_dir is not None
        if not replay_mode:
            self._operator_owner_window = None
        win = tk.Toplevel(self.root)
        self.operator_window = win
        win.title("Operator View — SESSION REPLAY" if replay_mode else "Operator View — Real-Time Sensor Picture")

        # Make Operator View fit the actual Tk/Windows screen size.
        # Windows display scaling (125%/150% etc.) can make a physical
        # 1920x1080 display expose a much smaller logical Tk work area.
        screen_w = max(900, int(win.winfo_screenwidth()))
        screen_h = max(600, int(win.winfo_screenheight()))
        view_w = min(1280, max(900, int(screen_w * 0.90)))
        view_h = min(900, max(600, int(screen_h * 0.88)))
        x = max(0, (screen_w - view_w) // 2)
        y = max(0, (screen_h - view_h) // 2)
        win.geometry(f"{view_w}x{view_h}+{x}+{y}")
        win.minsize(860, 520)

        # The operator controls are vertically scrollable so they remain
        # usable even on small logical screens or high-DPI Windows setups.
        left_host = ttk.Frame(win, width=370)
        left_host.pack(side="left", fill="y", padx=8, pady=8)
        left_host.pack_propagate(False)

        left_canvas = tk.Canvas(left_host, highlightthickness=0, borderwidth=0)
        left_scroll = ttk.Scrollbar(left_host, orient="vertical", command=left_canvas.yview)
        left_canvas.configure(yscrollcommand=left_scroll.set)
        left_scroll.pack(side="right", fill="y")
        left_canvas.pack(side="left", fill="both", expand=True)

        left = ttk.Frame(left_canvas, width=350)
        left_window_id = left_canvas.create_window((0, 0), window=left, anchor="nw")

        def _resize_operator_left(_event=None):
            try:
                left_canvas.configure(scrollregion=left_canvas.bbox("all"))
                left_canvas.itemconfigure(left_window_id, width=max(320, left_canvas.winfo_width() - 2))
            except Exception:
                pass

        left.bind("<Configure>", _resize_operator_left)
        left_canvas.bind("<Configure>", _resize_operator_left)

        def _operator_wheel(event):
            try:
                left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            except Exception:
                pass

        left_canvas.bind_all("<MouseWheel>", _operator_wheel, add="+")

        right = ttk.Frame(win)
        right.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)

        ttk.Label(left, text="OPERATOR VIEW", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(
            left,
            text=("SESSION REPLAY — recorded operator run" if replay_mode else
                  "Real-time event picture from the current AI model."),
            wraplength=320
        ).pack(anchor="w", pady=(2, 12))

        model_box = ttk.LabelFrame(left, text="AI model")
        model_box.pack(fill="x", pady=(0, 8))
        options = self._operator_model_options()
        if not self.operator_model_var.get() or self.operator_model_var.get() not in options:
            current = next(
                (d for d, p in self._operator_model_map.items() if Path(p) == Path(MODEL_PATH)),
                options[0]
            )
            self.operator_model_var.set(current)
        model_combo = ttk.Combobox(
            model_box, textvariable=self.operator_model_var, values=options,
            state="disabled" if replay_mode else "readonly", width=44
        )
        model_combo.pack(fill="x", padx=8, pady=(8, 4))
        if not replay_mode:
            model_combo.bind(
                "<<ComboboxSelected>>",
                lambda _e: self._load_operator_model(self.operator_model_var.get())
            )
        current_path = self._operator_model_map.get(self.operator_model_var.get(), MODEL_PATH)
        self.operator_model_info_var.set(
            ("Recorded model: " + self._operator_replay.get("model", "unknown"))
            if replay_mode and self._operator_replay
            else self._model_info(current_path)
        )
        ttk.Label(model_box, textvariable=self.operator_model_info_var, wraplength=320).pack(
            anchor="w", padx=8, pady=(0, 8)
        )

        if not replay_mode:
            watch_box = ttk.LabelFrame(left, text="Warn for these target classes")
            watch_box.pack(fill="x", pady=(0, 8))
            watch_list = tk.Listbox(watch_box, selectmode="multiple", height=7, exportselection=False)
            watch_list.pack(fill="both", expand=True, padx=8, pady=8)
            categories = list(self.classifier.categories) or get_categories()
            for i, label in enumerate(categories):
                watch_list.insert("end", label)
                if label in self.operator_watch_labels:
                    watch_list.selection_set(i)
            self._operator_watch_list = watch_list
            ttk.Label(
                watch_box, textvariable=self.operator_watch_summary_var, wraplength=320
            ).pack(anchor="w", padx=8, pady=(0, 8))
            self._refresh_operator_watch_summary()

        status_box = ttk.LabelFrame(left, text="Current status")
        status_box.pack(fill="x", pady=(0, 8))
        ttk.Label(status_box, textvariable=self.operator_status_var, wraplength=320).pack(anchor="w", padx=8, pady=5)
        ttk.Label(status_box, textvariable=self.operator_session_var, wraplength=320).pack(anchor="w", padx=8, pady=3)
        ttk.Label(status_box, textvariable=self.operator_event_var, wraplength=320).pack(anchor="w", padx=8, pady=3)

        sound_box = ttk.LabelFrame(left, text="Live sound shower")
        sound_box.pack(fill="x", pady=(0, 8))
        ttk.Label(sound_box, textvariable=self.operator_mic_text_a).pack(anchor="w", padx=8, pady=(6, 2))
        self.operator_mic_canvas_a = tk.Canvas(
            sound_box, height=18, background="#f4f4f4",
            highlightthickness=1, highlightbackground="#2ca25f"
        )
        self.operator_mic_canvas_a.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Label(sound_box, textvariable=self.operator_mic_text_b).pack(anchor="w", padx=8, pady=(2, 2))
        self.operator_mic_canvas_b = tk.Canvas(
            sound_box, height=18, background="#f4f4f4",
            highlightthickness=1, highlightbackground="#2ca25f"
        )
        self.operator_mic_canvas_b.pack(fill="x", padx=8, pady=(0, 4))
        ai_box = ttk.LabelFrame(left, text="WHAT AI THINKS IT HEARS")
        ai_box.pack(fill="x", pady=(0, 8))
        ttk.Label(
            ai_box, textvariable=self.operator_top_heard_var,
            font=("Segoe UI", 13, "bold"), wraplength=325, justify="left"
        ).pack(anchor="w", padx=10, pady=(8, 10))

        controls = ttk.Frame(left)
        controls.pack(fill="x", pady=4)
        if replay_mode:
            ttk.Button(controls, text="◀ LIVE OPERATOR", command=self._exit_replay_mode).pack(side="left", padx=(0, 4))
        else:
            ttk.Button(controls, text="▶ START SCAN", command=self.start_operator_scan).pack(side="left", padx=(0, 4))
            ttk.Button(controls, text="■ STOP SCAN", command=self.stop_operator_scan).pack(side="left", padx=4)
            ttk.Button(controls, text="✓ CONFIRM DRONE + RECORD", command=self.confirm_drone_recording).pack(side="left", padx=4)
        self.operator_session_alert_button = ttk.Button(
            controls, text="SESSION ALERTS (0)", command=self.open_operator_alert_manager
        )
        self.operator_session_alert_button.pack(side="left", padx=4)

        controls2 = ttk.Frame(left)
        controls2.pack(fill="x", pady=4)
        if not replay_mode:
            ttk.Button(controls2, text="⚙ SETTINGS", command=self.open_operator_settings).pack(side="left", padx=(0, 4))
        ttk.Button(controls2, text="🗂 SESSIONS", command=self.open_sessions).pack(side="left", padx=4)
        self.operator_all_detected_button = ttk.Button(
            controls2, text="ALL DETECTED (0)", command=self._operator_show_all_detected
        )
        self.operator_all_detected_button.pack(side="left", padx=4)

        radar_box = ttk.LabelFrame(right, text="Session radar" if replay_mode else "Sensor picture")
        radar_box.pack(fill="both", expand=True)
        self.operator_radar = tk.Canvas(radar_box, background="white", highlightthickness=0)
        self.operator_radar.pack(fill="both", expand=True, padx=8, pady=8)
        self.operator_radar.bind("<Button-1>", self._operator_radar_click)
        self.operator_radar.bind("<Configure>", lambda _e: self._draw_operator_radar())

        if replay_mode:
            self._build_replay_bar(right)
        else:
            footer = ttk.Frame(right)
            footer.pack(fill="x", pady=(6, 0))
            ttk.Label(footer, text="Green rings = configured sensing radius. Expanding ring = scan pulse.").pack(side="left")
            ttk.Label(footer, text="Click a target to inspect its saved audio.").pack(side="right")
            self._operator_next_pulse = time.time() + self.operator_pulse_interval.get()
            self._operator_animate_radar()

        win.protocol("WM_DELETE_WINDOW", self._close_operator_window)
        self._draw_operator_sound_shower()
        self._draw_operator_radar()

        if replay_mode:
            self._start_session_replay(Path(replay_session_dir))

    def _build_replay_bar(self, parent):
        bar = ttk.LabelFrame(parent, text="Session playback")
        bar.pack(fill="x", pady=(8, 0))

        self._replay_timeline = tk.Canvas(bar, height=26, background="#f7fff9",
                                          highlightthickness=1, highlightbackground="#2ca25f")
        self._replay_timeline.pack(fill="x", padx=8, pady=(8, 2))
        self._replay_timeline.bind("<Button-1>", self._replay_timeline_click)

        self._replay_slider = ttk.Scale(bar, from_=0, to=1, orient="horizontal",
                                        command=self._replay_slider_changed)
        self._replay_slider.pack(fill="x", padx=8)
        self._replay_slider.bind("<ButtonRelease-1>", self._replay_slider_released)
        ttk.Label(bar, textvariable=self._replay_time_var).pack(anchor="w", padx=8, pady=2)

        controls = ttk.Frame(bar)
        controls.pack(fill="x", padx=8, pady=(2, 8))
        ttk.Button(controls, text="▶ PLAY", command=self._replay_play).pack(side="left", padx=3)
        ttk.Button(controls, text="⏸ PAUSE", command=self._replay_pause).pack(side="left", padx=3)
        ttk.Button(controls, text="■ STOP", command=self._replay_stop).pack(side="left", padx=3)
        ttk.Button(controls, text="◀ PREV TARGET", command=self._replay_prev_target).pack(side="left", padx=(12, 3))
        ttk.Button(controls, text="NEXT TARGET ▶", command=self._replay_next_target).pack(side="left", padx=3)
        ttk.Button(controls, text="🗑 DELETE", command=self._delete_replay_session).pack(side="left", padx=14)
        ttk.Button(controls, text="↗ SHARE / EXPORT", command=self._share_replay_session).pack(side="left", padx=3)

    def _draw_operator_sound_shower(self):
        for canvas, var in (
            (self.operator_mic_canvas_a, self.operator_mic_peak_a),
            (self.operator_mic_canvas_b, self.operator_mic_peak_b),
        ):
            if canvas is None:
                continue
            try:
                canvas.delete("all")
                w = max(120, canvas.winfo_width())
                h = max(12, canvas.winfo_height())
                level = max(0.0, min(1.0, float(var.get())))
                canvas.create_rectangle(0, 0, w * level, h, fill="#2ca25f", outline="")
                for frac in (0.25, 0.5, 0.75):
                    x = w * frac
                    canvas.create_line(x, 0, x, h, fill="#d3eadb")
            except Exception:
                pass

    def _close_operator_window(self):
        """Reliably close Operator View, including replay/session state, without letting cleanup block X."""
        win = self.operator_window
        owner = getattr(self, "_operator_owner_window", None)

        # First invalidate UI callbacks/timers.
        self.operator_window = None
        self.operator_radar = None
        self.operator_all_detected_button = None
        self.operator_session_alert_button = None
        self.operator_mic_canvas_a = None
        self.operator_mic_canvas_b = None
        self._operator_hitboxes = {}
        self._replay_slider = None
        self._replay_timeline = None
        self._operator_closing = True

        if self._replay_update_job:
            try:
                self.root.after_cancel(self._replay_update_job)
            except Exception:
                pass
            self._replay_update_job = None
        self._replay_playing = False

        try:
            if win is not None and win.winfo_exists():
                try:
                    win.grab_release()
                except Exception:
                    pass
                win.withdraw()
        except Exception:
            pass

        # Stop alert/output audio immediately.
        self._operator_alert_sound_active = False
        try:
            sd.stop()
        except Exception:
            pass

        # Stop target/confirmed recordings without touching Tk widgets from a worker.
        for cleanup in (self._stop_target_recordings, self._stop_confirmed_drone_recording):
            try:
                cleanup()
            except Exception as exc:
                self._operator_error = str(exc)

        # Stop replay directly rather than calling _replay_stop(), which refreshes
        # the Operator UI and can schedule work against a window we just closed.
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
                try:
                    if hasattr(pygame.mixer.music, "unload"):
                        pygame.mixer.music.unload()
                except Exception:
                    pass
                try:
                    pygame.mixer.quit()
                except Exception:
                    pass
        except Exception:
            pass
        if self._replay_audio_temp:
            try:
                Path(self._replay_audio_temp).unlink(missing_ok=True)
            except Exception:
                pass
            self._replay_audio_temp = None
        self._operator_replay = None

        try:
            if win is not None and win.winfo_exists():
                win.destroy()
        except Exception as exc:
            self._operator_error = str(exc)

        self._operator_closing = False
        self._operator_owner_window = None

        # If Operator was opened from the Sessions window, bring that window back
        # to the front so closing Operator is visibly obvious.
        try:
            if owner is not None and owner.winfo_exists():
                owner.deiconify()
                owner.lift()
                owner.focus_force()
        except Exception:
            pass

    def _exit_replay_mode(self):
        self._replay_stop()
        self._operator_replay = None
        self._close_operator_window()
        self.open_operator_view()

    def _refresh_operator_watch_summary(self):
        watched = sorted(self.operator_watch_labels)
        self.operator_watch_summary_var.set(
            "Alerts: " + (", ".join(watched) if watched else "no target classes selected")
        )

    def open_operator_settings(self):
        if self.running and self.collection_mode == "operator":
            messagebox.showinfo(
                "Stop scan first",
                "Stop the Operator Scan before changing scan settings.",
                parent=self.operator_window or self.root
            )
            return

        original = {
            "threshold": float(self.operator_threshold.get()),
            "unknown_threshold": float(self.operator_unknown_threshold.get()),
            "target_timeout": float(self.operator_target_timeout.get()),
            "alert_repeat": float(self.operator_alert_repeat.get()),
            "pulse_interval": float(self.operator_pulse_interval.get()),
            "alert_volume": float(self.operator_alert_volume.get()),
            "alert_enabled": bool(self.operator_alert_enabled.get()),
            "record_session": bool(self.operator_record_session.get()),
            "save_event_clips": bool(self.operator_save_event_clips.get()),
            "unknown_alert": bool(self.operator_unknown_alert.get()),
            "reacquire_window": float(self.operator_reacquire_window.get()),
            "auto_record_drone": bool(self.operator_auto_record_drone.get()),
            "auto_record_drone_threshold": float(self.operator_auto_record_drone_threshold.get()),
            "drone_stop_threshold": float(self.operator_drone_stop_threshold.get()),
            "drone_stop_grace": float(self.operator_drone_stop_grace.get()),
            "watched": set(self.operator_watch_labels),
        }
        double_keys={
            "threshold","unknown_threshold","target_timeout","alert_repeat","pulse_interval",
            "alert_volume","reacquire_window","auto_record_drone_threshold",
            "drone_stop_threshold","drone_stop_grace"
        }
        local={k:tk.DoubleVar(value=v) for k,v in original.items() if k in double_keys}
        for k in ("alert_enabled","record_session","save_event_clips","unknown_alert","auto_record_drone"):
            local[k]=tk.BooleanVar(value=original[k])

        win=tk.Toplevel(self.operator_window or self.root)
        win.title("Operator Settings")
        self._fit_toplevel_to_screen(win,760,900,min_width=540,min_height=480)
        win.minsize(520,420)
        win.transient(self.operator_window or self.root)
        body, _canvas, _vbar, _hbar=self._make_scrollable_body(win,min_width=700)

        ttk.Label(body,text="Operator Settings",font=("Segoe UI",15,"bold")).pack(anchor="w",padx=16,pady=(14,8))
        ttk.Label(body,text="Changes are not applied until Confirm Changes. Close Without Saving discards everything in this window.",wraplength=660).pack(anchor="w",padx=16,pady=(0,12))

        scan=ttk.LabelFrame(body,text="Detection")
        scan.pack(fill="x",padx=16,pady=6)
        self._setting_scale(scan,"Target confidence threshold",local["threshold"],0.10,0.99,"{:.0%}")
        self._setting_scale(scan,"Unknown-event threshold",local["unknown_threshold"],0.10,0.90,"{:.0%}")
        self._setting_scale(scan,"Target disappears after",local["target_timeout"],1.0,30.0,"{:.1f} s")
        self._setting_scale(scan,"Repeat alert every",local["alert_repeat"],1.0,20.0,"{:.1f} s")
        self._setting_scale(scan,"Radar heartbeat pulse",local["pulse_interval"],0.5,10.0,"{:.1f} s")
        self._setting_scale(scan,"Re-acquire same class for",local["reacquire_window"],5.0,300.0,"{:.0f} s")
        ttk.Label(scan,text="Re-acquisition keeps a session target ID for the selected class + sensor. It is continuity memory, not proof that two sounds came from the same physical object.",foreground="#555",wraplength=660).pack(anchor="w",padx=10,pady=(0,8))

        sound=ttk.LabelFrame(body,text="Alert sound")
        sound.pack(fill="x",padx=16,pady=6)
        ttk.Checkbutton(sound,text="Enable alert sound",variable=local["alert_enabled"]).pack(anchor="w",padx=10,pady=(8,4))
        self._setting_scale(sound,"Alert volume",local["alert_volume"],0.0,100.0,"{:.0f}%")
        ttk.Checkbutton(sound,text="Alert for unknown / low-confidence events",variable=local["unknown_alert"]).pack(anchor="w",padx=10,pady=(2,8))

        archive=ttk.LabelFrame(body,text="Session recording")
        archive.pack(fill="x",padx=16,pady=6)
        ttk.Checkbutton(archive,text="Record full analyzed session audio",variable=local["record_session"]).pack(anchor="w",padx=10,pady=(8,4))
        ttk.Checkbutton(archive,text="Save short audio clips for detected targets",variable=local["save_event_clips"]).pack(anchor="w",padx=10,pady=(2,8))

        drone=ttk.LabelFrame(body,text="Drone confirmation / continuous recording")
        drone.pack(fill="x",padx=16,pady=6)
        ttk.Checkbutton(drone,text="Automatically start full drone recording",variable=local["auto_record_drone"]).pack(anchor="w",padx=10,pady=(8,2))
        self._setting_scale(drone,"Automatic start threshold",local["auto_record_drone_threshold"],0.80,0.99,"{:.0%}")
        self._setting_scale(drone,"Stop full recording below",local["drone_stop_threshold"],0.50,0.90,"{:.0%}")
        self._setting_scale(drone,"Below-threshold grace period",local["drone_stop_grace"],0.0,10.0,"{:.1f} s")
        ttk.Label(drone,text="Manual: click CONFIRM DRONE + RECORD. Automatic: when the AI's drone candidate reaches the start threshold, continuous recording begins. Recording stops after the drone confidence stays below the stop threshold for the grace period.",wraplength=660,foreground="#555").pack(anchor="w",padx=10,pady=(2,8))

        targets=ttk.LabelFrame(body,text="Warn-for target classes")
        targets.pack(fill="x",padx=16,pady=6)
        target_list=tk.Listbox(targets,selectmode="multiple",exportselection=False,height=10)
        target_list.pack(fill="both",expand=True,padx=10,pady=8)
        cats=list(self.classifier.categories) or get_categories()
        for i,label in enumerate(cats):
            target_list.insert("end",label)
            if label in original["watched"]:
                target_list.selection_set(i)

        buttons=ttk.Frame(body)
        buttons.pack(fill="x",padx=16,pady=(4,18))
        def confirm():
            self.operator_threshold.set(local["threshold"].get())
            self.operator_unknown_threshold.set(local["unknown_threshold"].get())
            self.operator_target_timeout.set(local["target_timeout"].get())
            self.operator_alert_repeat.set(local["alert_repeat"].get())
            self.operator_pulse_interval.set(local["pulse_interval"].get())
            self.operator_alert_volume.set(local["alert_volume"].get())
            self.operator_alert_enabled.set(local["alert_enabled"].get())
            self.operator_record_session.set(local["record_session"].get())
            self.operator_save_event_clips.set(local["save_event_clips"].get())
            self.operator_unknown_alert.set(local["unknown_alert"].get())
            self.operator_reacquire_window.set(local["reacquire_window"].get())
            self.operator_auto_record_drone.set(local["auto_record_drone"].get())
            self.operator_auto_record_drone_threshold.set(local["auto_record_drone_threshold"].get())
            self.operator_drone_stop_threshold.set(local["drone_stop_threshold"].get())
            self.operator_drone_stop_grace.set(local["drone_stop_grace"].get())
            self.operator_watch_labels={target_list.get(i) for i in target_list.curselection()}
            self._refresh_operator_watch_summary()
            self._capture_operator_settings()
            self._operator_next_pulse=time.time()+self.operator_pulse_interval.get()
            win.destroy()
        ttk.Button(buttons,text="✓ CONFIRM CHANGES",command=confirm).pack(side="right",padx=4)
        ttk.Button(buttons,text="CLOSE WITHOUT SAVING",command=win.destroy).pack(side="right",padx=4)
        win.bind("<Escape>",lambda _e:win.destroy())

    def _setting_scale(self, parent, label, var, start, end, fmt):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=10, pady=5)
        ttk.Label(row, text=label, width=30).pack(side="left")
        ttk.Scale(row, from_=start, to=end, variable=var, orient="horizontal", length=180).pack(side="left", padx=6)
        value = ttk.Label(row, text=fmt.format(float(var.get())), width=8)
        value.pack(side="left")
        var.trace_add("write", lambda *_: value.config(text=fmt.format(float(var.get()))) if value.winfo_exists() else None)

    def start_operator_scan(self):
        if self.running:
            messagebox.showinfo(
                "Already running",
                "Stop the current monitoring session before starting an Operator Scan.",
                parent=self.operator_window or self.root
            )
            return
        if hasattr(self, "_operator_watch_list"):
            self.operator_watch_labels = {
                self._operator_watch_list.get(i)
                for i in self._operator_watch_list.curselection()
            }
        self._refresh_operator_watch_summary()
        self._capture_operator_settings()
        self._start_operator_session()
        self._start_worker("operator", None)
        self.operator_status_var.set("Starting scan...")
        self.operator_session_var.set(f"Session: {self._operator_session_id}")

    def stop_operator_scan(self):
        # Invalidate queued/live alert sounds first. The audio callback can otherwise
        # fire briefly after the scan itself has already been stopped.
        self._operator_alert_sound_active = False
        try:
            sd.stop()
        except Exception:
            pass
        self._stop_target_recordings()
        self._stop_confirmed_drone_recording()
        if self.running and self.collection_mode == "operator":
            self.running = False
            self.collection_mode = None
            self.auto_deadline = None
            self.status.set("Operator scan stopping...")
            self.operator_status_var.set("Stopping — finalizing session archive...")
        elif self._operator_session_dir is not None and not (self.worker and self.worker.is_alive()):
            self._finish_operator_session()

    def _start_operator_session(self):
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        session_dir = self.sessions_dir / stamp
        (session_dir / "events").mkdir(parents=True, exist_ok=True)
        self._operator_session_dir = session_dir
        self._operator_last_session_dir = session_dir
        self._operator_alert_sound_active = True
        self._operator_session_id = stamp
        self._operator_session_start = time.time()
        self._operator_event_count = 0
        self._operator_unknown_count = 0
        self._operator_confidence_sum = 0.0
        self._operator_distinct_targets = 0
        self._operator_error = None
        self._operator_target_counter = 0
        self._stop_confirmed_drone_recording()
        self._operator_drone_armed = False
        self.operator_confirmed_drone.set(False)
        with self._operator_lock:
            self._operator_targets = {}
        self._operator_event_log = session_dir / "events.jsonl"

        model_path = self._operator_model_map.get(self.operator_model_var.get(), MODEL_PATH)
        self._operator_session_model = self._model_info(model_path)
        settings = getattr(self, "_operator_runtime_settings", {})
        metadata = {
            "session_id": stamp,
            "started_at": datetime.fromtimestamp(self._operator_session_start).isoformat(),
            "model": self._operator_session_model,
            "watched_targets": settings.get("watched", sorted(self.operator_watch_labels)),
            "settings": settings,
            "audio_format": "processed microphone audio, PCM_16 WAV",
            "range_and_bearing": "not estimated by current single-node MVP",
        }
        (session_dir / "session_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        try:
            if settings.get("record_session", True):
                self._operator_session_writer_a = sf.SoundFile(
                    str(session_dir / "session_mic_a.wav"), mode="w", samplerate=SAMPLE_RATE, channels=1, subtype="PCM_16"
                )
                if self.mode.get() == "Two microphones":
                    self._operator_session_writer_b = sf.SoundFile(
                        str(session_dir / "session_mic_b.wav"), mode="w", samplerate=SAMPLE_RATE, channels=1, subtype="PCM_16"
                    )
        except Exception as e:
            self._operator_error = f"Session audio recording could not start: {e}"

    def _record_operator_session_audio(self, clips):
        if self._operator_session_writer_a is None:
            return
        try:
            self._operator_session_writer_a.write(np.asarray(clips[0], dtype=np.float32))
            if len(clips) > 1 and self._operator_session_writer_b is not None:
                self._operator_session_writer_b.write(np.asarray(clips[1], dtype=np.float32))
        except Exception as e:
            self._operator_error = f"Session audio write error: {e}"

    def _operator_find_target(self, category, sensor_name, now):
        settings = getattr(self, "_operator_runtime_settings", {})
        timeout = float(settings.get("target_timeout", 4.0))
        reacquire = max(timeout, float(settings.get("reacquire_window", 120.0)))
        key = f"{category.lower()}::{sensor_name}"
        with self._operator_lock:
            target = self._operator_targets.get(key)
            if not isinstance(target, dict):
                target = None
            if target and now - float(target.get("last_seen", 0.0)) <= reacquire:
                return key, target
            self._operator_target_counter += 1
            target_id = f"T-{self._operator_target_counter:03d}"
            target = {
                "id": target_id,
                "label": category,
                "sensor": sensor_name,
                "first_seen": now,
                "last_seen": now,
                "event_count": 0,
                "confidence_sum": 0.0,
                "clips": [],
                "clip_records": [],
                "candidates": [],
                "best_guess": category,
                "last_confidence": 0.0,
                "range": None,
                "bearing": None,
                "motion": "not estimated",
                "signal_db": None,
                "signal_history": [],
            }
            self._operator_targets[key] = target
            self._operator_distinct_targets += 1
            return key, target

    @staticmethod
    def _drone_candidate_confidence(candidates):
        """Return the strongest drone confidence from a candidate list.

        The live loop stores per-sensor predictions as (candidates, metadata)
        pairs, so accept that shape too. Malformed entries are ignored rather
        than allowing one bad prediction to stop Operator View.
        """
        if isinstance(candidates, tuple) and len(candidates) >= 1 and isinstance(candidates[0], list):
            candidates = candidates[0]
        best = 0.0
        for item in candidates or []:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label", "")).strip().lower()
            if label == "drone" or label.startswith("drone/") or label.startswith("drone "):
                try:
                    best = max(best, float(item.get("confidence", 0.0)))
                except (TypeError, ValueError):
                    pass
        return best

    def _start_confirmed_drone_recording(self, audio, sensor_index, now, reason="manual"):
        if self._operator_session_dir is None or self._operator_drone_recording:
            return bool(self._operator_drone_recording)
        sensor_name=f"mic{sensor_index+1}"
        folder=self._operator_session_dir/"confirmed_drone"
        folder.mkdir(parents=True,exist_ok=True)
        stamp=datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path=folder/f"{stamp}_{sensor_name}_confirmed_drone.wav"
        try:
            writer=sf.SoundFile(str(path),mode="w",samplerate=SAMPLE_RATE,channels=1,subtype="PCM_16")
            self._operator_drone_writer=writer
            self._operator_drone_path=path
            self._operator_drone_sensor_index=int(sensor_index)
            self._operator_drone_recording=True
            self._operator_drone_below_since=None
            self._operator_drone_started_reason=str(reason)
            try:
                self.root.after(0, lambda: self.operator_confirmed_drone.set(True))
                self.root.after(0, lambda s=sensor_name: self.operator_status_var.set(
                    f"CONFIRMED DRONE RECORDING — {s}"))
            except Exception:
                pass
            writer.write(np.asarray(audio,dtype=np.float32))
            return True
        except Exception as exc:
            self._operator_error=f"Confirmed drone recording could not start: {exc}"
            return False

    def _stop_confirmed_drone_recording(self):
        writer=self._operator_drone_writer
        path=self._operator_drone_path
        sensor_index=self._operator_drone_sensor_index
        start_reason=self._operator_drone_started_reason
        last_confidence=float(getattr(self,"_operator_drone_last_confidence",0.0))
        last_reason=getattr(self,"_operator_drone_last_reason",None)
        if writer is not None:
            try: writer.flush()
            except Exception: pass
            try: writer.close()
            except Exception: pass
        self._operator_drone_writer=None
        self._operator_drone_recording=False
        self._operator_drone_sensor_index=None
        self._operator_drone_below_since=None
        if path:
            self._operator_drone_last_saved_path=str(path)
        self._operator_drone_path=None
        self._operator_drone_started_reason=None
        try:
            self.root.after(0, lambda: self.operator_confirmed_drone.set(False))
            self.root.after(0, lambda p=str(path) if path else "": self.operator_status_var.set(
                f"Drone recording saved: {Path(p).name}" if p else "Drone recording stopped"))
        except Exception:
            pass

        # Put the completed continuous recording into the target's clip list
        # and the session event log so it is available everywhere we manage WAVs.
        if path and Path(path).exists() and self._operator_session_dir is not None and self._operator_event_log is not None:
            try:
                target_id="CONFIRMED-DRONE"
                candidates=[]
                sensor_name=f"mic{(sensor_index if sensor_index is not None else 0)+1}"
                with self._operator_lock:
                    drone_targets=[dict(v) for v in self._operator_targets.values() if isinstance(v, dict) and str(v.get("label","")).lower()=="drone"]
                    latest=max(drone_targets,key=lambda x:float(x.get("last_seen",0.0))) if drone_targets else None
                    if latest:
                        target_id=str(latest.get("id",target_id))
                        candidates=list(latest.get("candidates") or [])
                        sensor_name=str(latest.get("sensor",sensor_name))
                        for key, live_target in self._operator_targets.items():
                            if live_target.get("id")==target_id:
                                live_target.setdefault("clips",[]).append(str(path))
                                live_target.setdefault("clip_records",[]).append({
                                    "path":str(path),
                                    "time":datetime.now().isoformat(),
                                    "confidence":last_confidence,
                                    "label":"drone",
                                    "candidates":[dict(x) for x in candidates[:5]],
                                    "recording_type":"continuous_confirmed_drone",
                                })
                                break
                event={
                    "time":datetime.now().isoformat(),
                    "target_id":target_id,
                    "label":"drone",
                    "model_confidence":1.0 if start_reason=="manual" else last_confidence,
                    "sensor":sensor_name,
                    "range":None,
                    "bearing":None,
                    "clip":str(path),
                    "candidates":candidates[:5],
                    "recording_type":"continuous_confirmed_drone",
                    "reason":last_reason or start_reason,
                }
                with self._operator_event_log.open("a",encoding="utf-8") as f:
                    f.write(json.dumps(event)+"\n")
            except Exception:
                pass

    def _update_confirmed_drone_recording(self, clips, candidates_by_sensor, best_sensor_index, now):
        if self.collection_mode != "operator" or not self.running:
            return
        settings = getattr(self, "_operator_runtime_settings", {})
        stop_threshold = float(settings.get("drone_stop_threshold", 0.70))
        grace = float(settings.get("drone_stop_grace", 2.0))

        sensor_candidates = []
        for sensor_idx, sensor_result in enumerate(candidates_by_sensor or []):
            try:
                conf = self._drone_candidate_confidence(sensor_result)
            except Exception:
                conf = 0.0
            sensor_candidates.append((float(conf), sensor_idx))

        best_drone_conf, best_drone_sensor = (
            max(sensor_candidates, key=lambda x: x[0])
            if sensor_candidates else (0.0, best_sensor_index)
        )

        just_started = False
        if not self._operator_drone_recording:
            auto_threshold = float(settings.get("auto_record_drone_threshold", 0.95))
            auto = bool(settings.get("auto_record_drone", False)) and best_drone_conf >= auto_threshold
            # Manual confirmation means: start on the next available audio chunk.
            # It does not wait for the model to reach the normal stop threshold.
            manual = bool(self._operator_drone_armed)
            if auto or manual:
                sensor_idx = best_drone_sensor if sensor_candidates else best_sensor_index
                if clips:
                    sensor_idx = max(0, min(int(sensor_idx), len(clips) - 1))
                    start_conf = best_drone_conf if sensor_candidates else 0.0
                    self._operator_drone_armed = False
                    reason = "automatic" if auto else "manual"
                    self._operator_drone_last_confidence = start_conf
                    self._operator_drone_last_reason = reason
                    just_started = self._start_confirmed_drone_recording(
                        clips[sensor_idx], sensor_idx, now, reason=reason
                    )

        if not self._operator_drone_recording:
            return

        sensor = self._operator_drone_sensor_index
        if sensor is None or sensor >= len(clips) or sensor >= len(candidates_by_sensor):
            self._stop_confirmed_drone_recording()
            return

        drone_conf = self._drone_candidate_confidence(candidates_by_sensor[sensor])
        self._operator_drone_last_confidence = drone_conf
        if drone_conf >= stop_threshold:
            self._operator_drone_below_since = None
            try:
                self._operator_drone_writer.write(np.asarray(clips[sensor], dtype=np.float32))
            except Exception as exc:
                self._operator_error = f"Confirmed drone recording write error: {exc}"
                self._stop_confirmed_drone_recording()
        else:
            if self._operator_drone_below_since is None:
                self._operator_drone_below_since = now
            elif now - self._operator_drone_below_since >= grace:
                # Target has disappeared for the configured grace period.
                # Stop the recorder but keep the Operator session itself alive.
                self._stop_confirmed_drone_recording()
                try:
                    self.root.after(0, self._draw_operator_radar)
                except Exception:
                    pass

    def confirm_drone_recording(self):
        if not (self.running and self.collection_mode == "operator"):
            messagebox.showinfo("Operator scan", "Start the Operator Scan first.", parent=self.operator_window or self.root)
            return
        self.operator_confirmed_drone.set(True)
        self._operator_drone_armed = True
        self.operator_status_var.set("DRONE CONFIRMED — continuous recording starts on the next audio chunk")

    def _update_target_motion(self, target, audio, now):
        """Estimate only relative signal trend; this is not an absolute range measurement."""
        try:
            rms = float(np.sqrt(np.mean(np.square(np.asarray(audio, dtype=np.float32)))) + 1e-12)
            db = 20.0 * math.log10(rms)
        except Exception:
            return "not estimated", None
        history = list(target.get("signal_history") or [])
        history.append((float(now), float(db)))
        history = history[-8:]
        target["signal_history"] = history
        target["signal_db"] = float(db)
        if len(history) < 3:
            motion = "insufficient history"
        else:
            t0, d0 = history[0]
            t1, d1 = history[-1]
            dt = max(0.25, t1 - t0)
            slope = (d1 - d0) / dt
            if slope > 0.9:
                motion = "likely closer (signal increasing)"
            elif slope < -0.9:
                motion = "likely farther (signal decreasing)"
            else:
                motion = "likely stationary (signal stable)"
        target["motion"] = motion
        return motion, db

    def _operator_analyze_chunk(self, audio, candidates, category, confidence, sensor_index, now, ai_findings=None):
        if self.collection_mode != "operator" or not self.running:
            return
        if not getattr(self, "_operator_runtime_settings", None):
            return
        settings = self._operator_runtime_settings
        sensor_name = f"mic{sensor_index + 1}"
        target_match = self.classifier.ready and category in settings.get("watched", []) and confidence >= settings.get("threshold", 0.75)
        unknown_match = self.classifier.ready and settings.get("unknown_alert", True) and (
            confidence < settings.get("unknown_threshold", 0.50) or category == "other"
        )

        if not target_match and not unknown_match:
            return

        with self._operator_lock:
            target_key = f"{category.lower()}::{sensor_name}"
            existing = self._operator_targets.get(target_key)
            if existing and now - existing["last_seen"] < settings.get("alert_repeat", 3.0):
                existing["last_seen"] = now
                return

        target_key, target = self._operator_find_target(category if target_match else "unknown", sensor_name, now)
        if target_match:
            target_label = category
            target_dir = self._operator_session_dir / "events" / target["id"]
            target_dir.mkdir(parents=True, exist_ok=True)
            clip_path = None
            if settings.get("save_event_clips", True):
                stamp = datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S_%f")[:-3]
                safe_label = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in category)
                clip_path = target_dir / f"{stamp}_{sensor_name}_{safe_label}_{confidence:.2f}.wav"
                try:
                    sf.write(str(clip_path), np.asarray(audio, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")
                except Exception as e:
                    self._operator_error = f"Event clip save error: {e}"
                    clip_path = None
        else:
            target_label = "unknown"
            self._operator_unknown_count += 1
            clip_path = None
            target_dir = self._operator_session_dir / "events" / target["id"]
            target_dir.mkdir(parents=True, exist_ok=True)
            if settings.get("save_event_clips", True):
                stamp = datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S_%f")[:-3]
                clip_path = target_dir / f"{stamp}_{sensor_name}_unknown_{confidence:.2f}.wav"
                try:
                    sf.write(str(clip_path), np.asarray(audio, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")
                except Exception as e:
                    self._operator_error = f"Unknown clip save error: {e}"
                    clip_path = None

        with self._operator_lock:
            target["label"] = target_label
            target["last_seen"] = now
            target["event_count"] += 1
            target["confidence_sum"] += float(confidence)
            target["last_confidence"] = float(confidence)
            target["candidates"] = [dict(x) for x in (candidates or [])[:5]]
            target["best_guess"] = str((candidates or [{}])[0].get("label", "unknown"))
            target["ai_findings"] = [dict(x) for x in (ai_findings or [])]
            motion, signal_db = self._update_target_motion(target, audio, now)
            if "clip_records" not in target:
                target["clip_records"] = []
            if clip_path:
                target["clips"].append(str(clip_path))
                target["clip_records"].append({
                    "path": str(clip_path),
                    "time": datetime.fromtimestamp(now).isoformat(),
                    "confidence": float(confidence),
                    "label": target_label,
                    "candidates": [dict(x) for x in (candidates or [])[:5]],
                })
            target_id = target["id"]
            range_value = target.get("range")
            bearing_value = target.get("bearing")

        self._operator_event_count += 1
        self._operator_confidence_sum += float(confidence)
        event_record = {
            "time": datetime.fromtimestamp(now).isoformat(),
            "target_id": target_id,
            "label": target_label,
            "model_confidence": float(confidence),
            "sensor": sensor_name,
            "range": range_value,
            "bearing": bearing_value,
            "motion": motion,
            "signal_db": signal_db,
            "range_status": "not available — current node is not calibrated for absolute range",
            "clip": str(clip_path) if clip_path else None,
            "candidates": candidates[:5],
            "ai_findings": ai_findings or [],
        }
        try:
            with self._operator_event_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event_record) + "\n")
        except Exception:
            pass

        self._operator_pulse_at = now
        self._operator_next_pulse = now + settings.get("pulse_interval", 2.0)
        self._last_operator_ai_findings = [dict(x) for x in (ai_findings or [])]
        self.root.after(0, self._operator_detection_ui, target_id, target_label, confidence, sensor_name)

    def _operator_detection_ui(self, target_id, label, confidence, sensor_name):
        if self.collection_mode != "operator" and not self._operator_replay:
            return
        findings_text = self._format_ai_findings(getattr(self, "_last_operator_ai_findings", []))
        self.operator_status_var.set(
            f"EVENT: {target_id} — {label.upper()} — {confidence:.1%} — {sensor_name}"
        )
        self.operator_event_var.set(
            f"Latest event: {label} ({confidence:.1%}) from {sensor_name}\n{findings_text}"
        )
        self.status.set(f"Operator event: {label} ({confidence:.1%})")
        if self.operator_all_detected_button is not None:
            try:
                count = len({t.get("id") for t in self._operator_targets.values() if isinstance(t, dict)})
                self.operator_all_detected_button.config(text=f"ALL DETECTED ({count})")
            except Exception:
                pass
        if self.operator_session_alert_button is not None:
            try:
                self.operator_session_alert_button.config(text=f"SESSION ALERTS ({self._operator_event_count})")
            except Exception:
                pass
        self._operator_alert_sound()
        self._draw_operator_radar()

    def _operator_alert_sound(self):
        if not self._operator_alert_sound_active or self.collection_mode != "operator" or not self.running:
            return
        settings = getattr(self, "_operator_runtime_settings", {})
        if settings and not settings.get("alert_enabled", True):
            return
        volume = settings.get("alert_volume", float(self.operator_alert_volume.get()))
        if volume <= 0:
            return
        try:
            sd.stop()
            fs = 22050
            dur = 0.18
            gap = 0.07
            t = np.arange(int(fs * dur), dtype=np.float32) / fs
            amp = 0.30 * (volume / 100.0)
            tone = amp * np.sin(2 * np.pi * 880.0 * t)
            silence = np.zeros(int(fs * gap), dtype=np.float32)
            signal = np.concatenate([tone, silence, tone]).astype(np.float32)
            sd.play(signal, fs, blocking=False)
        except Exception:
            pass

    def _operator_animate_radar(self):
        if getattr(self, "_operator_closing", False) or self.operator_window is None or self.operator_radar is None:
            return
        try:
            now = time.time()
            if now >= self._operator_next_pulse:
                self._operator_pulse_at = now
                self._operator_next_pulse = now + max(0.5, float(self.operator_pulse_interval.get()))
            self._draw_operator_radar()
            self.operator_radar.after(80, self._operator_animate_radar)
        except Exception as exc:
            try:
                self._operator_error = f"Radar animation error: {type(exc).__name__}: {exc}"
            except Exception:
                pass

    def _draw_operator_radar(self):
        canvas = self.operator_radar
        if canvas is None:
            return
        try:
            canvas.delete("all")
        except Exception:
            return

        w = max(500, canvas.winfo_width())
        h = max(500, canvas.winfo_height())
        cx, cy = w / 2, h / 2
        radius = min(w, h) * 0.36
        replay = self._operator_replay is not None

        # Prominent AI interpretation panel above the radar/bearing area.
        try:
            ai_lines = str(self.operator_top_heard_var.get()).splitlines()
            panel_h = 78 if len(ai_lines) <= 2 else 100
            x0, y0 = 18, 14
            x1 = min(w - 18, 430)
            y1 = y0 + panel_h
            canvas.create_rectangle(x0, y0, x1, y1, fill="#f7fff9", outline="#2ca25f", width=2)
            canvas.create_text(x0 + 10, y0 + 8, text="AI CURRENTLY HEARS", anchor="nw", fill="#0d5d30", font=("Segoe UI", 11, "bold"))
            shown = ai_lines[:3] if ai_lines else ["Waiting for analysis"]
            canvas.create_text(x0 + 10, y0 + 30, text="\n".join(shown), anchor="nw", fill="#173b25", font=("Segoe UI", 10, "bold"))
        except Exception:
            pass

        for frac in (1/3, 2/3, 1.0):
            r = radius * frac
            canvas.create_oval(cx-r, cy-r, cx+r, cy+r, outline="#2ca25f", width=2)
        canvas.create_line(cx-radius, cy, cx+radius, cy, fill="#d3eadb")
        canvas.create_line(cx, cy-radius, cx, cy+radius, fill="#d3eadb")

        canvas.create_text(cx, cy-radius-18, text="N / BEARING UNKNOWN", fill="#1b6e3e", font=("Segoe UI", 9, "bold"))
        canvas.create_text(cx, y0 + (panel_h if 'panel_h' in locals() else 100) + 8,
                           text="RANGE: NOT CALIBRATED • MOTION = RELATIVE SIGNAL TREND",
                           fill="#1b6e3e", font=("Segoe UI", 9, "bold"), anchor="n")
        canvas.create_text(
            cx, cy+radius+22,
            text=("SESSION REPLAY • LOCATION DATA NOT AVAILABLE" if replay else
                  "CURRENT MVP: ACOUSTIC DETECTION • LOCATION NOT ESTIMATED"),
            fill="#4c745b", font=("Segoe UI", 9)
        )

        if replay:
            now = float(self._replay_position)
            pulse_age = now - float(self._operator_replay.get("last_event_time", 0.0))
            snapshot = self._replay_targets_at(now)
            pulse_active = 0 <= pulse_age <= 1.0
            timeout = float(self._operator_replay.get("target_timeout", self.operator_target_timeout.get()))
        else:
            now = time.time()
            pulse_age = now - self._operator_pulse_at
            with self._operator_lock:
                snapshot = [dict(v) for v in self._operator_targets.values()
                            if isinstance(v, dict)]
            pulse_active = 0 <= pulse_age <= 1.0
            timeout = float(getattr(self, "_operator_runtime_settings", {}).get(
                "target_timeout", self.operator_target_timeout.get()
            ))

        if snapshot:
            try:
                latest = max(snapshot, key=lambda t: float(t.get("last_seen", 0.0)))
                motion_text = str(latest.get("motion") or "not estimated")
                canvas.create_text(18, (panel_h if 'panel_h' in locals() else 100) + 38,
                                   text=f"TARGET MOTION: {motion_text}", anchor="nw",
                                   fill="#b30f16" if "closer" in motion_text.lower() else "#1b6e3e",
                                   font=("Segoe UI", 10, "bold"))
            except Exception:
                pass

        if pulse_active:
            pr = radius * min(1.0, max(0.0, pulse_age))
            canvas.create_oval(cx-pr, cy-pr, cx+pr, cy+pr, outline="#39a96b", width=3)

        if not replay and getattr(self, "_operator_drone_recording", False):
            rec_x, rec_y = 28, 28
            canvas.create_oval(rec_x - 9, rec_y - 9, rec_x + 9, rec_y + 9,
                               fill="#d71920", outline="#8f0f15", width=2)
            canvas.create_text(rec_x + 28, rec_y, text="REC", anchor="w",
                               fill="#b30f16", font=("Segoe UI", 12, "bold"))

        self._operator_hitboxes = {}
        visible_index = 0
        for target in snapshot:
            try:
                last_seen = float(target.get("last_seen", now))
                age = max(0.0, now - last_seen)
                if age > timeout * 2.5:
                    continue
                faded = age > timeout
                angle = visible_index * 0.9 - math.pi/2
                rr = radius * (0.22 + 0.10 * (visible_index % 5))
                x = cx + math.cos(angle) * rr
                y = cy + math.sin(angle) * rr
                visible_index += 1
                color = "#9bd7b3" if faded else "#157a3f"
                text_color = "#78a88a" if faded else "#0d5d30"
                size = 21 if faded else 24
                count = max(1, int(target.get("event_count", 0)))
                conf = float(target.get("confidence_sum", 0.0)) / count
                target_id = str(target.get("id", "UNKNOWN"))
                label = str(target.get("label", "unknown"))
                canvas.create_oval(x-size, y-size, x+size, y+size, outline=color, width=3, fill="#f7fff9")
                canvas.create_text(x, y, text="?", fill=color, font=("Segoe UI", 15, "bold"))
                canvas.create_text(
                    x, y+size+14,
                    text=f"{target_id}  {label}  {conf:.0%}",
                    fill=text_color, font=("Segoe UI", 9, "bold")
                )
                self._operator_hitboxes[target_id] = (x, y, size+10)
            except Exception as exc:
                # One malformed target must never terminate radar rendering.
                try:
                    self._operator_error = f"Radar target skipped: {type(exc).__name__}: {exc}"
                except Exception:
                    pass
                continue

    def _replay_targets_at(self, position):
        if not self._operator_replay:
            return []
        state = {}
        for event in self._operator_replay.get("events", []):
            t = float(event.get("_rel", 0.0))
            if t > position:
                break
            tid = str(event.get("target_id", "UNKNOWN"))
            target = state.get(tid)
            if target is None:
                target = {
                    "id": tid,
                    "label": str(event.get("label", "unknown")),
                    "last_seen": t,
                    "event_count": 0,
                    "confidence_sum": 0.0,
                    "sensor": str(event.get("sensor", "")),
                    "clips": [],
                    "clip_records": [],
                    "candidates": list(event.get("candidates") or []),
                    "best_guess": str((event.get("candidates") or [{}])[0].get("label", event.get("label", "unknown"))),
                    "range": event.get("range"),
                    "bearing": event.get("bearing"),
                    "motion": event.get("motion", "not estimated"),
                    "signal_db": event.get("signal_db"),
                    "range_status": event.get("range_status", "not available"),
                }
                state[tid] = target
            target["label"] = str(event.get("label", target["label"]))
            target["last_seen"] = t
            target["event_count"] += 1
            target["confidence_sum"] += float(event.get("model_confidence", 0.0))
            target["motion"] = event.get("motion", target.get("motion", "not estimated"))
            target["signal_db"] = event.get("signal_db", target.get("signal_db"))
            if event.get("clip"):
                clip = str(event["clip"])
                target["clips"].append(clip)
                target.setdefault("clip_records", []).append({
                    "path": clip,
                    "time": event.get("time"),
                    "confidence": float(event.get("model_confidence", 0.0)),
                    "label": event.get("label", "unknown"),
                    "candidates": list(event.get("candidates") or []),
                })
        return list(state.values())


    def _operator_radar_click(self, event):
        for target_id, (x, y, rr) in list(self._operator_hitboxes.items()):
            if (event.x - x) ** 2 + (event.y - y) ** 2 <= rr ** 2:
                self._open_target_recordings(target_id)
                return

    def _load_operator_session_events(self, session_dir):
        """Read the session event log without requiring summary.json, so this also works live."""
        session_dir = Path(session_dir)
        events_path = session_dir / "events.jsonl"
        if not events_path.exists():
            return [], None
        info_path = session_dir / "session_info.json"
        start_text = None
        if info_path.exists():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                start_text = info.get("started_at")
            except Exception:
                pass
        session_start = None
        if start_text:
            try:
                session_start = datetime.fromisoformat(str(start_text))
            except Exception:
                session_start = None
        events = []
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            try:
                et = datetime.fromisoformat(str(e.get("time")))
            except Exception:
                et = None
            if session_start is not None and et is not None:
                e["_rel"] = max(0.0, (et - session_start).total_seconds())
            else:
                e["_rel"] = float(e.get("_rel", 0.0))
            events.append(e)
        events.sort(key=lambda x: float(x.get("_rel", 0.0)))
        return events, session_start

    def open_operator_alert_manager(self, session_dir=None):
        """Manage every alert in a live/finished/replayed session."""
        if self._operator_replay:
            replay = self._operator_replay
            events = [dict(e) for e in replay.get("events", [])]
            session_dir = Path(replay["dir"])
            session_start = None
            try:
                raw = replay.get("info", {}).get("started_at")
                session_start = datetime.fromisoformat(str(raw)) if raw else None
            except Exception:
                pass
        else:
            session_dir = Path(session_dir or self._operator_session_dir or self._operator_last_session_dir or "")
            events, session_start = self._load_operator_session_events(session_dir) if str(session_dir) else ([], None)
        if not str(session_dir) or not Path(session_dir).exists():
            messagebox.showinfo("Session alerts", "No Operator session is available yet.", parent=self.operator_window or self.root)
            return

        win = tk.Toplevel(self.operator_window or self.root)
        win.title(f"Session Alert Manager — {Path(session_dir).name}")
        self._fit_toplevel_to_screen(win, 1280, 760, min_width=900, min_height=540)
        win.minsize(900, 540)
        win.transient(self.operator_window or self.root)
        self._fit_toplevel_to_screen(win, 1280, 760, min_width=900, min_height=540)
        content, _canvas, _vbar, _hbar = self._make_scrollable_body(win, min_width=980)

        title = ttk.Frame(content)
        title.pack(fill="x", padx=12, pady=(12, 6))
        title_var = tk.StringVar(value="")
        ttk.Label(title, textvariable=title_var, font=("Segoe UI", 15, "bold")).pack(side="left")
        live_var = tk.StringVar(value="LIVE SESSION" if (self.running and self.collection_mode == "operator") else "SESSION ARCHIVE")
        ttk.Label(title, textvariable=live_var, foreground="#555").pack(side="right")

        timeline = tk.Canvas(content, height=44, background="#f7fff9", highlightthickness=1, highlightbackground="#2ca25f")
        timeline.pack(fill="x", padx=12, pady=(0, 6))

        table_body = ttk.Frame(content)
        table_body.pack(fill="both", expand=True, padx=12, pady=4)
        table_body.columnconfigure(0, weight=1)
        table_body.rowconfigure(0, weight=1)
        tree = ttk.Treeview(table_body, columns=("num","session","real","target","guess","conf","sensor","motion","clip"), show="headings", selectmode="extended")
        headings = {
            "num":"#", "session":"Session time", "real":"Real time", "target":"Detected tag",
            "guess":"AI top guesses", "conf":"Confidence", "sensor":"Sensor", "motion":"Motion", "clip":"Clip"
        }
        widths = {"num":50,"session":100,"real":190,"target":150,"guess":310,"conf":90,"sensor":75,"motion":220,"clip":280}
        for c, h in headings.items():
            tree.heading(c, text=h)
            tree.column(c, width=widths[c], anchor="center" if c in {"num","session","conf","sensor"} else "w", stretch=False)
        sy = ttk.Scrollbar(table_body, orient="vertical", command=tree.yview)
        sx = ttk.Scrollbar(table_body, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        tree.grid(row=0,column=0,sticky="nsew")
        sy.grid(row=0,column=1,sticky="ns")
        sx.grid(row=1,column=0,sticky="ew")

        details = ttk.LabelFrame(content, text="Selected alert")
        details.pack(fill="x", padx=12, pady=7)
        detail_var = tk.StringVar(value="Select an alert to see candidates, timing and clip information.")
        ttk.Label(details, textvariable=detail_var, wraplength=1200, justify="left").pack(anchor="w", padx=10, pady=8)

        state = {"events": events, "item_map": {}}

        def duration_guess():
            if state["events"]:
                return max(0.1, float(state["events"][-1].get("_rel", 0.0)) + 1.0)
            if self._operator_replay:
                return max(0.1, float(self._operator_replay.get("duration", 0.1)))
            if self._operator_session_start:
                return max(0.1, time.time() - float(self._operator_session_start))
            return 1.0

        def draw_timeline():
            timeline.delete("all")
            w = max(400, timeline.winfo_width())
            h = max(30, timeline.winfo_height())
            dur = duration_guess()
            timeline.create_rectangle(0, h/2-2, w, h/2+2, fill="#2ca25f", outline="")
            for i, event in enumerate(state["events"]):
                x = w * min(1.0, max(0.0, float(event.get("_rel", 0.0)) / dur))
                timeline.create_line(x, 7, x, h-7, fill="#157a3f", width=2)
            timeline.create_text(8, 8, anchor="nw", text="0:00", fill="#555")
            timeline.create_text(w-8, 8, anchor="ne", text=self._format_time(dur), fill="#555")
        timeline.bind("<Configure>", lambda _e: draw_timeline())

        def render():
            for item in tree.get_children():
                tree.delete(item)
            state["item_map"] = {}
            evs = state["events"]
            for i, event in enumerate(evs, start=1):
                guesses = " • ".join(
                    f"{str(x.get('label','unknown'))} {float(x.get('confidence',0)):.0%}"
                    for x in (event.get("candidates") or [])[:4]
                ) or str(event.get("label", "unknown"))
                clip = str(event.get("clip") or "")
                item = tree.insert("", "end", values=(
                    i,
                    self._format_time(float(event.get("_rel", 0.0))),
                    str(event.get("time", "")),
                    str(event.get("label", "unknown")),
                    guesses,
                    f"{float(event.get('model_confidence',0)):.1%}",
                    str(event.get("sensor", "")),
                    str(event.get("motion", "not estimated")),
                    Path(clip).name if clip else "—",
                ))
                state["item_map"][item] = event
            title_var.set(f"{len(evs):,} alert(s)  •  {Path(session_dir).name}")
            draw_timeline()
            if self.operator_session_alert_button is not None and session_dir == self._operator_last_session_dir:
                try:
                    self.operator_session_alert_button.config(text=f"SESSION ALERTS ({len(evs)})")
                except Exception:
                    pass

        def current_event():
            sel = tree.selection()
            return state["item_map"].get(sel[0]) if sel else None

        def show_details(_event=None):
            event = current_event()
            if not event:
                return
            guesses = "\n".join(
                f"  {i}. {x.get('label','unknown')} — {float(x.get('confidence',0)):.1%}"
                for i, x in enumerate((event.get("candidates") or [])[:8], start=1)
            ) or "  No stored candidate list"
            detail_var.set(
                f"Target: {event.get('target_id','—')}\n"
                f"Session time: {self._format_time(float(event.get('_rel',0.0)))}   •   Real time: {event.get('time','—')}\n"
                f"Detected label: {event.get('label','unknown')}   •   Confidence: {float(event.get('model_confidence',0)):.1%}   •   Sensor: {event.get('sensor','—')}\n"
                f"AI candidate list:\n{guesses}\n"
                f"Clip: {event.get('clip') or 'No clip saved'}"
            )

        def selected_events():
            return [state["item_map"][x] for x in tree.selection() if x in state["item_map"]]

        def selected_clip(event=None):
            e = event or current_event()
            if not e:
                return None
            clip = str(e.get("clip") or "").strip()
            return Path(clip) if clip else None

        def play_selected():
            clip = selected_clip()
            if clip and clip.exists():
                self.play_audio(clip)
            else:
                messagebox.showinfo("Playback", "This alert has no saved clip.", parent=win)

        def edit_selected():
            e = current_event()
            clip = selected_clip(e)
            if not clip or not clip.exists():
                messagebox.showinfo("Edit alert", "This alert has no saved clip.", parent=win)
                return
            self.open_pending_wave_editor(clip, parent=win, on_saved=lambda _p: refresh_events())

        def save_selected_to_data():
            picked = selected_events()
            files = [Path(str(e.get("clip"))) for e in picked if str(e.get("clip") or "").strip() and Path(str(e.get("clip"))).exists()]
            if not files:
                messagebox.showinfo("Save to data", "Select one or more alerts with saved clips.", parent=win)
                return
            dialog = tk.Toplevel(win)
            dialog.title(f"Save {len(files):,} alert clip(s) to Data")
            self._fit_toplevel_to_screen(dialog, 700, 290, min_width=560, min_height=220)
            dialog.minsize(520, 200)
            dialog.transient(win)
            entries = self._tag_ui_entries()
            display_to_path = {d:p for p,d in entries}
            tag_var = tk.StringVar(value=entries[0][1] if entries else "")
            combo = ttk.Combobox(dialog, textvariable=tag_var, values=[d for _,d in entries] + ["Custom path..."], state="readonly", width=72)
            combo.pack(fill="x", padx=16, pady=(18, 6))
            custom_var = tk.StringVar()
            ttk.Entry(dialog, textvariable=custom_var, width=72).pack(fill="x", padx=16, pady=6)
            aff_var = tk.StringVar(value="unspecified")
            ar = ttk.Frame(dialog); ar.pack(fill="x", padx=16, pady=6)
            ttk.Label(ar, text="Affiliation").pack(side="left", padx=(0,8))
            ttk.Combobox(ar, textvariable=aff_var, values=AFFILIATIONS, state="readonly", width=20).pack(side="left")
            ttk.Label(dialog, text=f"Keeping the session clip unchanged. {len(files):,} clip(s) will be copied into the organized Data library.", foreground="#555", wraplength=650).pack(anchor="w", padx=16, pady=5)
            def chosen_tag():
                display = tag_var.get().strip()
                return custom_var.get().strip() if display == "Custom path..." else display_to_path.get(display, "")
            def do_save():
                tag = chosen_tag()
                if not tag:
                    messagebox.showwarning("Tag required", "Choose a tag or enter a custom path.", parent=dialog)
                    return
                try:
                    ensure_tag_path(tag, affiliation=aff_var.get() or "unspecified")
                    from recorder import save_imported_audio_direct
                    batch = f"operator_event_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                    saved, errors = 0, []
                    for e in picked:
                        raw_src = str(e.get("clip") or "").strip()
                        if not raw_src:
                            continue
                        src = Path(raw_src)
                        if not src.exists():
                            errors.append(f"{src.name}: clip no longer exists")
                            continue
                        try:
                            save_imported_audio_direct(src, tag, aff_var.get() or "unspecified", import_batch_id=batch, parsed_tag=tag.split("/")[-1], original_name=src.name, bulk_name=f"Operator session {Path(session_dir).name}")
                            saved += 1
                        except Exception as exc:
                            errors.append(f"{src.name}: {type(exc).__name__}: {exc}")
                    dialog.destroy()
                    msg = f"Saved {saved:,} alert clip(s) to Data under '{tag}'."
                    if errors:
                        msg += f"\n\n{len(errors):,} item(s) failed."
                        self._show_import_errors(errors, parent=win)
                    else:
                        messagebox.showinfo("Saved to Data", msg, parent=win)
                except Exception as exc:
                    self._report_exception("Save alert clips error", type(exc), exc, exc.__traceback__)
            ttk.Button(dialog, text="SAVE SELECTED TO DATA", command=do_save).pack(side="left", padx=16, pady=12)
            ttk.Button(dialog, text="CANCEL", command=dialog.destroy).pack(side="right", padx=16, pady=12)
            combo.bind("<<ComboboxSelected>>", lambda _e: custom_var.set("") if tag_var.get() != "Custom path..." else None)

        def delete_selected_clip():
            picked = selected_events()
            if not picked:
                return
            existing = [Path(str(e.get("clip"))) for e in picked if str(e.get("clip") or "").strip()]
            existing = [x for x in existing if x.exists()]
            if not existing:
                messagebox.showinfo("Delete", "No saved clips are attached to the selected alerts.", parent=win)
                return
            if not messagebox.askyesno("Delete alert clips", f"Delete {len(existing):,} saved event clip(s)? The session audio is not deleted.", parent=win):
                return
            errors=[]
            for path in existing:
                try:
                    self.stop_playback()
                    path.unlink(missing_ok=True)
                except Exception as exc:
                    errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            for event in state["events"]:
                if str(event.get("clip") or "") and not Path(str(event["clip"])).exists():
                    event["clip"] = None
            render()
            detail_var.set(f"Deleted {len(existing)-len(errors):,} alert clip(s). Session continuous audio is unchanged.")
            if errors:
                self._show_import_errors(errors, parent=win)

        def refresh_events():
            if self._operator_replay and Path(session_dir) == Path(self._operator_replay["dir"]):
                state["events"] = [dict(e) for e in self._operator_replay.get("events", [])]
            else:
                fresh, _ = self._load_operator_session_events(session_dir)
                state["events"] = fresh
            render()

        def refresh_live():
            try:
                if not win.winfo_exists():
                    return
                refresh_events()
                if self.running and self.collection_mode == "operator":
                    win.after(1000, refresh_live)
            except tk.TclError:
                return
            except Exception:
                return
        
        toolbar = ttk.Frame(content)
        toolbar.pack(fill="x", padx=12, pady=(0, 10))
        ttk.Button(toolbar, text="▶ PLAY", command=play_selected).pack(side="left", padx=3)
        ttk.Button(toolbar, text="⏸ PAUSE", command=self.pause_playback).pack(side="left", padx=3)
        ttk.Button(toolbar, text="↻ RESUME", command=self.resume_playback).pack(side="left", padx=3)
        ttk.Button(toolbar, text="■ STOP", command=self.stop_playback).pack(side="left", padx=3)
        ttk.Button(toolbar, text="✎ EDIT", command=edit_selected).pack(side="left", padx=8)
        ttk.Button(toolbar, text="SAVE SELECTED TO DATA", command=save_selected_to_data).pack(side="left", padx=3)
        ttk.Button(toolbar, text="DELETE CLIP", command=delete_selected_clip).pack(side="left", padx=3)
        ttk.Button(toolbar, text="REFRESH", command=refresh_events).pack(side="left", padx=8)
        ttk.Button(toolbar, text="CLOSE", command=win.destroy).pack(side="right", padx=3)

        tree.bind("<<TreeviewSelect>>", show_details)
        render()
        if self.running and self.collection_mode == "operator":
            win.after(1000, refresh_live)

    def _operator_show_all_detected(self):
        targets = self._replay_targets_at(self._replay_position) if self._operator_replay else [
            dict(v) for v in self._operator_targets.values()
        ]
        win = tk.Toplevel(self.operator_window or self.root)
        win.title("All detected")
        self._fit_toplevel_to_screen(win, 820, 620, min_width=620, min_height=440)
        body, _canvas, _vbar, _hbar = self._make_scrollable_body(win, min_width=620)
        ttk.Label(
            body,
            text=("All detected at this replay position" if self._operator_replay else "All detected in current scan"),
            font=("Segoe UI", 14, "bold")
        ).pack(anchor="w", padx=12, pady=(12, 6))
        lst = tk.Listbox(body, height=20)
        lst.pack(fill="both", expand=True, padx=12, pady=6)
        mapping = []
        for target in sorted(targets, key=lambda x: x["id"]):
            avg = target["confidence_sum"] / max(1, target["event_count"])
            guesses = " • ".join(f"{str(x.get('label','unknown'))} {float(x.get('confidence',0)):.0%}" for x in (target.get('candidates') or [])[:3])
            if not guesses:
                guesses = str(target.get('best_guess') or target.get('label') or 'unknown')
            lst.insert("end", f"{target['id']}  |  detected: {target['label']}  |  AI: {guesses}  |  {target['event_count']} events  |  avg {avg:.0%}")
            mapping.append(target)
        def open_selected():
            sel = lst.curselection()
            if sel and sel[0] < len(mapping):
                self._open_target_recordings(mapping[sel[0]]["id"])
        row = ttk.Frame(body)
        row.pack(fill="x", padx=12, pady=10)
        ttk.Button(row, text="OPEN RECORDINGS", command=open_selected).pack(side="left", padx=4)
        ttk.Button(row, text="Close", command=win.destroy).pack(side="right", padx=4)
        if not mapping:
            ttk.Label(body, text="No targets detected yet.").pack(pady=6)

    def _open_save_audio_to_data_dialog(self, paths, parent=None, suggested_tag="drone"):
        paths=[Path(p) for p in paths if Path(p).exists()]
        if not paths:
            messagebox.showinfo("Save to Data","No existing WAV files were selected.",parent=parent or self.root); return
        win=tk.Toplevel(parent or self.root)
        win.title(f"Save {len(paths):,} recording(s) to Data")
        self._fit_toplevel_to_screen(win,720,300,min_width=560,min_height=220)
        body, _c, _v, _h=self._make_scrollable_body(win,min_width=650)
        ttk.Label(body,text=f"Save {len(paths):,} recording(s) to Data",font=("Segoe UI",13,"bold")).pack(anchor="w",padx=16,pady=(15,7))
        entries=self._tag_ui_entries(); disp_to_path={d:p for p,d in entries}
        initial=next((d for p,d in entries if p.lower()==str(suggested_tag).lower()), entries[0][1] if entries else "")
        tag_var=tk.StringVar(value=initial)
        combo=ttk.Combobox(body,textvariable=tag_var,values=[d for _,d in entries]+["Custom path..."],state="readonly",width=72)
        combo.pack(fill="x",padx=16,pady=6)
        custom=tk.StringVar(); ttk.Entry(body,textvariable=custom,width=72).pack(fill="x",padx=16,pady=6)
        aff=tk.StringVar(value="unspecified")
        rr=ttk.Frame(body); rr.pack(fill="x",padx=16,pady=6)
        ttk.Label(rr,text="Affiliation").pack(side="left",padx=(0,8))
        ttk.Combobox(rr,textvariable=aff,values=AFFILIATIONS,state="readonly",width=20).pack(side="left")
        ttk.Label(body,text="Original session/event WAV remains untouched.",foreground="#555").pack(anchor="w",padx=16,pady=4)
        def chosen():
            d=tag_var.get().strip(); return custom.get().strip() if d=="Custom path..." else disp_to_path.get(d,"")
        def save():
            tag=chosen()
            if not tag:
                messagebox.showwarning("Tag required","Choose a tag or enter a custom path.",parent=win); return
            try:
                ensure_tag_path(tag,affiliation=aff.get() or "unspecified")
                from recorder import save_imported_audio_direct
                batch=f"operator_audio_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                ok=0; errors=[]
                for src in paths:
                    try:
                        save_imported_audio_direct(src,tag,aff.get() or "unspecified",import_batch_id=batch,parsed_tag=tag.split("/")[-1],original_name=src.name,bulk_name=f"Operator audio {datetime.now().strftime('%Y-%m-%d %H:%M')}")
                        ok+=1
                    except Exception as exc: errors.append(f"{src.name}: {type(exc).__name__}: {exc}")
                win.destroy()
                if errors:
                    self._show_import_errors(errors,parent=parent or self.root)
                else:
                    messagebox.showinfo("Saved to Data",f"Saved {ok:,} recording(s) under '{tag}'.",parent=parent or self.root)
            except Exception as exc:
                self._report_exception("Save audio to Data error",type(exc),exc,exc.__traceback__)
        buttons=ttk.Frame(body); buttons.pack(fill="x",padx=16,pady=12)
        ttk.Button(buttons,text="SAVE TO DATA",command=save).pack(side="left",padx=4)
        ttk.Button(buttons,text="CANCEL",command=win.destroy).pack(side="right",padx=4)
        combo.bind("<<ComboboxSelected>>",lambda _e: custom.set("") if tag_var.get()!="Custom path..." else None)

    def _open_target_recordings(self, target_id):
        if self._operator_replay:
            target=next((x for x in self._replay_targets_at(self._replay_position) if x["id"]==target_id),None)
        else:
            with self._operator_lock:
                target=next((dict(v) for v in self._operator_targets.values() if isinstance(v, dict) and v.get("id")==target_id),None)
        if target is None: return
        win=tk.Toplevel(self.operator_window or self.root)
        win.title(f"{target_id} — recordings")
        self._fit_toplevel_to_screen(win,1000,740,min_width=720,min_height=500)
        body, _c, _v, _h=self._make_scrollable_body(win,min_width=920)
        label=str(target.get("label","unknown")); avg=target["confidence_sum"]/max(1,target["event_count"])
        candidates=target.get("candidates") or []
        guesses=" • ".join(f"{x.get('label','unknown')}: {float(x.get('confidence',0)):.0%}" for x in candidates[:5]) or str(target.get("best_guess") or label)
        ttk.Label(body,text=f"{target_id} • {label}",font=("Segoe UI",14,"bold")).pack(anchor="w",padx=12,pady=(12,4))
        ttk.Label(body,text=f"Sensor: {target.get('sensor','n/a')} • Events: {target['event_count']} • Average confidence: {avg:.1%}",wraplength=880).pack(anchor="w",padx=12)
        ttk.Label(body,text=f"Range: not calibrated • Motion: {target.get('motion','not estimated')}",wraplength=880,foreground="#555").pack(anchor="w",padx=12,pady=(2,2))
        ttk.Label(body,text=f"AI guesses: {guesses}",wraplength=880,foreground="#555").pack(anchor="w",padx=12,pady=(3,8))
        rows=ttk.LabelFrame(body,text="WAV recordings")
        rows.pack(fill="x",padx=12,pady=(4,10))
        def existing_records():
            raw=target.get("clips") or []
            return [Path(p) for p in raw if Path(p).exists()]
        def edit_clip(p):
            self.open_pending_wave_editor(p,parent=win,on_saved=lambda _p: refresh_rows())
        def delete_clip(p):
            if not messagebox.askyesno("Delete WAV",f"Delete {Path(p).name}?",parent=win): return
            self.stop_playback()
            try: Path(p).unlink(missing_ok=True); refresh_rows()
            except Exception as exc: self._report_exception("Delete event WAV error",type(exc),exc,exc.__traceback__)
        def refresh_rows():
            for child in rows.winfo_children(): child.destroy()
            recs=existing_records(); meta_by_path={str(x.get("path")):x for x in (target.get("clip_records") or [])}
            for i,p in enumerate(recs,1):
                rec=meta_by_path.get(str(p),{})
                cand=rec.get("candidates") or target.get("candidates") or []
                guess=" • ".join(f"{x.get('label','unknown')} {float(x.get('confidence',0)):.0%}" for x in cand[:3]) or str(target.get("best_guess") or label)
                row=ttk.Frame(rows); row.pack(fill="x",padx=8,pady=4)
                ttk.Label(row,text=f"{i}. {p.name}",width=48).pack(side="left",anchor="w")
                ttk.Label(row,text=f"AI: {guess}",width=33).pack(side="left",anchor="w",padx=4)
                ttk.Button(row,text="▶",width=3,command=lambda q=p:self.play_audio(q)).pack(side="left",padx=2)
                ttk.Button(row,text="✎",width=3,command=lambda q=p:edit_clip(q)).pack(side="left",padx=2)
                ttk.Button(row,text="💾",width=3,command=lambda q=p:self._open_save_audio_to_data_dialog([q],parent=win,suggested_tag=label)).pack(side="left",padx=2)
                ttk.Button(row,text="×",width=3,command=lambda q=p:delete_clip(q)).pack(side="left",padx=2)
        refresh_rows()
        bar=ttk.Frame(body); bar.pack(fill="x",padx=12,pady=(0,12))
        ttk.Button(bar,text="▶ PLAY ALL",command=lambda:self._play_target_recordings(existing_records())).pack(side="left",padx=3)
        ttk.Button(bar,text="⏸ PAUSE",command=self.pause_playback).pack(side="left",padx=3)
        ttk.Button(bar,text="↻ RESUME",command=self.resume_playback).pack(side="left",padx=3)
        ttk.Button(bar,text="■ STOP",command=self._stop_target_recordings).pack(side="left",padx=3)
        ttk.Button(bar,text="SAVE ALL TO DATA",command=lambda:self._open_save_audio_to_data_dialog(existing_records(),parent=win,suggested_tag=label)).pack(side="left",padx=8)
        ttk.Button(bar,text="ALERT MANAGER",command=self.open_operator_alert_manager).pack(side="left",padx=3)
        ttk.Button(bar,text="CLOSE",command=win.destroy).pack(side="right",padx=3)

    def _play_target_recordings(self, clips):
        clips = [Path(p) for p in clips if Path(p).exists()]
        if not clips:
            return
        self._stop_target_recordings()
        self.stop_playback()
        self._target_play_stop.clear()
        def worker():
            try:
                import pygame
                pygame.mixer.init()
                for path in clips:
                    if self._target_play_stop.is_set():
                        break
                    tmp = self._make_amplified_copy(path)
                    self._playback_temp = tmp
                    try:
                        pygame.mixer.music.load(str(tmp))
                        pygame.mixer.music.set_volume(1.0)
                        pygame.mixer.music.play()
                        while pygame.mixer.music.get_busy() and not self._target_play_stop.is_set():
                            time.sleep(0.05)
                    finally:
                        try:
                            pygame.mixer.music.stop()
                            if hasattr(pygame.mixer.music, "unload"):
                                pygame.mixer.music.unload()
                        except Exception:
                            pass
                        try:
                            Path(tmp).unlink(missing_ok=True)
                        except Exception:
                            pass
                        if self._playback_temp == tmp:
                            self._playback_temp = None
                try:
                    pygame.mixer.quit()
                except Exception:
                    pass
            except Exception as e:
                try:
                    self.root.after(0, lambda err=str(e): messagebox.showerror("Playback error", err))
                except Exception:
                    pass
            finally:
                self._target_play_thread = None
        self._target_play_thread = threading.Thread(target=worker, daemon=True)
        self._target_play_thread.start()

    def _stop_target_recordings(self):
        self._target_play_stop.set()
        self._operator_alert_sound_active = False if self.collection_mode != "operator" else self._operator_alert_sound_active
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
                if hasattr(pygame.mixer.music, "unload"):
                    pygame.mixer.music.unload()
                pygame.mixer.quit()
        except Exception:
            pass


    def _finish_operator_session(self):
        if self._operator_session_dir is None:
            return
        self._stop_confirmed_drone_recording()
        try:
            for attr in ("_operator_session_writer_a", "_operator_session_writer_b"):
                writer = getattr(self, attr, None)
                if writer is not None:
                    try:
                        writer.flush()
                    except Exception:
                        pass
                    try:
                        writer.close()
                    except Exception:
                        pass
                    setattr(self, attr, None)

            ended = time.time()
            duration = max(0.0, ended - (self._operator_session_start or ended))
            avg_conf = self._operator_confidence_sum / max(1, self._operator_event_count)
            summary = {
                "session_id": self._operator_session_id,
                "started_at": datetime.fromtimestamp(self._operator_session_start or ended).isoformat(),
                "ended_at": datetime.fromtimestamp(ended).isoformat(),
                "duration_seconds": round(duration, 2),
                "duration_human": f"{duration/60:.1f} minutes",
                "distinct_targets": int(self._operator_distinct_targets),
                "detected_events": int(self._operator_event_count),
                "unknown_events": int(self._operator_unknown_count),
                "average_confidence": round(float(avg_conf), 4),
                "model": getattr(self, "_operator_session_model", self.operator_model_info_var.get()),
                "error": self._operator_error,
            }
            (self._operator_session_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            session_name = self._operator_session_id
            self._operator_session_dir = None
            self._operator_session_id = None
            self._operator_session_start = None
            self.root.after(0, lambda: self._operator_session_finished_ui(session_name, summary))
        except Exception as e:
            self._operator_error = str(e)

    def _operator_session_finished_ui(self, session_name, summary):
        self._operator_alert_sound_active = False
        try:
            sd.stop()
        except Exception:
            pass
        try:
            self.operator_status_var.set(
                f"Session finished — {summary['detected_events']} events, {summary['distinct_targets']} targets, {summary['unknown_events']} unknown."
            )
            self.operator_session_var.set(f"Last session: {session_name}  •  {summary['duration_human']}  •  avg {summary['average_confidence']:.1%}")
        except Exception:
            return
        if self.operator_session_alert_button is not None:
            try:
                self.operator_session_alert_button.config(text=f"SESSION ALERTS ({summary.get('detected_events', 0)})")
            except Exception:
                pass
        if self.collection_mode == "operator":
            self.collection_mode = None
            self.running = False

    def _format_time(self, seconds):
        seconds = max(0, int(round(float(seconds))))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _load_replay_data(self, session_dir):
        session_dir = Path(session_dir)
        summary_path = session_dir / "summary.json"
        info_path = session_dir / "session_info.json"
        audio_path = session_dir / "session_mic_a.wav"
        if not summary_path.exists():
            raise RuntimeError("This session has no summary.json.")
        if not audio_path.exists():
            raise RuntimeError("This session has no continuous session_mic_a.wav.")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        session_start_text = info.get("started_at")
        events = []
        events_path = session_dir / "events.jsonl"
        if events_path.exists():
            for line in events_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    if session_start_text:
                        st = datetime.fromisoformat(str(session_start_text))
                        et = datetime.fromisoformat(str(event.get("time")))
                        event["_rel"] = max(0.0, (et - st).total_seconds())
                    else:
                        event["_rel"] = float(event.get("_rel", 0.0))
                    events.append(event)
                except Exception:
                    pass
        events.sort(key=lambda x: float(x.get("_rel", 0.0)))
        try:
            duration = float(sf.info(str(audio_path)).duration)
        except Exception:
            duration = float(summary.get("duration_seconds", 0.1))
        if events:
            duration = max(duration, float(events[-1].get("_rel", 0.0)))
        settings = info.get("settings", {})
        return {
            "dir": session_dir,
            "summary": summary,
            "info": info,
            "events": events,
            "audio_path": audio_path,
            "duration": max(0.1, duration),
            "target_timeout": float(settings.get("target_timeout", self.operator_target_timeout.get())),
            "model": summary.get("model") or info.get("model") or "unknown",
            "last_event_time": float(events[-1].get("_rel", 0.0)) if events else 0.0,
        }

    def _start_session_replay(self, session_dir):
        try:
            self._replay_stop()
            self._operator_replay = self._load_replay_data(session_dir)
        except Exception as e:
            messagebox.showerror("Session replay", str(e), parent=self.operator_window or self.root)
            return
        replay = self._operator_replay
        self._replay_position = 0.0
        self._replay_playing = False
        self._replay_time_var.set(f"00:00 / {self._format_time(replay['duration'])}")
        s = replay["summary"]
        self.operator_status_var.set("Session loaded — press PLAY to replay.")
        self.operator_session_var.set(
            f"Session: {replay['dir'].name}  •  {self._format_time(replay['duration'])}  •  "
            f"{s.get('detected_events', 0)} events  •  avg {float(s.get('average_confidence', 0)):.1%}")
        self.operator_event_var.set(f"Recorded unknown events: {s.get('unknown_events', 0)}")
        self.operator_top_heard_var.set("Recorded AI state — move the slider to inspect the run")
        if self._replay_slider is not None:
            self._replay_slider.configure(to=replay["duration"])
            self._set_replay_slider(0.0)
        self._draw_replay_timeline()
        self._draw_operator_radar()

    def _draw_replay_timeline(self):
        c = self._replay_timeline
        if c is None or not self._operator_replay:
            return
        try:
            c.delete("all")
            w = max(300, c.winfo_width())
            h = max(20, c.winfo_height())
            duration = max(0.1, float(self._operator_replay["duration"]))
            c.create_rectangle(0, h/2-2, w, h/2+2, fill="#2ca25f", outline="")
            for e in self._operator_replay["events"]:
                x = w * min(1.0, max(0.0, float(e.get("_rel",0.0))/duration))
                c.create_line(x, 3, x, h-3, fill="#157a3f", width=2)
            px = w * min(1.0, max(0.0, self._replay_position/duration))
            c.create_oval(px-4, h/2-4, px+4, h/2+4, fill="#0d5d30", outline="")
        except Exception:
            pass

    def _replay_timeline_click(self, event):
        if not self._operator_replay or self._replay_timeline is None:
            return
        w = max(1, self._replay_timeline.winfo_width())
        self._replay_seek((event.x / w) * float(self._operator_replay["duration"]))

    def _replay_slider_changed(self, value):
        # Fired for programmatic .set() as well, so bail out when we caused it.
        if self._replay_slider_updating:
            return
        self._replay_slider_updating = True
        try:
            # Dragging only moves the position/visuals; audio is re-seeked on release.
            self._replay_seek(float(value), restart_audio=False, update_slider=False)
        finally:
            self._replay_slider_updating = False

    def _replay_seek(self, position, restart_audio=True, update_slider=True):
        if not self._operator_replay:
            return
        duration = float(self._operator_replay["duration"])
        self._replay_position = max(0.0, min(duration, float(position)))
        if restart_audio and self._replay_playing:
            self._replay_start_audio(self._replay_position)
            self._replay_started_clock = time.monotonic() - self._replay_position
        self._refresh_replay_view(update_slider=update_slider)

    def _refresh_replay_view(self, update_slider=True):
        if not self._operator_replay:
            return
        duration = float(self._operator_replay["duration"])
        if update_slider:
            self._set_replay_slider(self._replay_position)
        self._replay_time_var.set(f"{self._format_time(self._replay_position)} / {self._format_time(duration)}")
        nearest = None
        for e in self._operator_replay["events"]:
            if float(e.get("_rel", 0.0)) <= self._replay_position:
                nearest = e
            else:
                break
        if nearest:
            self.operator_event_var.set(
                f"At {self._format_time(self._replay_position)}: {nearest.get('target_id', '')} — "
                f"{nearest.get('label', '')} — {float(nearest.get('model_confidence', 0)):.1%}")
            try:
                tops = [f"{x.get('label', 'unknown')}: {float(x.get('confidence', 0)):.0%}"
                        for x in (nearest.get("candidates") or [])[:3]]
                self.operator_top_heard_var.set(
                    "Recorded AI state: " + ("   •   ".join(tops) if tops
                                             else str(nearest.get("label", "unknown"))))
            except Exception:
                pass
        else:
            self.operator_event_var.set("No event has occurred yet at this position.")
        self._draw_replay_timeline()
        self._draw_operator_radar()
        if self.operator_all_detected_button is not None:
            try:
                count = len(self._replay_targets_at(self._replay_position))
                self.operator_all_detected_button.config(text=f"ALL DETECTED ({count})")
            except Exception:
                pass

    def _replay_target_order(self):
        if not self._operator_replay:
            return []
        first_seen = {}
        for event in self._operator_replay.get("events", []):
            tid = str(event.get("target_id", "UNKNOWN"))
            if tid not in first_seen:
                first_seen[tid] = float(event.get("_rel", 0.0))
        return [tid for tid, _ in sorted(first_seen.items(), key=lambda x: x[1])]

    def _replay_jump_target(self, direction):
        if not self._operator_replay:
            return
        order = self._replay_target_order()
        if not order:
            return
        current_id = None
        nearest_time = None
        for event in self._operator_replay.get("events", []):
            t = float(event.get("_rel", 0.0))
            if t <= self._replay_position:
                current_id = str(event.get("target_id", "UNKNOWN"))
                nearest_time = t
        if current_id in order:
            idx = order.index(current_id)
            target_idx = idx + (1 if direction > 0 else -1)
            if 0 <= target_idx < len(order):
                target_id = order[target_idx]
            else:
                target_id = order[0] if direction > 0 else order[-1]
        else:
            if direction > 0:
                target_id = order[0]
            else:
                target_id = order[-1]
        times = [float(e.get("_rel", 0.0)) for e in self._operator_replay.get("events", [])
                 if str(e.get("target_id", "UNKNOWN")) == target_id]
        if not times:
            return
        if direction > 0:
            candidates = [t for t in times if t > float(self._replay_position) + 0.01]
            jump = min(candidates) if candidates else min(times)
        else:
            candidates = [t for t in times if t < float(self._replay_position) - 0.01]
            jump = max(candidates) if candidates else max(times)
        self._replay_seek(jump, restart_audio=True)

    def _replay_next_target(self):
        self._replay_jump_target(1)

    def _replay_prev_target(self):
        self._replay_jump_target(-1)

    def _replay_play(self):
        if not self._operator_replay:
            return
        duration = float(self._operator_replay["duration"])
        if self._replay_position >= duration - 0.05:
            self._replay_position = 0.0
        self._replay_start_audio(self._replay_position)
        self._replay_playing = True
        self._replay_started_clock = time.monotonic() - self._replay_position
        self._replay_tick()

    def _replay_pause(self):
        if not self._operator_replay:
            return
        if self._replay_playing:
            self._replay_position = min(
                float(self._operator_replay["duration"]),
                max(0.0, time.monotonic() - self._replay_started_clock)
            )
        self._replay_playing = False
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.pause()
        except Exception:
            pass
        self._refresh_replay_view()

    def _replay_stop(self):
        self._replay_playing = False
        self._replay_position = 0.0
        if self._replay_update_job:
            try:
                self.root.after_cancel(self._replay_update_job)
            except Exception:
                pass
            self._replay_update_job = None
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
                if hasattr(pygame.mixer.music, "unload"):
                    pygame.mixer.music.unload()
                pygame.mixer.quit()
        except Exception:
            pass
        if self._replay_audio_temp:
            try:
                Path(self._replay_audio_temp).unlink(missing_ok=True)
            except Exception:
                pass
            self._replay_audio_temp = None
        if self._operator_replay:
            self._refresh_replay_view()

    def _set_replay_slider(self, value):
        if self._replay_slider is None:
            return
        try:
            if not self._replay_slider.winfo_exists():
                return
            self._replay_slider_updating = True
            try:
                self._replay_slider.set(float(value))
            finally:
                self._replay_slider_updating = False
        except tk.TclError:
            self._replay_slider_updating = False
        except Exception:
            self._replay_slider_updating = False

    def _replay_slider_released(self, _event=None):
        if not self._operator_replay:
            return
        if self._replay_playing:
            self._replay_start_audio(self._replay_position)
            self._replay_started_clock = time.monotonic() - self._replay_position

    def _replay_start_audio(self, position):
        if not self._operator_replay:
            return
        path = self._operator_replay["audio_path"]
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
                try:
                    if hasattr(pygame.mixer.music, "unload"):
                        pygame.mixer.music.unload()
                except Exception:
                    pass
            else:
                pygame.mixer.init()
            if self._replay_audio_temp:
                try:
                    Path(self._replay_audio_temp).unlink(missing_ok=True)
                except Exception:
                    pass
            self._replay_audio_temp = self._make_amplified_copy(path)
            pygame.mixer.music.load(str(self._replay_audio_temp))
            pygame.mixer.music.set_volume(1.0)
            pygame.mixer.music.play(start=max(0.0, float(position)))
        except Exception as e:
            self._replay_playing = False
            messagebox.showerror("Replay playback", str(e), parent=self.operator_window or self.root)

    def _replay_tick(self):
        if not self._operator_replay or not self._replay_playing:
            return
        duration = float(self._operator_replay["duration"])
        self._replay_position = min(duration, max(0.0, time.monotonic() - self._replay_started_clock))
        try:
            import pygame
            busy = bool(pygame.mixer.get_init() and pygame.mixer.music.get_busy())
        except Exception:
            busy = False
        if self._replay_position >= duration or not busy:
            self._replay_playing = False
            self._replay_position = duration
            self._refresh_replay_view()
            return
        self._refresh_replay_view()
        self._replay_update_job = self.root.after(100, self._replay_tick)

    def _delete_replay_session(self):
        if not self._operator_replay:
            return
        d = Path(self._operator_replay["dir"])
        if not messagebox.askyesno("Delete session", f"Delete this session archive?\n\n{d.name}", parent=self.operator_window or self.root):
            return
        self._replay_stop()
        try:
            shutil.rmtree(d)
        except Exception as e:
            messagebox.showerror("Delete session", str(e), parent=self.operator_window or self.root)
            return
        self._operator_replay = None
        self._close_operator_window()
        self.open_sessions()

    def _share_replay_session(self):
        if not self._operator_replay:
            return
        d = Path(self._operator_replay["dir"])
        dest_root = filedialog.askdirectory(
            title="Choose destination for session export",
            parent=self.operator_window or self.root
        )
        if not dest_root:
            return
        dest = Path(dest_root) / d.name
        if dest.exists():
            dest = Path(dest_root) / f"{d.name}_copy"
        try:
            shutil.copytree(d, dest)
            messagebox.showinfo("Session exported", f"Copied session to:\n{dest}", parent=self.operator_window or self.root)
        except Exception as e:
            messagebox.showerror("Session export", str(e), parent=self.operator_window or self.root)


    def open_sessions(self):
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        win = tk.Toplevel(self.root)
        win.title("Sessions — recorded Operator runs")
        self._fit_toplevel_to_screen(win, 1450, 900, min_width=1050, min_height=680)
        self._sessions_window = win
        win.minsize(1050, 680)
        try:
            win.resizable(True, True)
        except Exception:
            pass
        self._add_window_controls(win, win, "SESSIONS")
        body, _canvas, _vbar, _hbar = self._make_scrollable_body(win, min_width=1100)

        left = ttk.Frame(body)
        left.pack(side="left", fill="y", padx=10, pady=10)
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)

        ttk.Label(left, text="Recorded sessions", font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 6))
        session_list_frame = ttk.Frame(left)
        session_list_frame.pack(fill="both", expand=True)
        lst = tk.Listbox(session_list_frame, width=46, height=30)
        lst.pack(side="left", fill="both", expand=True)
        session_vbar = ttk.Scrollbar(session_list_frame, orient="vertical", command=lst.yview)
        session_vbar.pack(side="right", fill="y")
        lst.configure(yscrollcommand=session_vbar.set)

        details = ttk.Label(right, text="Select a session", font=("Segoe UI", 13, "bold"))
        details.pack(anchor="w", pady=(0, 6))
        summary_label = ttk.Label(right, text="", wraplength=700)
        summary_label.pack(anchor="w", pady=(0, 10))

        ttk.Label(right, text="Events in this session", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(right, text="Select an event, then use PLAY / EDIT / SAVE TO DATA / DELETE WAV below.", foreground="#555").pack(anchor="w", pady=(0, 4))
        event_list_frame = ttk.Frame(right)
        event_list_frame.pack(fill="both", expand=True, pady=6)
        event_list = tk.Listbox(event_list_frame, height=18)
        event_list.pack(side="left", fill="both", expand=True)
        event_vbar = ttk.Scrollbar(event_list_frame, orient="vertical", command=event_list.yview)
        event_vbar.pack(side="right", fill="y")
        event_list.configure(yscrollcommand=event_vbar.set)

        selected = {"dir": None, "summary": None, "events": []}

        def load_sessions():
            lst.delete(0, "end")
            mapping = []
            for d in sorted(self.sessions_dir.iterdir(), reverse=True):
                if not d.is_dir():
                    continue
                sfp = d / "summary.json"
                if not sfp.exists():
                    continue
                try:
                    s = json.loads(sfp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                mapping.append((d, s))
                lst.insert(
                    "end",
                    f"{d.name}  |  {s.get('detected_events',0)} events  |  "
                    f"{s.get('unknown_events',0)} unknown  |  {s.get('duration_human','n/a')}"
                )
            win._session_mapping = mapping

        def on_select(_e=None):
            sel = lst.curselection()
            if not sel or sel[0] >= len(win._session_mapping):
                return
            d, s = win._session_mapping[sel[0]]
            selected["dir"] = d
            selected["summary"] = s
            details.config(text=f"Session {d.name}")
            summary_label.config(
                text=(
                    f"Run time: {s.get('duration_human','n/a')}\n"
                    f"Events: {s.get('detected_events',0)}   |   "
                    f"Distinct targets: {s.get('distinct_targets',0)}   |   "
                    f"Unknown: {s.get('unknown_events',0)}\n"
                    f"Average confidence: {float(s.get('average_confidence',0)):.1%}\n"
                    f"Model: {s.get('model','n/a')}"
                )
            )
            event_list.delete(0, "end")
            events = []
            jf = d / "events.jsonl"
            if jf.exists():
                try:
                    for line in jf.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            events.append(json.loads(line))
                except Exception:
                    pass
            selected["events"] = events
            for e in events:
                event_list.insert(
                    "end",
                    f"{e.get('time','')}  {e.get('target_id','')}  "
                    f"{e.get('label','')}  {float(e.get('model_confidence',0)):.0%}"
                )

        lst.bind("<<ListboxSelect>>", on_select)
        load_sessions()

        row = ttk.Frame(right)
        row.pack(fill="x", pady=10)
        ttk.Button(
            row, text="▶ PLAY SESSION",
            command=lambda: self._play_session_audio(selected["dir"], owner_window=win)
        ).pack(side="left", padx=4)
        ttk.Button(
            row, text="▶ PLAY EVENT",
            command=lambda: self._play_selected_session_event(selected["dir"], selected["events"], event_list)
        ).pack(side="left", padx=4)
        ttk.Button(
            row, text="✎ EDIT EVENT WAV",
            command=lambda: self._edit_selected_session_event(selected["dir"], selected["events"], event_list, win)
        ).pack(side="left", padx=4)
        ttk.Button(
            row, text="💾 SAVE EVENT TO DATA",
            command=lambda: self._copy_selected_session_event(selected["dir"], selected["events"], event_list)
        ).pack(side="left", padx=4)
        ttk.Button(
            row, text="🗑 DELETE EVENT WAV",
            command=lambda: self._delete_selected_session_event(selected["dir"], selected["events"], event_list)
        ).pack(side="left", padx=4)
        ttk.Button(
            row, text="📁 OPEN SESSION FOLDER",
            command=lambda: self._open_folder(selected["dir"]) if selected["dir"] else None
        ).pack(side="left", padx=4)
        ttk.Button(row, text="Refresh", command=load_sessions).pack(side="right", padx=4)

    def _selected_session_event(self, events, event_list):
        sel = event_list.curselection()
        if not sel:
            messagebox.showinfo("Event", "Select an event first.")
            return None, None
        idx = sel[0]
        if idx >= len(events):
            return None, None
        return idx, events[idx]

    def _edit_selected_session_event(self, session_dir, events, event_list, parent):
        idx, event = self._selected_session_event(events, event_list)
        if event is None:
            return
        clip = event.get("clip")
        if not clip or not Path(clip).exists():
            messagebox.showinfo("Event editor", "This event does not have a saved WAV clip.", parent=parent)
            return
        self.open_pending_wave_editor(Path(clip), parent=parent)

    def _delete_selected_session_event(self, session_dir, events, event_list):
        idx, event = self._selected_session_event(events, event_list)
        if event is None:
            return
        clip = event.get("clip")
        if not clip:
            return
        path = Path(clip)
        if not path.exists():
            event["clip"] = None
            return
        if not messagebox.askyesno("Delete event WAV", f"Delete the saved WAV for event {event.get('target_id','')}?\n\nThe session timeline/event record will remain.", parent=self.root):
            return
        try:
            self.stop_playback()
            path.unlink(missing_ok=True)
            event["clip"] = None
            events_path = Path(session_dir) / "events.jsonl"
            with events_path.open("w", encoding="utf-8") as f:
                for item in events:
                    f.write(json.dumps(item) + "\n")
            event_list.delete(idx)
            event_list.insert(idx, f"{event.get('time','')}  {event.get('target_id','')}  {event.get('label','')}  {float(event.get('model_confidence',0)):.0%}  [WAV deleted]")
            event_list.selection_set(idx)
        except Exception as exc:
            self._report_exception("Delete session event WAV", type(exc), exc, exc.__traceback__)

    def _play_session_audio(self, session_dir, owner_window=None):
        if not session_dir:
            return
        self._operator_owner_window = owner_window
        self.open_operator_view(replay_session_dir=Path(session_dir))

    def _play_selected_session_event(self, session_dir, events, event_list):
        sel = event_list.curselection()
        if not sel:
            messagebox.showinfo("Event", "Select an event first.")
            return
        idx = sel[0]
        if idx >= len(events):
            return
        clip = events[idx].get("clip")
        if clip and Path(clip).exists():
            self.play_audio(clip)
        else:
            messagebox.showinfo("Event", "This event did not have a saved short clip.")

    def _copy_selected_session_event(self, session_dir, events, event_list):
        sel = event_list.curselection()
        if not sel:
            messagebox.showinfo("Dataset", "Select an event first.")
            return
        idx = sel[0]
        if idx >= len(events):
            return
        event = events[idx]
        clip = event.get("clip")
        if not clip or not Path(clip).exists():
            messagebox.showinfo("Dataset", "This event has no saved clip to copy.")
            return
        label = simpledialog.askstring(
            "Save to dataset",
            "Dataset label for this event:",
            initialvalue=str(event.get("label", "other")),
            parent=self.root,
        )
        if not label:
            return
        destination_dir = RAW / label.strip()
        destination_dir.mkdir(parents=True, exist_ok=True)
        src = Path(clip)
        dest = destination_dir / src.name
        if dest.exists():
            dest = destination_dir / f"{src.stem}_copy{src.suffix}"
        shutil.copy2(src, dest)
        messagebox.showinfo(
            "Dataset copy",
            f"Copied a copy to:\n{dest}\n\nThe original session recording was left untouched.",
            parent=self.root,
        )

    def _open_play_all_controls(self):
        """Open a popup showing the current recording and playback controls."""
        if self.play_all_window is not None:
            try:
                if self.play_all_window.winfo_exists():
                    self.play_all_window.lift()
                    return
            except Exception:
                pass

        win = tk.Toplevel(self.root)
        self.play_all_window = win
        win.title("Play All - Playback Control")
        self._fit_toplevel_to_screen(win, 520, 190, min_width=420, min_height=170)
        win.minsize(400, 150)
        win.resizable(False, False)

        ttk.Label(win, text="Playing pending recordings", font=("Segoe UI", 11, "bold")).pack(pady=(12, 5))
        self.play_all_status = ttk.Label(win, text="Starting...", width=62)
        self.play_all_status.pack(pady=5)
        button_row = ttk.Frame(win)
        button_row.pack(pady=10)
        self.play_all_toggle_button = ttk.Button(button_row, text="⏸ PAUSE", width=18, command=self._toggle_play_all_pause)
        self.play_all_toggle_button.pack(side="left", padx=6)
        ttk.Button(button_row, text="■ STOP", width=18, command=self._stop_play_all).pack(side="left", padx=6)
        win.protocol("WM_DELETE_WINDOW", self._stop_play_all)

    def _update_play_all_ui(self, button_text=None, status=None):
        def update():
            try:
                if button_text is not None:
                    if getattr(self, "review_play_all_button", None):
                        self.review_play_all_button.config(text=button_text)
                    if getattr(self, "play_all_toggle_button", None):
                        self.play_all_toggle_button.config(text=button_text)
                if status is not None:
                    if getattr(self, "review_play_all_status", None):
                        self.review_play_all_status.config(text=status)
                    if getattr(self, "play_all_status", None):
                        self.play_all_status.config(text=status)
            except Exception:
                pass
        try:
            self.root.after(0, update)
        except Exception:
            pass

    def _toggle_play_all_pause(self):
        """Pause/resume the CURRENT recording without advancing the queue."""
        thread = self._play_all_thread
        if not (thread and thread.is_alive()) or self._play_all_stop.is_set():
            return
        try:
            import pygame
            if self._play_all_paused.is_set():
                self._play_all_paused.clear()
                if pygame.mixer.get_init():
                    pygame.mixer.music.unpause()
                self._update_play_all_ui("⏸ PAUSE", "Resuming current recording...")
            else:
                self._play_all_paused.set()
                if pygame.mixer.get_init():
                    pygame.mixer.music.pause()
                self._update_play_all_ui("▶ RESUME", "Paused current recording")
        except Exception as e:
            try:
                self.root.after(0, lambda err=str(e): messagebox.showerror("Playback error", err))
            except Exception:
                pass

    def _stop_play_all(self):
        """Stop the Play All queue without starting or skipping another track."""
        self._play_all_stop.set()
        self._play_all_paused.clear()
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
        except Exception:
            pass
        self._update_play_all_ui("▶ PLAY ALL", "Stopping...")

    def _play_all_pending(self):
        """Play pending recordings sequentially without opening another window."""
        files = list_pending_clips()
        if not files:
            messagebox.showinfo("Play all", "There are no recordings waiting for human confirmation.")
            return

        if self._play_all_thread and self._play_all_thread.is_alive():
            with self._playback_lock:
                paused = self._playback_paused
            if paused:
                self.resume_playback()
            else:
                self.pause_playback()
            return

        self.stop_playback()
        self._play_all_stop.clear()
        gain_percent = float(self.playback_volume.get())

        def worker():
            try:
                import pygame
                total = len(files)
                with self._playback_lock:
                    self._playback_mode = "all"

                for index, path in enumerate(files, start=1):
                    if self._play_all_stop.is_set() or not Path(path).exists():
                        break

                    tmp = self._make_amplified_copy(path, gain_percent)
                    self._playback_temp = tmp
                    with self._playback_lock:
                        self._playback_current_path = Path(path)
                        self._playback_paused = False

                    self._update_playback_status(f"Playing {index}/{total}: {Path(path).name}")
                    pygame.mixer.init()
                    pygame.mixer.music.load(tmp)
                    pygame.mixer.music.set_volume(1.0)
                    pygame.mixer.music.play()

                    while not self._play_all_stop.is_set():
                        with self._playback_lock:
                            paused = self._playback_paused
                            current = self._playback_current_path
                        if paused:
                            self._update_playback_status(f"Paused {index}/{total}: {Path(current).name}")
                        elif not pygame.mixer.music.get_busy():
                            break
                        else:
                            self._update_playback_status(f"Playing {index}/{total}: {Path(current).name}")
                        time.sleep(0.08)

                    if self._play_all_stop.is_set():
                        break

                    self._pygame_stop()
                    try:
                        Path(tmp).unlink(missing_ok=True)
                    except Exception:
                        pass
                    self._playback_temp = None

                self._pygame_stop()
                if not self._play_all_stop.is_set():
                    self._update_playback_status("Finished playing all pending recordings")
            except Exception as e:
                try:
                    self.root.after(0, lambda err=str(e): messagebox.showerror("Play all error", err))
                except Exception:
                    pass
            finally:
                with self._playback_lock:
                    self._playback_mode = None
                    self._playback_paused = False
                    self._playback_current_path = None
                if self._playback_temp:
                    try:
                        Path(self._playback_temp).unlink(missing_ok=True)
                    except Exception:
                        pass
                    self._playback_temp = None
                self._play_all_thread = None

        self._play_all_thread = threading.Thread(target=worker, daemon=True)
        self._play_all_thread.start()


    def _close_play_all_popup(self):
        if self.play_all_window is not None:
            try:
                if self.play_all_window.winfo_exists():
                    self.play_all_window.destroy()
            except Exception:
                pass
        self.play_all_window = None
        self.play_all_toggle_button = None
        self.play_all_status = None

    def _save_all_with_label(self, win, refresh=None):
        files = list_pending_clips()
        if not files:
            messagebox.showinfo("Save all", "There are no recordings waiting for human confirmation.", parent=win)
            return

        dialog = tk.Toplevel(win)
        dialog.title("Save all recordings with one label")
        self._fit_toplevel_to_screen(dialog, 430, 160, min_width=380, min_height=140)
        dialog.minsize(360, 130)
        dialog.transient(win)
        ttk.Label(dialog, text=f"Save all {len(files)} pending recordings as:").pack(pady=(18, 6))
        label_var = tk.StringVar()
        entry = ttk.Entry(dialog, textvariable=label_var, width=38)
        entry.pack()
        entry.focus_set()

        def do_save():
            label = label_var.get().strip()
            if not label:
                messagebox.showwarning("Label required", "Enter the label to use for all recordings.", parent=dialog)
                return
            self._stop_play_all()
            self.stop_playback()
            time.sleep(0.05)
            saved, errors = 0, []
            for path in files:
                try:
                    meta = read_pending_metadata(path)
                    destination, saved_label = finalize_pending_clip(path, [label])
                    preds = meta.get("predictions", [])
                    predicted = ", ".join(str(x.get("label", "")) for x in preds)
                    confidence = float(preds[0].get("confidence", 0)) if preds else 0.0
                    save_feedback(destination, predicted, confidence, saved_label,
                                  notes="bulk-human-confirmed")
                    saved += 1
                except Exception as e:
                    errors.append(f"{Path(path).name}: {e}")
            dialog.destroy()
            self.refresh_pending_count()
            if refresh is not None:
                refresh()
            msg = f"Saved {saved} recording(s) as '{label}'."
            if errors:
                msg += f"\n\n{len(errors)} could not be saved."
            messagebox.showinfo("Bulk save complete", msg, parent=self.root)

        ttk.Button(dialog, text="SAVE ALL", command=do_save).pack(pady=12)
        dialog.bind("<Return>", lambda _e: do_save())

    def _delete_reviewed_clip(self, path, load_clip, win):
        if not messagebox.askyesno(
            "Delete recording",
            "Delete this pending recording permanently?",
            parent=win,
        ):
            return
        self.stop_playback()
        time.sleep(0.05)
        delete_pending_clip(path)
        remaining = list_pending_clips()
        self.refresh_pending_count()
        if remaining:
            load_clip(remaining[0])
        else:
            self._close_review_window()
            if self.resume_after_review:
                self.resume_after_review = False
                self.awaiting_review = False
                self.start()

    def _close_review_window(self):
        self._stop_play_all()
        self.stop_playback()
        if self.review_window is not None:
            try:
                self.review_window.destroy()
            except Exception:
                pass
        self.review_window = None
        self.review_play_all_button = None
        self.review_play_all_status = None
        self._playback_temp = None
        if self.awaiting_review:
            self.status.set("Listening paused — resolve the pending alert in REVIEW PENDING.")

    def _refresh_model_ui_after_training(self):
        try:
            self.model_label.config(
                text="Training model: " + ("LOADED" if self.classifier.ready else "NOT LOADED")
            )
        except Exception:
            pass
        try:
            options = self._operator_model_options()
            current = next(
                (d for d, p in self._operator_model_map.items() if Path(p) == Path(MODEL_PATH)),
                options[0] if options else "No .pt model files found"
            )
            self.main_model_var.set(current)
        except Exception:
            pass

    def _training_log_window(self, title):
        win = tk.Toplevel(self.root)
        win.title(title)
        self._fit_toplevel_to_screen(win, 780, 520, min_width=620, min_height=420)
        win.minsize(620, 420)
        text = tk.Text(win, wrap="word", height=25)
        text.pack(fill="both", expand=True, padx=10, pady=10)
        text.insert("end", title + "\n\n")
        text.configure(state="disabled")
        return win, text

    def _log_training(self, widget, message):
        def write():
            widget.configure(state="normal")
            widget.insert("end", str(message) + "\n")
            widget.see("end")
            widget.configure(state="disabled")
        self.root.after(0, write)

    def build_dataset(self):
        if self.running or self.recording:
            messagebox.showinfo("Stop first", "Stop monitoring/recording before rebuilding the dataset index.")
            return
        win, log = self._training_log_window("Build Dataset")
        self.status.set("Building dataset index...")
        threading.Thread(target=self._run_script, args=("build_dataset.py", log, win, "Dataset index built."), daemon=True).start()

    def train_model(self):
        if self.running or self.recording:
            messagebox.showinfo("Stop first", "Stop monitoring/recording before training the model.")
            return
        win, log = self._training_log_window("Train Model")
        self.status.set("Training model... this may take a while.")
        threading.Thread(target=self._run_script, args=("train_model.py", log, win, "Model training finished."), daemon=True).start()

    def build_and_train(self):
        if self.running or self.recording:
            messagebox.showinfo("Stop first", "Stop monitoring/recording before building/training.")
            return
        win, log = self._training_log_window("Build Dataset + Train Model")
        self.status.set("Building dataset and training model...")
        threading.Thread(target=self._run_build_train, args=(log, win), daemon=True).start()

    def _run_script(self, script_name, log, win, success_message):
        script = Path(__file__).resolve().parent / "scripts" / script_name
        try:
            proc = subprocess.Popen(
                [sys.executable, str(script)],
                cwd=str(Path(__file__).resolve().parent),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            for line in proc.stdout:
                self._log_training(log, line.rstrip())
            code = proc.wait()
            if code == 0:
                self.classifier = Classifier()
                self.root.after(0, self._refresh_model_ui_after_training)
                self.root.after(0, lambda: self.status.set(success_message))
                self._log_training(log, "\n✓ " + success_message)
            else:
                self.root.after(0, lambda: self.status.set("Training/build failed — see the log window."))
                self._log_training(log, f"\n✗ Process exited with code {code}")
        except Exception as e:
            self._log_training(log, f"\n✗ Error: {e}")
            self.root.after(0, lambda: self.status.set("Training/build failed — see the log window."))

    def _run_build_train(self, log, win):
        base = Path(__file__).resolve().parent
        try:
            for script_name in ("build_dataset.py", "train_model.py"):
                script = base / "scripts" / script_name
                self._log_training(log, f"\n>>> Running {script_name}")
                proc = subprocess.Popen(
                    [sys.executable, str(script)], cwd=str(base),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1,
                )
                for line in proc.stdout:
                    self._log_training(log, line.rstrip())
                code = proc.wait()
                if code != 0:
                    self._log_training(log, f"\n✗ {script_name} failed with exit code {code}")
                    self.root.after(0, lambda: self.status.set("Build/train failed — see the log window."))
                    return
            self.classifier = Classifier()
            self.root.after(0, self._refresh_model_ui_after_training)
            self.root.after(0, lambda: self.status.set("Dataset built and model trained successfully."))
            self._log_training(log, "\n✓ Dataset built and model trained successfully.")
        except Exception as e:
            self._log_training(log, f"\n✗ Error: {e}")
            self.root.after(0, lambda: self.status.set("Build/train failed — see the log window."))

    def open_pending_folder(self):
        PENDING.mkdir(parents=True, exist_ok=True)
        self._open_folder(PENDING)

    def open_sessions_folder(self):
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._open_folder(self.sessions_dir)

    def open_data_folder(self):
        RAW.mkdir(parents=True, exist_ok=True)
        self._open_folder(RAW)

    def _open_folder(self, path):
        path = Path(path)
        try:
            if os.name == "nt":
                os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.run(["open", str(path)], check=False)
            else:
                subprocess.run(["xdg-open", str(path)], check=False)
        except Exception as e:
            messagebox.showerror("Open folder error", str(e))

    def feedback(self, label):
        # Kept for compatibility with older integrations.
        if not self.last_clip:
            messagebox.showinfo("No alert", "There is no alert clip to label.")
            return
        save_feedback(
            self.last_clip,
            self.last_prediction,
            self.last_confidence,
            label,
        )
        messagebox.showinfo("Saved", f"Feedback saved as: {label}")

    def on_close(self):
        self.running = False
        self.recording = False
        self.collection_mode = None
        self._target_play_stop.set()
        self._replay_stop()
        self.stop_playback()
        # The operator worker owns finalizing an active session, so it can close
        # the session WAV cleanly in its own finally block.
        self.root.destroy()


if __name__ == "__main__":
    import sys
    root = tk.Tk()
    App(root)
    root.mainloop()
