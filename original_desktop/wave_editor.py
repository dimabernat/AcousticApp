from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import soundfile as sf


class WaveEditor:
    """Small VLC/CapCut-style waveform editor for one finalized recording."""

    def __init__(self, parent, app, path, on_saved=None):
        self.parent = parent
        self.app = app
        self.path = Path(path)
        self.on_saved = on_saved
        self.win = tk.Toplevel(parent)
        self.win.title(f"Wave Editor — {self.path.name}")
        self.win.geometry("1100x680")
        self.win.minsize(900, 560)
        self.win.transient(parent)
        self.win.protocol("WM_DELETE_WINDOW", self.close)

        self.audio, self.rate = sf.read(str(self.path), dtype="float32", always_2d=False)
        self.audio = np.asarray(self.audio, dtype=np.float32)
        if self.audio.ndim > 1:
            self.audio = np.mean(self.audio, axis=1).astype(np.float32)
        if not len(self.audio):
            raise ValueError("The WAV file contains no audio samples.")
        self.rate = int(self.rate)
        self.original_audio = self.audio.copy()
        self.undo_stack: list[np.ndarray] = []
        self.redo_stack: list[np.ndarray] = []
        self.play_thread = None
        self.play_stop = threading.Event()
        self.play_generation = 0
        self.play_temp = None
        self.playing = False
        self.paused = False
        self.play_position = 0.0
        self.ui_job = None
        self.dragging = False

        self.duration = len(self.audio) / self.rate
        self.start_var = tk.DoubleVar(value=0.0)
        self.end_var = tk.DoubleVar(value=self.duration)
        self.position_var = tk.DoubleVar(value=0.0)
        self.time_var = tk.StringVar(value=f"00:00.000 / {self._fmt(self.duration)}")
        self.status_var = tk.StringVar(value="Loaded — click the waveform to seek.")
        self.selection_var = tk.StringVar(value=f"Selection: 00:00.000 → {self._fmt(self.duration)}")

        self._build_ui()
        self._draw_waveform()
        self._update_ui_loop()

    def _fmt(self, seconds: float) -> str:
        seconds = max(0.0, float(seconds))
        mins = int(seconds // 60)
        secs = seconds - mins * 60
        if mins >= 60:
            hrs = mins // 60
            mins %= 60
            return f"{hrs:02d}:{mins:02d}:{secs:06.3f}"
        return f"{mins:02d}:{secs:06.3f}"

    def _push_undo(self):
        self.undo_stack.append(self.audio.copy())
        if len(self.undo_stack) > 20:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _set_audio(self, audio, record_undo=False):
        if record_undo:
            self._push_undo()
        self.audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not len(self.audio):
            raise ValueError("The edit would leave an empty audio file.")
        self.duration = len(self.audio) / self.rate
        self.start_var.set(max(0.0, min(self.start_var.get(), self.duration)))
        self.end_var.set(max(self.start_var.get(), min(self.end_var.get(), self.duration)))
        self.position_var.set(max(0.0, min(self.position_var.get(), self.duration)))
        self._draw_waveform()
        self._update_labels()

    def _build_ui(self):
        info = ttk.Frame(self.win)
        info.pack(fill="x", padx=10, pady=(10, 4))
        ttk.Label(info, text=self.path.name, font=("Segoe UI", 14, "bold")).pack(side="left")
        ttk.Label(info, textvariable=self.time_var).pack(side="right")

        wave_box = ttk.LabelFrame(self.win, text="Waveform / timeline")
        wave_box.pack(fill="both", expand=True, padx=10, pady=6)
        self.canvas = tk.Canvas(wave_box, background="#121212", highlightthickness=0, height=280)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<Configure>", lambda _e: self._draw_waveform())
        self.canvas.bind("<Button-1>", self._seek_click)
        self.canvas.bind("<B1-Motion>", self._seek_drag)
        self.canvas.bind("<ButtonRelease-1>", lambda _e: setattr(self, "dragging", False))

        controls = ttk.Frame(self.win)
        controls.pack(fill="x", padx=10, pady=(0, 5))
        ttk.Button(controls, text="▶ PLAY", command=self.play).pack(side="left", padx=3)
        ttk.Button(controls, text="⏸ PAUSE", command=self.pause).pack(side="left", padx=3)
        ttk.Button(controls, text="↻ RESUME", command=self.resume).pack(side="left", padx=3)
        ttk.Button(controls, text="■ STOP", command=self.stop).pack(side="left", padx=3)
        ttk.Button(controls, text="UNDO", command=self.undo).pack(side="left", padx=(16, 3))
        ttk.Button(controls, text="REDO", command=self.redo).pack(side="left", padx=3)
        ttk.Button(controls, text="SAVE AS COPY", command=self.save_as_copy).pack(side="right", padx=3)
        ttk.Button(controls, text="REPLACE ORIGINAL", command=self.replace_original).pack(side="right", padx=3)

        timeline = ttk.Frame(self.win)
        timeline.pack(fill="x", padx=10, pady=2)
        ttk.Label(timeline, text="Playhead").grid(row=0, column=0, sticky="w")
        self.position_scale = ttk.Scale(timeline, from_=0.0, to=max(0.01, self.duration), variable=self.position_var,
                                        orient="horizontal", command=self._position_changed)
        self.position_scale.grid(row=0, column=1, sticky="ew", padx=8)
        timeline.columnconfigure(1, weight=1)

        sel = ttk.LabelFrame(self.win, text="Cut / selection")
        sel.pack(fill="x", padx=10, pady=6)
        ttk.Label(sel, text="Start").grid(row=0, column=0, padx=8, pady=5, sticky="w")
        self.start_scale = ttk.Scale(sel, from_=0.0, to=max(0.01, self.duration), variable=self.start_var,
                                     orient="horizontal", command=self._selection_changed)
        self.start_scale.grid(row=0, column=1, sticky="ew", padx=8)
        ttk.Label(sel, text="End").grid(row=1, column=0, padx=8, pady=5, sticky="w")
        self.end_scale = ttk.Scale(sel, from_=0.0, to=max(0.01, self.duration), variable=self.end_var,
                                   orient="horizontal", command=self._selection_changed)
        self.end_scale.grid(row=1, column=1, sticky="ew", padx=8)
        sel.columnconfigure(1, weight=1)
        ttk.Label(sel, textvariable=self.selection_var).grid(row=2, column=0, columnspan=2, padx=8, pady=3, sticky="w")

        edit_buttons = ttk.Frame(self.win)
        edit_buttons.pack(fill="x", padx=10, pady=(0, 5))
        ttk.Button(edit_buttons, text="START = PLAYHEAD", command=self.set_start_to_playhead).pack(side="left", padx=3)
        ttk.Button(edit_buttons, text="END = PLAYHEAD", command=self.set_end_to_playhead).pack(side="left", padx=3)
        ttk.Button(edit_buttons, text="TRIM TO SELECTION", command=self.trim_to_selection).pack(side="left", padx=(16, 3))
        ttk.Button(edit_buttons, text="DELETE SELECTION", command=self.delete_selection).pack(side="left", padx=3)
        ttk.Label(edit_buttons, textvariable=self.status_var, foreground="#555").pack(side="right", padx=4)

        bottom = ttk.Frame(self.win)
        bottom.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Label(bottom, text=f"Length: {self._fmt(self.duration)}   •   Sample rate: {self.rate:,} Hz   •   Waveform is the full loaded file; playhead shows playback progress.").pack(side="left")
        ttk.Button(bottom, text="CLOSE", command=self.close).pack(side="right")

    def _envelope(self, width):
        width = max(1, int(width))
        data = np.asarray(self.audio)
        block = max(1, int(np.ceil(len(data) / width)))
        n = int(np.ceil(len(data) / block))
        pad = n * block - len(data)
        if pad:
            data = np.pad(data, (0, pad))
        data = data.reshape(n, block)
        return np.max(data, axis=1), np.min(data, axis=1)

    def _draw_waveform(self):
        if not hasattr(self, "canvas"):
            return
        try:
            self.canvas.delete("all")
            w = max(300, self.canvas.winfo_width())
            h = max(160, self.canvas.winfo_height())
            mid = h / 2
            margin_x = 12
            span_w = max(20, w - 2 * margin_x)
            hi, lo = self._envelope(int(span_w))
            n = max(1, len(hi))

            start = max(0.0, min(self.start_var.get(), self.duration))
            end = max(start, min(self.end_var.get(), self.duration))
            px_per_sec = span_w / max(self.duration, 1e-9)
            sx = margin_x + start * px_per_sec
            ex = margin_x + end * px_per_sec
            self.canvas.create_rectangle(sx, 8, ex, h - 8, fill="#343f4d", outline="")

            step = span_w / max(1, n - 1)
            amp = (h * 0.42)
            for i in range(n):
                x = margin_x + i * step
                y1 = mid - float(hi[i]) * amp
                y2 = mid - float(lo[i]) * amp
                self.canvas.create_line(x, y1, x, y2, fill="#74c0fc")

            for frac in (0.25, 0.5, 0.75):
                x = margin_x + span_w * frac
                self.canvas.create_line(x, 0, x, h, fill="#272727")

            play = max(0.0, min(self.position_var.get(), self.duration))
            px = margin_x + play * px_per_sec
            self.canvas.create_line(px, 0, px, h, fill="#ffcc00", width=2)
            self.canvas.create_text(8, 8, anchor="nw", fill="#e0e0e0", text="0:00")
            self.canvas.create_text(w - 8, 8, anchor="ne", fill="#e0e0e0", text=self._fmt(self.duration))
        except Exception:
            pass

    def _update_labels(self):
        start = self.start_var.get()
        end = max(start, self.end_var.get())
        self.selection_var.set(f"Selection: {self._fmt(start)} → {self._fmt(end)}   ({self._fmt(max(0, end-start))})")
        self.time_var.set(f"{self._fmt(self.position_var.get())} / {self._fmt(self.duration)}")

    def _position_changed(self, _value=None):
        self.position_var.set(max(0.0, min(self.position_var.get(), self.duration)))
        self._update_labels()
        self._draw_waveform()

    def _selection_changed(self, _value=None):
        start = max(0.0, min(self.start_var.get(), self.duration))
        end = max(0.0, min(self.end_var.get(), self.duration))
        if end < start:
            end = start
            self.end_var.set(end)
        self._update_labels()
        self._draw_waveform()

    def _seek_from_x(self, x):
        w = max(300, self.canvas.winfo_width())
        x = max(12, min(w - 12, x))
        frac = (x - 12) / max(1, w - 24)
        self.position_var.set(frac * self.duration)
        self._position_changed()

    def _seek_click(self, event):
        self.dragging = True
        self._seek_from_x(event.x)

    def _seek_drag(self, event):
        if self.dragging:
            self._seek_from_x(event.x)

    def set_start_to_playhead(self):
        self.start_var.set(min(self.position_var.get(), self.end_var.get()))
        self._selection_changed()

    def set_end_to_playhead(self):
        self.end_var.set(max(self.position_var.get(), self.start_var.get()))
        self._selection_changed()

    def trim_to_selection(self):
        start = max(0, min(self.duration, self.start_var.get()))
        end = max(start, min(self.duration, self.end_var.get()))
        if end - start < 1.0 / self.rate:
            messagebox.showwarning("Trim", "Selection is empty.", parent=self.win)
            return
        a = int(round(start * self.rate))
        b = int(round(end * self.rate))
        try:
            self.stop()
            self._set_audio(self.audio[a:b], record_undo=True)
            self.start_var.set(0.0)
            self.end_var.set(self.duration)
            self.position_var.set(0.0)
            self.status_var.set("Trimmed to selection. Use UNDO before saving if needed.")
            self._draw_waveform()
        except Exception as e:
            messagebox.showerror("Trim failed", str(e), parent=self.win)

    def delete_selection(self):
        start = max(0, min(self.duration, self.start_var.get()))
        end = max(start, min(self.duration, self.end_var.get()))
        if end - start < 1.0 / self.rate:
            messagebox.showwarning("Delete", "Selection is empty.", parent=self.win)
            return
        if start <= 0 and end >= self.duration:
            messagebox.showwarning("Delete", "The whole file is selected. Use Trim with a smaller selection or cancel.", parent=self.win)
            return
        a = int(round(start * self.rate))
        b = int(round(end * self.rate))
        try:
            self.stop()
            self._set_audio(np.concatenate((self.audio[:a], self.audio[b:])), record_undo=True)
            self.start_var.set(0.0)
            self.end_var.set(self.duration)
            self.position_var.set(min(start, self.duration))
            self.status_var.set("Selection deleted. Use UNDO before saving if needed.")
            self._draw_waveform()
        except Exception as e:
            messagebox.showerror("Delete failed", str(e), parent=self.win)

    def undo(self):
        if not self.undo_stack:
            return
        self.redo_stack.append(self.audio.copy())
        self._set_audio(self.undo_stack.pop(), record_undo=False)
        self.status_var.set("Undo applied.")

    def redo(self):
        if not self.redo_stack:
            return
        self.undo_stack.append(self.audio.copy())
        self._set_audio(self.redo_stack.pop(), record_undo=False)
        self.status_var.set("Redo applied.")

    def _make_temp(self, start=0.0):
        gain = 1.0
        try:
            gain = max(0.0, min(8.0, float(self.app.playback_volume.get()) / 100.0))
        except Exception:
            pass
        start_sample = int(max(0.0, min(float(start), self.duration)) * self.rate)
        data = self.audio[start_sample:] if start_sample > 0 else self.audio
        data = np.clip(data * gain, -1.0, 1.0)
        fd, tmp = tempfile.mkstemp(prefix="wave_editor_", suffix=".wav")
        os.close(fd)
        sf.write(tmp, data, self.rate)
        return tmp

    def play(self):
        self.stop(join=True)
        start = max(0.0, min(self.position_var.get(), self.duration))
        self.play_stop.clear()
        self.play_generation += 1
        my_generation = self.play_generation
        self.playing = True
        self.paused = False

        def worker():
            try:
                import pygame
                self.app.stop_playback()
                tmp = self._make_temp(start=start)
                self.play_temp = tmp
                pygame.mixer.init()
                pygame.mixer.music.load(tmp)
                pygame.mixer.music.play()
                started = time.time() - start
                while not self.play_stop.is_set() and my_generation == self.play_generation and pygame.mixer.music.get_busy():
                    if not self.paused:
                        self.play_position = max(0.0, min(self.duration, time.time() - started))
                    time.sleep(0.04)
                try:
                    pygame.mixer.music.stop()
                    if hasattr(pygame.mixer.music, "unload"):
                        pygame.mixer.music.unload()
                    pygame.mixer.quit()
                except Exception:
                    pass
            except Exception as e:
                error_text = str(e)
                try:
                    self.win.after(0, lambda msg=error_text: self.status_var.set(f"Playback error: {msg}"))
                except Exception:
                    pass
            finally:
                current = my_generation == self.play_generation
                if current:
                    self.playing = False
                    if self.play_position >= self.duration - 0.08:
                        self.play_position = 0.0
                        try:
                            self.position_var.set(0.0)
                        except Exception:
                            pass
                    if self.play_temp == locals().get("tmp"):
                        self.play_temp = None
                try:
                    Path(locals().get("tmp", "")).unlink(missing_ok=True)
                except Exception:
                    pass

        self.play_position = start
        self.position_var.set(start)
        self.play_thread = threading.Thread(target=worker, daemon=True)
        self.play_thread.start()
        self.status_var.set("Playing — click the waveform or use the playhead slider to choose a new position.")

    def pause(self):
        if not self.playing:
            return
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.pause()
                self.paused = True
                self.status_var.set("Paused.")
        except Exception:
            pass

    def resume(self):
        if not self.playing:
            self.play()
            return
        if not self.paused:
            return
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.unpause()
                self.paused = False
                self.status_var.set("Playing.")
        except Exception:
            pass

    def stop(self, join=False):
        self.play_stop.set()
        self.play_generation += 1
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
                if hasattr(pygame.mixer.music, "unload"):
                    pygame.mixer.music.unload()
                pygame.mixer.quit()
        except Exception:
            pass
        thread = self.play_thread
        if join and thread and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=0.4)
        self.playing = False
        self.paused = False
        self.status_var.set("Stopped.")

    def replace_original(self):
        if not messagebox.askyesno("Replace original", "Replace this WAV with the edited version? The original audio cannot be recovered from the app after this action.", parent=self.win):
            return
        try:
            self.stop(join=True)
            temp = self.path.with_suffix(self.path.suffix + ".editing")
            sf.write(temp, self.audio, self.rate)
            os.replace(temp, self.path)
            self.original_audio = self.audio.copy()
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.status_var.set("Saved — original recording replaced.")
            if self.on_saved:
                self.on_saved(self.path)
        except Exception as e:
            messagebox.showerror("Save failed", str(e), parent=self.win)

    def save_as_copy(self):
        initial = f"{self.path.stem}_edited.wav"
        target = filedialog.asksaveasfilename(parent=self.win, title="Save edited WAV", initialfile=initial,
                                              defaultextension=".wav", filetypes=[("WAV files", "*.wav")])
        if not target:
            return
        try:
            self.stop(join=True)
            sf.write(target, self.audio, self.rate)
            self.status_var.set(f"Saved copy: {Path(target).name}")
            if self.on_saved:
                self.on_saved(Path(target))
        except Exception as e:
            messagebox.showerror("Save copy failed", str(e), parent=self.win)

    def _update_ui_loop(self):
        if not self.win.winfo_exists():
            return
        if self.playing and not self.paused:
            try:
                self.position_var.set(max(0.0, min(self.duration, self.play_position)))
                self._update_labels()
                self._draw_waveform()
            except Exception:
                pass
        self.ui_job = self.win.after(60, self._update_ui_loop)

    def close(self):
        try:
            self.stop(join=True)
        finally:
            if self.ui_job:
                try:
                    self.win.after_cancel(self.ui_job)
                except Exception:
                    pass
            if self.play_temp:
                try:
                    Path(self.play_temp).unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                self.win.destroy()
            except Exception:
                pass


def open_wave_editor(parent, app, path, on_saved=None):
    """Open the editor and show a friendly error if the file cannot be read."""
    try:
        return WaveEditor(parent, app, Path(path), on_saved=on_saved)
    except Exception as exc:
        messagebox.showerror("Wave editor", f"Could not open this audio file:\n\n{exc}", parent=parent)
        return None
