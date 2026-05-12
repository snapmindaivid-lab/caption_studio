"""
Caption Studio Pro v1.1 alpha
Core engine from the proven simple implementation +
full feature set: GPU auto-detect, themes, waveform,
profanity filter, AI learning, real device switcher, export, etc.
"""
#  Licensed under GNU GPL v3
#  Copyright (C) 2026 NovaCode
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program. If not, see <https://www.gnu.org/licenses/>.

import tkinter as tk
from tkinter import ttk, colorchooser, filedialog, messagebox, font as tkfont
import threading
import queue
import time
import datetime
import os
import re
import json
import collections

import numpy as np
import sounddevice as sd
import torch

try:
    from faster_whisper import WhisperModel
    WHISPER_OK = True
except ImportError:
    WHISPER_OK = False
    print("faster-whisper not installed. Run: pip install faster-whisper")

# ─────────────────────────────────────────────────────────────
# CONSTANTS / DEFAULTS
# ─────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
BLOCKSIZE   = 2048
CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
MODEL_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

LANGUAGES = {
    "English":     "en",
    "Sinhala":     "si",
    "Japanese":    "ja",
    "French":      "fr",
    "Spanish":     "es",
    "German":      "de",
    "Chinese":     "zh",
    "Arabic":      "ar",
    "Hindi":       "hi",
    "Korean":      "ko",
    "Portuguese":  "pt",
    "Russian":     "ru",
    "Auto Detect": None,
}

MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v2"]

DARK = dict(
    bg="#0d0d0d", card="#161616", fg="#e8e8e8",
    accent="#00d1ff", accent2="#ff3b30",
    btn="#1e1e1e", btn_fg="#e0e0e0",
    entry="#222222", border="#2a2a2a",
    success="#32d74b", warn="#ff9f0a",
    con_fg="#44ff88",
)
LIGHT = dict(
    bg="#f0f2f5", card="#ffffff", fg="#1a1a1a",
    accent="#0077cc", accent2="#cc2200",
    btn="#e0e0e0", btn_fg="#1a1a1a",
    entry="#ffffff", border="#cccccc",
    success="#28a745", warn="#fd7e14",
    con_fg="#005500",
)

DEFAULT_STATE = dict(
    font_size=32, font_color="#ffffff", bg_color="#000000",
    language="en", font_family="Arial",
    speed=2.0, opacity=0.90,
    theme="dark", model_size="base",
    noise_gate=0.005,
    task="transcribe", device="auto",
    mic_device_index=None,
    loop_device_index=None,
    audio_mode="Microphone",          # Microphone | System Audio | Both
    profanity_filter=False,
    profanity_words=["badword1", "badword2"],
    show_waveform=True,
    ai_learning=True,
    max_history=80,
    overlay_x=200, overlay_y=650,
    overlay_w=960, overlay_h=230,
)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
def load_config() -> dict:
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, encoding="utf-8") as f:
                return {**DEFAULT_STATE, **json.load(f)}
        except Exception:
            pass
    return dict(DEFAULT_STATE)

def save_config(s: dict):
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2, ensure_ascii=False)
    except Exception as e:
        log(f"Save error: {e}", "error")

state = load_config()

# ─────────────────────────────────────────────────────────────
# LOGGING / HISTORY
# ─────────────────────────────────────────────────────────────
log_lines: list[str] = []
history:   list[dict] = []

def log(msg: str, level: str = "info"):
    prefix = {"error": "✗", "warn": "!", "ok": "✓"}.get(level, "·")
    entry  = f"[{time.strftime('%H:%M:%S')}] {prefix} {msg}"
    log_lines.append(entry)
    if len(log_lines) > 24:
        log_lines.pop(0)
    print(entry)

def add_history(text: str):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    history.append({"time": ts, "text": text})
    if len(history) > state["max_history"]:
        history.pop(0)

# ─────────────────────────────────────────────────────────────
# AUDIO DEVICE HELPERS
# ─────────────────────────────────────────────────────────────
def list_input_devices() -> list[dict]:
    """Return all input-capable devices."""
    devs = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            devs.append({"index": i, "name": d["name"]})
    return devs

def find_loopback_device() -> int | None:
    """Try to find a loopback / monitor / stereo-mix device."""
    keywords = ["stereo mix", "what u hear", "loopback",
                "monitor", "wave out mix", "record what"]
    for d in list_input_devices():
        n = d["name"].lower()
        if any(k in n for k in keywords):
            return d["index"]
    return None

def device_label(index: int | None) -> str:
    if index is None:
        return "Default"
    try:
        return sd.query_devices(index)["name"]
    except Exception:
        return str(index)

# ─────────────────────────────────────────────────────────────
# AI WORD LEARNER
# ─────────────────────────────────────────────────────────────
WHISPER_HALLUCINATIONS = [
    r"(?i)thank you\.?\s*$",
    r"(?i)(like and )?subscribe\.?\s*$",
    r"(?i)please subscribe",
    r"(?i)transcribed by\b.*",
    r"(?i)amara\.org.*",
    r"(?i)www\.\S+",
    r"\s{2,}",
]

class WordLearner:
    def __init__(self):
        self.freq: collections.Counter = collections.Counter()
        self.corrections: dict[str, str] = {}

    def process(self, text: str) -> str:
        if not text:
            return text
        for pat in WHISPER_HALLUCINATIONS:
            text = re.sub(pat, " ", text)
        text = text.strip()
        self.freq.update(re.findall(r"\b\w+\b", text.lower()))
        for wrong, right in self.corrections.items():
            text = re.sub(r"\b" + re.escape(wrong) + r"\b",
                          right, text, flags=re.IGNORECASE)
        return text

    def add_correction(self, wrong: str, right: str):
        self.corrections[wrong.lower()] = right

    def top(self, n=20) -> list[tuple[str, int]]:
        return self.freq.most_common(n)

learner = WordLearner()

# ─────────────────────────────────────────────────────────────
# PROFANITY
# ─────────────────────────────────────────────────────────────
def apply_profanity(text: str) -> str:
    if not state.get("profanity_filter"):
        return text
    for w in state.get("profanity_words", []):
        if w:
            text = re.sub(r"\b" + re.escape(w) + r"\b",
                          "***", text, flags=re.IGNORECASE)
    return text

# ─────────────────────────────────────────────────────────────
# WHISPER MODEL
# ─────────────────────────────────────────────────────────────
model: "WhisperModel | None" = None

def _best_device() -> tuple[str, str]:
    if torch.cuda.is_available():
        return "cuda", "int8"          # int8 works on both GPU and CPU
    return "cpu", "int8"

def _get_model_path(size: str) -> str:
    """Return a local model path if available, otherwise return the model size name."""
    local_dir = os.path.join(MODEL_DIR, size)
    local_bin = os.path.join(MODEL_DIR, f"{size}.bin")
    if os.path.isdir(local_dir):
        return local_dir
    if os.path.isfile(local_bin):
        return local_bin
    return size


def load_model(size: str | None = None, on_done=None):
    global model
    sz  = size or state["model_size"]
    cfg = state.get("device", "auto")

    if cfg == "auto":
        dev, ctype = _best_device()
    elif cfg == "cuda":
        dev, ctype = ("cuda", "int8") if torch.cuda.is_available() else ("cpu", "int8")
    else:
        dev, ctype = "cpu", "int8"

    model_src = _get_model_path(sz)
    log(f"Loading '{sz}' on {dev.upper()} [{ctype}]…")
    if model_src != sz:
        log(f"Using offline model path: {model_src}")

    try:
        if not WHISPER_OK:
            raise ImportError("faster-whisper missing")
        model = WhisperModel(model_src, device=dev, compute_type=ctype)
        log(f"'{sz}' ready ({dev.upper()})", "ok")
    except Exception as e:
        log(f"Load error: {e}", "error")
        try:
            model = WhisperModel(model_src, device="cpu", compute_type="int8")
            log(f"'{sz}' loaded on CPU fallback", "ok")
        except Exception as e2:
            log(f"Fatal load error: {e2}", "error")
            model = None
    if on_done:
        on_done()

# ─────────────────────────────────────────────────────────────
# SHARED AUDIO STATE
# ─────────────────────────────────────────────────────────────
audio_q:      queue.Queue = queue.Queue(maxsize=500)
running:      bool = False
engine_text   = {"value": "Ready — press START"}
waveform_buf: list[float] = [0.0] * 80
audio_rms     = {"v": 0.0}

# ─────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════
#  CAPTION ENGINE  (based on the proven simple implementation)
# ════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────
# Per-language initial prompts help Whisper anchor to the right script/vocabulary
LANG_PROMPTS: dict[str, str] = {
    "si": "මෙය සිංහල කතාවකි. පහත සිංහල වචන ලියන්න.",   # Sinhala
    "ja": "以下は日本語の音声です。",
    "zh": "以下是中文语音内容。",
    "ar": "هذا نص باللغة العربية.",
    "hi": "यह हिन्दी में बोला गया है।",
}


def _preprocess(audio: np.ndarray) -> np.ndarray:
    """
    Normalise + pre-emphasis so quiet speaker-playback audio
    is as intelligible as close-mic speech.
    """
    # High-pass pre-emphasis (removes low-freq hum / room bass)
    pre = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])

    # Adaptive gain: bring RMS up to a target level
    rms = float(np.sqrt(np.mean(pre ** 2) + 1e-9))
    target = 0.08
    if rms > 1e-6:
        gain = min(target / rms, 8.0)   # cap at 8× to avoid clipping noise
        pre = pre * gain

    return np.clip(pre, -1.0, 1.0).astype(np.float32)


def process_audio():
    """
    Proven buffer-fill + roll + transcribe engine, with:
    - per-language initial prompts (especially improves Sinhala)
    - adaptive beam-size (higher accuracy for non-English / translate)
    - audio pre-processing for speaker-playback capture
    - fallback temperature list for when Whisper is uncertain
    """
    buf_len  = SAMPLE_RATE * 6
    buffer   = np.zeros(buf_len, dtype=np.float32)
    index    = 0
    interval = max(0.5, state.get("speed", 2.0))

    while running:
        try:
            data = audio_q.get(timeout=0.3)
        except queue.Empty:
            continue

        n = len(data)

        # Noise gate (after pre-processing so we gate on true signal level)
        rms = float(np.sqrt(np.mean(data ** 2) + 1e-9))
        if rms < state.get("noise_gate", 0.005):
            continue

        # Fill buffer (rolling)
        if index + n < len(buffer):
            buffer[index:index + n] = data
            index += n
        else:
            buffer[:] = np.roll(buffer, -n)
            buffer[-n:] = data

        # Run Whisper every <speed> seconds
        if model and index > SAMPLE_RATE * interval:
            try:
                lang      = state.get("language") or None
                task      = state.get("task", "transcribe")
                is_si     = lang == "si"
                is_xlat   = task == "translate"
                is_noneng = lang not in (None, "en")

                # Higher beam-size for Sinhala and translation (accuracy > speed)
                beam      = 5 if (is_si or is_xlat or is_noneng) else 2
                temps     = [0.0, 0.2, 0.4] if is_si else [0.0, 0.2]
                prompt    = LANG_PROMPTS.get(lang or "", "")

                chunk = _preprocess(buffer[:index].copy())
                index = 0

                kwargs: dict = dict(
                    language              = lang,
                    task                  = task,
                    beam_size             = beam,
                    temperature           = temps,
                    condition_on_previous_text = True,
                    no_speech_threshold   = 0.5,
                    log_prob_threshold    = -1.0,
                )
                if prompt:
                    kwargs["initial_prompt"] = prompt

                segs, _ = model.transcribe(chunk, **kwargs)
                text = " ".join(s.text for s in segs).strip()

                if text:
                    text = apply_profanity(text)
                    if state.get("ai_learning"):
                        text = learner.process(text)
                    if text.strip():
                        engine_text["value"] = text
                        add_history(text)

            except Exception as e:
                log(f"Whisper error: {e}", "error")

# ─────────────────────────────────────────────────────────────
# AUDIO CALLBACKS — one per source type
# ─────────────────────────────────────────────────────────────
def _push(data: np.ndarray):
    mono = data[:, 0] if data.ndim > 1 else data
    rms  = float(np.sqrt(np.mean(mono ** 2) + 1e-9))
    audio_rms["v"] = rms
    amp = float(np.abs(mono).mean()) * 8
    waveform_buf.append(min(amp, 1.0))
    if len(waveform_buf) > 80:
        waveform_buf.pop(0)
    if not audio_q.full():
        audio_q.put_nowait(mono.copy())

def cb_mic(indata, frames, t, status):
    _push(indata)

def cb_loop(indata, frames, t, status):
    _push(indata)

mix_buf_mic:  list[np.ndarray] = []
mix_buf_loop: list[np.ndarray] = []
mix_lock = threading.Lock()

def cb_mix_mic(indata, frames, t, status):
    with mix_lock:
        mix_buf_mic.append(indata[:, 0].copy())
    _flush_mix()

def cb_mix_loop(indata, frames, t, status):
    with mix_lock:
        mix_buf_loop.append(indata[:, 0].copy())
    _flush_mix()

def _flush_mix():
    with mix_lock:
        while mix_buf_mic and mix_buf_loop:
            a = mix_buf_mic.pop(0)
            b = mix_buf_loop.pop(0)
            n = min(len(a), len(b))
            mixed = np.clip((a[:n] + b[:n]) * 0.5, -1.0, 1.0)
            _push(mixed.reshape(-1, 1))

# ─────────────────────────────────────────────────────────────
# STREAM MANAGER
# ─────────────────────────────────────────────────────────────
class StreamManager:
    """Opens the correct sounddevice stream(s) for the chosen mode."""

    def __init__(self):
        self._streams: list[sd.InputStream] = []

    def start(self, mode: str, mic_idx: int | None, loop_idx: int | None):
        self.stop()
        mix_buf_mic.clear()
        mix_buf_loop.clear()

        def mk(device, callback):
            s = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=BLOCKSIZE,
                device=device,
                callback=callback,
            )
            s.start()
            return s

        try:
            if mode == "Microphone":
                self._streams.append(mk(mic_idx, cb_mic))
                log(f"Mic open: {device_label(mic_idx)}", "ok")

            elif mode == "System Audio":
                if loop_idx is None:
                    log("No loopback device found — enable Stereo Mix in Windows Sound settings", "warn")
                    self._streams.append(mk(mic_idx, cb_mic))   # fallback to mic
                else:
                    self._streams.append(mk(loop_idx, cb_loop))
                    log(f"Loopback open: {device_label(loop_idx)}", "ok")

            elif mode == "Both":
                self._streams.append(mk(mic_idx, cb_mix_mic))
                log(f"Mic open: {device_label(mic_idx)}", "ok")
                if loop_idx is not None:
                    self._streams.append(mk(loop_idx, cb_mix_loop))
                    log(f"Loopback open: {device_label(loop_idx)}", "ok")
                else:
                    log("No loopback device — only mic active", "warn")

        except Exception as e:
            log(f"Stream error: {e}", "error")
            self.stop()

    def stop(self):
        for s in self._streams:
            try:
                s.stop(); s.close()
            except Exception:
                pass
        self._streams.clear()

stream_mgr = StreamManager()

# ─────────────────────────────────────────────────────────────
# CAPTION OVERLAY
# ─────────────────────────────────────────────────────────────
class CaptionOverlay:
    BAR_N = 70

    def __init__(self, master, close_cb=None):
        self.close_cb = close_cb
        self.root = tk.Toplevel(master)
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        x, y = state["overlay_x"], state["overlay_y"]
        w, h = state["overlay_w"], state["overlay_h"]
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self._dx = self._dy = 0
        self._rx = self._ry = self._rw = self._rh = 0
        self._build()
        self._tick()

    def _build(self):
        bg = state["bg_color"]

        self.outer = tk.Frame(self.root, bg=bg)
        self.outer.pack(expand=True, fill="both")

        # ── Top drag bar ─────────────────────────────────────
        self.bar = tk.Frame(self.outer, bg="#111111", height=22, cursor="fleur")
        self.bar.pack(fill="x", side="top")
        self.bar.pack_propagate(False)

        tk.Label(self.bar, text="≡ Caption Studio Pro",
                 fg="#555", bg="#111111", font=("Arial", 8)
                 ).pack(side="left", padx=8)

        close_lbl = tk.Label(self.bar, text="✕", fg="#888", bg="#111111",
                             cursor="hand2", font=("Arial", 10, "bold"), padx=8)
        close_lbl.pack(side="right")
        close_lbl.bind("<Button-1>", lambda _: self._on_close())

        for w in (self.bar,) + tuple(self.bar.winfo_children()):
            try:
                w.bind("<Button-1>",  self._drag_start)
                w.bind("<B1-Motion>", self._drag_move)
            except Exception:
                pass

        # ── Caption label ────────────────────────────────────
        self.label = tk.Label(
            self.outer,
            text=engine_text["value"],
            fg=state["font_color"], bg=bg,
            font=(state["font_family"], int(state["font_size"]), "bold"),
            wraplength=state["overlay_w"] - 40,
            justify="center", padx=14, pady=8,
        )
        self.label.pack(expand=True, fill="both")
        self.label.bind("<Button-1>",  self._drag_start)
        self.label.bind("<B1-Motion>", self._drag_move)

        # ── Waveform canvas ──────────────────────────────────
        self.wc = tk.Canvas(self.outer, height=32, bg=bg, highlightthickness=0)
        self.wc.pack(fill="x", side="bottom")

        # ── Resize grip ──────────────────────────────────────
        grip = tk.Label(self.outer, text="⊿", fg="#555", bg=bg,
                        cursor="size_nw_se", font=("Arial", 11))
        grip.place(relx=1.0, rely=1.0, anchor="se")
        grip.bind("<Button-1>",  self._res_start)
        grip.bind("<B1-Motion>", self._res_drag)

    # ── Drag ────────────────────────────────────────────────
    def _drag_start(self, e):
        self._dx = e.x_root - self.root.winfo_x()
        self._dy = e.y_root - self.root.winfo_y()

    def _drag_move(self, e):
        x = e.x_root - self._dx
        y = e.y_root - self._dy
        self.root.geometry(f"+{x}+{y}")
        state["overlay_x"] = x
        state["overlay_y"] = y

    # ── Resize ───────────────────────────────────────────────
    def _res_start(self, e):
        self._rx, self._ry = e.x_root, e.y_root
        self._rw = self.root.winfo_width()
        self._rh = self.root.winfo_height()

    def _res_drag(self, e):
        nw = max(300, self._rw + (e.x_root - self._rx))
        nh = max(80,  self._rh + (e.y_root - self._ry))
        self.root.geometry(f"{int(nw)}x{int(nh)}")
        self.label.config(wraplength=int(nw) - 40)
        state["overlay_w"] = int(nw)
        state["overlay_h"] = int(nh)

    def _on_close(self):
        if self.close_cb:
            self.close_cb()

    # ── Render loop ──────────────────────────────────────────
    def _tick(self):
        if not self.root.winfo_exists():
            return
        bg = state["bg_color"]
        fg = state["font_color"]
        fs = max(8, int(state["font_size"]))

        self.label.config(
            text=engine_text["value"],
            font=(state["font_family"], fs, "bold"),
            fg=fg, bg=bg,
        )
        self.outer.config(bg=bg)
        self.wc.config(bg=bg)
        self.root.attributes("-alpha", state["opacity"])

        # Draw waveform or level bar
        self.wc.delete("all")
        cw = self.root.winfo_width()
        if state.get("show_waveform", True):
            self._draw_wave(cw, fg)
        else:
            lv = min(audio_rms["v"] * 30, 1.0)
            bw = int(lv * (cw - 20))
            if bw > 0:
                self.wc.create_rectangle(10, 8, 10 + bw, 24, fill=fg, outline="")

        self.root.after(40, self._tick)

    def _draw_wave(self, cw: int, color: str):
        bars  = waveform_buf[-self.BAR_N:]
        n     = len(bars)
        if n == 0:
            return
        step  = cw / max(n, 1)
        mid   = 16
        for i, amp in enumerate(bars):
            x   = int(i * step)
            bh  = max(1, int(amp * (mid - 2)))
            br  = int(60 + amp * 195)
            col = f"#{min(255,br):02x}{min(255,br+40):02x}{min(255,br):02x}"
            self.wc.create_rectangle(
                x, mid - bh, x + max(1, int(step) - 1), mid + bh,
                fill=col, outline=""
            )

    def destroy(self):
        if self.root.winfo_exists():
            state["overlay_x"] = self.root.winfo_x()
            state["overlay_y"] = self.root.winfo_y()
            self.root.destroy()

# ─────────────────────────────────────────────────────────────
# CONTROLLER UI
# ─────────────────────────────────────────────────────────────
class Controller:
    def __init__(self, root: tk.Tk):
        self.root    = root
        self.root.title("Caption Studio Pro")
        self.root.geometry("480x820")
        self.root.minsize(460, 640)
        self.overlay: CaptionOverlay | None = None
        self._proc_thread: threading.Thread | None = None
        self.T = DARK if state["theme"] == "dark" else LIGHT

        self._build_ui()
        self._apply_theme()
        self._refresh_ui()

        threading.Thread(
            target=load_model, daemon=True,
            kwargs={"on_done": self._on_model_ready}
        ).start()

    # ── UI BUILD ─────────────────────────────────────────────
    def _build_ui(self):
        self.header = tk.Frame(self.root)
        self.header.pack(fill="x")

        self.title_lbl = tk.Label(
            self.header, text="CAPTION STUDIO PRO",
            font=("Impact", 20), pady=6,
        )
        self.title_lbl.pack()

        gpu = torch.cuda.is_available()
        hw  = (f"GPU: {torch.cuda.get_device_name(0)}" if gpu else "CPU mode")
        self.hw_lbl = tk.Label(self.header, text=hw, font=("Consolas", 10))
        self.hw_lbl.pack(pady=(0, 2))

        # ── Notebook ─────────────────────────────────────────
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=10, pady=4)

        tabs: dict[str, tk.Frame] = {}
        for name in ("Controls", "Style", "Engine", "Filters", "History", "AI Learn", "About"):
            f = tk.Frame(self.nb)
            self.nb.add(f, text=f"  {name}  ")
            tabs[name] = f

        self._build_controls(tabs["Controls"])
        self._build_style(tabs["Style"])
        self._build_engine(tabs["Engine"])
        self._build_filters(tabs["Filters"])
        self._build_history(tabs["History"])
        self._build_ai(tabs["AI Learn"])
        self._build_about(tabs["About"])

        # ── Live waveform in GUI ─────────────────────────────
        wf = tk.Frame(self.root)
        wf.pack(fill="x", padx=10, pady=(4, 0))

        wf_top = tk.Frame(wf)
        wf_top.pack(fill="x")
        tk.Label(wf_top, text="Visualizer", font=("Arial", 10, "bold"))\
            .pack(side="left")
        self.wave_toggle_btn = tk.Button(
            wf_top, text="ON", font=("Arial", 9, "bold"),
            width=5, relief="flat", cursor="hand2",
            command=self._toggle_waveform,
        )
        self.wave_toggle_btn.pack(side="right")

        self.gui_wave = tk.Canvas(wf, height=48, highlightthickness=0, bd=0)
        self.gui_wave.pack(fill="x", pady=(2, 0))

        # ── Log ──────────────────────────────────────────────
        lf = tk.Frame(self.root)
        lf.pack(fill="x", padx=10, pady=(4, 0))
        tk.Label(lf, text="System Log", font=("Arial", 9)).pack(anchor="w")
        self.log_box = tk.Text(
            lf, height=4, font=("Consolas", 9),
            state="disabled", relief="solid", bd=1,
        )
        self.log_box.pack(fill="x")

        # ── Launch ───────────────────────────────────────────
        self.launch_btn = tk.Button(
            self.root, text="▶  START CAPTIONS",
            font=("Arial", 14, "bold"), height=2,
            relief="flat", cursor="hand2",
            command=self._toggle,
        )
        self.launch_btn.pack(fill="x", padx=10, pady=8)

    # ── Controls tab ─────────────────────────────────────────
    def _build_controls(self, p: tk.Frame):
        p.columnconfigure(1, weight=1)
        r = 0

        # Language
        self._lbl(p, r, "Language")
        self.lang_v = tk.StringVar(value=self._code_to_name(state["language"]))
        ttk.Combobox(p, textvariable=self.lang_v, values=list(LANGUAGES.keys()),
                     state="readonly", width=22
                     ).grid(row=r, column=1, padx=10, pady=5, sticky="ew",
                             columnspan=2)
        self.lang_v.trace_add("write", lambda *_:
            state.update({"language": LANGUAGES.get(self.lang_v.get(), "en")}))
        r += 1

        # Mode
        self._lbl(p, r, "Mode")
        self.task_v = tk.StringVar(value=state["task"])
        ttk.Combobox(p, textvariable=self.task_v,
                     values=["transcribe", "translate"],
                     state="readonly", width=22
                     ).grid(row=r, column=1, padx=10, pady=5, sticky="ew",
                             columnspan=2)
        self.task_v.trace_add("write", lambda *_:
            state.update({"task": self.task_v.get()}))
        r += 1

        # ── Audio source mode ────────────────────────────────
        self._lbl(p, r, "Audio Mode")
        self.src_v = tk.StringVar(value=state["audio_mode"])
        ttk.Combobox(p, textvariable=self.src_v,
                     values=["Microphone", "System Audio", "Both"],
                     state="readonly", width=22
                     ).grid(row=r, column=1, padx=10, pady=5, sticky="ew",
                             columnspan=2)
        self.src_v.trace_add("write", lambda *_:
            state.update({"audio_mode": self.src_v.get()}))
        r += 1

        # ── Microphone device picker ─────────────────────────
        all_devs    = list_input_devices()
        dev_names   = ["Default"] + [d["name"] for d in all_devs]
        self._dev_map = {d["name"]: d["index"] for d in all_devs}

        self._lbl(p, r, "Microphone Device")
        cur_mic = device_label(state.get("mic_device_index"))
        self.mic_v = tk.StringVar(value=cur_mic if cur_mic in dev_names else "Default")
        mic_cb = ttk.Combobox(p, textvariable=self.mic_v, values=dev_names,
                               state="readonly", width=30)
        mic_cb.grid(row=r, column=1, padx=10, pady=5, sticky="ew", columnspan=2)
        self.mic_v.trace_add("write", lambda *_:
            state.update({"mic_device_index":
                          self._dev_map.get(self.mic_v.get())}))
        r += 1

        # ── Loopback device picker ───────────────────────────
        auto_loop = find_loopback_device()
        if auto_loop is not None and state.get("loop_device_index") is None:
            state["loop_device_index"] = auto_loop

        self._lbl(p, r, "Loopback Device")
        loop_names  = ["None"] + [d["name"] for d in all_devs]
        cur_loop    = device_label(state.get("loop_device_index"))
        self.loop_v = tk.StringVar(
            value=cur_loop if cur_loop in loop_names else "None")
        loop_cb = ttk.Combobox(p, textvariable=self.loop_v, values=loop_names,
                                state="readonly", width=30)
        loop_cb.grid(row=r, column=1, padx=10, pady=5, sticky="ew", columnspan=2)
        self.loop_v.trace_add("write", lambda *_:
            state.update({"loop_device_index":
                          (self._dev_map.get(self.loop_v.get())
                           if self.loop_v.get() != "None" else None)}))
        r += 1

        # ── Loopback hint ────────────────────────────────────
        hint = ("Windows: enable Stereo Mix in Sound settings.\n"
                "Linux: use a PulseAudio monitor source.")
        tk.Label(p, text=hint, font=("Arial", 8), justify="left", anchor="w")\
            .grid(row=r, column=0, columnspan=3, padx=10, sticky="w")
        r += 1

        # Speed
        self._lbl(p, r, "Speed (s)")
        self.spd_v   = tk.DoubleVar(value=state["speed"])
        self.spd_lbl = tk.Label(p, text=f"{state['speed']:.1f}s", width=5)
        self.spd_lbl.grid(row=r, column=2, padx=(0, 10))
        ttk.Scale(p, from_=0.5, to=8.0, variable=self.spd_v, orient="horizontal",
                  command=lambda v: (
                      state.update({"speed": round(float(v), 1)}),
                      self.spd_lbl.config(text=f"{float(v):.1f}s")
                  )).grid(row=r, column=1, padx=10, pady=4, sticky="ew")
        r += 1

        # Noise gate
        self._lbl(p, r, "Noise Gate")
        self.ng_v = tk.DoubleVar(value=state["noise_gate"])
        ttk.Scale(p, from_=0.0, to=0.05, variable=self.ng_v, orient="horizontal",
                  command=lambda v: state.update({"noise_gate": float(v)})
                  ).grid(row=r, column=1, padx=10, pady=4, sticky="ew", columnspan=2)
        r += 1

        # Opacity
        self._lbl(p, r, "Overlay Opacity")
        self.op_v = tk.DoubleVar(value=state["opacity"])
        ttk.Scale(p, from_=0.1, to=1.0, variable=self.op_v, orient="horizontal",
                  command=lambda v: state.update({"opacity": float(v)})
                  ).grid(row=r, column=1, padx=10, pady=4, sticky="ew", columnspan=2)
        r += 1

        # Theme
        tk.Button(p, text="Toggle Light / Dark Theme", relief="flat", cursor="hand2",
                  command=self._toggle_theme
                  ).grid(row=r, column=0, columnspan=3, padx=10, pady=6, sticky="ew")
        r += 1

        # Export / Clear
        ef = tk.Frame(p)
        ef.grid(row=r, column=0, columnspan=3, padx=10, pady=4, sticky="ew")
        ef.columnconfigure((0, 1, 2), weight=1)
        for i, (txt, cmd) in enumerate([
            ("Export TXT",    self._export_txt),
            ("Export SRT",    self._export_srt),
            ("Clear History", lambda: history.clear()),
        ]):
            tk.Button(ef, text=txt, relief="flat", cursor="hand2",
                      command=cmd).grid(row=0, column=i, sticky="ew", padx=2)

    # ── Style tab ─────────────────────────────────────────────
    def _build_style(self, p: tk.Frame):
        p.columnconfigure(1, weight=1)
        r = 0

        # Font family
        self._lbl(p, r, "Font Family")
        families   = sorted(set(tkfont.families()))
        self.ff_v  = tk.StringVar(value=state["font_family"])
        ff_cb      = ttk.Combobox(p, textvariable=self.ff_v, values=families, width=26)
        ff_cb.grid(row=r, column=1, padx=10, pady=5, sticky="ew")
        ff_cb.bind("<<ComboboxSelected>>",
                   lambda _: state.update({"font_family": self.ff_v.get()}))
        r += 1

        # Font size
        self._lbl(p, r, "Font Size")
        self.fs_v   = tk.IntVar(value=state["font_size"])
        self.fs_lbl = tk.Label(p, text=str(state["font_size"]), width=4)
        self.fs_lbl.grid(row=r, column=2, padx=(0, 10))
        ttk.Scale(p, from_=10, to=96, variable=self.fs_v, orient="horizontal",
                  command=lambda v: (
                      state.update({"font_size": int(float(v))}),
                      self.fs_lbl.config(text=str(int(float(v))))
                  )).grid(row=r, column=1, padx=10, pady=4, sticky="ew")
        r += 1

        # Text color
        self._lbl(p, r, "Text Color")
        self.tc_sw = tk.Frame(p, width=44, height=24, bg=state["font_color"],
                               relief="ridge", bd=1, cursor="hand2")
        self.tc_sw.grid(row=r, column=1, padx=10, pady=5, sticky="w")
        self.tc_sw.bind("<Button-1>", self._pick_text)
        r += 1

        # BG color
        self._lbl(p, r, "BG Color")
        self.bc_sw = tk.Frame(p, width=44, height=24, bg=state["bg_color"],
                               relief="ridge", bd=1, cursor="hand2")
        self.bc_sw.grid(row=r, column=1, padx=10, pady=5, sticky="w")
        self.bc_sw.bind("<Button-1>", self._pick_bg)
        r += 1

        # ── Caption box size ─────────────────────────────────
        self._lbl(p, r, "Caption Width")
        self.ow_v   = tk.IntVar(value=state["overlay_w"])
        self.ow_lbl = tk.Label(p, text=str(state["overlay_w"]), width=5,
                                font=("Arial", 10))
        self.ow_lbl.grid(row=r, column=2, padx=(0, 8))
        ttk.Scale(p, from_=300, to=1920, variable=self.ow_v, orient="horizontal",
                  command=lambda v: (
                      state.update({"overlay_w": int(float(v))}),
                      self.ow_lbl.config(text=str(int(float(v)))),
                      self._resize_overlay()
                  )).grid(row=r, column=1, padx=10, pady=4, sticky="ew")
        r += 1

        self._lbl(p, r, "Caption Height")
        self.oh_v   = tk.IntVar(value=state["overlay_h"])
        self.oh_lbl = tk.Label(p, text=str(state["overlay_h"]), width=5,
                                font=("Arial", 10))
        self.oh_lbl.grid(row=r, column=2, padx=(0, 8))
        ttk.Scale(p, from_=60, to=500, variable=self.oh_v, orient="horizontal",
                  command=lambda v: (
                      state.update({"overlay_h": int(float(v))}),
                      self.oh_lbl.config(text=str(int(float(v)))),
                      self._resize_overlay()
                  )).grid(row=r, column=1, padx=10, pady=4, sticky="ew")
        r += 1

        # Waveform in overlay toggle (also controlled by GUI toggle button)
        self._lbl(p, r, "Overlay Waveform")
        self.wave_v = tk.BooleanVar(value=state.get("show_waveform", True))
        ttk.Checkbutton(p, variable=self.wave_v,
                        command=self._sync_waveform_toggle
                        ).grid(row=r, column=1, padx=10, pady=4, sticky="w")
        r += 1

        # Live preview
        self._lbl(p, r, "Live Preview")
        self.preview = tk.Label(
            p, text=" Sample Caption Text ",
            font=(state["font_family"], 16, "bold"),
            fg=state["font_color"], bg=state["bg_color"],
            padx=10, pady=8,
        )
        self.preview.grid(row=r, column=1, padx=10, pady=6, sticky="ew")

    # ── Engine tab ────────────────────────────────────────────
    def _build_engine(self, p: tk.Frame):
        p.columnconfigure(1, weight=1)
        r = 0

        self._lbl(p, r, "Whisper Model")
        self.model_v = tk.StringVar(value=state["model_size"])
        ttk.Combobox(p, textvariable=self.model_v, values=MODEL_SIZES,
                     state="readonly", width=18
                     ).grid(row=r, column=1, padx=10, pady=5, sticky="w")
        tk.Label(p, text="Local models: ./models/tiny, ./models/base, ./models/small",
                 font=("Arial", 9), fg="#555", anchor="w", wraplength=420).grid(row=r+1, column=0, columnspan=2, padx=10, pady=(0, 6), sticky="w")
        r += 2

        self.reload_btn = tk.Button(p, text="Reload Model", relief="flat",
                                     cursor="hand2", command=self._reload_model)
        self.reload_btn.grid(row=r, column=0, columnspan=2, padx=10, pady=4,
                              sticky="ew")
        r += 1

        self._lbl(p, r, "Device Mode")
        self.dev_v = tk.StringVar(value=state.get("device", "auto"))
        ttk.Combobox(p, textvariable=self.dev_v,
                     values=["auto", "cuda", "cpu"], state="readonly", width=12
                     ).grid(row=r, column=1, padx=10, pady=5, sticky="w")
        self.dev_v.trace_add("write", lambda *_:
            state.update({"device": self.dev_v.get()}))
        r += 1

        gpu = torch.cuda.is_available()
        self._lbl(p, r, "Hardware")
        hw = (f"CUDA {torch.version.cuda}  —  {torch.cuda.get_device_name(0)}"
              if gpu else "No GPU detected (CPU mode)")
        tk.Label(p, text=hw, font=("Consolas", 9))\
            .grid(row=r, column=1, padx=10, pady=5, sticky="w")
        r += 1

        self._lbl(p, r, "Max History")
        self.mh_v = tk.IntVar(value=state["max_history"])
        ttk.Scale(p, from_=10, to=300, variable=self.mh_v, orient="horizontal",
                  command=lambda v: state.update({"max_history": int(float(v))})
                  ).grid(row=r, column=1, padx=10, pady=4, sticky="ew")
        r += 1

        tk.Button(p, text="Save All Settings", relief="flat", cursor="hand2",
                  command=self._save
                  ).grid(row=r, column=0, columnspan=2, padx=10, pady=8, sticky="ew")
        r += 1

        self.eng_lbl = tk.Label(p, text="", font=("Consolas", 9), anchor="w")
        self.eng_lbl.grid(row=r, column=0, columnspan=2, padx=10, pady=2, sticky="ew")
        r += 1

        tip = (
            "Tips:\n"
            "• Sinhala (si): use 'small' or 'medium' model for best results.\n"
            "• Speaker audio: lower Noise Gate and raise Speed to ~3s.\n"
            "• Translation: set Mode → translate for English output."
        )
        tk.Label(p, text=tip, font=("Arial", 8), justify="left", anchor="w",
                 wraplength=420
                 ).grid(row=r, column=0, columnspan=2, padx=10, pady=8, sticky="w")

    # ── Filters tab ───────────────────────────────────────────
    def _build_filters(self, p: tk.Frame):
        p.columnconfigure(1, weight=1)

        self._lbl(p, 0, "Profanity Filter")
        self.prof_v = tk.BooleanVar(value=state.get("profanity_filter", False))
        ttk.Checkbutton(p, variable=self.prof_v,
                        command=lambda: state.update({"profanity_filter": self.prof_v.get()})
                        ).grid(row=0, column=1, padx=10, pady=6, sticky="w")

        tk.Label(p, text="Banned words (one per line):", anchor="w")\
            .grid(row=1, column=0, columnspan=2, padx=10, pady=(14, 2), sticky="w")

        self.ban_text = tk.Text(p, height=8, font=("Consolas", 10),
                                 relief="solid", bd=1)
        self.ban_text.grid(row=2, column=0, columnspan=2, padx=10, pady=4, sticky="ew")
        self.ban_text.insert("end", "\n".join(state.get("profanity_words", [])))

        tk.Button(p, text="Save Filter List", relief="flat", cursor="hand2",
                  command=self._save_filters
                  ).grid(row=3, column=0, columnspan=2, padx=10, pady=6, sticky="ew")

        info = ("Auto-Translation: set Mode → translate.\n"
                "Whisper will output English regardless of input language.")
        tk.Label(p, text=info, font=("Arial", 9), justify="left", anchor="w")\
            .grid(row=4, column=0, columnspan=2, padx=10, pady=14, sticky="w")

    # ── History tab ───────────────────────────────────────────
    def _build_history(self, p: tk.Frame):
        p.columnconfigure(0, weight=1)
        p.rowconfigure(0, weight=1)
        self.hist_text = tk.Text(p, font=("Consolas", 10), state="disabled",
                                  relief="flat", bd=0, wrap="word")
        sb = ttk.Scrollbar(p, command=self.hist_text.yview)
        self.hist_text.configure(yscrollcommand=sb.set)
        self.hist_text.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=8)
        sb.grid(row=0, column=1, sticky="ns", pady=8)

    # ── AI Learn tab ──────────────────────────────────────────
    def _build_ai(self, p: tk.Frame):
        p.columnconfigure(1, weight=1)

        self._lbl(p, 0, "AI Word Learning")
        self.ai_v = tk.BooleanVar(value=state.get("ai_learning", True))
        ttk.Checkbutton(p, variable=self.ai_v,
                        command=lambda: state.update({"ai_learning": self.ai_v.get()})
                        ).grid(row=0, column=1, padx=10, pady=6, sticky="w")

        tk.Label(p, text="Custom correction  ( wrong → right ):", anchor="w")\
            .grid(row=1, column=0, columnspan=2, padx=10, pady=(14, 2), sticky="w")

        cr = tk.Frame(p)
        cr.grid(row=2, column=0, columnspan=2, padx=10, pady=4, sticky="ew")
        cr.columnconfigure((0, 2), weight=1)
        self.wrong_e = ttk.Entry(cr, width=14)
        self.wrong_e.grid(row=0, column=0, padx=(0, 4))
        tk.Label(cr, text="→").grid(row=0, column=1, padx=4)
        self.right_e = ttk.Entry(cr, width=14)
        self.right_e.grid(row=0, column=2, padx=(4, 0))

        tk.Button(p, text="Add Correction", relief="flat", cursor="hand2",
                  command=self._add_correction
                  ).grid(row=3, column=0, columnspan=2, padx=10, pady=6, sticky="ew")

        tk.Label(p, text="Top words heard this session:", anchor="w")\
            .grid(row=4, column=0, columnspan=2, padx=10, pady=(14, 2), sticky="w")

        self.words_box = tk.Text(p, height=8, font=("Consolas", 9),
                                  state="disabled", relief="solid", bd=1)
        self.words_box.grid(row=5, column=0, columnspan=2, padx=10, pady=4, sticky="ew")

    # ── About tab ─────────────────────────────────────────────
    def _build_about(self, p: tk.Frame):
        p.columnconfigure(0, weight=1)

        tk.Label(
            p, text="Caption Studio Pro",
            font=("Impact", 22),
        ).pack(pady=(28, 2))

        tk.Label(
            p, text="v1.1 alpha",
            font=("Arial", 11),
        ).pack(pady=(0, 4))

        ttk.Separator(p, orient="horizontal").pack(fill="x", padx=30, pady=12)

        tk.Label(
            p,
            text="Licensed under GNU GPL v3",
            font=("Arial", 12, "bold"),
        ).pack(pady=(0, 4))

        tk.Label(
            p,
            text="Copyright \u00a9 2026 NovaCode",
            font=("Arial", 11),
        ).pack(pady=(0, 2))

        ttk.Separator(p, orient="horizontal").pack(fill="x", padx=30, pady=12)

        notice = (
            "This program is free software: you can redistribute it\n"
            "and/or modify it under the terms of the GNU General\n"
            "Public License as published by the Free Software\n"
            "Foundation, either version 3 of the License, or\n"
            "(at your option) any later version.\n\n"
            "This program is distributed in the hope that it will\n"
            "be useful, but WITHOUT ANY WARRANTY; without even the\n"
            "implied warranty of MERCHANTABILITY or FITNESS FOR A\n"
            "PARTICULAR PURPOSE. See the GNU GPL v3 for details."
        )
        tk.Label(
            p, text=notice,
            font=("Arial", 9), justify="center",
            wraplength=380,
        ).pack(padx=20)

        def _open_gpl(_=None):
            import webbrowser
            webbrowser.open("https://www.gnu.org/licenses/gpl-3.0.html")

        lnk = tk.Label(
            p, text="https://www.gnu.org/licenses/gpl-3.0.html",
            font=("Arial", 9, "underline"), cursor="hand2",
        )
        lnk.pack(pady=(10, 4))
        lnk.bind("<Button-1>", _open_gpl)

    # ── Helpers ───────────────────────────────────────────────
    def _lbl(self, p, row, text):
        tk.Label(p, text=text, anchor="w", font=("Arial", 11))\
            .grid(row=row, column=0, padx=10, pady=4, sticky="w")

    def _code_to_name(self, code):
        for n, c in LANGUAGES.items():
            if c == code:
                return n
        return "English"

    def _pick_text(self, _=None):
        c = colorchooser.askcolor(color=state["font_color"], title="Text Color")[1]
        if c:
            state["font_color"] = c
            self.tc_sw.config(bg=c)

    def _pick_bg(self, _=None):
        c = colorchooser.askcolor(color=state["bg_color"], title="BG Color")[1]
        if c:
            state["bg_color"] = c
            self.bc_sw.config(bg=c)

    def _resize_overlay(self):
        """Apply W/H from sliders to live overlay."""
        if self.overlay and self.overlay.root.winfo_exists():
            x = self.overlay.root.winfo_x()
            y = self.overlay.root.winfo_y()
            w = state["overlay_w"]
            h = state["overlay_h"]
            self.overlay.root.geometry(f"{w}x{h}+{x}+{y}")
            self.overlay.label.config(wraplength=w - 40)

    def _toggle_waveform(self):
        """Toggle waveform on/off from the GUI button."""
        state["show_waveform"] = not state.get("show_waveform", True)
        self._sync_waveform_toggle()

    def _sync_waveform_toggle(self):
        """Keep checkbox, button label, and state in sync."""
        on = state.get("show_waveform", True)
        state["show_waveform"] = on
        if hasattr(self, "wave_v"):
            self.wave_v.set(on)
        if hasattr(self, "wave_toggle_btn"):
            self.wave_toggle_btn.config(
                text="ON " if on else "OFF",
                bg=self.T["success"] if on else self.T["accent2"],
            )

    def _toggle_theme(self):
        state["theme"] = "light" if state["theme"] == "dark" else "dark"
        self.T = DARK if state["theme"] == "dark" else LIGHT
        self._apply_theme()

    def _reload_model(self):
        sz = self.model_v.get()
        state["model_size"] = sz
        self.reload_btn.config(text="Loading…", state="disabled")
        threading.Thread(
            target=load_model, daemon=True,
            kwargs={"size": sz, "on_done": self._on_model_ready}
        ).start()

    def _on_model_ready(self):
        self.root.after(0, lambda: self.reload_btn.config(
            text="Reload Model", state="normal"))

    def _save_filters(self):
        words = [w.strip()
                 for w in self.ban_text.get("1.0", "end").splitlines()
                 if w.strip()]
        state["profanity_words"] = words
        log("Filter list saved.", "ok")

    def _add_correction(self):
        w = self.wrong_e.get().strip()
        r = self.right_e.get().strip()
        if w and r:
            learner.add_correction(w, r)
            log(f"Correction: '{w}' → '{r}'", "ok")
            self.wrong_e.delete(0, "end")
            self.right_e.delete(0, "end")

    def _save(self):
        save_config(state)
        log("Settings saved.", "ok")
        messagebox.showinfo("Saved", "Settings saved!")

    def _export_txt(self):
        if not history:
            messagebox.showinfo("Empty", "No captions yet."); return
        p = filedialog.asksaveasfilename(defaultextension=".txt",
                                          filetypes=[("Text", "*.txt")],
                                          initialfile="captions.txt")
        if p:
            with open(p, "w", encoding="utf-8") as f:
                for e in history:
                    f.write(f"[{e['time']}] {e['text']}\n")
            log(f"Exported TXT → {os.path.basename(p)}", "ok")

    def _export_srt(self):
        if not history:
            messagebox.showinfo("Empty", "No captions yet."); return
        p = filedialog.asksaveasfilename(defaultextension=".srt",
                                          filetypes=[("SRT", "*.srt")],
                                          initialfile="captions.srt")
        if p:
            with open(p, "w", encoding="utf-8") as f:
                for i, e in enumerate(history, 1):
                    t = e["time"]
                    f.write(f"{i}\n{t},000 --> {t},999\n{e['text']}\n\n")
            log(f"Exported SRT → {os.path.basename(p)}", "ok")

    # ── Toggle captions ───────────────────────────────────────
    def _toggle(self):
        global running
        if running:
            self._stop()
        else:
            self._start()

    def _start(self):
        global running
        if not model:
            messagebox.showwarning("Not ready", "Model is still loading. Please wait.")
            return
        running = True
        engine_text["value"] = "Listening…"

        stream_mgr.start(
            mode     = state["audio_mode"],
            mic_idx  = state.get("mic_device_index"),
            loop_idx = state.get("loop_device_index"),
        )

        self._proc_thread = threading.Thread(target=process_audio, daemon=True)
        self._proc_thread.start()

        self.overlay = CaptionOverlay(self.root, close_cb=self._stop)
        self.launch_btn.config(text="■  STOP CAPTIONS",
                                bg=self.T["accent2"], fg="white")
        log("Captions started.", "ok")

    def _stop(self):
        global running
        running = False
        stream_mgr.stop()

        if self.overlay:
            self.overlay.destroy()
            self.overlay = None

        self.launch_btn.config(text="▶  START CAPTIONS",
                                bg=self.T["accent"], fg="white")
        log("Captions stopped.", "ok")

    # ── Theme ─────────────────────────────────────────────────
    def _apply_theme(self):
        T = self.T
        s = ttk.Style()
        try:
            s.theme_use("clam")
        except Exception:
            pass

        s.configure("TNotebook",     background=T["bg"],  borderwidth=0)
        s.configure("TNotebook.Tab", background=T["btn"], foreground=T["fg"],
                    padding=[10, 4])
        s.map("TNotebook.Tab",
              background=[("selected", T["accent"])],
              foreground=[("selected", "white")])
        s.configure("Horizontal.TScale", background=T["card"],
                    troughcolor=T["border"], sliderlength=16)
        s.configure("TCombobox",
                    fieldbackground=T["entry"],
                    background=T["btn"],
                    foreground=T["fg"],
                    selectbackground=T["accent"],
                    selectforeground="white",
                    insertcolor=T["fg"],
                    arrowcolor=T["fg"])
        s.map("TCombobox",
              fieldbackground=[("readonly", T["entry"]), ("disabled", T["card"])],
              foreground=[("readonly", T["fg"]), ("disabled", T["border"]),
                          ("focus", T["fg"]), ("!focus", T["fg"])],
              selectbackground=[("readonly", T["accent"])],
              selectforeground=[("readonly", "white")])
        # Style the native dropdown listbox (ttk styles don't reach it on Windows)
        self.root.option_add("*TCombobox*Listbox.background",       T["entry"])
        self.root.option_add("*TCombobox*Listbox.foreground",       T["fg"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", T["accent"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", "white")
        self.root.option_add("*TCombobox*Listbox.relief",           "flat")
        self.root.option_add("*TCombobox*Listbox.font",             "Arial 10")
        s.configure("TScrollbar", background=T["btn"], troughcolor=T["card"])
        s.configure("TCheckbutton", background=T["card"], foreground=T["fg"])
        s.map("TCheckbutton", background=[("active", T["card"])])

        self.root.configure(bg=T["bg"])
        self.header.configure(bg=T["bg"])
        self.title_lbl.configure(bg=T["bg"], fg=T["accent"])
        gpu = torch.cuda.is_available()
        self.hw_lbl.configure(bg=T["bg"], fg=T["success"] if gpu else T["warn"])
        self.log_box.configure(bg=T["entry"], fg=T["con_fg"],
                                insertbackground=T["fg"])
        self.launch_btn.configure(
            bg=T["accent2"] if running else T["accent"], fg="white",
            activebackground=T["accent"], activeforeground="white")
        # Waveform area
        if hasattr(self, "gui_wave"):
            self.gui_wave.configure(bg=T["card"])
        if hasattr(self, "wave_toggle_btn"):
            on = state.get("show_waveform", True)
            self.wave_toggle_btn.configure(
                bg=T["success"] if on else T["accent2"], fg="white",
                activebackground=T["accent"], activeforeground="white")

        for tab in self.nb.winfo_children():
            self._recolor(tab, T)

    def _recolor(self, w, T):
        cls = w.__class__.__name__
        try:
            if   cls == "Label":  w.configure(bg=T["card"], fg=T["fg"])
            elif cls == "Frame":  w.configure(bg=T["card"])
            elif cls == "Button": w.configure(bg=T["btn"], fg=T["btn_fg"],
                                               activebackground=T["accent"],
                                               activeforeground="white",
                                               relief="flat")
            elif cls == "Text":   w.configure(bg=T["entry"], fg=T["fg"],
                                               insertbackground=T["fg"],
                                               selectbackground=T["accent"])
        except tk.TclError:
            pass
        for child in w.winfo_children():
            self._recolor(child, T)

    # ── UI refresh loop ───────────────────────────────────────
    def _refresh_ui(self):
        T = self.T

        # Log
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.insert("end", "\n".join(log_lines[-8:]))
        self.log_box.configure(state="disabled")

        # History tab
        self.hist_text.configure(state="normal")
        self.hist_text.delete("1.0", "end")
        for e in reversed(history[-60:]):
            self.hist_text.insert("end", f"[{e['time']}]  {e['text']}\n")
        self.hist_text.configure(state="disabled")

        # AI words tab
        self.words_box.configure(state="normal")
        self.words_box.delete("1.0", "end")
        for word, cnt in learner.top(20):
            self.words_box.insert("end", f"{cnt:>5}×  {word}\n")
        self.words_box.configure(state="disabled")

        # Style preview
        if hasattr(self, "preview"):
            fs = max(8, int(state["font_size"]) // 2)
            self.preview.configure(
                font=(state["font_family"], fs, "bold"),
                fg=state["font_color"], bg=state["bg_color"])

        # Engine status
        if hasattr(self, "eng_lbl"):
            m = state["model_size"] if model else "not loaded"
            d = "GPU" if (model and torch.cuda.is_available()) else "CPU"
            self.eng_lbl.configure(
                text=f"Model: {m}  |  {d}  |  Running: {running}",
                bg=T["card"], fg=T["fg"])

        # In-GUI waveform
        if hasattr(self, "gui_wave"):
            self._draw_gui_wave()

        self.root.after(80, self._refresh_ui)

    def _draw_gui_wave(self):
        c  = self.gui_wave
        T  = self.T
        cw = c.winfo_width()
        ch = c.winfo_height()
        if cw < 2:
            return
        c.delete("all")
        bars  = waveform_buf[-60:]
        n     = len(bars)
        if n == 0:
            return
        step  = cw / max(n, 1)
        mid   = ch // 2
        accent = T["accent"]
        for i, amp in enumerate(bars):
            x   = int(i * step)
            bh  = max(1, int(amp * (mid - 3)))
            alpha = min(1.0, amp * 2)
            def blend(a_hex, b_hex, t):
                ar, ag, ab = int(a_hex[1:3],16), int(a_hex[3:5],16), int(a_hex[5:7],16)
                br, bg, bb = int(b_hex[1:3],16), int(b_hex[3:5],16), int(b_hex[5:7],16)
                r = int(ar + (br-ar)*t); g = int(ag + (bg-ag)*t); b = int(ab + (bb-ab)*t)
                return f"#{r:02x}{g:02x}{b:02x}"
            col = blend(T["border"], accent, alpha)
            c.create_rectangle(
                x, mid - bh, x + max(1, int(step) - 1), mid + bh,
                fill=col, outline=""
            )

    def on_close(self):
        global running
        running = False
        save_config(state)
        stream_mgr.stop()
        self.root.destroy()


# ─────────────────────────────────────────────────────────────
# ENTRY
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    # App icon (place app_icon.ico next to this script)
    try:
        _icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_icon.ico")
        if os.path.exists(_icon_path):
            root.iconbitmap(_icon_path)
    except Exception:
        pass
    app  = Controller(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
