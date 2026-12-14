#!/usr/bin/env python3
"""
Nocturne Resonance — YouTube & Audio to Teacher Blueprint Engine
----------------------------------------------------------------
Extracts a singer's melody contour, octave-locked pitch, real H1-H2/H3
Chest / Mix / Head vertical register curtains, Hard Flip vs. Soft Blend
transitions, breath pauses, and word-level synced lyrics into a compact
`.nocturne.json` Teacher Blueprint.

Works out of the box with just `yt-dlp` + `ffmpeg` + `numpy`, and
automatically upgrades to studio-grade vocal isolation (`demucs`) and
word-level lyric alignment (`faster-whisper`) whenever installed.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

ProgressCb = Optional[Callable[[str, int, str], None]]

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}


def is_valid_youtube_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme not in ("http", "https"):
            return False
        host = (parsed.hostname or "").lower()
        return host in YOUTUBE_HOSTS
    except Exception:
        return False


def detect_capabilities() -> Dict[str, Any]:
    def has_mod(name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False

    return {
        "yt_dlp": bool(shutil.which("yt-dlp") or has_mod("yt_dlp")),
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "demucs": bool(shutil.which("demucs") or has_mod("demucs")),
        "faster_whisper": has_mod("faster_whisper"),
        "whisper": has_mod("whisper"),
    }


def _emit(cb: ProgressCb, stage: str, progress: int, message: str) -> None:
    if cb:
        cb(stage, progress, message)


def freq_to_midi(freq: float) -> float:
    return 69.0 + 12.0 * math.log2(max(1e-6, freq) / 440.0)


def midi_to_freq(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def format_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60}:{s % 60:02d}"


def _run_cmd(cmd: List[str], cwd: Optional[str] = None, timeout: int = 300) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-700:]
        raise RuntimeError(f"Command failed ({cmd[0]}): {err_tail}")
    return proc


def read_wav_mono(path: Path) -> Tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into float32 mono [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise RuntimeError(f"Unsupported WAV sample width: {sampwidth} bytes")
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sr


def convert_to_wav(
    src_path: Path,
    dst_path: Path,
    sr: int = 22050,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
    mono: bool = True,
    vocal_bandpass: bool = False,
) -> Path:
    """Convert any audio file to clean PCM WAV (using ffmpeg if available, else direct WAV copy/slice)."""
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        if start_sec > 0:
            cmd += ["-ss", f"{start_sec:.3f}"]
        cmd += ["-i", str(src_path)]
        if duration_sec and duration_sec > 0:
            cmd += ["-t", f"{duration_sec:.3f}"]
        if vocal_bandpass:
            # Gentle center-channel vocal focus + 75Hz-4800Hz speech/singing passband
            cmd += ["-af", "highpass=f=75,lowpass=f=4800"]
        if mono:
            cmd += ["-ac", "1"]
        cmd += ["-ar", str(sr), "-c:a", "pcm_s16le", str(dst_path)]
        _run_cmd(cmd)
        return dst_path

    # Pure-Python fallback when src_path is already WAV and ffmpeg isn't installed
    if src_path.suffix.lower() == ".wav":
        samples, orig_sr = read_wav_mono(src_path)
        s_idx = int(max(0.0, start_sec) * orig_sr)
        e_idx = int((start_sec + duration_sec) * orig_sr) if duration_sec else len(samples)
        sliced = samples[s_idx:min(len(samples), e_idx)]
        pcm = np.clip(sliced * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(dst_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(orig_sr)
            wf.writeframes(pcm.tobytes())
        return dst_path

    raise RuntimeError("ffmpeg is required to decode non-WAV audio files. Install ffmpeg and try again.")


def encode_mp3(src_wav: Path, dst_mp3: Path, bitrate: str = "128k") -> Optional[Path]:
    if not shutil.which("ffmpeg") or not src_wav.exists():
        return None
    try:
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src_wav), "-codec:a", "libmp3lame", "-b:a", bitrate, str(dst_mp3)
        ])
        return dst_mp3
    except Exception:
        return None


def download_youtube_audio(
    url: str,
    work_dir: Path,
    start_sec: float = 0.0,
    duration_sec: float = 45.0,
    progress_cb: ProgressCb = None,
) -> Dict[str, Any]:
    """Download audio + metadata + optional json3 captions from YouTube via yt-dlp."""
    if not is_valid_youtube_url(url):
        raise ValueError("Please provide a valid YouTube URL (youtube.com, youtu.be, or music.youtube.com).")

    yt_dlp_bin = shutil.which("yt-dlp")
    yt_cmd_prefix = [yt_dlp_bin] if yt_dlp_bin else [sys.executable, "-m", "yt_dlp"]

    cookies_browser = os.environ.get("NOCTURNE_YT_COOKIES_BROWSER", "").strip()
    cookies_file = os.environ.get("NOCTURNE_YT_COOKIES_FILE", "").strip()
    cookies_b64 = os.environ.get("NOCTURNE_YT_COOKIES_B64", "").strip()
    cookies_text = os.environ.get("NOCTURNE_YT_COOKIES_TEXT", "").strip()
    cookie_args: List[str] = []
    if cookies_file and Path(cookies_file).exists():
        cookie_args = ["--cookies", cookies_file]
    elif cookies_b64:
        tmp_ck = work_dir / "yt_cookies.txt"
        tmp_ck.write_bytes(base64.b64decode(cookies_b64))
        cookie_args = ["--cookies", str(tmp_ck)]
    elif cookies_text:
        tmp_ck = work_dir / "yt_cookies.txt"
        tmp_ck.write_text(cookies_text, encoding="utf-8")
        cookie_args = ["--cookies", str(tmp_ck)]
    elif cookies_browser:
        cookie_args = ["--cookies-from-browser", cookies_browser]

    _emit(progress_cb, "downloading", 10, "Fetching YouTube track info...")
    info_cmd = yt_cmd_prefix + [
        "--no-playlist",
        "--dump-single-json",
        "--no-warnings",
        *cookie_args,
        url,
    ]
    info_proc = _run_cmd(info_cmd, cwd=str(work_dir), timeout=90)
    info = json.loads(info_proc.stdout.strip().splitlines()[-1])

    title = (info.get("track") or info.get("title") or "YouTube Song").strip()
    artist = (info.get("artist") or info.get("uploader") or info.get("channel") or "").strip()
    total_dur = float(info.get("duration") or 0)
    thumbnail = info.get("thumbnail") or ""
    video_id = info.get("id") or ""

    # Clamp requested clip window cleanly inside video duration
    start_sec = max(0.0, float(start_sec))
    if total_dur > 5 and start_sec >= total_dur - 3:
        start_sec = max(0.0, total_dur - min(30.0, duration_sec))
    clip_dur = min(float(duration_sec), max(5.0, total_dur - start_sec)) if total_dur > 0 else float(duration_sec)
    end_sec = start_sec + clip_dur

    _emit(progress_cb, "downloading", 22, f"Downloading audio ({format_mmss(start_sec)} – {format_mmss(end_sec)})...")
    out_tpl = str(work_dir / "source.%(ext)s")
    dl_cmd = yt_cmd_prefix + [
        "--no-playlist",
        "--no-warnings",
        "-f", "bestaudio/best",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs", "en.*,en",
        "--sub-format", "json3",
        "-o", out_tpl,
        *cookie_args,
    ]
    if shutil.which("ffmpeg") and total_dur > clip_dur + 15:
        dl_cmd += ["--download-sections", f"*{start_sec:.2f}-{end_sec:.2f}"]
        downloaded_trimmed = True
    else:
        downloaded_trimmed = False
    dl_cmd.append(url)
    _run_cmd(dl_cmd, cwd=str(work_dir), timeout=180)

    # Locate downloaded audio file (ignore .json3 subtitle files)
    audio_files = [
        p for p in work_dir.iterdir()
        if p.name.startswith("source.") and p.suffix.lower() not in (".json3", ".vtt", ".srt", ".part", ".ytdl")
    ]
    if not audio_files:
        raise RuntimeError("yt-dlp finished but no audio file was produced.")
    raw_audio = audio_files[0]

    # Locate any downloaded json3 subtitle file
    sub_files = sorted(work_dir.glob("source*.json3"))
    subtitle_words = parse_youtube_json3_words(sub_files[0], start_sec, end_sec) if sub_files else []

    return {
        "audio_path": raw_audio,
        "title": title,
        "artist": artist,
        "thumbnail": thumbnail,
        "video_id": video_id,
        "url": url,
        "start_sec": start_sec,
        "duration_sec": clip_dur,
        "already_trimmed": downloaded_trimmed,
        "subtitle_words": subtitle_words,
    }


def parse_youtube_json3_words(sub_path: Path, clip_start: float, clip_end: float) -> List[Dict[str, Any]]:
    """Extract word-level timestamps from YouTube's json3 caption format (shifted relative to clip_start)."""
    try:
        data = json.loads(sub_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    words: List[Dict[str, Any]] = []
    for ev in data.get("events", []):
        t_base_ms = ev.get("tStartMs")
        if t_base_ms is None:
            continue
        segs = ev.get("segs") or []
        for seg in segs:
            txt = (seg.get("utf8") or "").replace("\n", " ").strip()
            if not txt or re.fullmatch(r"\[[^\]]+\]", txt):
                continue
            t_sec = (t_base_ms + float(seg.get("tOffsetMs") or 0)) / 1000.0
            # Split multi-word segments evenly if needed
            parts = [w.strip() for w in txt.split() if w.strip()]
            if not parts:
                continue
            ev_dur = max(0.25, float(ev.get("dDurationMs") or 400) / 1000.0)
            step = min(0.38, ev_dur / max(1, len(parts)))
            for idx, w in enumerate(parts):
                wt = t_sec + idx * step
                if clip_start - 0.2 <= wt <= clip_end + 0.2:
                    clean_w = re.sub(r"[^\w'’\-!?]", "", w)
                    if clean_w:
                        words.append({
                            "w": clean_w,
                            "t": max(0.0, wt - clip_start),
                            "end": max(0.05, wt - clip_start + step),
                        })
    return words


def isolate_vocals_demucs(
    stereo_wav: Path,
    work_dir: Path,
    progress_cb: ProgressCb = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Run Demucs two-stem vocal separation if installed. Returns (vocals_wav, instrumental_wav)."""
    caps = detect_capabilities()
    if not caps["demucs"]:
        return None, None

    _emit(progress_cb, "isolating_vocals", 42, "Isolating lead vocals from instruments (Demucs)...")
    out_dir = work_dir / "demucs_out"
    out_dir.mkdir(exist_ok=True)
    demucs_bin = shutil.which("demucs")
    cmd = ([demucs_bin] if demucs_bin else [sys.executable, "-m", "demucs"]) + [
        "--two-stems=vocals",
        "-n", os.environ.get("NOCTURNE_DEMUCS_MODEL", "htdemucs"),
        "-o", str(out_dir),
        str(stereo_wav),
    ]
    try:
        _run_cmd(cmd, cwd=str(work_dir), timeout=420)
    except Exception as exc:
        print(f"[BlueprintEngine] Demucs skipped due to error: {exc}", file=sys.stderr)
        return None, None

    vocals = next(out_dir.rglob("vocals.wav"), None)
    no_vocals = next(out_dir.rglob("no_vocals.wav"), None)
    return vocals, no_vocals


def transcribe_words_whisper(
    vocals_wav: Path,
    progress_cb: ProgressCb = None,
) -> List[Dict[str, Any]]:
    """Extract word-level timestamps directly from isolated vocals using faster-whisper or openai-whisper."""
    caps = detect_capabilities()
    if caps["faster_whisper"]:
        try:
            _emit(progress_cb, "syncing_lyrics", 64, "Aligning sung words to timeline (Whisper)...")
            from faster_whisper import WhisperModel  # type: ignore

            model_size = os.environ.get("NOCTURNE_WHISPER_MODEL", "small")
            device = os.environ.get("NOCTURNE_WHISPER_DEVICE", "cpu")
            model = WhisperModel(model_size, device=device, compute_type="int8")
            segments, _ = model.transcribe(
                str(vocals_wav),
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 220},
                beam_size=5,
                condition_on_previous_text=True,
                initial_prompt="Sung vocal song lyrics.",
            )
            words: List[Dict[str, Any]] = []
            for seg in segments:
                for w in getattr(seg, "words", []) or []:
                    txt = re.sub(r"[^\w'’\-!?]", "", (w.word or "").strip())
                    if txt:
                        words.append({"w": txt, "t": float(w.start), "end": float(w.end)})
            print(f"[BlueprintEngine] faster-whisper ({model_size}) aligned {len(words)} words", flush=True)
            return words
        except Exception as exc:
            print(f"[BlueprintEngine] faster-whisper skipped: {exc}", file=sys.stderr)

    if caps["whisper"]:
        try:
            _emit(progress_cb, "syncing_lyrics", 64, "Aligning sung words to timeline (Whisper)...")
            import whisper  # type: ignore

            model_size = os.environ.get("NOCTURNE_WHISPER_MODEL", "small")
            model = whisper.load_model(model_size)
            res = model.transcribe(str(vocals_wav), word_timestamps=True)
            words = []
            for seg in res.get("segments", []):
                for w in seg.get("words", []) or []:
                    txt = re.sub(r"[^\w'’\-!?]", "", (w.get("word") or "").strip())
                    if txt:
                        words.append({"w": txt, "t": float(w["start"]), "end": float(w["end"])})
            return words
        except Exception as exc:
            print(f"[BlueprintEngine] whisper skipped: {exc}", file=sys.stderr)

    return []


# =============================================================================
# Octave-Locked Multi-Candidate YIN + Harmonic-Comb Vocal DSP (Pure NumPy)
# =============================================================================

def _compute_yin_cmndf(frame: np.ndarray, sr: int) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    n = len(frame)
    half = n // 2
    min_lag = max(2, int(sr / 1050.0))
    max_lag = min(half - 2, int(sr / 65.0))

    # Fast FFT-based YIN difference function: d(tau) = E(x[0:half]) + E(x[tau:tau+half]) - 2*xcorr(tau)
    x0 = frame[:half].astype(np.float64)
    x_full = frame.astype(np.float64)
    fft_n = 1 << (n - 1).bit_length()
    if fft_n < n + half:
        fft_n <<= 1

    fx0 = np.fft.rfft(x0, n=fft_n)
    fxf = np.fft.rfft(x_full, n=fft_n)
    # Cross-correlation sum_{i=0}^{half-1} frame[i] * frame[i + tau]
    corr = np.fft.irfft(np.conj(fx0) * fxf, n=fft_n)[:max_lag + 1]

    sq = x_full * x_full
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    e0 = csum[half]
    taus = np.arange(0, max_lag + 1)
    e_tau = csum[taus + half] - csum[taus]
    diff = np.maximum(0.0, e0 + e_tau - 2.0 * corr)
    diff[0] = 0.0

    cmndf = np.ones(max_lag + 1, dtype=np.float64)
    run_sum = np.cumsum(diff[1:])
    nz = run_sum > 1e-12
    cmndf[1:][nz] = (diff[1:][nz] * np.arange(1, max_lag + 1)[nz]) / run_sum[nz]

    candidates: List[Dict[str, float]] = []
    for tau in range(min_lag + 1, max_lag - 1):
        v = cmndf[tau]
        if v < 0.58 and v <= cmndf[tau - 1] and v <= cmndf[tau + 1]:
            s0, s1, s2 = cmndf[tau - 1], v, cmndf[tau + 1]
            denom = 2.0 * s1 - s2 - s0
            shift = (s2 - s0) / (2.0 * denom) if abs(denom) > 1e-9 else 0.0
            r_tau = tau + max(-0.5, min(0.5, shift))
            candidates.append({"tau": float(tau), "freq": sr / r_tau, "val": float(v)})

    return cmndf, candidates


def _compute_harmonic_comb(f: float, mag_db: np.ndarray, bin_hz: float, avg_floor: float) -> float:
    if f < 65.0 or f > 1050.0:
        return -999.0
    max_bin = len(mag_db) - 3

    def interp_db(hz: float) -> float:
        b = hz / bin_hz
        i0 = int(math.floor(b))
        if i0 < 1 or i0 >= max_bin - 1:
            return -110.0
        frac = b - i0
        return float(mag_db[i0] * (1.0 - frac) + mag_db[i0 + 1] * frac)

    def peak_db(hz: float, tol: float = 0.35) -> float:
        c = interp_db(hz)
        if tol <= 0:
            return c
        return max(c, interp_db(hz - tol * bin_hz), interp_db(hz + tol * bin_hz))

    weights = (1.05, 1.0, 0.90, 0.72, 0.55)
    h = [0.0] * 5
    harm_sum = 0.0
    odd_sum = 0.0
    even_sum = 0.0
    for k in range(1, 6):
        hz = f * k
        if hz > 3600.0:
            break
        prom = max(0.0, peak_db(hz, 0.85 if k >= 4 else 0.35) - avg_floor)
        h[k - 1] = prom
        harm_sum += prom * weights[k - 1]
        if k % 2 == 1:
            odd_sum += prom
        else:
            even_sum += prom

    inter_penalty = 0.0
    for mult, w in ((0.5, 0.95), (1.5, 1.15), (2.5, 0.95), (3.5, 0.65)):
        hz = f * mult
        if hz < 65.0 or hz > 3200.0:
            continue
        prom = max(0.0, peak_db(hz, 0.15 if f < 105.0 else 0.45) - avg_floor)
        if prom > 6.5:
            inter_penalty += (prom - 4.5) * w

    sub_penalty = 0.0
    if even_sum > 14.0 and odd_sum < even_sum * 0.34:
        sub_penalty = (even_sum * 0.42 - odd_sum) * 1.45

    if not (h[0] > 6.0 or (h[1] > 10.0 and h[2] > 9.0)):
        return -50.0

    return harm_sum - inter_penalty - sub_penalty


def _exact_harmonic_db(frame: np.ndarray, sr: int, freq: float, window: np.ndarray) -> float:
    """Exact single-frequency DFT magnitude in dB (equivalent to windowed Goertzel)."""
    if freq <= 0 or freq >= sr * 0.49:
        return -110.0
    n = len(frame)
    w = 2.0 * math.pi * freq / sr
    t = np.arange(n, dtype=np.float64)
    x = frame * window
    re = float(np.dot(x, np.cos(w * t)))
    im = float(np.dot(x, np.sin(w * t)))
    mag = math.hypot(re, im) / max(1, n)
    return 20.0 * math.log10(max(1e-7, mag))


_SHEET_NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
_MAJOR_SCALE_PCS = {0, 2, 4, 5, 7, 9, 11}
_MINOR_SCALE_PCS = {0, 2, 3, 5, 7, 8, 10}


def detect_key_and_scale(notes: List[Dict[str, Any]]) -> Tuple[str, set]:
    """Krumhansl-Schmuckler duration-weighted key & diatonic scale detector."""
    hist = np.zeros(12, dtype=np.float64)
    for n in notes:
        if n.get("d", 0.0) >= 0.14:
            hist[int(round(n["m"])) % 12] += float(n["d"])
    if float(hist.sum()) <= 0.0:
        return "C Major", set(range(12))
    hist = hist / float(hist.sum())
    best_r = -9.0
    best_name = "C Major"
    best_scale = set(_MAJOR_SCALE_PCS)
    for root in range(12):
        rot = np.roll(hist, -root)
        r_maj = float(np.corrcoef(rot, _KS_MAJOR)[0, 1])
        if r_maj > best_r:
            best_r = r_maj
            best_name = f"{_SHEET_NOTE_NAMES[root]} Major"
            best_scale = {(root + s) % 12 for s in _MAJOR_SCALE_PCS}
        r_min = float(np.corrcoef(rot, _KS_MINOR)[0, 1])
        if r_min > best_r:
            best_r = r_min
            best_name = f"{_SHEET_NOTE_NAMES[root]} Minor"
            best_scale = {(root + s) % 12 for s in _MINOR_SCALE_PCS}
    return best_name, best_scale


def extract_sheet_music_bars(
    raw_notes: List[Dict[str, Any]],
    breath_list: List[float],
    bpm_val: float,
    beat_off: float,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Reverse-engineer clean, readable Sheet Music bars from a raw vocal pitch contour:
      1. Krumhansl-Schmuckler key & scale detection + micro-tuning calibration
      2. Viterbi HMM note-level decoding (20ms frame grid) with note-switch commitment cost
         & diatonic scale prior (eliminates scoops, vibrato flips, and release drops)
      3. Adaptive minimum musical note duration & scoop absorption
      4. Strict beat-grid rhythmic quantization (1/8th note at >=90 BPM, 1/16th on slow ballads)
      5. Word-onset re-articulation for repeated same-pitch lyrics without splitting vibrato
    """
    if not raw_notes:
        return [], "C Major"

    key_name, scale_pcs = detect_key_and_scale(raw_notes)
    bpm_clamped = max(55.0, min(190.0, float(bpm_val or 120.0)))
    beat_sec = 60.0 / bpm_clamped
    grid_sec = beat_sec * 0.25 if bpm_clamped < 90.0 else beat_sec * 0.5
    min_note_sec = max(0.175, grid_sec * 0.92)

    fracs = [n["m"] - round(n["m"]) for n in raw_notes if n.get("d", 0.0) >= 0.22]
    tuning_off = float(np.median(fracs)) if fracs else 0.0
    if abs(tuning_off) > 0.35:
        tuning_off = 0.0

    def has_breath_between(t_a: float, t_b: float) -> bool:
        for bt in breath_list:
            if t_a - 0.04 <= bt <= t_b + 0.04:
                return True
        return False

    # 1. Group raw notes into contiguous voiced phrases (break on pause >= 0.14s or breath)
    groups: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for n in raw_notes:
        if not cur:
            cur = [n]
            continue
        prev = cur[-1]
        prev_end = prev["t"] + prev["d"]
        if (n["t"] - prev_end) >= 0.14 or has_breath_between(prev_end, n["t"]):
            groups.append(cur)
            cur = [n]
        else:
            cur.append(n)
    if cur:
        groups.append(cur)

    # 2. Viterbi HMM Decoding on 20ms frame grid inside each voiced phrase
    dt = 0.020
    decoded: List[Dict[str, Any]] = []
    word_onsets = [float(n["t"]) for n in raw_notes if (n.get("syl") or n.get("w"))]

    for grp in groups:
        t0 = float(grp[0]["t"])
        t1 = max(float(n["t"]) + float(n["d"]) for n in grp)
        dur = t1 - t0
        if dur < 0.13:
            continue
        n_frames = max(2, int(round(dur / dt)))
        obs_m = np.full(n_frames, np.nan, dtype=np.float64)
        word_frames = set()
        for n in grp:
            i0 = max(0, int(round((float(n["t"]) - t0) / dt)))
            i1 = min(n_frames, max(i0 + 1, int(round((float(n["t"]) + float(n["d"]) - t0) / dt))))
            obs_m[i0:i1] = float(n["m"]) - tuning_off
            if n.get("syl") or n.get("w"):
                word_frames.add(i0)
        valid = np.where(~np.isnan(obs_m))[0]
        if len(valid) == 0:
            continue
        for i in range(n_frames):
            if np.isnan(obs_m[i]):
                obs_m[i] = obs_m[valid[int(np.argmin(np.abs(valid - i)))]]

        lo_p = int(math.floor(float(np.min(obs_m)))) - 1
        hi_p = int(math.ceil(float(np.max(obs_m)))) + 1
        states = list(range(lo_p, hi_p + 1))
        n_states = len(states)
        dp = np.zeros((n_frames, n_states), dtype=np.float64)
        back = np.zeros((n_frames, n_states), dtype=np.int32)

        base_switch_cost = 7.2
        word_switch_cost = 3.2
        scale_pen = np.array([0.0 if (p % 12) in scale_pcs else 0.62 for p in states], dtype=np.float64)
        states_arr = np.array(states, dtype=np.float64)

        diff0 = np.abs(obs_m[0] - states_arr)
        dp[0] = np.minimum(diff0 ** 2, 16.0) + scale_pen

        for t in range(1, n_frames):
            diff = np.abs(obs_m[t] - states_arr)
            emit = np.where(diff <= 1.2, diff ** 2, 1.44 + 2.4 * (diff - 1.2)) + scale_pen
            sw = word_switch_cost if (t in word_frames or (t - 1) in word_frames) else base_switch_cost
            prev_row = dp[t - 1]
            best_prev_idx = int(np.argmin(prev_row))
            best_prev_val = float(prev_row[best_prev_idx])
            for s in range(n_states):
                stay_val = float(prev_row[s])
                jump_val = best_prev_val + sw
                if stay_val <= jump_val:
                    dp[t, s] = stay_val + float(emit[s])
                    back[t, s] = s
                else:
                    dp[t, s] = jump_val + float(emit[s])
                    back[t, s] = best_prev_idx

        path = np.zeros(n_frames, dtype=np.int32)
        path[-1] = int(np.argmin(dp[-1]))
        for t in range(n_frames - 2, -1, -1):
            path[t] = back[t + 1, path[t + 1]]

        run_s = 0
        for t in range(1, n_frames + 1):
            if t == n_frames or path[t] != path[run_s]:
                nt0 = t0 + run_s * dt
                nt1 = t0 + t * dt
                has_w = any(run_s <= wf < t for wf in word_frames)
                decoded.append({"t": nt0, "d": nt1 - nt0, "m": states[int(path[run_s])], "has_w": has_w})
                run_s = t

    # 3. Minimum Musical Note Duration & Scoop Absorption
    cleaned: List[Dict[str, Any]] = []
    for i, b in enumerate(decoded):
        if b["d"] < min_note_sec * 0.82:
            prev_b = cleaned[-1] if cleaned else None
            next_b = decoded[i + 1] if i + 1 < len(decoded) else None
            gap_prev = (b["t"] - (prev_b["t"] + prev_b["d"])) if prev_b else 99.0
            gap_next = (next_b["t"] - (b["t"] + b["d"])) if next_b else 99.0
            if gap_next <= 0.10 and next_b and (gap_prev > 0.10 or abs(b["m"] - next_b["m"]) <= abs(b["m"] - prev_b["m"])):
                next_b["d"] = (next_b["t"] + next_b["d"]) - b["t"]
                next_b["t"] = b["t"]
                next_b["has_w"] = next_b["has_w"] or b["has_w"]
                continue
            elif gap_prev <= 0.10 and prev_b:
                prev_b["d"] = (b["t"] + b["d"]) - prev_b["t"]
                continue
            else:
                if not b["has_w"] or b["d"] < 0.13:
                    continue
        if cleaned and cleaned[-1]["m"] == b["m"] and (b["t"] - (cleaned[-1]["t"] + cleaned[-1]["d"])) <= 0.11 and not has_breath_between(cleaned[-1]["t"] + cleaned[-1]["d"], b["t"]):
            cleaned[-1]["d"] = (b["t"] + b["d"]) - cleaned[-1]["t"]
            continue
        cleaned.append(dict(b))

    # 4. Strict Beat-Grid Rhythmic Quantization
    quantized: List[Dict[str, Any]] = []
    for b in cleaned:
        raw_start = b["t"]
        raw_end = b["t"] + b["d"]
        q_start = max(0.0, beat_off + round((raw_start - beat_off) / grid_sec) * grid_sec)
        q_end = max(q_start + grid_sec, beat_off + round((raw_end - beat_off) / grid_sec) * grid_sec)
        q_dur = max(grid_sec, q_end - q_start)

        if quantized:
            prev = quantized[-1]
            prev_end = prev["t"] + prev["d"]
            if q_start < prev_end - 0.005:
                if prev["m"] == b["m"] and not has_breath_between(prev_end - 0.04, q_start + 0.04):
                    prev["d"] = round(max(prev["d"], q_end - prev["t"]), 3)
                    continue
                if abs(q_start - prev["t"]) < grid_sec * 0.4:
                    if q_dur > prev["d"]:
                        prev["m"] = int(b["m"])
                        prev["d"] = round(q_dur, 3)
                    continue
                prev["d"] = round(max(grid_sec * 0.85, q_start - prev["t"] - 0.025), 3)
            elif q_start - prev_end < 0.025:
                prev["d"] = round(max(grid_sec * 0.85, q_start - prev["t"] - 0.025), 3)

        for bt in breath_list:
            if q_start < bt < q_start + q_dur:
                if bt - q_start >= grid_sec * 0.8:
                    q_dur = max(grid_sec * 0.8, bt - q_start - 0.04)
                break

        quantized.append({"t": round(q_start, 3), "d": round(q_dur, 3), "m": int(b["m"])})

    # 5. Sheet-Music Word-Onset Re-Articulation for repeated same-pitch lyrics
    articulated: List[Dict[str, Any]] = []
    for bar in quantized:
        b0 = bar["t"]
        b1 = bar["t"] + bar["d"]
        if bar["d"] < grid_sec * 1.9:
            articulated.append(bar)
            continue
        splits: List[float] = []
        for wt in word_onsets:
            if b0 + grid_sec * 0.6 <= wt <= b1 - grid_sec * 0.6:
                qw = beat_off + round((wt - beat_off) / grid_sec) * grid_sec
                if qw >= b0 + grid_sec * 0.9 and qw <= b1 - grid_sec * 0.9:
                    if not splits or qw - splits[-1] >= grid_sec * 0.9:
                        splits.append(round(qw, 3))
        if not splits:
            articulated.append(bar)
            continue
        pts = [b0] + splits + [b1]
        for k in range(len(pts) - 1):
            st = pts[k]
            en = pts[k + 1]
            gap = 0.026 if k < len(pts) - 2 else 0.0
            articulated.append({"t": round(st, 3), "d": round(max(grid_sec * 0.82, en - st - gap), 3), "m": bar["m"]})

    # 6. Word-ID Tagging (connects same-word melismas cleanly, breaks crisply on every new word!)
    word_events: List[Tuple[float, str, int]] = []
    cur_wid = 0
    prev_hyphen = False
    for n in raw_notes:
        txt = str(n.get("syl") or n.get("w") or "").strip()
        if not txt:
            continue
        if not prev_hyphen:
            cur_wid += 1
        word_events.append((float(n["t"]), txt, cur_wid))
        prev_hyphen = txt.endswith("-")

    # Map each word onset to its closest Sheet Music bar onset (within ±1.25 grid_sec)
    bar_wids: List[Optional[int]] = [None] * len(articulated)
    bar_words: List[Optional[str]] = [None] * len(articulated)
    for wt, txt, wid in word_events:
        best_i = -1
        best_dist = grid_sec * 1.25
        for i, bar in enumerate(articulated):
            dist = abs(bar["t"] - wt)
            # Prefer a bar that doesn't already own a different word onset
            if bar_words[i] is not None:
                dist += grid_sec * 0.45
            if dist < best_dist:
                best_dist = dist
                best_i = i
        if best_i >= 0 and bar_words[best_i] is None:
            bar_wids[best_i] = wid
            bar_words[best_i] = txt

    # Propagate same wordId onto melisma/continuation bars (no new word, no breath, close in time <= 0.16s)
    last_wid: Optional[int] = None
    for i, bar in enumerate(articulated):
        if bar_wids[i] is not None:
            last_wid = bar_wids[i]
        elif i > 0 and last_wid is not None:
            prev = articulated[i - 1]
            gap = bar["t"] - (prev["t"] + prev["d"])
            if gap <= 0.16 and not has_breath_between(prev["t"] + prev["d"], bar["t"]):
                bar_wids[i] = last_wid
            else:
                last_wid = None

    # Attach wid / w and guarantee crisp visual separation before every NEW word vs tight link on SAME word
    for i, bar in enumerate(articulated):
        if bar_wids[i] is not None:
            bar["wid"] = int(bar_wids[i])
        if bar_words[i] is not None:
            bar["w"] = bar_words[i]
        if i > 0:
            prev = articulated[i - 1]
            same_word = (
                prev.get("wid") is not None
                and bar.get("wid") is not None
                and prev.get("wid") == bar.get("wid")
            )
            if not same_word:
                # Guarantee a crisp >= 44ms visual break before a different word starts!
                max_prev_end = bar["t"] - 0.044
                if prev["t"] + prev["d"] > max_prev_end:
                    prev["d"] = round(max(grid_sec * 0.65, max_prev_end - prev["t"]), 3)

    return articulated, key_name


def refine_beat_grid_with_words(
    raw_notes: List[Dict[str, Any]],
    bpm_val: float,
    beat_off: float,
    beats_per_bar: int = 4,
) -> Tuple[float, float]:
    """Refine beat phase & downbeat offset so beats and barlines lock onto vocal word & pitch accents."""
    if not raw_notes:
        return bpm_val, beat_off
    onsets = [
        (float(n["t"]), 1.65 if (n.get("syl") or n.get("w")) else 0.75)
        for n in raw_notes
        if (n.get("syl") or n.get("w") or float(n.get("d", 0.0)) >= 0.28)
    ]
    if len(onsets) < 6:
        return bpm_val, beat_off

    bpm = max(55.0, min(190.0, float(bpm_val or 120.0)))
    bp_sec = 60.0 / bpm
    best_off = beat_off % bp_sec
    best_sc = -1.0
    for step in range(48):
        off = (step / 48.0) * bp_sec
        sc = 0.0
        for t, wt in onsets:
            p1 = ((t - off) / bp_sec) % 1.0
            d1 = min(p1, 1.0 - p1)
            p2 = ((t - off) / (bp_sec * 0.5)) % 1.0
            d2 = min(p2, 1.0 - p2)
            if d1 < 0.16:
                sc += wt * (1.0 - d1 / 0.16) * 1.45
            elif d2 < 0.16:
                sc += wt * (1.0 - d2 / 0.16) * 0.80
        if sc > best_sc:
            best_sc = sc
            best_off = off

    # Pick which beat in the bar (0..beats_per_bar-1) carries the strongest accented downbeats
    bpb = max(2, int(beats_per_bar))
    bar_scores = [0.0] * bpb
    for n in raw_notes:
        if not (n.get("syl") or n.get("w") or float(n.get("d", 0.0)) >= 0.35):
            continue
        b_idx = int(round((float(n["t"]) - best_off) / bp_sec))
        wt = 1.8 if float(n.get("d", 0.0)) >= 0.38 else 1.0
        bar_scores[b_idx % bpb] += wt
    best_downbeat = int(np.argmax(bar_scores))
    aligned_off = round((best_off + best_downbeat * bp_sec) % (bp_sec * bpb), 4)
    return round(bpm, 2), aligned_off


def analyze_vocals_to_blueprint(
    vocals_wav: Path,
    title: str,
    subtitle_prefix: str = "YouTube Blueprint",
    words: Optional[List[Dict[str, Any]]] = None,
    user_bridge_midi: float = 64.0,
    source_meta: Optional[Dict[str, Any]] = None,
    progress_cb: ProgressCb = None,
) -> Dict[str, Any]:
    """Analyze a vocal WAV file and return a Nocturne Resonance Teacher Blueprint JSON object."""
    _emit(progress_cb, "analyzing_voice", 76, "Measuring octave-locked pitch, H1-H2 register weight & breaths...")

    samples, sr = read_wav_mono(vocals_wav)
    if len(samples) < sr // 4:
        raise RuntimeError("Audio clip is too short to analyze.")

    # Normalize loudness cleanly
    peak = float(np.max(np.abs(samples)))
    if peak > 1e-4:
        samples = samples * (0.85 / peak)

    hop = max(256, int(round(sr * 0.055)))  # ~55ms frame step
    win_len = 1 << int(math.floor(math.log2(max(1024, sr * 0.085))))
    win_len = min(4096, max(2048, win_len))
    blackman = np.blackman(win_len).astype(np.float64)
    bin_hz = sr / float(win_len)

    b_lo = max(2, int(80.0 / bin_hz))
    b_hi = min(win_len // 2 - 2, int(2800.0 / bin_hz))

    frames: List[Dict[str, Any]] = []
    midi_vals: List[float] = []
    tilt_vals: List[float] = []
    prev_midi: Optional[float] = None

    total_samples = len(samples)
    # Compute adaptive vocal-vs-reverb RMS gate so hall reverb tails never scribble across silent breath pauses!
    all_rms = [
        float(np.sqrt(np.mean(samples[p:p + win_len] ** 2)))
        for p in range(0, total_samples - win_len, hop * 2)
    ]
    p85_rms = float(np.percentile(all_rms, 85)) if all_rms else 0.12
    rms_gate = max(0.022, min(0.065, p85_rms * 0.085))

    for pos in range(0, total_samples - win_len, hop):
        sl = samples[pos:pos + win_len]
        t_sec = pos / float(sr)
        rms = float(np.sqrt(np.mean(sl * sl)))
        if rms < rms_gate:
            frames.append({"t": t_sec, "voiced": False, "midi": None, "tilt": 0.0, "rms": rms})
            prev_midi = None
            continue

        cmndf, cands = _compute_yin_cmndf(sl, sr)
        spec = np.abs(np.fft.rfft(sl * blackman)) / float(win_len)
        mag_db = 20.0 * np.log10(np.maximum(1e-6, spec))
        avg_floor = float(np.mean(mag_db[b_lo:b_hi:2])) if b_hi > b_lo else -80.0

        # Build deduplicated candidate frequencies + octave neighbors
        cand_freqs: List[float] = []

        def add_f(f: float) -> None:
            if not math.isfinite(f) or f < 75.0 or f > 1000.0:
                return
            m = freq_to_midi(f)
            if not any(abs(freq_to_midi(ef) - m) < 0.35 for ef in cand_freqs):
                cand_freqs.append(f)

        for c in sorted(cands, key=lambda x: x["val"])[:6]:
            add_f(c["freq"])
            add_f(c["freq"] * 0.5)
            add_f(c["freq"] * 2.0)

        best = None
        for f in cand_freqs:
            m = freq_to_midi(f)
            comb = _compute_harmonic_comb(f, mag_db, bin_hz, avg_floor)
            lag = int(round(sr / f))
            if 2 <= lag < len(cmndf) - 1:
                lo_k = max(2, lag - 2)
                hi_k = min(len(cmndf) - 1, lag + 2)
                y_clr = max(0.0, min(1.0, 1.0 - float(np.min(cmndf[lo_k:hi_k + 1]))))
            else:
                y_clr = 0.1

            score = comb + y_clr * 28.0
            if prev_midi is not None:
                dist = abs(m - prev_midi)
                if dist <= 3.5:
                    score += 13.0 - dist * 1.4
                elif dist <= 7.5:
                    score += 6.0 - (dist - 3.5) * 1.2
                else:
                    near_oct = abs(dist - 12.0) < 2.4 or abs(dist - 24.0) < 2.8
                    score -= 18.0 if near_oct else min(14.0, dist * 0.9)

            if best is None or score > best["score"]:
                best = {"freq": f, "midi": m, "score": score, "comb": comb, "clarity": y_clr}

        if best and (best["comb"] >= 14.5 or best["clarity"] >= 0.64):
            f_win = best["freq"]
            # Sub-sample refine from nearest YIN candidate
            for c in cands:
                if abs(freq_to_midi(c["freq"]) - best["midi"]) < 0.45:
                    f_win = c["freq"]
                    break
            m_win = freq_to_midi(f_win)
            h1 = _exact_harmonic_db(sl, sr, f_win, blackman)
            h2 = _exact_harmonic_db(sl, sr, f_win * 2.0, blackman)
            h3 = _exact_harmonic_db(sl, sr, f_win * 3.0, blackman)
            tilt = h1 - (h2 * 0.6 + h3 * 0.4)
            frames.append({
                "t": t_sec,
                "voiced": True,
                "midi": m_win,
                "tilt": tilt,
                "rms": rms,
                "clarity": best["clarity"],
            })
            midi_vals.append(m_win)
            tilt_vals.append(tilt)
            prev_midi = m_win
        else:
            frames.append({"t": t_sec, "voiced": False, "midi": None, "tilt": 0.0, "rms": rms})

    # Clean up messy downloaded filenames like "Frozen_-_Let_It_Go_(mp3.pm)" -> "Frozen - Let It Go"
    title = re.sub(r"\s*\((?:mp3\.pm|official[^)]*|audio|lyrics?|hd|hq|320kbps)\)", "", title, flags=re.IGNORECASE)
    title = re.sub(r"_+", " ", title)
    title = re.sub(r"\s{2,}", " ", title).strip(" -_") or "Teacher Blueprint"

    # Drop isolated 1-frame voiced blips floating inside silence (reverb/consonant ticks!)
    for i in range(1, len(frames) - 1):
        if frames[i]["voiced"] and not frames[i - 1]["voiced"] and not frames[i + 1]["voiced"]:
            frames[i]["voiced"] = False
            frames[i]["midi"] = None

    # 5-frame outlier pitch filter on voiced frames to eliminate 1-frame consonant / vocal-fry blips
    voiced_indices = [idx for idx, fr in enumerate(frames) if fr["voiced"]]
    for vi, idx in enumerate(voiced_indices):
        neigh = [frames[voiced_indices[k]]["midi"] for k in range(max(0, vi - 2), min(len(voiced_indices), vi + 3)) if k != vi]
        if len(neigh) >= 2:
            med = sorted(neigh)[len(neigh) // 2]
            if abs(frames[idx]["midi"] - med) > 4.5:
                frames[idx]["midi"] = med

    midi_vals = [fr["midi"] for fr in frames if fr["voiced"] and fr["midi"] is not None]
    if len(midi_vals) < 5:
        raise RuntimeError("Could not detect clear singing vocals in this clip. Try a chorus timestamp where the singer is clearly audible.")

    _emit(progress_cb, "analyzing_voice", 88, "Building Chest / Mix / Head curtains & phrase loops...")

    arr_m = np.array(midi_vals, dtype=np.float64)
    arr_t = np.array(tilt_vals, dtype=np.float64)
    m_lo = float(np.percentile(arr_m, 15))
    m_hi = float(np.percentile(arr_m, 88))
    m_span = max(4.0, m_hi - m_lo)
    t_lo = float(np.percentile(arr_t, 22))
    t_hi = float(np.percentile(arr_t, 78))
    t_span = max(4.0, t_hi - t_lo)

    for fr in frames:
        if not fr["voiced"]:
            fr["head_score"] = None
            fr["reg"] = None
            continue
        p_norm = max(0.0, min(1.0, (fr["midi"] - m_lo) / m_span))
        t_norm = max(0.0, min(1.0, (fr["tilt"] - t_lo) / t_span))
        # Balanced tessitura + vocal-weight spectral tilt
        fr["head_score"] = t_norm * 0.45 + p_norm * 0.55

    # Musical 15-frame (~0.82s) moving average on head_score so consonants never cause flickering micro-curtains!
    for idx, fr in enumerate(frames):
        if not fr["voiced"]:
            continue
        vals = [frames[k]["head_score"] for k in range(max(0, idx - 7), min(len(frames), idx + 8)) if frames[k].get("head_score") is not None]
        avg_hs = sum(vals) / len(vals) if vals else fr["head_score"]
        fr["smooth_hs"] = avg_hs
        fr["reg"] = "chest" if avg_hs < 0.36 else ("head" if avg_hs > 0.65 else "mix")

    # Extract clean musical notes (merging vibrato wobbles cleanly, NEVER overlapping next note!), breaths & curtains
    notes: List[Dict[str, Any]] = []
    note_pitch_acc: List[List[float]] = []
    breaths: List[float] = []
    strips: List[Dict[str, Any]] = []
    silence_start: Optional[float] = None
    had_voice = False
    last_voiced: Optional[Dict[str, Any]] = None
    transition_midis: List[float] = []
    frame_step_sec = hop / float(sr)

    for fr in frames:
        if not fr["voiced"]:
            if had_voice and silence_start is None:
                silence_start = fr["t"]
            continue

        if silence_start is not None:
            gap = fr["t"] - silence_start
            if 0.22 <= gap <= 2.6:
                breaths.append(round(silence_start + gap * 0.55, 3))
            silence_start = None
        elif not had_voice and fr["t"] > 0.18:
            breaths.append(round(max(0.08, fr["t"] - 0.22), 3))
        had_voice = True

        # Merge sustained vibrato frames within ±0.85 st into ONE steady musical note!
        if notes and abs(notes[-1]["m"] - fr["midi"]) <= 0.85 and (fr["t"] - (notes[-1]["t"] + notes[-1]["d"])) <= frame_step_sec * 1.35:
            note_pitch_acc[-1].append(fr["midi"])
            med_m = sorted(note_pitch_acc[-1])[len(note_pitch_acc[-1]) // 2]
            notes[-1]["m"] = round(med_m * 2.0) / 2.0  # crisp 0.5-semitone musical center
            notes[-1]["d"] = round((fr["t"] - notes[-1]["t"]) + frame_step_sec * 0.92, 3)
        else:
            # Clamp previous note so it NEVER overlaps into this new note
            if notes and notes[-1]["t"] + notes[-1]["d"] > fr["t"] - 0.015:
                notes[-1]["d"] = round(max(0.05, fr["t"] - notes[-1]["t"] - 0.015), 3)
            q_midi = round(fr["midi"] * 2.0) / 2.0
            notes.append({"t": round(fr["t"], 3), "d": round(frame_step_sec * 0.92, 3), "m": q_midi})
            note_pitch_acc.append([fr["midi"]])

        if strips and strips[-1]["reg"] == fr["reg"] and (fr["t"] - strips[-1]["end"]) <= 0.65:
            strips[-1]["end"] = round(fr["t"] + 0.065, 3)
        else:
            edge = "soft"
            if last_voiced and strips and strips[-1]["reg"] != fr["reg"]:
                d_tilt = abs(fr["tilt"] - last_voiced["tilt"])
                d_pitch = abs(fr["midi"] - last_voiced["midi"])
                if d_tilt >= 6.5 or d_pitch >= 4.0:
                    edge = "hard"
                transition_midis.append((fr["midi"] + last_voiced["midi"]) * 0.5)
            strips.append({
                "start": round(fr["t"], 3),
                "end": round(fr["t"] + 0.065, 3),
                "reg": fr["reg"],
                "edge": edge,
            })
        last_voiced = fr

    # Drop tiny transient pitch spikes (< 0.12s long jumping > 2.5 st away from both neighbors)
    cleaned_notes: List[Dict[str, Any]] = []
    for idx, n in enumerate(notes):
        if n["d"] < 0.12 and 0 < idx < len(notes) - 1:
            prev_m, next_m = notes[idx - 1]["m"], notes[idx + 1]["m"]
            if abs(n["m"] - prev_m) > 2.5 and abs(n["m"] - next_m) > 2.5:
                continue
        cleaned_notes.append(n)
    notes = cleaned_notes

    # Absorb any micro-curtain shorter than 0.75s into its neighbor so curtains stay calm, bold & singable!
    if len(strips) > 1:
        merged_strips: List[Dict[str, Any]] = []
        for st in strips:
            dur_st = st["end"] - st["start"]
            if merged_strips and (st["reg"] == merged_strips[-1]["reg"] or dur_st < 0.75):
                merged_strips[-1]["end"] = max(merged_strips[-1]["end"], st["end"])
            else:
                merged_strips.append(dict(st))
        # Second pass coalesce adjacent matching registers
        clean_strips: List[Dict[str, Any]] = []
        for st in merged_strips:
            if clean_strips and clean_strips[-1]["reg"] == st["reg"]:
                clean_strips[-1]["end"] = max(clean_strips[-1]["end"], st["end"])
            else:
                clean_strips.append(st)
        strips = clean_strips

    hard_flips = sum(1 for idx in range(1, len(strips)) if strips[idx]["edge"] == "hard")

    # Map word-level synced lyrics onto the nearest sung notes (splitting sustained notes when multiple words share one pitch!)
    synced_words = words or []
    if synced_words and notes:
        for wobj in synced_words:
            wt = float(wobj["t"])
            for idx, n in enumerate(notes):
                n_end = n["t"] + n["d"]
                if n["t"] + 0.22 < wt < n_end - 0.14:
                    first_d = round(wt - n["t"] - 0.02, 3)
                    rem_d = round(n_end - wt, 3)
                    if first_d >= 0.12 and rem_d >= 0.12:
                        n["d"] = first_d
                        notes.insert(idx + 1, {"t": round(wt, 3), "d": rem_d, "m": n["m"]})
                    break

        used_note_indices = set()
        for wobj in synced_words:
            wt = float(wobj["t"])
            best_idx = None
            best_dist = 0.65
            for idx, n in enumerate(notes):
                if idx in used_note_indices:
                    continue
                dist = abs(n["t"] - wt)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None:
                notes[best_idx]["syl"] = wobj["w"]
                notes[best_idx]["w"] = wobj["w"]
                used_note_indices.add(best_idx)

    # Auto-align singer's break to the user's personal break
    if transition_midis:
        orig_break = sorted(transition_midis)[len(transition_midis) // 2]
    else:
        orig_break = m_lo + m_span * 0.60
    suggested_shift = max(-12, min(12, int(round(user_bridge_midi - orig_break))))

    total_dur = len(samples) / float(sr)
    # Start Phrase 1 right before the first actual sung note (skipping long silent piano intros!)
    vocal_start = round(max(0.0, notes[0]["t"] - 0.55), 2) if notes else 0.0

    # Smart phrase splitting on natural breath gaps (target ~6–10s phrases)
    boundaries = [vocal_start]
    for bt in breaths:
        if bt > vocal_start + 5.0 and bt - boundaries[-1] >= 5.2 and total_dur - bt >= 2.8:
            boundaries.append(bt)
    # Split any overly long phrase (> 11s) cleanly
    refined_bounds = [vocal_start]
    for b in boundaries[1:] + [total_dur]:
        while b - refined_bounds[-1] > 11.0:
            refined_bounds.append(round(refined_bounds[-1] + 8.0, 2))
        if b - refined_bounds[-1] >= 1.5 or len(refined_bounds) == 1:
            refined_bounds.append(round(b, 2))
        else:
            refined_bounds[-1] = round(b, 2)

    phrases: List[Dict[str, Any]] = []
    for p_idx in range(len(refined_bounds) - 1):
        s = refined_bounds[p_idx]
        e = refined_bounds[p_idx + 1]
        p_notes = [n for n in notes if s <= n["t"] < e]
        if not p_notes:
            continue  # Skip completely empty instrumental interludes
        p_strips = [
            {
                "start": round(max(s, st["start"]), 3),
                "end": round(min(e, st["end"]), 3),
                "reg": st["reg"],
                "edge": st["edge"],
            }
            for st in strips
            if st["end"] > s and st["start"] < e
        ]
        p_breaths = [bt for bt in breaths if s <= bt < e]
        p_words = [n["w"] for n in p_notes if n.get("w")]
        if not p_words and synced_words:
            p_words = [w["w"] for w in synced_words if s <= float(w["t"]) < e]
        lyric_line = " ".join(p_words).strip() if p_words else f"{title} · Part {len(phrases) + 1} ({format_mmss(s)} – {format_mmss(e)})"
        phrases.append({
            "lyric": lyric_line,
            "next": "",
            "start": round(s, 3),
            "end": round(e, 3),
            "breathAt": p_breaths[0] if p_breaths else round(s + 0.18, 3),
            "breathSpots": p_breaths if p_breaths else [round(s + 0.18, 3)],
            "blueprintStrips": p_strips,
            "notes": p_notes,
        })
    if not phrases:
        phrases.append({
            "lyric": title,
            "next": "Looping Teacher Blueprint",
            "start": 0.0,
            "end": round(total_dur, 3),
            "breathAt": 0.18,
            "breathSpots": [0.18],
            "blueprintStrips": strips,
            "notes": notes or [{"t": 0.4, "d": 1.8, "m": round(orig_break - 2, 2)}],
        })

    for idx, ph in enumerate(phrases):
        ph["next"] = phrases[idx + 1]["lyric"] if idx + 1 < len(phrases) else "Looping Teacher Blueprint"

    def _detect_bpm_and_offset(sig: np.ndarray, sample_rate: int) -> Tuple[float, float]:
        """Pure-NumPy spectral-flux onset autocorrelation BPM & beat-phase estimator (65–165 BPM)."""
        try:
            hop_o = max(256, int(round(sample_rate * 0.023)))  # ~43.5 Hz onset envelope rate
            win_o = 1024
            if len(sig) < win_o * 8:
                return 120.0, 0.0
            hann = np.hanning(win_o)
            n_fr = (len(sig) - win_o) // hop_o
            # Cap analysis to first 90s for fast CPU execution
            n_fr = min(n_fr, int(90.0 * sample_rate / hop_o))
            flux = np.zeros(n_fr, dtype=np.float64)
            prev_mag = None
            for idx in range(n_fr):
                seg = sig[idx * hop_o : idx * hop_o + win_o] * hann
                mag = np.abs(np.fft.rfft(seg))
                if prev_mag is not None:
                    diff = mag - prev_mag
                    flux[idx] = float(np.sum(diff[diff > 0]))
                prev_mag = mag
            if np.max(flux) <= 1e-9:
                return 120.0, 0.0
            flux = flux - np.mean(flux)
            fps = sample_rate / float(hop_o)
            min_lag = max(4, int(round(fps * 60.0 / 168.0)))
            max_lag = min(len(flux) // 3, int(round(fps * 60.0 / 64.0)))
            if max_lag <= min_lag + 2:
                return 120.0, 0.0
            ac = np.correlate(flux, flux, mode="full")[len(flux) - 1 :]
            best_lag = min_lag
            best_val = -1e18
            for lag in range(min_lag, max_lag + 1):
                bpm_cand = 60.0 * fps / float(lag)
                # Gentle perceptual prior favoring natural singing tempos (~85–142 BPM)
                prior = math.exp(-0.5 * ((math.log2(bpm_cand / 112.0)) / 0.55) ** 2)
                sc = float(ac[lag]) * (0.75 + 0.25 * prior)
                if sc > best_val:
                    best_val = sc
                    best_lag = lag
            bpm = round(60.0 * fps / float(best_lag), 1)
            # Find beat phase offset with strongest onset alignment
            best_phase = 0
            best_p_sum = -1e18
            for ph in range(best_lag):
                s_val = float(np.sum(flux[ph::best_lag]))
                if s_val > best_p_sum:
                    best_p_sum = s_val
                    best_phase = ph
            offset_sec = round(best_phase / fps, 3)
            return bpm, offset_sec
        except Exception:
            return 120.0, 0.0

    detected_bpm, beat_offset = _detect_bpm_and_offset(samples, sr)
    detected_bpm, beat_offset = refine_beat_grid_with_words(notes, detected_bpm, beat_offset, beats_per_bar=4)
    sheet_bars, key_name = extract_sheet_music_bars(notes, breaths, detected_bpm, beat_offset)

    shift_count = max(0, len(strips) - 1)
    shift_word = "shift" if shift_count == 1 else "shifts"
    flip_word = "flip" if hard_flips == 1 else "flips"
    sign = "+" if suggested_shift >= 0 else ""

    blueprint = {
        "schemaVersion": 1,
        "id": f"yt-blueprint-{int(round(total_dur * 1000))}-{abs(hash(title)) % 100000}",
        "title": title,
        "isBlueprint": True,
        "subtitle": f"{subtitle_prefix} · {key_name} · {int(round(detected_bpm))} BPM · Fit {sign}{suggested_shift} st",
        "bpm": 60,
        "detectedBpm": detected_bpm,
        "beatOffset": beat_offset,
        "beatsPerBar": 4,
        "keyName": key_name,
        "isSecondsBased": True,
        "defaultTranspose": suggested_shift,
        "origBreakMidi": round(orig_break, 2),
        "shiftCount": shift_count,
        "hardFlipCount": hard_flips,
        "source": source_meta or {},
        "sheetBars": sheet_bars,
        "phrases": phrases,
    }
    _emit(progress_cb, "done", 100, "Teacher Blueprint ready!")
    return blueprint


def build_blueprint_from_youtube(
    url: str,
    work_dir: Path,
    start_sec: float = 0.0,
    duration_sec: float = 45.0,
    separate_vocals: bool = True,
    transcribe_lyrics: bool = True,
    user_bridge_midi: float = 64.0,
    progress_cb: ProgressCb = None,
) -> Dict[str, Any]:
    """Full end-to-end YouTube URL -> (Demucs vocals + instrumental) -> (Whisper/YT lyrics) -> Blueprint."""
    dl = download_youtube_audio(url, work_dir, start_sec, duration_sec, progress_cb=progress_cb)

    clip_start = 0.0 if dl["already_trimmed"] else dl["start_sec"]
    clip_dur = dl["duration_sec"]

    _emit(progress_cb, "downloading", 34, "Preparing clean studio audio...")
    stereo_wav = convert_to_wav(
        dl["audio_path"],
        work_dir / "clip_stereo.wav",
        sr=44100,
        start_sec=clip_start,
        duration_sec=clip_dur,
        mono=False,
    )

    vocals_wav: Optional[Path] = None
    inst_wav: Optional[Path] = None
    used_demucs = False

    if separate_vocals:
        vocals_wav, inst_wav = isolate_vocals_demucs(stereo_wav, work_dir, progress_cb=progress_cb)
        used_demucs = vocals_wav is not None

    # Prepare analysis mono WAV (isolated vocals if Demucs ran, else bandpass-focused mono mix)
    analysis_wav = convert_to_wav(
        vocals_wav if vocals_wav else stereo_wav,
        work_dir / "analysis_mono.wav",
        sr=22050,
        mono=True,
        vocal_bandpass=not used_demucs,
    )

    words: List[Dict[str, Any]] = []
    lyric_source = "none"
    if transcribe_lyrics:
        words = transcribe_words_whisper(analysis_wav, progress_cb=progress_cb)
        if words:
            lyric_source = "whisper"
    if not words and dl.get("subtitle_words"):
        words = dl["subtitle_words"]
        lyric_source = "youtube_captions"

    subtitle_prefix = "YouTube · Isolated Vocals" if used_demucs else "YouTube Blueprint"
    blueprint = analyze_vocals_to_blueprint(
        analysis_wav,
        title=dl["title"],
        subtitle_prefix=subtitle_prefix,
        words=words,
        user_bridge_midi=user_bridge_midi,
        source_meta={
            "type": "youtube",
            "url": dl["url"],
            "videoId": dl["video_id"],
            "artist": dl["artist"],
            "thumbnail": dl["thumbnail"],
            "startSec": dl["start_sec"],
            "durationSec": dl["duration_sec"],
            "vocalsIsolated": used_demucs,
            "lyricSource": lyric_source,
        },
        progress_cb=progress_cb,
    )

    # Encode compact MP3 stems for streaming playback in the browser (optional)
    stems: Dict[str, Optional[Path]] = {
        "original": encode_mp3(stereo_wav, work_dir / "original.mp3"),
        "vocals": encode_mp3(vocals_wav, work_dir / "vocals.mp3") if vocals_wav else None,
        "instrumental": encode_mp3(inst_wav, work_dir / "instrumental.mp3") if inst_wav else None,
    }
    return {"blueprint": blueprint, "stems": stems}


def build_blueprint_from_file(
    src_path: Path,
    work_dir: Path,
    title: Optional[str] = None,
    start_sec: float = 0.0,
    duration_sec: float = 60.0,
    separate_vocals: bool = True,
    transcribe_lyrics: bool = True,
    user_bridge_midi: float = 64.0,
    progress_cb: ProgressCb = None,
) -> Dict[str, Any]:
    """Full end-to-end local audio file -> optional Demucs + Whisper -> Blueprint."""
    clean_title = (title or src_path.stem).strip() or "Uploaded Song"
    _emit(progress_cb, "downloading", 20, "Decoding audio clip...")
    stereo_wav = convert_to_wav(
        src_path,
        work_dir / "clip_stereo.wav",
        sr=44100 if shutil.which("ffmpeg") else 22050,
        start_sec=start_sec,
        duration_sec=duration_sec,
        mono=not shutil.which("ffmpeg"),
    )

    vocals_wav: Optional[Path] = None
    inst_wav: Optional[Path] = None
    used_demucs = False
    if separate_vocals:
        vocals_wav, inst_wav = isolate_vocals_demucs(stereo_wav, work_dir, progress_cb=progress_cb)
        used_demucs = vocals_wav is not None

    analysis_wav = convert_to_wav(
        vocals_wav if vocals_wav else stereo_wav,
        work_dir / "analysis_mono.wav",
        sr=22050,
        mono=True,
        vocal_bandpass=(not used_demucs) and bool(shutil.which("ffmpeg")),
    )

    words: List[Dict[str, Any]] = []
    lyric_source = "none"
    if transcribe_lyrics:
        words = transcribe_words_whisper(analysis_wav, progress_cb=progress_cb)
        if words:
            lyric_source = "whisper"

    blueprint = analyze_vocals_to_blueprint(
        analysis_wav,
        title=clean_title,
        subtitle_prefix="Isolated Vocals" if used_demucs else "Teacher Blueprint",
        words=words,
        user_bridge_midi=user_bridge_midi,
        source_meta={
            "type": "file",
            "filename": src_path.name,
            "startSec": start_sec,
            "durationSec": duration_sec,
            "vocalsIsolated": used_demucs,
            "lyricSource": lyric_source,
        },
        progress_cb=progress_cb,
    )

    stems: Dict[str, Optional[Path]] = {
        "original": encode_mp3(stereo_wav, work_dir / "original.mp3") or stereo_wav,
        "vocals": encode_mp3(vocals_wav, work_dir / "vocals.mp3") if vocals_wav else None,
        "instrumental": encode_mp3(inst_wav, work_dir / "instrumental.mp3") if inst_wav else None,
    }
    return {"blueprint": blueprint, "stems": stems}


def parse_timecode_sec(raw: str) -> float:
    s = (raw or "").strip()
    if not s:
        return 0.0
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return max(0.0, float(s))
    parts = s.split(":")
    if all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts):
        nums = [float(p) for p in parts]
        if len(nums) == 2:
            return nums[0] * 60.0 + nums[1]
        if len(nums) == 3:
            return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
    return 0.0


def update_library_manifest(library_dir: Path) -> Path:
    """Scan library_dir/*.nocturne.json and write library_dir/index.json sorted newest-first."""
    library_dir.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    for p in sorted(library_dir.glob("*.nocturne.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            entries.append({
                "id": data.get("id") or p.stem,
                "title": data.get("title") or p.stem,
                "subtitle": data.get("subtitle") or "Teacher Blueprint",
                "file": p.name,
                "createdAt": data.get("createdAt") or datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "source": data.get("source") or {},
            })
        except Exception:
            continue
    entries.sort(key=lambda e: e.get("createdAt", ""), reverse=True)
    manifest_path = library_dir / "index.json"
    manifest_path.write_text(
        json.dumps({"updatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(), "blueprints": entries}, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a Nocturne Resonance Teacher Blueprint (.nocturne.json) from a YouTube URL or audio file."
    )
    parser.add_argument("source", help="YouTube URL or path to local audio file (MP3/WAV/M4A)")
    parser.add_argument("--start", default="0", help="Start offset in seconds or MM:SS (default: 0)")
    parser.add_argument("--duration", type=float, default=45.0, help="Clip duration in seconds (default: 45)")
    parser.add_argument("--bridge", type=float, default=64.0, help="Your personal vocal break MIDI note (default: 64 = E4)")
    parser.add_argument("--title", default="", help="Optional custom song title override")
    parser.add_argument("--no-demucs", action="store_true", help="Skip Demucs vocal isolation even if installed")
    parser.add_argument("--no-whisper", action="store_true", help="Skip Whisper lyric transcription even if installed")
    parser.add_argument("--library-dir", default="", help="Save into a blueprints/ library folder and update index.json")
    parser.add_argument("-o", "--output", default="", help="Output .nocturne.json path")
    args = parser.parse_args()

    start_sec = parse_timecode_sec(str(args.start))
    duration_sec = max(10.0, min(300.0, float(args.duration)))

    def cli_progress(stage: str, pct: int, msg: str) -> None:
        print(f"[{pct:3d}%] ({stage}) {msg}", flush=True)

    with tempfile.TemporaryDirectory(prefix="nocturne_bp_") as tmp:
        work_dir = Path(tmp)
        if is_valid_youtube_url(args.source):
            res = build_blueprint_from_youtube(
                args.source,
                work_dir=work_dir,
                start_sec=start_sec,
                duration_sec=duration_sec,
                separate_vocals=not args.no_demucs,
                transcribe_lyrics=not args.no_whisper,
                user_bridge_midi=args.bridge,
                progress_cb=cli_progress,
            )
        else:
            p = Path(args.source).expanduser().resolve()
            if not p.exists():
                sys.exit(f"File not found: {p}")
            res = build_blueprint_from_file(
                p,
                work_dir=work_dir,
                title=args.title.strip() or None,
                start_sec=start_sec,
                duration_sec=duration_sec,
                separate_vocals=not args.no_demucs,
                transcribe_lyrics=not args.no_whisper,
                user_bridge_midi=args.bridge,
                progress_cb=cli_progress,
            )

        bp = res["blueprint"]
        if args.title.strip():
            bp["title"] = args.title.strip()
        bp["createdAt"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", bp["title"]).strip("_").lower()[:48] or "song"
        if args.library_dir:
            lib_dir = Path(args.library_dir)
            lib_dir.mkdir(parents=True, exist_ok=True)
            out_path = lib_dir / f"{safe_slug}.nocturne.json"
            out_path.write_text(json.dumps(bp, indent=2) + "\n", encoding="utf-8")
            manifest = update_library_manifest(lib_dir)
            print(f"\nSaved to Cloud Library -> {out_path.resolve()}")
            print(f"Updated Manifest       -> {manifest.resolve()}")
        else:
            out_path = Path(args.output) if args.output else Path(f"{safe_slug}.nocturne.json")
            out_path.write_text(json.dumps(bp, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved Teacher Blueprint -> {out_path.resolve()}")
        print(f"Title:    {bp['title']}")
        print(f"Summary:  {bp['subtitle']}")
        print(f"Phrases:  {len(bp['phrases'])}")


if __name__ == "__main__":
    main()
