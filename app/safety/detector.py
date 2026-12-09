"""Rule-based danger-sound detection: smoke/CO alarms and breaking glass.

Smoke and CO alarms are easy to hear reliably: a ~3.2 kHz tone beeping in a
strict on/off rhythm (temporal-3 / temporal-4) for as long as the danger lasts.
Glass breaking is a loud broadband crash with a high-frequency ringing tail;
claps and dropped pans can look similar, so those reports stay "possible".
Works at any sample rate (all filters are specified in Hz and seconds).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("sonku.safety")

ALARM_BAND = (2700.0, 3700.0)
GLASS_BAND = (5000.0, 7500.0)


@dataclass
class Detection:
    kind: str  # "alarm" | "glass"
    confidence: float  # 0..1
    detail: str = ""


def _envelope(x: np.ndarray, rate: int, lo: float, hi: float | None, smooth_ms: float = 15.0) -> np.ndarray:
    from scipy.signal import butter, sosfilt
    from scipy.ndimage import uniform_filter1d

    nyquist = rate / 2
    hi = min(hi, nyquist * 0.95) if hi else None
    if hi is not None and hi <= lo:
        hi = None
    if hi is None:
        sos = butter(4, lo / nyquist, btype="highpass", output="sos")
    else:
        sos = butter(4, [lo / nyquist, hi / nyquist], btype="bandpass", output="sos")
    env = np.abs(sosfilt(sos, x.astype(np.float32)))
    width = max(1, int(rate * smooth_ms / 1000))
    return uniform_filter1d(env, size=width)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end sample indices of every True run."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]])
    return list(zip(starts.tolist(), ends.tolist()))


def detect_alarm(x: np.ndarray, rate: int) -> Detection | None:
    """Temporal-3/4 alarm pattern: loud ~3.2 kHz beeps, strict rhythm, seconds long."""
    x = np.asarray(x).ravel()
    if x.size < rate:  # need at least a second of audio
        return None
    peak_all = float(np.max(np.abs(x.astype(np.float32))))
    if peak_all < 1200:  # too quiet to be an alarm going off in the home
        return None
    env = _envelope(x, rate, *ALARM_BAND)
    outside = _envelope(x, rate, 300.0, 2000.0, smooth_ms=30.0)
    peak = float(np.max(env))
    if peak < 800 or peak / (float(np.mean(outside)) + 1.0) < 4.0:
        return None  # the alarm band must dominate the sound
    thr = peak * 0.45
    runs = [(s / rate, e / rate) for s, e in _runs(env > thr)]
    beeps = [(s, e) for s, e in runs if 0.25 <= e - s <= 1.0]
    trains, cur = [], []
    for b in beeps:  # a long pause starts a new cycle; each cycle must stand alone
        if cur and b[0] - cur[-1][1] > 1.2:
            trains.append(cur)
            cur = []
        cur.append(b)
    if cur:
        trains.append(cur)
    good = [t for t in trains if len(t) >= 3 and t[-1][1] - t[0][0] >= 2.0
            and all(0.15 <= t[i + 1][0] - t[i][1] <= 1.2 for i in range(len(t) - 1))]
    if not good:
        return None
    beeps = max(good, key=len)
    gaps = [beeps[i + 1][0] - beeps[i][1] for i in range(len(beeps) - 1)]
    regular = (np.std(gaps) / (np.mean(gaps) + 1e-6)) < 0.5
    freq = _dominant_freq(x, rate, int(beeps[0][0] * rate), int(beeps[0][1] * rate))
    conf = 0.9 if (len(beeps) >= 4 or regular) else 0.75
    return Detection("alarm", conf, f"{len(beeps)} beeps at {freq / 1000:.1f} kHz")


def _dominant_freq(x: np.ndarray, rate: int, s: int, e: int) -> float:
    seg = x[max(0, s):max(e, s + 1)].astype(np.float32)
    if seg.size < 64:
        return 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
    freqs = np.fft.rfftfreq(seg.size, 1 / rate)
    band = (freqs >= ALARM_BAND[0]) & (freqs <= ALARM_BAND[1])
    if not np.any(band):
        return 0.0
    return float(freqs[band][np.argmax(spec[band])])


def detect_glass(x: np.ndarray, rate: int) -> Detection | None:
    """A loud crash with a high-frequency ringing tail (best effort: claps rhyme)."""
    x = np.asarray(x).ravel()
    if x.size < rate // 2:
        return None
    hf = _envelope(x, rate, *GLASS_BAND, smooth_ms=5.0)
    base = float(np.median(hf)) + 1.0
    peak = float(np.max(hf))
    if peak < 2500 or peak / base < 8.0:
        return None
    i = int(np.argmax(hf))
    over = np.flatnonzero(hf > peak * 0.3)
    dur = (over[-1] - over[0]) / rate if len(over) else 0.0
    if not 0.05 <= dur <= 0.8:
        return None
    tail = hf[i + int(0.1 * rate):i + int(0.4 * rate)]
    if tail.size and float(np.mean(tail)) < peak * 0.03:
        return None  # no ringing tail: a thud, not shattering
    return Detection("glass", 0.6, "crash with a high-frequency tail")


def analyze(x: np.ndarray, rate: int) -> list[Detection]:
    out = []
    for fn in (detect_alarm, detect_glass):
        try:
            hit = fn(x, rate)
        except Exception:
            log.exception("safety detector crashed")
            hit = None
        if hit:
            out.append(hit)
    return out
