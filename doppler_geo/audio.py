"""Audio loading, spectrograms and extraction of the Doppler curve."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import stft


def load_wav(path: str | Path):
    """Read a WAV file as mono float64 in [-1, 1]. Returns (samples, sample_rate)."""
    fs, x = wavfile.read(str(path))
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / np.iinfo(x.dtype).max
    else:
        x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(fs)


@dataclass
class Spectrogram:
    t: np.ndarray       # frame centre times (s from start of file)
    f: np.ndarray       # frequencies (Hz)
    db: np.ndarray      # power in dB, shape (len(f), len(t))


def spectrogram(x: np.ndarray, fs: int, fmin: float = 0.0, fmax: float | None = None,
                win_s: float = 0.5, hop_s: float = 0.1, pad: int = 4) -> Spectrogram:
    nper = max(16, int(round(win_s * fs)))
    hop = max(1, int(round(hop_s * fs)))
    nfft = int(2 ** np.ceil(np.log2(nper * pad)))
    f, t, Z = stft(x, fs=fs, window="hann", nperseg=nper, noverlap=nper - hop,
                   nfft=nfft, boundary=None, padded=False)
    fmax = fs / 2 if fmax is None else fmax
    band = (f >= fmin) & (f <= fmax)
    p = np.abs(Z[band]) ** 2
    db = 10 * np.log10(p + 1e-20)
    return Spectrogram(t=t, f=f[band], db=db)


@dataclass
class Curve:
    t: np.ndarray       # seconds from recording start, or unix seconds
    f: np.ndarray       # Hz
    snr_db: np.ndarray | None = None


def extract_ridge(spec: Spectrogram, fmin: float, fmax: float, t0: float | None = None,
                  t1: float | None = None, max_slope_hz_s: float = 15.0,
                  jump_penalty_db: float = 1.0, min_snr_db: float = 6.0) -> Curve:
    """Follow the strongest continuous tone in a band with dynamic programming.

    Each frame picks one frequency bin. The path maximises total power minus a
    penalty for frequency jumps, and may not move faster than max_slope_hz_s.
    Peaks are refined with parabolic interpolation. Frames whose peak is less
    than min_snr_db above the band median are dropped.
    """
    fb = (spec.f >= fmin) & (spec.f <= fmax)
    tb = np.ones_like(spec.t, dtype=bool)
    if t0 is not None:
        tb &= spec.t >= t0
    if t1 is not None:
        tb &= spec.t <= t1
    f = spec.f[fb]
    t = spec.t[tb]
    S = spec.db[np.ix_(fb, tb)]
    nF, nT = S.shape
    if nF < 3 or nT < 3:
        raise ValueError("band or time window too small")
    df = f[1] - f[0]
    hop = t[1] - t[0]
    maxjump = max(1, int(np.ceil(max_slope_hz_s * hop / df)))

    score = S[:, 0].copy()
    back = np.zeros((nF, nT), dtype=np.int32)
    idx = np.arange(nF)
    for j in range(1, nT):
        best = np.full(nF, -np.inf)
        arg = np.zeros(nF, dtype=np.int32)
        for k in range(-maxjump, maxjump + 1):
            src = idx - k
            ok = (src >= 0) & (src < nF)
            cand = np.full(nF, -np.inf)
            cand[ok] = score[src[ok]] - jump_penalty_db * abs(k)
            better = cand > best
            best[better] = cand[better]
            arg[better] = src[better]
        score = best + S[:, j]
        back[:, j] = arg
    path = np.zeros(nT, dtype=np.int32)
    path[-1] = int(np.argmax(score))
    for j in range(nT - 1, 0, -1):
        path[j - 1] = back[path[j], j]

    # Parabolic refinement and SNR
    fr = np.empty(nT)
    snr = np.empty(nT)
    for j in range(nT):
        i = path[j]
        col = S[:, j]
        if 0 < i < nF - 1:
            a, b, c = col[i - 1], col[i], col[i + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den != 0 else 0.0
            off = float(np.clip(off, -0.5, 0.5))
        else:
            off = 0.0
        fr[j] = f[i] + off * df
        snr[j] = col[i] - np.median(col)
    keep = snr >= min_snr_db
    return Curve(t=t[keep], f=fr[keep], snr_db=snr[keep])


_num = re.compile(r"^\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?\s*$")


def load_curve(path: str | Path) -> Curve:
    """Read a time/frequency curve.

    Accepts this tool's own CSV and Sonic Visualiser's "Export Annotation
    Layer" output for a time-value layer: the first column is the time in
    seconds and the second the value (frequency in Hz). Header lines,
    comments and extra columns (such as labels) are ignored.
    """
    t, f = [], []
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = [p for p in re.split(r"[,\t;]|\s+", line.strip()) if p != ""]
            if len(parts) < 2 or not (_num.match(parts[0]) and _num.match(parts[1])):
                continue
            t.append(float(parts[0])); f.append(float(parts[1]))
    if len(t) < 5:
        raise ValueError(f"{path}: found fewer than 5 time,frequency rows")
    order = np.argsort(t)
    return Curve(t=np.array(t)[order], f=np.array(f)[order])


def save_curve(curve: Curve, path: str | Path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_s", "freq_hz", "snr_db"])
        snr = curve.snr_db if curve.snr_db is not None else np.full(len(curve.t), np.nan)
        for a, b, s in zip(curve.t, curve.f, snr):
            w.writerow([f"{a:.3f}", f"{b:.3f}", "" if np.isnan(s) else f"{s:.1f}"])


def plot_spectrogram(spec: Spectrogram, png: str | Path, curves=(), title: str = "",
                     dyn_db: float = 50.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=110)
    vmax = np.percentile(spec.db, 99.5)
    ax.pcolormesh(spec.t, spec.f, spec.db, shading="auto", cmap="magma",
                  vmin=vmax - dyn_db, vmax=vmax)
    for c, style, label in curves:
        ax.plot(c.t, c.f, style, lw=1.4, ms=2.5, label=label)
    if curves:
        ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("Time from start of recording (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title or "Spectrogram")
    fig.tight_layout()
    fig.savefig(png)
    plt.close(fig)
