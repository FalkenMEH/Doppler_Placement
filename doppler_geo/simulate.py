"""Make a synthetic test case with a known answer: flight tracks + a recording."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .export import iso
from .flight import LocalFrame
from .physics import DenseTrack, doppler_ratio, speed_of_sound

DEFAULT_FLIGHTS = [
    # heading (deg), signed closest-approach offset (m, + = aircraft passes to the
    # right of the microphone as seen along the heading), speed (m/s), height (m),
    # emitted tone f0 (Hz), time of closest approach (s after recording start)
    {"name": "LN-ABC", "heading": 70.0, "cpa_offset": 900.0, "speed": 65.0,
     "height": 600.0, "f0": 96.0, "cpa_time": 45.0},
    {"name": "LN-XYZ", "heading": 160.0, "cpa_offset": -1300.0, "speed": 75.0,
     "height": 750.0, "f0": 118.0, "cpa_time": 135.0},
]


def straight_track(mic_xy, heading_deg, cpa_offset, speed, height, t_cpa, t0, t1, dt=0.05):
    h = np.radians(heading_deg)
    u = np.array([np.sin(h), np.cos(h)])           # direction of travel (east, north)
    n = np.array([u[1], -u[0]])                     # to the right of travel
    p_cpa = np.asarray(mic_xy) - n * cpa_offset     # aircraft point closest to the mic
    tt = np.arange(t0, t1, dt)
    xy = p_cpa[None, :] + np.outer(tt - t_cpa, u * speed)
    pos = np.column_stack([xy, np.full(len(tt), height)])
    vel = np.tile([u[0] * speed, u[1] * speed, 0.0], (len(tt), 1))
    return DenseTrack(tt[0], dt, pos, vel)


def simulate(out: Path, mic_lat=60.205, mic_lon=11.065, start_utc=1793530800.0,
             duration=180.0, fs=4000, flights=None, temp_c=5.0, noise=0.02,
             adsb_interval=1.0, seed=1):
    """Write flight CSVs, a WAV recording and truth.json into `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    flights = flights or DEFAULT_FLIGHTS
    frame = LocalFrame.around(mic_lat, mic_lon)
    mx, my = frame.xy(mic_lat, mic_lon)
    mic = np.array([[float(mx), float(my), 0.0]])
    c = speed_of_sound(temp_c)

    t_audio = start_utc + np.arange(int(duration * fs)) / fs
    audio = np.zeros_like(t_audio)
    truth = {"mic_lat": mic_lat, "mic_lon": mic_lon, "start_utc": iso(start_utc),
             "start_unix": start_utc, "temp_c": temp_c, "flights": []}

    for fl in flights:
        tcpa = start_utc + fl["cpa_time"]
        trk = straight_track((mx, my), fl["heading"], fl["cpa_offset"], fl["speed"],
                             fl["height"], tcpa, start_utc - 600, start_utc + duration + 600)
        # Audio: the phase heard at time ta is the phase emitted at te.
        _, te, dist, valid = doppler_ratio(trk, mic, t_audio, c)
        te, dist = te[0], dist[0]
        amp = np.where(valid[0], 300.0 / np.maximum(dist, 50.0), 0.0)
        sig = np.zeros_like(t_audio)
        for k, a in ((1, 1.0), (2, 0.5), (3, 0.3)):
            sig += a * np.sin(2 * np.pi * k * fl["f0"] * (te - start_utc) + rng.uniform(0, 6.28))
        audio += amp * sig

        # ADS-B style reports: every ~adsb_interval s, small position noise,
        # altitude rounded to 25 ft like real reports.
        rep_t = np.arange(start_utc - 300, start_utc + duration + 300, adsb_interval)
        rep_t = rep_t + rng.uniform(-0.2, 0.2, len(rep_t))
        p, _, _ = trk.interp(rep_t)
        x = p[:, 0] + rng.normal(0, 4, len(rep_t))
        y = p[:, 1] + rng.normal(0, 4, len(rep_t))
        lat, lon = frame.latlon(x, y)
        alt_ft = np.round(p[:, 2] / 0.3048 / 25) * 25
        csv_path = out / f"track_{fl['name']}.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "lat", "lon", "alt_geom_ft"])
            for a, b, cc, d in zip(rep_t, lat, lon, alt_ft):
                w.writerow([iso(a), f"{b:.6f}", f"{cc:.6f}", int(d)])
        truth["flights"].append({**fl, "track_csv": csv_path.name})

    audio += rng.normal(0, noise, len(audio)) * np.abs(audio).max()
    audio /= np.abs(audio).max() * 1.05
    wavfile.write(out / "recording.wav", fs, (audio * 32767).astype(np.int16))
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    return truth
