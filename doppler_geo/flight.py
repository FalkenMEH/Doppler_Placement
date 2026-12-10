"""Load ADS-B flight tracks and turn them into a dense metric track.

Two input formats are supported:

1. CSV with a header row. Required columns (names are case-insensitive):
     time       UTC, either ISO 8601 (2026-11-02T14:03:10Z) or unix seconds
     lat, lon   WGS84 degrees
     alt_ft or alt_m   altitude in feet or metres (geometric/GNSS preferred)
   Common alternatives are accepted: timestamp, latitude, longitude,
   alt_geom (feet, as in readsb), altitude_ft, altitude_m.

2. readsb / tar1090 trace JSON (trace_full_<hex>.json), as written by readsb
   and archived by adsb.lol. Geometric altitude is used when present,
   otherwise barometric altitude.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
from scipy.interpolate import PchipInterpolator, make_smoothing_spline

from .physics import DenseTrack

FT = 0.3048


@dataclass
class FlightTrack:
    """Raw ADS-B positions."""
    times: np.ndarray            # unix seconds
    lat: np.ndarray
    lon: np.ndarray
    alt_m: np.ndarray            # altitude in metres
    name: str = "aircraft"
    alt_kind: str = "unknown"    # "geometric", "barometric" or "unknown"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        order = np.argsort(self.times)
        for k in ("times", "lat", "lon", "alt_m"):
            setattr(self, k, np.asarray(getattr(self, k), dtype=float)[order])
        # Drop repeated timestamps
        keep = np.concatenate([[True], np.diff(self.times) > 0])
        for k in ("times", "lat", "lon", "alt_m"):
            setattr(self, k, getattr(self, k)[keep])
        if len(self.times) < 4:
            raise ValueError(f"{self.name}: need at least 4 positions, got {len(self.times)}")


def parse_time(value: str) -> float:
    """Parse ISO 8601 or unix seconds into unix seconds (UTC)."""
    s = str(value).strip()
    try:
        return float(s)
    except ValueError:
        pass
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _pick(header: list[str], *names: str) -> int | None:
    low = [h.strip().lower() for h in header]
    for n in names:
        if n in low:
            return low.index(n)
    return None


def load_csv(path: str | Path) -> FlightTrack:
    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        rows = list(csv.reader(f, dialect))
    header, rows = rows[0], [r for r in rows[1:] if any(c.strip() for c in r)]
    it = _pick(header, "time", "timestamp", "utc", "datetime", "unix", "time_utc")
    ila = _pick(header, "lat", "latitude")
    ilo = _pick(header, "lon", "lng", "long", "longitude")
    ift = _pick(header, "alt_ft", "altitude_ft", "alt_geom", "alt_geom_ft", "alt_baro", "alt_baro_ft")
    im = _pick(header, "alt_m", "altitude_m", "alt_geom_m", "height_m")
    if None in (it, ila, ilo) or (ift is None and im is None):
        raise ValueError(
            f"{path.name}: need columns time, lat, lon and alt_ft or alt_m. Found: {header}")
    t, la, lo, al = [], [], [], []
    for r in rows:
        try:
            alt = float(r[im]) if im is not None else float(r[ift]) * FT
            t.append(parse_time(r[it])); la.append(float(r[ila])); lo.append(float(r[ilo])); al.append(alt)
        except (ValueError, IndexError):
            continue
    hdr = header[ift].lower() if (im is None and ift is not None) else ""
    kind = "barometric" if "baro" in hdr else ("geometric" if "geom" in hdr else "unknown")
    return FlightTrack(np.array(t), np.array(la), np.array(lo), np.array(al), name=path.stem, alt_kind=kind)


def load_readsb_trace(path: str | Path) -> FlightTrack:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    base = float(data["timestamp"])
    t, la, lo, al = [], [], [], []
    n_geom = 0
    for p in data["trace"]:
        lat, lon = p[1], p[2]
        if lat is None or lon is None:
            continue
        alt_ft = None
        flags = p[6] if len(p) > 6 and isinstance(p[6], int) else 0
        if len(p) > 10 and isinstance(p[10], (int, float)):
            alt_ft = float(p[10]); n_geom += 1
        elif isinstance(p[3], (int, float)):
            alt_ft = float(p[3])
            if flags & 8:
                n_geom += 1
        if alt_ft is None:
            continue
        t.append(base + float(p[0])); la.append(lat); lo.append(lon); al.append(alt_ft * FT)
    kind = "geometric" if n_geom == len(t) else ("mixed" if n_geom else "barometric")
    name = data.get("r") or data.get("icao") or path.stem
    meta = {k: data.get(k) for k in ("icao", "r", "t", "desc") if data.get(k)}
    return FlightTrack(np.array(t), np.array(la), np.array(lo), np.array(al), name=str(name),
                       alt_kind=kind, meta=meta)


def load_track(path: str | Path) -> FlightTrack:
    path = Path(path)
    if path.suffix.lower() == ".json":
        return load_readsb_trace(path)
    return load_csv(path)


def utm_crs_for(lat: float, lon: float) -> CRS:
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    epsg = (32600 if lat >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


class LocalFrame:
    """WGS84 <-> metric (UTM) conversion around an area of interest."""

    def __init__(self, crs: CRS):
        self.crs = crs
        self.to_xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        self.to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    @classmethod
    def around(cls, lat: float, lon: float) -> "LocalFrame":
        return cls(utm_crs_for(lat, lon))

    def xy(self, lat, lon):
        x, y = self.to_xy.transform(np.asarray(lon), np.asarray(lat))
        return np.asarray(x), np.asarray(y)

    def latlon(self, x, y):
        lon, lat = self.to_ll.transform(np.asarray(x), np.asarray(y))
        return np.asarray(lat), np.asarray(lon)


def dense_track(track: FlightTrack, frame: LocalFrame, ground_alt_m: float = 0.0,
                dt: float = 0.05, smooth: bool = True) -> DenseTrack:
    """Smooth, uniformly sampled metric track with heights above the microphone.

    ADS-B positions carry a few metres of noise. Differentiating them directly
    gives velocity errors of several m/s, which is about 1-2 % in Doppler
    ratio. A smoothing spline (smoothing chosen by generalised
    cross-validation) removes most of that. Use smooth=False to interpolate
    exactly through the reported points.
    """
    x, y = frame.xy(track.lat, track.lon)
    z = track.alt_m - ground_alt_m
    t = track.times
    tt = np.arange(t[0], t[-1], dt)
    pos, vel = [], []
    for comp in (x, y, z):
        if smooth and len(t) >= 8:
            s = make_smoothing_spline(t - t[0], comp)
            pos.append(s(tt - t[0])); vel.append(s.derivative()(tt - t[0]))
        else:
            s = PchipInterpolator(t, comp)
            pos.append(s(tt)); vel.append(s.derivative()(tt))
    return DenseTrack(tt[0], dt, np.column_stack(pos), np.column_stack(vel))
