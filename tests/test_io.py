import json

import numpy as np

from doppler_geo.audio import load_curve
from doppler_geo.flight import load_track, parse_time


def test_sonic_visualiser_export(tmp_path):
    # Sonic Visualiser writes seconds with nine decimals, then the value, then a label.
    p = tmp_path / "sv.csv"
    rows = ["TIME,VALUE,LABEL"] + [f"{1 + i * 0.1:.9f},{100 - i * 0.5},pt{i}" for i in range(20)]
    p.write_text("\n".join(rows) + "\n")
    c = load_curve(p)
    assert len(c.t) == 20
    assert abs(c.t[0] - 1.0) < 1e-9 and abs(c.f[0] - 100.0) < 1e-9


def test_parse_time():
    assert parse_time("1970-01-01T00:01:00Z") == 60.0
    assert parse_time("120.5") == 120.5


def test_readsb_trace(tmp_path):
    base = 1663259853.016
    trace = {"icao": "3c66b0", "r": "D-AIUP", "timestamp": base, "trace": [
        [0.0, 60.0, 10.0, 3000, 200.0, 90.0, 0, 0, None, "adsb_icao", 3150, 0, 180, 0.0],
        [5.0, 60.0, 10.01, 3000, 200.0, 90.0, 0, 0, None, "adsb_icao", 3150, 0, 180, 0.0],
        [10.0, 60.0, 10.02, "ground", 0.0, 90.0, 0, 0, None],
        [15.0, 60.0, 10.03, 3025, 200.0, 90.0, 0, 0, None, "adsb_icao", 3175, 0, 180, 0.0],
        [20.0, 60.0, 10.04, 3050, 200.0, 90.0, 0, 0, None, "adsb_icao", 3200, 0, 180, 0.0],
        [25.0, 60.0, 10.05, 3050, 200.0, 90.0, 0, 0, None, "adsb_icao", 3200, 0, 180, 0.0],
    ]}
    p = tmp_path / "trace_full_3c66b0.json"
    p.write_text(json.dumps(trace))
    t = load_track(p)
    assert t.name == "D-AIUP"
    assert len(t.times) == 5                         # the "ground" point is skipped
    assert abs(t.times[0] - base) < 1e-6
    assert abs(t.alt_m[0] - 3150 * 0.3048) < 1e-6    # geometric altitude preferred
    assert t.alt_kind == "geometric"
