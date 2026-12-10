"""Simulate two aircraft passes, extract both curves from the audio and locate."""
import json

import numpy as np

from doppler_geo.cli import main


def test_two_passes_find_the_microphone(tmp_path, capsys):
    main(["simulate", "--out", str(tmp_path), "--flights", "2"])
    wav = str(tmp_path / "recording.wav")
    main(["extract", wav, "--fmin", "70", "--fmax", "135", "--t0", "5", "--t1", "90",
          "--out", str(tmp_path / "c1.csv")])
    main(["extract", wav, "--fmin", "85", "--fmax", "165", "--t0", "95", "--t1", "178",
          "--out", str(tmp_path / "c2.csv")])
    out = tmp_path / "res"
    main(["locate", "--event", str(tmp_path / "c1.csv"), str(tmp_path / "track_LN-ABC.csv"),
          "--event", str(tmp_path / "c2.csv"), str(tmp_path / "track_LN-XYZ.csv"),
          "--start", "2026-11-01T11:00:00Z", "--temp", "5", "--radius", "2.5", "--step", "50",
          "--max-samples", "80", "--out", str(out)])
    truth = json.loads((tmp_path / "truth.json").read_text())
    best = json.loads((out / "report.json").read_text())["candidates"][0]
    # Distance in metres between best candidate and the true microphone position
    dlat = (best["lat"] - truth["mic_lat"]) * 111_320
    dlon = (best["lon"] - truth["mic_lon"]) * 111_320 * np.cos(np.radians(truth["mic_lat"]))
    assert np.hypot(dlat, dlon) < 40
    for name in ("misfit.asc", "misfit.prj", "misfit.qml", "tracks.geojson",
                 "candidates.geojson", "fit.png", "map.png"):
        assert (out / name).exists(), name
