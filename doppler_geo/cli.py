"""Command line interface: python -m doppler_geo <command> ..."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import audio as au
from .export import iso, plot_fits, plot_map, write_all
from .flight import LocalFrame, dense_track, load_track, parse_time
from .locate import Event, auto_center, find_candidates, grid_search
from .physics import speed_of_sound


def cmd_spectrogram(a):
    x, fs = au.load_wav(a.audio)
    spec = au.spectrogram(x, fs, a.fmin, a.fmax, a.win, a.hop)
    styles = ["c.", "y.", "m.", "w.", "g."]
    curves = []
    for k, path in enumerate(a.overlay or []):
        curves.append((au.load_curve(path), styles[k % len(styles)], Path(path).name))
    au.plot_spectrogram(spec, a.out, curves, title=Path(a.audio).name)
    print(f"Wrote {a.out}")


def cmd_extract(a):
    x, fs = au.load_wav(a.audio)
    spec = au.spectrogram(x, fs, max(0.0, a.fmin - 20), a.fmax + 20, a.win, a.hop)
    curve = au.extract_ridge(spec, a.fmin, a.fmax, a.t0, a.t1, a.max_slope, a.penalty, a.min_snr)
    au.save_curve(curve, a.out)
    print(f"Wrote {a.out}: {len(curve.t)} points, {curve.f.min():.1f}-{curve.f.max():.1f} Hz")
    png = a.png or str(Path(a.out).with_suffix(".png"))
    au.plot_spectrogram(spec, png, [(curve, "c.", "extracted curve")],
                        title=f"{Path(a.audio).name}: {a.fmin:g}-{a.fmax:g} Hz")
    print(f"Wrote {png} (check that the cyan dots follow the line you meant)")


def cmd_locate(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = parse_time(a.start) if a.start else None
    c = speed_of_sound(a.temp)

    tracks = [load_track(tr) for _, tr in a.event]
    lat0 = float(np.mean([t.lat.mean() for t in tracks]))
    lon0 = float(np.mean([t.lon.mean() for t in tracks]))
    frame = LocalFrame.around(lat0, lon0)

    events = []
    for (curve_path, _), trk in zip(a.event, tracks):
        curve = au.load_curve(curve_path)
        if curve.t.max() > 1e9:
            t_abs = curve.t
        elif t_start is not None:
            t_abs = t_start + curve.t
        else:
            sys.exit("Curve times are relative to the recording. Give --start (UTC).")
        if t_abs.min() < trk.times[0] or t_abs.max() > trk.times[-1]:
            print(f"Warning: {Path(curve_path).name} reaches outside the time span of "
                  f"{trk.name}'s track ({iso(trk.times[0])} - {iso(trk.times[-1])}).")
        dt = dense_track(trk, frame, ground_alt_m=a.ground_alt)
        events.append(Event(trk.name, t_abs, curve.f, dt).decimated(a.max_samples))
        print(f"Event {trk.name}: {len(curve.t)} curve points, altitude source {trk.alt_kind}")

    grid_offsets = fine_offsets = (0.0,)
    if a.time_tolerance > 0:
        n = int(np.ceil(a.time_tolerance))
        grid_offsets = tuple(np.arange(-n, n + 1) * 1.0)
        m = int(np.ceil(a.time_tolerance / 0.25))
        fine_offsets = tuple(np.arange(-m, m + 1) * 0.25)

    center = auto_center(events) if a.center is None else frame.xy(*a.center)
    radius = a.radius * 1000
    step = a.step or max(10.0, radius / 100)
    print(f"Searching {2 * radius / 1000:.1f} km square at {step:.0f} m steps "
          f"(c = {c:.1f} m/s, {len(grid_offsets)} clock offset(s))...")
    grid = grid_search(events, center, radius, step, c, grid_offsets)
    cands = find_candidates(grid, events, c, fine_offsets, n_max=a.candidates)

    write_all(out, grid, cands, events, frame, frame.crs)
    plot_fits(out, events, cands, t_start)
    truth_xy = None
    if a.truth:
        tr = json.loads(Path(a.truth).read_text())
        truth_xy = frame.xy(tr["mic_lat"], tr["mic_lon"])
    plot_map(out, grid, cands, events, truth_xy)

    report = {"crs": frame.crs.to_string(), "speed_of_sound": c, "ground_alt_m": a.ground_alt,
              "events": [e.name for e in events], "candidates": []}
    print("\nCandidates (lower score is better, 1.0 = fits every pass as well as possible):")
    for i, cnd in enumerate(cands, 1):
        lat, lon = frame.latlon(cnd.x, cnd.y)
        lat, lon = float(lat), float(lon)
        line = f"  {i}. {lat:.5f}, {lon:.5f}  score {cnd.score:.2f}"
        if truth_xy is not None:
            line += f"  ({np.hypot(cnd.x - truth_xy[0], cnd.y - truth_xy[1]):.0f} m from truth)"
        print(line)
        for e in cnd.events:
            print(f"       {e['event']}: rms {e['rms_hz']:.2f} Hz, f0 {e['f0_hz']:.1f} Hz, "
                  f"closest approach {e['cpa_distance_m']:.0f} m at {iso(e['cpa_time_unix'])}")
        if a.time_tolerance > 0:
            print(f"       clock offset of the recording: {cnd.offset:+.2f} s")
        report["candidates"].append({"rank": i, "lat": lat, "lon": lon, "score": cnd.score,
                                     "clock_offset_s": cnd.offset,
                                     "events": [{k: v for k, v in e.items() if k != "model_f"}
                                                for e in cnd.events]})
    if len(cands) > 1 and cands[1].score < 1.5:
        print("\nNote: the two best candidates fit almost equally well. With one aircraft this is "
              "normal (mirror image on the other side of the flight line). Add a second pass "
              "with a different heading to tell them apart.")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"\nWrote results to {out}/ (open misfit.asc, tracks.geojson and candidates.geojson in QGIS)")


def cmd_simulate(a):
    from .simulate import DEFAULT_FLIGHTS, simulate
    flights = DEFAULT_FLIGHTS[: a.flights]
    truth = simulate(Path(a.out), flights=flights, seed=a.seed)
    print(f"Wrote synthetic recording and {len(flights)} track(s) to {a.out}/")
    print(f"Recording start: {truth['start_utc']}  true position: "
          f"{truth['mic_lat']}, {truth['mic_lon']}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="doppler-geo",
                                description="Geolocate a recording from aircraft Doppler curves and ADS-B tracks.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("spectrogram", help="Save a spectrogram image of a WAV file")
    s.add_argument("audio"); s.add_argument("--out", default="spectrogram.png")
    s.add_argument("--fmin", type=float, default=20); s.add_argument("--fmax", type=float, default=1000)
    s.add_argument("--win", type=float, default=0.5, help="window length (s)")
    s.add_argument("--hop", type=float, default=0.1, help="step between frames (s)")
    s.add_argument("--overlay", nargs="*", help="curve CSV files to draw on top")
    s.set_defaults(func=cmd_spectrogram)

    e = sub.add_parser("extract", help="Follow one tone in a frequency band and save the curve")
    e.add_argument("audio")
    e.add_argument("--fmin", type=float, required=True); e.add_argument("--fmax", type=float, required=True)
    e.add_argument("--t0", type=float, help="start of the pass (s from start of file)")
    e.add_argument("--t1", type=float, help="end of the pass (s from start of file)")
    e.add_argument("--win", type=float, default=0.5); e.add_argument("--hop", type=float, default=0.1)
    e.add_argument("--max-slope", type=float, default=15.0, help="max change in Hz per second")
    e.add_argument("--penalty", type=float, default=1.0, help="dB penalty per bin of jump")
    e.add_argument("--min-snr", type=float, default=6.0, help="drop frames weaker than this (dB)")
    e.add_argument("--out", required=True); e.add_argument("--png")
    e.set_defaults(func=cmd_extract)

    l = sub.add_parser("locate", help="Search for the recording position")
    l.add_argument("--event", nargs=2, action="append", required=True, metavar=("CURVE", "TRACK"),
                   help="curve CSV and the matching aircraft track (CSV or readsb JSON); repeat per aircraft")
    l.add_argument("--start", help="UTC time of the first sample of the recording, ISO 8601")
    l.add_argument("--temp", type=float, default=10.0, help="air temperature (C)")
    l.add_argument("--ground-alt", type=float, default=0.0,
                   help="height of the microphone on the same datum as the aircraft altitude (m)")
    l.add_argument("--radius", type=float, default=5.0, help="half-width of the search square (km)")
    l.add_argument("--step", type=float, help="grid step (m); default radius/150")
    l.add_argument("--center", nargs=2, type=float, metavar=("LAT", "LON"),
                   help="centre of the search; default is under the aircraft where the curve falls fastest")
    l.add_argument("--time-tolerance", type=float, default=0.0,
                   help="allow the recording clock to be off by up to this many seconds")
    l.add_argument("--max-samples", type=int, default=150, help="curve points used per pass")
    l.add_argument("--candidates", type=int, default=5)
    l.add_argument("--truth", help="truth.json from simulate (for testing)")
    l.add_argument("--out", default="results")
    l.set_defaults(func=cmd_locate)

    m = sub.add_parser("simulate", help="Create a synthetic test case with a known answer")
    m.add_argument("--out", default="examples/synthetic")
    m.add_argument("--flights", type=int, default=2, choices=[1, 2])
    m.add_argument("--seed", type=int, default=1)
    m.set_defaults(func=cmd_simulate)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
