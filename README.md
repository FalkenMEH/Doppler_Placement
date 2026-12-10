# doppler-geo

**Find where an audio recording was made from the Doppler shift of passing aircraft, and map the answer in QGIS.**

When a propeller plane or helicopter flies past a microphone, its engine tone slides from high to low. The exact shape of that slide depends on how far away the microphone was and on which side of the flight path. Match the slide against the aircraft's ADS-B track, and only a few spots on the ground fit. Add a second aircraft on a different heading, and usually only one spot fits.

![Spectrogram with two Doppler curves](docs/spectrogram.png)

This tool does the matching. It takes:

1. **The curve** you see in the spectrogram (time and frequency), traced automatically or by hand in Sonic Visualiser.
2. **The aircraft's track** from ADS-B (a CSV, or a readsb/tar1090 trace file).
3. **The UTC start time** of the recording.

It returns a heat map of likely recording positions, the best candidate points and the flight tracks, as files that open styled in QGIS.

| One aircraft: two mirror-image answers | Two aircraft: one answer |
| --- | --- |
| ![One pass](docs/map_one_pass.png) | ![Two passes](docs/map_two_passes.png) |

---

## Contents

- [Install](#install)
- [Try it in two minutes](#try-it-in-two-minutes)
- [Use it on a real recording](#use-it-on-a-real-recording)
- [Open the results in QGIS](#open-the-results-in-qgis)
- [How it works](#how-it-works)
- [How accurate is it?](#how-accurate-is-it)
- [Limitations](#limitations)
- [Use it responsibly](#use-it-responsibly)
- [Project layout and tests](#project-layout-and-tests)

## Install

You need Python 3.10 or newer. Clone or download this repository, open a terminal in its folder and run:

```bash
pip install -r requirements.txt
```

All commands run as `python -m doppler_geo <command>`. If you install the package (`pip install .`), you can type `doppler-geo <command>` instead.

## Try it in two minutes

The `simulate` command makes a test case with a known answer: a three-minute recording of two light aircraft passing a microphone near Gardermoen, plus their ADS-B tracks.

```bash
# 1. Make the test case
python -m doppler_geo simulate --out examples/synthetic

# 2. Trace each aircraft's tone in the spectrogram
python -m doppler_geo extract examples/synthetic/recording.wav --fmin 70 --fmax 135 --t0 5 --t1 90 --out examples/synthetic/curve_LN-ABC.csv
python -m doppler_geo extract examples/synthetic/recording.wav --fmin 85 --fmax 165 --t0 95 --t1 178 --out examples/synthetic/curve_LN-XYZ.csv

# 3. Search for the microphone
python -m doppler_geo locate \
  --event examples/synthetic/curve_LN-ABC.csv examples/synthetic/track_LN-ABC.csv \
  --event examples/synthetic/curve_LN-XYZ.csv examples/synthetic/track_LN-XYZ.csv \
  --start 2026-11-01T11:00:00Z --temp 5 --radius 4 \
  --truth examples/synthetic/truth.json --out examples/synthetic/results_two_passes
```

Output:

```
Candidates (lower score is better, 1.0 = fits every pass as well as possible):
  1. 60.20500, 11.06500  score 1.00  (0 m from truth)
       track_LN-ABC: rms 0.02 Hz, f0 96.0 Hz, closest approach 1083 m at 2026-11-01T11:00:44.979Z
       track_LN-XYZ: rms 0.03 Hz, f0 118.0 Hz, closest approach 1499 m at 2026-11-01T11:02:15.011Z
```

The `examples/synthetic` folder in this repository already contains all of these files and results.

## Use it on a real recording

### 1. Prepare the audio

- Convert to **WAV** (Sonic Visualiser, Audacity or ffmpeg can do this). Mono or stereo both work.
- Find the **UTC time of the first sample**. Phone recordings often store a creation time in the file metadata; check whether it is local time or UTC. If you are unsure of the clock, use `--time-tolerance` (see below).

### 2. Find the pass in the spectrogram

```bash
python -m doppler_geo spectrogram recording.wav --fmin 20 --fmax 600 --out spectrogram.png
```

Look for a line that slides down in an S-shape. Propellers and helicopter rotors give strong, steady tones (the blade-passing frequency and its harmonics). Any harmonic works, as long as you follow the same line through the whole pass.

### 3. Trace the curve

**Automatically:**

```bash
python -m doppler_geo extract recording.wav --fmin 70 --fmax 140 --t0 20 --t1 95 --out curve.csv
```

Choose a band (`--fmin`, `--fmax`) that holds the line through the whole pass and no stronger line, and a time window (`--t0`, `--t1`, seconds from the start of the file). Always check the picture it writes (`curve.png`): the cyan dots must follow your line.

**By hand in Sonic Visualiser** (best for noisy recordings):

1. Open the WAV and choose **Layer → Add Peak Frequency Spectrogram**.
2. Choose **Layer → Add New Time Values Layer** and click points along the line.
3. Choose **File → Export Annotation Layer...** and save as CSV.

The tool reads that file directly: the first column is time in seconds, the second the frequency in Hz.

### 4. Get the aircraft's track

You need the ADS-B positions of the aircraft that made the sound, covering the time of the pass. Two formats are supported:

- **CSV** with columns `time` (UTC, ISO 8601 or unix seconds), `lat`, `lon` and `alt_ft` or `alt_m`. Geometric (GNSS) altitude is better than barometric; name the column `alt_geom_ft` and the tool notes it.
- **readsb / tar1090 trace JSON** (`trace_full_<hex>.json`), the format used by readsb-based trackers and their history archives, such as the openly licensed archives from adsb.lol. Geometric altitude is used when the file has it.

Which aircraft was it? Open a flight tracker's history for the time and place, and look for aircraft passing within a few kilometres while the tone was loud.

### 5. Run the search

```bash
python -m doppler_geo locate \
  --event curve1.csv track1.json \
  --event curve2.csv track2.csv \
  --start 2026-11-02T14:03:10Z \
  --temp 8 --ground-alt 190 --radius 5 \
  --out results
```

| Option | What it does |
| --- | --- |
| `--event CURVE TRACK` | One aircraft pass. Repeat for each aircraft. |
| `--start` | UTC time of the first sample of the recording. |
| `--temp` | Air temperature in °C. It sets the speed of sound (about 0.6 m/s per °C). |
| `--ground-alt` | Height of the microphone in metres, on the same datum as the aircraft altitude. ADS-B geometric altitude is measured from the WGS84 ellipsoid, not sea level. The difference (the geoid height) is tens of metres in Norway, so add it to a height above sea level. |
| `--radius` | Half-width of the search square in km, centred under the aircraft where the tone falls fastest. Use `--center LAT LON` to move it. |
| `--time-tolerance` | Let the recording clock be off by up to this many seconds. All passes share the same offset. |
| `--step` | Grid spacing in metres (default: radius / 100). |

## Open the results in QGIS

Drag these three files from the `results` folder into QGIS. Each has a matching `.qml` style file next to it, which QGIS applies automatically:

| File | What it shows |
| --- | --- |
| `misfit.asc` | Heat map of how well the model fits at each spot, as rms error in Hz. Red = good fit, transparent = poor. Projected in the local UTM zone (`misfit.prj`). |
| `candidates.geojson` | The best positions as stars, with the score, fitted tone and closest-approach distance for each pass in the attribute table. |
| `tracks.geojson` | The flight tracks during the passes. |

Add a background map, for example Kartverket's topographic map, to see the terrain. The folder also contains `fit.png` (heard curve versus model), `map.png` (a quick-look map) and `report.json` (every number above).

![Heard curve versus model](docs/fit.png)

## How it works

A tone emitted with frequency f₀ when the aircraft is at position **P**(tₑ) reaches the microphone at **X** at time

  tₐ = tₑ + |**P**(tₑ) − **X**| / c

and is heard with frequency

  f = f₀ / (1 + (**P** − **X**) · **V** / (|**P** − **X**| · c))

where **V** is the aircraft's velocity and c the speed of sound.

For every point on a grid around the flight path the tool:

1. Solves the first equation for the emission time of each curve sample (Newton's method).
2. Predicts the shape of the Doppler curve from the second equation.
3. Fits the unknown engine tone f₀ by least squares and records the rms misfit in Hz.

The best local minima are then refined to metre precision.

The ADS-B track is smoothed with a spline before velocities are computed. Raw positions have a few metres of noise, which would otherwise give errors of several m/s in speed, or 1–2 % in the predicted pitch.

**Why one aircraft gives two answers:** a straight flight line looks the same from both sides. The curve tells you how far away you were and when the aircraft was closest, but not which side you were on. A second aircraft on a different heading breaks the tie, and so does a turning aircraft.

## How accurate is it?

These are tested results on simulated data, not guarantees for real recordings:

| Case | Error |
| --- | --- |
| Two passes, clean audio, exact clock and temperature | 0–1 m |
| One pass | Correct spot found, plus its mirror image on the other side of the track |
| Two passes with noisy audio, ADS-B every 5 s, +150 ft altitude error, temperature off by 5 °C and clock off by 2 s (with `--time-tolerance 3`) | about 70 m |

Real recordings add wind, echoes, changing engine power and overlapping sounds. Treat the result as a search area to check against other evidence, not as proof on its own.

## Limitations

- **Still air.** Wind shifts the result, by roughly the wind speed times the sound's travel time.
- **Steady engine tone.** The model assumes the aircraft emits the same frequency through the pass. Power changes during climbs or approaches break this.
- **The microphone must not move** during the pass.
- **Altitude datum.** Mixing barometric altitude with a ground height above sea level adds error. Prefer geometric altitude and give `--ground-alt` on the same datum.
- **Jets** are harder: high altitude means a weak, slow curve, and their tones are less pure than a propeller's.
- **The right aircraft.** A curve matched against the wrong track gives a confident wrong answer. Check that the time of closest approach in the report matches when the tone was loudest.

## Use it responsibly

This technique can reveal where a person was. Use it only with a legal basis and a clear purpose, on recordings you are entitled to analyse, and treat results as leads to verify. Never present a single unverified estimate as a fact.

## Project layout and tests

```
doppler_geo/
  physics.py    Doppler and travel-time model (Newton solve for emission time)
  flight.py     ADS-B loaders (CSV, readsb trace JSON), UTM projection, smoothing
  audio.py      WAV loading, spectrogram, ridge tracking, Sonic Visualiser import
  locate.py     Grid search, shared clock offset, candidate refinement
  export.py     ASCII grid + .prj, GeoJSON, QGIS .qml styles, figures
  simulate.py   Synthetic flyovers with a known answer
  cli.py        Command line interface
tests/          Physics checked against brute force, file formats, end-to-end run
examples/       The synthetic test case with results
```

Run the tests with `pip install pytest` and then `pytest`. GitHub Actions runs them on every push.

## Licence

MIT. See [LICENSE](LICENSE).
