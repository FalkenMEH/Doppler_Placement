"""Write results as files QGIS opens directly, with matching .qml styles.

QGIS loads a .qml file automatically when it sits next to a layer file with
the same base name (for example misfit.asc + misfit.qml).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

NODATA = -9999.0


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


# ---------------------------------------------------------------- raster

def write_ascii_grid(path: Path, x: np.ndarray, y: np.ndarray, Z: np.ndarray, crs):
    """ESRI ASCII grid (north-up) plus .prj with the CRS."""
    step = float(x[1] - x[0])
    data = np.where(np.isfinite(Z), Z, NODATA)[::-1]          # first row = north
    with open(path, "w") as f:
        f.write(f"ncols {len(x)}\nnrows {len(y)}\n")
        f.write(f"xllcorner {x[0] - step / 2:.3f}\nyllcorner {y[0] - step / 2:.3f}\n")
        f.write(f"cellsize {step:.3f}\nNODATA_value {NODATA:g}\n")
        for row in data:
            f.write(" ".join(f"{v:.4f}" for v in row) + "\n")
    path.with_suffix(".prj").write_text(crs.to_wkt(version="WKT1_ESRI"))


def raster_qml(vmin: float, vmax: float) -> str:
    """Single-band pseudocolour style: low misfit = strong red, high = transparent."""
    stops = [(0.00, "#99000d", 235), (0.15, "#e31a1c", 215), (0.35, "#fd8d3c", 180),
             (0.65, "#fecc5c", 120), (1.00, "#ffffb2", 0)]
    items = "\n".join(
        f'          <item label="{vmin + s * (vmax - vmin):.2f}" value="{vmin + s * (vmax - vmin):.6f}" '
        f'color="{col}" alpha="{a}"/>' for s, col, a in stops)
    return f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34" styleCategories="AllStyleCategories">
  <pipe>
    <rasterrenderer type="singlebandpseudocolor" band="1" opacity="0.85" alphaBand="-1" nodataColor="" classificationMin="{vmin:.6f}" classificationMax="{vmax:.6f}">
      <minMaxOrigin>
        <limits>None</limits>
        <extent>WholeRaster</extent>
        <statAccuracy>Estimated</statAccuracy>
        <cumulativeCutLower>0.02</cumulativeCutLower>
        <cumulativeCutUpper>0.98</cumulativeCutUpper>
        <stdDevFactor>2</stdDevFactor>
      </minMaxOrigin>
      <rastershader>
        <colorrampshader colorRampType="INTERPOLATED" classificationMode="1" clip="0" minimumValue="{vmin:.6f}" maximumValue="{vmax:.6f}" labelPrecision="2">
{items}
        </colorrampshader>
      </rastershader>
    </rasterrenderer>
  </pipe>
</qgis>
"""


# ---------------------------------------------------------------- vector

def _line_qml(color: str, width: float) -> str:
    return f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34" styleCategories="AllStyleCategories">
  <renderer-v2 symbollevels="0" type="singleSymbol">
    <symbols>
      <symbol alpha="1" type="line" name="0">
        <layer pass="0" class="SimpleLine" locked="0">
          <prop k="capstyle" v="round"/>
          <prop k="joinstyle" v="round"/>
          <prop k="line_color" v="{color}"/>
          <prop k="line_style" v="solid"/>
          <prop k="line_width" v="{width}"/>
          <prop k="line_width_unit" v="MM"/>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""


def _point_qml(color: str, size: float, shape: str) -> str:
    return f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34" styleCategories="AllStyleCategories">
  <renderer-v2 symbollevels="0" type="singleSymbol">
    <symbols>
      <symbol alpha="1" type="marker" name="0">
        <layer pass="0" class="SimpleMarker" locked="0">
          <prop k="angle" v="0"/>
          <prop k="color" v="{color}"/>
          <prop k="outline_color" v="0,0,0,255"/>
          <prop k="color_border" v="0,0,0,255"/>
          <prop k="name" v="{shape}"/>
          <prop k="outline_style" v="solid"/>
          <prop k="outline_width" v="0.4"/>
          <prop k="outline_width_unit" v="MM"/>
          <prop k="size" v="{size}"/>
          <prop k="size_unit" v="MM"/>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""


def write_geojson(path: Path, features: list[dict]):
    fc = {"type": "FeatureCollection", "features": features}
    path.write_text(json.dumps(fc, indent=1))


def track_features(events, frame, pad_s: float = 120.0) -> list[dict]:
    feats = []
    for ev in events:
        t0 = ev.t_abs.min() - pad_s
        t1 = ev.t_abs.max() + pad_s
        tt = ev.track.times()
        sel = (tt >= t0) & (tt <= t1)
        idx = np.nonzero(sel)[0][::20]          # one vertex per second
        lat, lon = frame.latlon(ev.track.pos[idx, 0], ev.track.pos[idx, 1])
        feats.append({"type": "Feature",
                      "properties": {"event": ev.name, "start_utc": iso(tt[idx[0]]),
                                     "end_utc": iso(tt[idx[-1]])},
                      "geometry": {"type": "LineString",
                                   "coordinates": [[float(a), float(b)] for a, b in zip(lon, lat)]}})
    return feats


def candidate_features(cands, frame) -> list[dict]:
    feats = []
    for rank, c in enumerate(cands, 1):
        lat, lon = frame.latlon(c.x, c.y)
        props = {"rank": rank, "score": round(c.score, 4), "lat": round(float(lat), 6),
                 "lon": round(float(lon), 6)}
        for e in c.events:
            k = e["event"]
            props[f"{k}_rms_hz"] = round(e["rms_hz"], 3)
            props[f"{k}_f0_hz"] = round(e["f0_hz"], 3)
            props[f"{k}_cpa_m"] = round(e["cpa_distance_m"], 1)
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]}})
    return feats


def colour_range(Z):
    finite = Z[np.isfinite(Z)]
    vmin = float(finite.min())
    return vmin, vmin + max(1.0, 4 * vmin)


def write_all(out: Path, grid, cands, events, frame, crs):
    """misfit.asc holds the rms misfit in Hz: low values = likely positions."""
    out.mkdir(parents=True, exist_ok=True)
    write_ascii_grid(out / "misfit.asc", grid.x, grid.y, grid.combined_hz, crs)
    (out / "misfit.qml").write_text(raster_qml(*colour_range(grid.combined_hz)))
    write_geojson(out / "tracks.geojson", track_features(events, frame))
    (out / "tracks.qml").write_text(_line_qml("31,120,180,255", 0.6))
    write_geojson(out / "candidates.geojson", candidate_features(cands, frame))
    (out / "candidates.qml").write_text(_point_qml("0,255,255,255", 4.0, "star"))


# ---------------------------------------------------------------- figures

def plot_fits(out: Path, events, cands, t_start: float | None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not cands:
        return
    best = cands[0]
    fig, axes = plt.subplots(len(events), 1, figsize=(9, 3.2 * len(events)), dpi=110, squeeze=False)
    for ax, ev, info in zip(axes[:, 0], events, best.events):
        t0 = t_start if t_start is not None else ev.t_abs.min()
        ax.plot(ev.t_abs - t0, ev.f_obs, ".", ms=3, label="heard (from spectrogram)")
        ax.plot(ev.t_abs - t0, info["model_f"], "-", lw=1.5,
                label=f"model at best position (f0 {info['f0_hz']:.1f} Hz)")
        ax.set_title(f"{ev.name}: rms {info['rms_hz']:.2f} Hz, closest approach "
                     f"{info['cpa_distance_m']:.0f} m")
        ax.set_xlabel("Time from start of recording (s)")
        ax.set_ylabel("Hz")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fit.png")
    plt.close(fig)


def plot_map(out: Path, grid, cands, events, truth_xy=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 7), dpi=110)
    vmin, vmax = colour_range(grid.combined_hz)
    im = ax.pcolormesh(grid.x, grid.y, grid.combined_hz, shading="auto", cmap="inferno_r",
                       vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label="rms misfit (Hz), low = likely")
    for ev in events:
        ax.plot(ev.track.pos[::20, 0], ev.track.pos[::20, 1], "-", lw=1, label=ev.name)
    for i, c in enumerate(cands, 1):
        ax.plot(c.x, c.y, "c*", ms=12 if i == 1 else 8, mec="k")
        ax.annotate(str(i), (c.x, c.y), xytext=(4, 4), textcoords="offset points", color="c")
    if truth_xy is not None:
        ax.plot(*truth_xy, "g+", ms=16, mew=2, label="true position")
    ax.set_xlim(grid.x[0], grid.x[-1]); ax.set_ylim(grid.y[0], grid.y[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Where could the recording have been made?")
    fig.tight_layout()
    fig.savefig(out / "map.png")
    plt.close(fig)
