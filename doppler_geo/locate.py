"""Find where on the ground a Doppler curve could have been recorded."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.optimize import minimize

from .physics import DenseTrack, doppler_ratio


@dataclass
class Event:
    """One aircraft pass: the heard curve plus that aircraft's track."""
    name: str
    t_abs: np.ndarray        # unix time of each curve sample (s)
    f_obs: np.ndarray        # heard frequency (Hz)
    track: DenseTrack

    def decimated(self, max_samples: int) -> "Event":
        if len(self.t_abs) <= max_samples:
            return self
        idx = np.unique(np.linspace(0, len(self.t_abs) - 1, max_samples).round().astype(int))
        return Event(self.name, self.t_abs[idx], self.f_obs[idx], self.track)

    def steepest_time(self) -> float:
        """Time where the curve falls fastest: close to the closest approach."""
        order = np.argsort(self.t_abs)
        t, f = self.t_abs[order], self.f_obs[order]
        k = max(1, len(t) // 20)
        fs = np.convolve(f, np.ones(k) / k, mode="same")
        slope = np.gradient(fs, t)
        inner = slice(k, len(t) - k) if len(t) > 2 * k + 2 else slice(None)
        j = np.argmin(slope[inner]) + (inner.start or 0)
        return float(t[j])


def fit_event(event: Event, observers: np.ndarray, c: float, offset: float = 0.0,
              chunk: int = 4000):
    """Least-squares fit of the emitted frequency f0 at each observer position.

    `offset` shifts the curve times (clock error of the recording).
    Returns dict with rms (Hz) and f0 (Hz), each shape (N,).
    """
    N = len(observers)
    rms_all = np.full(N, np.inf)
    f0_all = np.full(N, np.nan)
    f = event.f_obs
    ta = event.t_abs + offset
    for s in range(0, N, chunk):
        obs = observers[s:s + chunk]
        r, _, _, valid = doppler_ratio(event.track, obs, ta, c)
        w = valid.astype(float)
        num = (w * r * f[None, :]).sum(1)
        den = (w * r * r).sum(1)
        f0 = num / np.maximum(den, 1e-12)
        res = (f[None, :] - f0[:, None] * r) * w
        n = w.sum(1)
        rms = np.sqrt((res ** 2).sum(1) / np.maximum(n, 1))
        rms[n < 0.8 * len(f)] = np.inf      # curve not covered by the track
        rms_all[s:s + chunk] = rms
        f0_all[s:s + chunk] = f0
    return {"rms": rms_all, "f0": f0_all}


@dataclass
class GridResult:
    x: np.ndarray            # (nx,) easting of cell centres
    y: np.ndarray            # (ny,) northing of cell centres
    combined: np.ndarray     # (ny, nx) combined misfit, 1.0 = as good as each event's best
    combined_hz: np.ndarray  # (ny, nx) root-mean-square of the per-pass rms values (Hz)
    per_event: list          # list of (ny, nx) rms in Hz
    ref_rms: list            # best rms per event (Hz)
    offset: np.ndarray       # (ny, nx) best common clock offset (s)
    step: float


@dataclass
class Candidate:
    x: float
    y: float
    score: float
    offset: float = 0.0
    events: list = field(default_factory=list)   # per event dict


def grid_search(events: list[Event], center_xy, radius_m: float, step_m: float, c: float,
                offsets=(0.0,)) -> GridResult:
    """Evaluate every grid cell. All passes share one clock offset (same recording)."""
    cx, cy = center_xy
    xs = np.arange(cx - radius_m, cx + radius_m + step_m / 2, step_m)
    ys = np.arange(cy - radius_m, cy + radius_m + step_m / 2, step_m)
    X, Y = np.meshgrid(xs, ys)
    obs = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    best_hz = np.full(X.size, np.inf)
    best_off = np.zeros(X.size)
    per = [np.full(X.size, np.inf) for _ in events]
    for off in offsets:
        rms = [fit_event(ev, obs, c, off)["rms"] for ev in events]
        hz = np.sqrt(np.mean([r ** 2 for r in rms], axis=0))
        better = hz < best_hz
        best_hz[better] = hz[better]
        best_off[better] = off
        for i in range(len(events)):
            per[i][better] = rms[i][better]
    refs = [float(np.min(p[np.isfinite(p)])) if np.isfinite(p).any() else np.inf for p in per]
    comb = np.sqrt(np.mean([(p / max(r, 1e-6)) ** 2 for p, r in zip(per, refs)], axis=0))
    shape = X.shape
    return GridResult(xs, ys, comb.reshape(shape), best_hz.reshape(shape),
                      [p.reshape(shape) for p in per], refs, best_off.reshape(shape), step_m)


def _score_at(xy, events, c, refs, offsets):
    """Best combined score at one position, over the allowed clock offsets."""
    obs = np.array([[xy[0], xy[1], 0.0]])
    best, best_off = np.inf, 0.0
    for off in offsets:
        tot = 0.0
        for ev, ref in zip(events, refs):
            rms = fit_event(ev, obs, c, off)["rms"][0]
            tot += (rms / max(ref, 1e-6)) ** 2
        sc = np.sqrt(tot / len(events))
        if sc < best:
            best, best_off = sc, off
    return best, best_off


def find_candidates(grid: GridResult, events: list[Event], c: float, offsets=(0.0,),
                    n_max: int = 5, min_sep_m: float = 300.0) -> list[Candidate]:
    """Refine the best local minima of the grid. `offsets` here can be finer than
    the ones used for the grid, since only single points are evaluated."""
    Z = np.where(np.isfinite(grid.combined), grid.combined, np.inf)
    size = max(3, int(round(min_sep_m / grid.step)) | 1)
    local_min = (Z == minimum_filter(Z, size=size, mode="nearest")) & np.isfinite(Z)
    iy, ix = np.nonzero(local_min)
    order = np.argsort(Z[iy, ix])
    seeds = [(grid.x[ix[k]], grid.y[iy[k]]) for k in order[: n_max * 3]]

    refs = grid.ref_rms
    out: list[Candidate] = []
    for sx, sy in seeds:
        res = minimize(lambda p: _score_at(p, events, c, refs, offsets)[0], x0=[sx, sy],
                       method="Nelder-Mead",
                       options={"xatol": 1.0, "fatol": 1e-4, "initial_simplex":
                                [[sx, sy], [sx + grid.step, sy], [sx, sy + grid.step]]})
        x, y = res.x
        if any(np.hypot(x - o.x, y - o.y) < min_sep_m for o in out):
            continue
        sc, off = _score_at((x, y), events, c, refs, offsets)
        out.append(Candidate(float(x), float(y), float(sc), float(off)))
        if len(out) >= n_max:
            break

    for cnd in out:
        obs = np.array([[cnd.x, cnd.y, 0.0]])
        for ev in events:
            fit = fit_event(ev, obs, c, cnd.offset)
            r, te, dist, valid = doppler_ratio(ev.track, obs, ev.t_abs + cnd.offset, c)
            # Closest approach of the aircraft to the microphone (along the whole track)
            d = np.linalg.norm(ev.track.pos - obs[0], axis=1)
            j = int(np.argmin(d))
            cnd.events.append({
                "event": ev.name,
                "rms_hz": float(fit["rms"][0]),
                "f0_hz": float(fit["f0"][0]),
                "time_offset_s": cnd.offset,
                "cpa_distance_m": float(d[j]),
                "cpa_height_m": float(ev.track.pos[j, 2]),
                "cpa_time_unix": float(ev.track.t0 + j * ev.track.dt),
                "model_f": (fit["f0"][0] * r[0]).tolist(),
            })

    # Re-score against the best fit actually found for each pass, so the best
    # candidate scores close to 1.0 and the others show how much worse they fit.
    if out:
        best = [min([refs[i]] + [cnd.events[i]["rms_hz"] for cnd in out]) for i in range(len(events))]
        for cnd in out:
            cnd.score = float(np.sqrt(np.mean([(e["rms_hz"] / max(b, 1e-6)) ** 2
                                               for e, b in zip(cnd.events, best)])))
        out.sort(key=lambda cnd: cnd.score)
    return out


def auto_center(events: list[Event]) -> tuple[float, float]:
    pts = []
    for ev in events:
        p, _, _ = ev.track.interp(np.array([ev.steepest_time()]))
        pts.append(p[0, :2])
    return tuple(np.mean(pts, axis=0))
