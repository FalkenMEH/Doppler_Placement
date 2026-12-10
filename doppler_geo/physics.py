"""Acoustic Doppler model for a moving aircraft and a stationary microphone.

Coordinates are local and metric (x east, y north, z up, in metres), for
example a UTM projection with heights relative to the microphone.

A tone emitted with frequency f0 at time te is heard at time ta, where

    ta = te + |P(te) - X| / c

and the heard frequency is

    f = f0 / (1 + (P(te) - X) . V(te) / (|P(te) - X| * c))

P and V are the aircraft position and velocity, X the microphone and c the
speed of sound. The denominator is exactly d(ta)/d(te), which is also the
derivative used to solve for te with Newton's method. Still air is assumed.
"""

from __future__ import annotations

import numpy as np


def speed_of_sound(temp_c: float = 15.0) -> float:
    """Speed of sound in dry air (m/s) at a temperature in degrees Celsius."""
    return 331.3 * np.sqrt(1.0 + temp_c / 273.15)


class DenseTrack:
    """An aircraft path sampled on a uniform time grid.

    t0   : unix time of the first sample (s)
    dt   : sample spacing (s)
    pos  : (n, 3) positions in metres
    vel  : (n, 3) velocities in m/s
    """

    def __init__(self, t0: float, dt: float, pos: np.ndarray, vel: np.ndarray):
        self.t0 = float(t0)
        self.dt = float(dt)
        self.pos = np.asarray(pos, dtype=float)
        self.vel = np.asarray(vel, dtype=float)
        if self.pos.shape != self.vel.shape or self.pos.shape[1] != 3:
            raise ValueError("pos and vel must both have shape (n, 3)")
        if len(self.pos) < 2:
            raise ValueError("a track needs at least two samples")

    @property
    def t_end(self) -> float:
        return self.t0 + self.dt * (len(self.pos) - 1)

    def times(self) -> np.ndarray:
        return self.t0 + self.dt * np.arange(len(self.pos))

    def interp(self, t: np.ndarray):
        """Linear interpolation of position and velocity at times t (any shape).

        Returns (pos, vel, valid) where pos and vel have shape t.shape + (3,)
        and valid marks times inside the track.
        """
        t = np.asarray(t, dtype=float)
        u = (t - self.t0) / self.dt
        n = len(self.pos)
        valid = (u >= 0.0) & (u <= n - 1)
        i = np.clip(np.floor(u).astype(np.int64), 0, n - 2)
        w = np.clip(u - i, 0.0, 1.0)[..., None]
        p = self.pos[i] * (1.0 - w) + self.pos[i + 1] * w
        v = self.vel[i] * (1.0 - w) + self.vel[i + 1] * w
        return p, v, valid


def doppler_ratio(track: DenseTrack, observers: np.ndarray, t_arrival: np.ndarray,
                  c: float, iterations: int = 5):
    """Heard/emitted frequency ratio for each observer and arrival time.

    observers : (N, 3) microphone positions
    t_arrival : (M,) unix times at which the sound is heard

    Returns (ratio, t_emit, distance, valid), each of shape (N, M).
    """
    obs = np.atleast_2d(np.asarray(observers, dtype=float))
    ta = np.asarray(t_arrival, dtype=float)

    # Start from the straight-line delay to where the aircraft is at ta.
    p, _, _ = track.interp(ta)
    d = p[None, :, :] - obs[:, None, :]
    r = np.linalg.norm(d, axis=-1)
    te = ta[None, :] - r / c

    for _ in range(iterations):
        p, v, _ = track.interp(te)
        d = p - obs[:, None, :]
        r = np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
        g = te + r / c - ta[None, :]
        gp = 1.0 + np.einsum("nmk,nmk->nm", d, v) / (r * c)
        te = te - g / gp

    p, v, valid = track.interp(te)
    d = p - obs[:, None, :]
    r = np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
    gp = 1.0 + np.einsum("nmk,nmk->nm", d, v) / (r * c)
    ratio = 1.0 / gp
    return ratio, te, r, valid
