import numpy as np

from doppler_geo.physics import DenseTrack, doppler_ratio, speed_of_sound
from doppler_geo.simulate import straight_track

C = speed_of_sound(10.0)


def brute_force(track, obs, ta, c):
    """Solve ta = te + |P(te) - X| / c by bisection, then apply the Doppler formula."""
    lo, hi = ta - 60.0, ta
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p, _, _ = track.interp(np.array([mid]))
        g = mid + np.linalg.norm(p[0] - obs) / c - ta
        lo, hi = (mid, hi) if g < 0 else (lo, mid)
    te = 0.5 * (lo + hi)
    p, v, _ = track.interp(np.array([te]))
    d = p[0] - obs
    r = np.linalg.norm(d)
    return te, 1.0 / (1.0 + d @ v[0] / (r * c))


def test_ratio_matches_brute_force():
    trk = straight_track((0.0, 0.0), 35.0, 800.0, 70.0, 500.0, 100.0, 0.0, 200.0)
    obs = np.array([[0.0, 0.0, 0.0]])
    ta = np.array([60.0, 95.0, 101.0, 104.0, 140.0])
    ratio, te, _, valid = doppler_ratio(trk, obs, ta, C)
    assert valid.all()
    for k, t in enumerate(ta):
        te_ref, r_ref = brute_force(trk, obs[0], t, C)
        assert abs(te[0, k] - te_ref) < 1e-6
        assert abs(ratio[0, k] - r_ref) < 1e-9


def test_pitch_falls_through_the_pass():
    trk = straight_track((0.0, 0.0), 90.0, 500.0, 60.0, 300.0, 50.0, 0.0, 100.0)
    ratio, _, _, _ = doppler_ratio(trk, np.array([[0.0, 0.0, 0.0]]), np.linspace(20, 80, 61), C)
    r = ratio[0]
    assert r[0] > 1.0 > r[-1]
    assert np.all(np.diff(r) < 0)
    # Far from the aircraft the ratio tends to 1 / (1 -/+ v/c)
    assert abs(r[0] - 1 / (1 - 60 / C)) < 0.03


def test_speed_of_sound():
    assert abs(speed_of_sound(0.0) - 331.3) < 1e-9
    assert 340 < speed_of_sound(20.0) < 345
