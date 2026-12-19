import numpy as np
from conformalnbeats import ConformalNBEATS, ConformalNBEATSConfig, ConformalNHITS, ConformalNHITSConfig


def test_causality_and_monotonicity():
    rng = np.random.default_rng(42)
    t = np.arange(260, dtype=np.float64)
    y = 15.0 + 0.04 * t + 3.0 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 0.5, 260)
    yc = y.copy()
    yc[200:] += 1e6

    for cls in (ConformalNBEATS, ConformalNHITS):
        o1 = cls().fit(y[:200]).predict_quantiles(horizon=12)
        o2 = cls().fit(yc[:200]).predict_quantiles(horizon=12)
        assert np.max(np.abs(o1["quantiles"] - o2["quantiles"])) == 0.0
        assert np.all(np.diff(o1["quantiles"], axis=1) >= -1e-12)


def test_edge_cases_and_streaming():
    rng = np.random.default_rng(7)
    cases = [
        1e10 + 1e7 * np.sin(np.arange(160) * 2 * np.pi / 12.0),
        np.zeros(100),
        np.maximum(0.0, rng.poisson(2.0, 160).astype(float)),
        np.linspace(1.0, 25.0, 24),
    ]
    for cls in (ConformalNBEATS, ConformalNHITS):
        for y in cases:
            m = cls().fit(y[:-6])
            q = m.predict_quantiles(horizon=6)["quantiles"]
            assert np.isfinite(q).all()
            for yt in y[-6:]:
                p = m.predict()
                lo, hi = m.predict_interval(0.05)
                assert np.isfinite([p, lo, hi]).all() and hi >= lo
                m.update(float(yt))
