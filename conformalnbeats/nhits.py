"""ConformalNHITS — Multi-Rate Hierarchical Interpolation Forecaster with Native Conformal Prediction.

Pure-NumPy/BLAS analytical realization of N-HiTS (Challu et al., AAAI 2023) upgraded with native
distribution-free Conformal Prediction:
  - Stack 1 (Coarse Multi-Rate Pooling & Interpolation): Downsamples history at rate k_coarse (AvgPool +
    local envelope), fits damped orthogonal trend + coarse knot forecast, and linearly interpolates backcast/forecast.
  - Stack 2 (Medium Multi-Rate Seasonal Stack): Medium-rate pooling (k_med) + auto-ACF multi-period Fourier
    + phase-aligned seasonal pool with hierarchical upsampling.
  - Stack 3 (Fine-Scale k=1 High-Frequency Residual Stack): Shift-invariant level-centered AR + seasonal lags
    (t-m, t-2m) + Random Fourier Feature nonlinear residual block with online GCV/WIS gating.
  - Stack 4 (Native Direct k-Step Conformal Probabilistic Layer): Forecast-error-scaled direct k-step conformal
    pools + online ACI for abrupt regime shifts + causal non-negativity & flat-run guard + strictly monotone
    multi-quantile output (0.01..0.99).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .core import (
    DEFAULT_QUANTILES,
    _detect_causal_periods,
    _erfinv_approx,
    _fit_damped_trend_stack,
    _fit_generic_residual_stack,
    _fit_seasonality_stack,
    _weighted_quantile,
)


@dataclass
class ConformalNHITSConfig:
    season_length: int | None = None
    auto_period: bool = True
    max_lookback: int = 512
    # Multi-rate hierarchical pooling rates (Challu et al., AAAI 2023)
    pool_coarse: int = 12
    pool_medium: int = 2
    # Stack 1 (Coarse trend/envelope)
    trend_max_deg: int = 1
    trend_recency_halflife: float = 48.0
    # Stack 2 (Medium multi-rate seasonality)
    max_harmonics: int = 8
    fourier_ridge: float = 0.2
    seasonal_pool_blend: float = 0.40
    # Stack 3 (Fine k=1 residual block)
    ar_lags: int = 12
    rff_features: int = 0
    generic_ridge: float = 1.5
    generic_recency_decay: float = 0.996
    seed: int = 42
    # Stack 4 (Native Conformal Layer)
    cal_pool_size: int = 100
    cal_recency_decay: float = 0.975
    aci_gamma: float = 0.02
    use_aci: bool = True
    nonneg_guard: bool = True
    flat_run_guard: bool = True
    stream_refit_every: int = 1


def _pool_1d(y: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Causal right-aligned multi-rate average pooling returning (knot_positions, pooled_values)."""
    n = len(y)
    k = max(1, int(k))
    if k == 1 or n < 2 * k:
        return np.arange(n, dtype=np.float64), y.astype(np.float64)
    n_blocks = n // k
    rem = n - n_blocks * k
    trimmed = y[rem:].reshape(n_blocks, k)
    vals = np.mean(trimmed, axis=1)
    # Block centers aligned to original time index
    pos = rem + np.arange(n_blocks, dtype=np.float64) * k + 0.5 * (k - 1)
    return pos, vals


def _interp_knots(knot_pos: np.ndarray, knot_vals: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    """Linear hierarchical interpolation with smooth endpoint clamping."""
    if len(knot_pos) == 0:
        return np.zeros_like(target_pos, dtype=np.float64)
    if len(knot_pos) == 1:
        return np.full_like(target_pos, float(knot_vals[0]), dtype=np.float64)
    return np.interp(target_pos, knot_pos, knot_vals)


def _fit_coarse_nhits_stack(
    y: np.ndarray,
    horizon: int,
    pool_k: int = 8,
    max_deg: int = 2,
    recency_halflife: float = 96.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack 1 (Coarse Rate k): Multi-rate pooled trend & low-frequency envelope + hierarchical interpolation."""
    n = len(y)
    eff_k = min(max(1, int(pool_k)), max(1, n // 12))
    if eff_k <= 1 or n < 32:
        return _fit_damped_trend_stack(y, horizon, max_deg=max_deg, recency_halflife=recency_halflife)

    # Check for abrupt regime shock at fine scale before pooling (avoid smoothing over a jump!)
    dy_rec = np.abs(np.diff(y[-min(n, 32) :]))
    sig_step = max(1e-8, float(np.median(dy_rec)) * 1.4826) if len(dy_rec) else 1.0
    if n >= 16 and abs(float(np.mean(y[-4:])) - float(np.mean(y[-16:-4]))) > 3.5 * sig_step:
        return _fit_damped_trend_stack(y, horizon, max_deg=0, recency_halflife=6.0)

    pos_b, y_pool = _pool_1d(y, eff_k)
    h_knots = max(1, int(math.ceil(horizon / eff_k)) + 1)
    b_pool, f_pool = _fit_damped_trend_stack(
        y_pool, h_knots, max_deg=max_deg, recency_halflife=max(12.0, recency_halflife / eff_k)
    )
    # Build continuous knot grid across backcast + forecast and linearly interpolate (exact N-HiTS!)
    pos_f = (n - 1) + (np.arange(1, h_knots + 1, dtype=np.float64) * eff_k) - 0.5 * (eff_k - 1)
    all_pos = np.concatenate([pos_b, pos_f])
    all_val = np.concatenate([b_pool, f_pool])

    t_b = np.arange(n, dtype=np.float64)
    t_f = np.arange(n, n + horizon, dtype=np.float64)
    backcast = _interp_knots(all_pos, all_val, t_b)
    forecast = _interp_knots(all_pos, all_val, t_f)
    # Anchor smooth coarse envelope to avoid multi-step endpoint bias when eff_k is large
    end_shift = 0.5 * (float(np.mean(y[-min(n, max(2, eff_k // 2)) :])) - float(backcast[-1]))
    backcast = backcast + end_shift
    forecast = forecast + end_shift
    return backcast, forecast


def _fit_medium_nhits_stack(
    r: np.ndarray,
    horizon: int,
    periods: list[int],
    pool_k: int = 2,
    max_harmonics: int = 8,
    ridge: float = 1e-2,
    pool_blend: float = 0.40,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack 2 (Medium Rate): Multi-rate seasonal Fourier + hierarchical seasonal pool."""
    n = len(r)
    if not periods or n < 12:
        return np.zeros(n, dtype=np.float64), np.zeros(horizon, dtype=np.float64)
    p0 = periods[0]
    # Use multi-rate pooling only when period is large enough (e.g., hourly m>=24 or 5-min m>=96)
    eff_k = min(int(pool_k), max(1, p0 // 12)) if (p0 >= 24 and n >= 3 * p0) else 1
    if eff_k <= 1:
        return _fit_seasonality_stack(r, horizon, periods=periods, max_harmonics=max_harmonics, ridge=ridge, pool_blend=pool_blend)

    # Fit coarse-seasonal on pooled series + fine phase residual
    pos_b, r_pool = _pool_1d(r, eff_k)
    p_scaled = [max(2, int(round(p / eff_k))) for p in periods if int(round(p / eff_k)) >= 2]
    h_knots = max(1, int(math.ceil(horizon / eff_k)) + 1)
    b_p, f_p = _fit_seasonality_stack(r_pool, h_knots, periods=p_scaled, max_harmonics=max_harmonics, ridge=ridge, pool_blend=pool_blend)
    pos_f = (n - 1) + (np.arange(1, h_knots + 1, dtype=np.float64) * eff_k) - 0.5 * (eff_k - 1)
    all_pos = np.concatenate([pos_b, pos_f])
    all_val = np.concatenate([b_p, f_p])
    b_med = _interp_knots(all_pos, all_val, np.arange(n, dtype=np.float64))
    f_med = _interp_knots(all_pos, all_val, np.arange(n, n + horizon, dtype=np.float64))

    # Refine high-frequency residual seasonality at rate 1
    b_fine, f_fine = _fit_seasonality_stack(r - b_med, horizon, periods=periods[:1], max_harmonics=min(6, max_harmonics), ridge=ridge * 2.0, pool_blend=pool_blend)
    return b_med + b_fine, f_med + f_fine


class ConformalNHITS:
    """Analytical Multi-Rate Hierarchical Interpolation (N-HiTS) with Native Conformal Prediction."""

    def __init__(self, config: ConformalNHITSConfig | None = None, **kwargs) -> None:
        if config is None:
            config = ConformalNHITSConfig(**kwargs)
        self.cfg = config
        self._history: list[float] = []
        self._periods: list[int] = []
        self._nonneg: bool = False
        self._res_buf: list[float] = []
        self._err_ewma: float = 1.0
        self._aci_offset: dict[float, float] = {}
        self._last_pred_pt: float | None = None
        self._last_pred_iv: dict[float, tuple[float, float]] = {}
        self._gen_loss_ts: float = 0.0
        self._gen_loss_full: float = 0.0
        self._gen_k: int = 0
        self._loss_hier: float = 0.0
        self._loss_local: float = 0.0
        self._loss_naive: float = 0.0
        self._hedge_k: int = 0
        self._last_base_ts: float | None = None
        self._last_full_gen: float | None = None
        self._last_pt_hier: float | None = None
        self._last_pt_local: float | None = None
        self._last_pt_naive: float | None = None
        self._cached_point_1step: float | None = None
        self._cached_len: int = -1
        self._stream_steps_since_refit: int = 999
        self._cached_seas_profile: np.ndarray | None = None
        self._cached_seas_period: int = 0
        self._cached_ar_coef: np.ndarray | None = None
        self._cached_ar_L: int = 0
        self._cached_ar_scale: float = 1.0
        self._last_shock: bool = False

    def _generic_weight(self) -> float:
        if self._gen_k < 4:
            return 0.65
        sc = max(1e-12, min(self._gen_loss_ts, self._gen_loss_full) / self._gen_k)
        diff = float(np.clip((self._gen_loss_ts - self._gen_loss_full) / (sc * 3.0), -10.0, 10.0))
        return float(1.0 / (1.0 + math.exp(-diff)))

    def _three_head_weights(self) -> tuple[float, float, float]:
        if self._hedge_k < 3:
            return (0.50, 0.40, 0.10)
        losses = np.array([self._loss_hier, self._loss_local, self._loss_naive], dtype=np.float64)
        sc = max(1e-12, float(np.min(losses)) / self._hedge_k)
        logits = np.clip(-(losses - float(np.min(losses))) / (sc * 1.6), -12.0, 0.0)
        ex = np.exp(logits)
        w = ex / float(np.sum(ex))
        return (float(w[0]), float(w[1]), float(w[2]))

    def _decompose_and_forecast(self, y: np.ndarray, horizon: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        c = self.cfg
        y_w = y[-c.max_lookback :].astype(np.float64)
        periods = _detect_causal_periods(y_w, c.season_length) if c.auto_period else (
            [int(c.season_length)] if (c.season_length and c.season_length >= 2) else []
        )

        # Stack 1: Coarse Multi-Rate Hierarchical Envelope + Interpolation
        b1, f1 = _fit_coarse_nhits_stack(
            y_w, horizon, pool_k=c.pool_coarse, max_deg=c.trend_max_deg, recency_halflife=c.trend_recency_halflife
        )
        r1 = y_w - b1

        # Stack 2: Medium Multi-Rate Seasonal Stack + Hierarchical Upsampling
        b2, f2 = _fit_medium_nhits_stack(
            r1, horizon, periods=periods, pool_k=c.pool_medium,
            max_harmonics=c.max_harmonics, ridge=c.fourier_ridge, pool_blend=c.seasonal_pool_blend,
        )
        r2 = r1 - b2

        # Stack 3: Fine Rate k=1 High-Frequency Residual AR + Seasonal-Lag + RFF
        b3, f3 = _fit_generic_residual_stack(
            r2, horizon, ar_lags=c.ar_lags, rff_features=c.rff_features,
            ridge=c.generic_ridge, recency_decay=c.generic_recency_decay, seed=c.seed,
            season_period=(periods[0] if periods else 0),
        )
        pt_hier = f1 + f2 + self._generic_weight() * f3

        # Parallel Zero-Lag Local-Level / Seasonal-Differenced Head + Persistence Head
        y_last = float(y_w[-1]) if len(y_w) > 0 else 0.0
        pt_naive = np.full(horizon, y_last, dtype=np.float64)
        if periods and len(y_w) >= periods[0] + 2:
            m0 = periods[0]
            s_steps = np.zeros(horizon, dtype=np.float64)
            for h_i in range(horizon):
                t_prev = len(y_w) - m0 + (h_i % m0)
                if 1 <= t_prev < len(y_w):
                    s_steps[h_i] = float(y_w[t_prev] - y_w[t_prev - 1])
            pt_local = np.empty(horizon, dtype=np.float64)
            cur = y_last
            for h_i in range(horizon):
                cur = cur + 0.55 * s_steps[h_i]
                pt_local[h_i] = cur
            pt_local = 0.55 * (y_last + (f2 - float(b2[-1]))) + 0.45 * pt_local
        else:
            if len(y_w) >= 4:
                ew = float(y_w[-min(len(y_w), 24)])
                for v in y_w[-min(len(y_w), 24) + 1 :]:
                    ew = 0.35 * float(v) + 0.65 * ew
                pt_local = np.full(horizon, 0.6 * y_last + 0.4 * ew, dtype=np.float64)
            else:
                pt_local = pt_naive.copy()

        wh, wl, wn = self._three_head_weights()
        point = wh * pt_hier + wl * pt_local + wn * pt_naive
        if c.nonneg_guard and len(y_w) >= 16 and float(np.min(y_w)) >= 0.0:
            point = np.maximum(point, 0.0)
            pt_hier = np.maximum(pt_hier, 0.0)
            pt_local = np.maximum(pt_local, 0.0)
            pt_naive = np.maximum(pt_naive, 0.0)
        return point, {
            "coarse": f1, "medium": f2, "fine": f3, "base_ts": f1 + f2,
            "pt_hier": pt_hier, "pt_local": pt_local, "pt_naive": pt_naive,
        }

    def _is_flat_tail(self, y: np.ndarray, k: int = 12) -> bool:
        if not self.cfg.flat_run_guard or len(y) < k:
            return False
        tail = y[-k:]
        return bool(np.ptp(tail) <= 1e-12 * (1.0 + abs(float(tail[-1]))))

    def fit(self, y_train: np.ndarray | Sequence[float]) -> "ConformalNHITS":
        arr = np.asarray(y_train, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        self._history = arr.tolist()
        self._nonneg = bool(self.cfg.nonneg_guard and len(arr) >= 16 and float(np.min(arr)) >= 0.0)
        self._periods = _detect_causal_periods(arr, self.cfg.season_length) if self.cfg.auto_period else (
            [int(self.cfg.season_length)] if (self.cfg.season_length and self.cfg.season_length >= 2) else []
        )
        self._aci_offset.clear()
        self._last_pred_iv.clear()
        self._cached_len = -1
        self._stream_steps_since_refit = 999
        self._cached_seas_profile = None
        self._cached_seas_period = 0
        self._last_shock = False
        self._gen_loss_ts = self._gen_loss_full = 0.0
        self._gen_k = 0
        self._loss_hier = self._loss_local = self._loss_naive = 0.0
        self._hedge_k = 0
        self._last_base_ts = self._last_full_gen = None
        self._last_pt_hier = self._last_pt_local = self._last_pt_naive = None

        n = len(arr)
        self._res_buf = []
        if n >= 20:
            n_cal = min(self.cfg.cal_pool_size, max(16, n - 16))
            max_origs = 32 if n <= 260 else 24
            step = max(1, n_cal // max_origs)
            origins = list(range(max(14, n - n_cal), n, step))
            err_sc = max(1e-8, float(np.median(np.abs(np.diff(arr[: max(14, origins[0])])))) * 1.4826) if origins else 1.0
            floor_sc = max(1e-8, 0.02 * float(np.std(arr)))
            err_sc = max(err_sc, floor_sc)
            for t in origins:
                sub = arr[:t]
                pt, comps = self._decompose_and_forecast(sub, horizon=1)
                yt = float(arr[t])
                raw_e = yt - float(pt[0])
                self._res_buf.append(float(np.clip(raw_e / err_sc, -25.0, 25.0)))
                err_sc = max(floor_sc, 0.18 * abs(raw_e) + 0.82 * err_sc)
                p_ts = float(comps["base_ts"][0])
                p_fu = p_ts + float(comps["fine"][0])
                self._gen_loss_ts = 0.94 * self._gen_loss_ts + abs(yt - p_ts) / err_sc
                self._gen_loss_full = 0.94 * self._gen_loss_full + abs(yt - p_fu) / err_sc
                self._gen_k += 1
                self._loss_hier = 0.92 * self._loss_hier + abs(yt - float(comps["pt_hier"][0])) / err_sc
                self._loss_local = 0.92 * self._loss_local + abs(yt - float(comps["pt_local"][0])) / err_sc
                self._loss_naive = 0.92 * self._loss_naive + abs(yt - float(comps["pt_naive"][0])) / err_sc
                self._hedge_k += 1
            self._err_ewma = err_sc
        elif n >= 4:
            dy = np.diff(arr)
            sc = max(1e-8, float(np.std(arr)))
            self._err_ewma = sc
            self._res_buf = (dy / sc).tolist()
        return self

    def _refresh_stream_cache(self, y: np.ndarray):
        pt, comps = self._decompose_and_forecast(y, horizon=1)
        p_full = float(pt[0])
        p_ts = float(comps["base_ts"][0])
        p_gen = p_ts + float(comps["fine"][0])
        p_h = float(comps["pt_hier"][0])
        p_l = float(comps["pt_local"][0])
        p_n = float(comps["pt_naive"][0])

        if int(self.cfg.stream_refit_every) <= 1:
            self._stream_steps_since_refit = 0
            self._last_shock = False
            return p_full, p_ts, p_gen, p_h, p_l, p_n

        y_w = y[-min(len(y), self.cfg.max_lookback) :]
        m0 = self._periods[0] if self._periods else 0
        if m0 >= 2 and len(y_w) >= 2 * m0:
            tail_s = y_w[-min(len(y_w), 6 * m0) :]
            prof = np.zeros(m0, dtype=np.float64)
            t0_off = len(y) - len(tail_s)
            idx = np.arange(len(tail_s))
            for ph in range(m0):
                vals = tail_s[(t0_off + idx) % m0 == ph]
                if len(vals) > 0:
                    prof[ph] = float(np.mean(vals))
            prof -= float(np.mean(prof))
            self._cached_seas_profile = prof
            self._cached_seas_period = m0
        else:
            self._cached_seas_profile = None
            self._cached_seas_period = 0

        L_fast = min(6, max(2, len(y_w) // 8))
        if len(y_w) >= L_fast + 16:
            d_seq = y_w - (self._cached_seas_profile[np.arange(len(y) - len(y_w), len(y)) % m0] if self._cached_seas_profile is not None else 0.0)
            sc = max(1e-8, float(np.std(d_seq)))
            dn = d_seq / sc
            nr = len(dn) - L_fast
            idx = np.arange(nr)[:, None] + np.arange(L_fast)[None, :]
            Xr = dn[idx]; anc = Xr[:, -1:]; Xl = Xr - anc; Yt = dn[L_fast:] - anc[:, 0]
            w = 0.99 ** np.arange(nr - 1, -1, -1, dtype=np.float64)
            Xw = Xl * np.sqrt(w)[:, None]; Yw = Yt * np.sqrt(w)
            try:
                self._cached_ar_coef = np.linalg.solve(Xw.T @ Xw + 4.0 * np.eye(L_fast), Xw.T @ Yw)
                self._cached_ar_L = L_fast; self._cached_ar_scale = sc
            except np.linalg.LinAlgError:
                self._cached_ar_coef = None
        else:
            self._cached_ar_coef = None

        self._stream_steps_since_refit = 0
        self._last_shock = False
        return p_full, p_ts, p_gen, p_h, p_l, p_n

    def _fast_cached_step(self, y: np.ndarray):
        n = len(y); y_last = float(y[-1])
        m0 = self._cached_seas_period; prof = self._cached_seas_profile
        seas_delta = float(prof[n % m0] - prof[(n - 1) % m0]) if (prof is not None and m0 >= 2) else 0.0
        p_ts = y_last + seas_delta
        ar_inc = 0.0
        if self._cached_ar_coef is not None and n >= self._cached_ar_L:
            tail = y[-self._cached_ar_L :].copy()
            if prof is not None and m0 >= 2:
                tail = tail - prof[np.arange(n - self._cached_ar_L, n) % m0]
            xl = (tail - tail[-1]) / self._cached_ar_scale
            ar_inc = float(np.clip(np.dot(xl, self._cached_ar_coef), -5.0, 5.0)) * self._cached_ar_scale
        w_gen = self._generic_weight()
        p_gen = p_ts + ar_inc
        p_h = p_ts + w_gen * ar_inc
        if m0 >= 2 and n >= m0 + 2:
            s_step = float(y[n - m0] - y[n - m0 - 1])
            p_l = 0.55 * (y_last + seas_delta) + 0.45 * (y_last + 0.55 * s_step)
        else:
            p_l = 0.65 * y_last + 0.35 * float(np.mean(y[-min(n, 4) :]))
        p_n = y_last
        wh, wl, wn = self._three_head_weights()
        p_full = wh * p_h + wl * p_l + wn * p_n
        if self._nonneg:
            p_full = max(0.0, p_full); p_h = max(0.0, p_h); p_l = max(0.0, p_l); p_n = max(0.0, p_n)
        return p_full, p_ts, p_gen, p_h, p_l, p_n

    def predict(self) -> float:
        y = np.asarray(self._history, dtype=np.float64)
        if self._is_flat_tail(y):
            self._last_pred_pt = float(y[-1])
            self._last_base_ts = self._last_full_gen = self._last_pt_hier = self._last_pt_local = self._last_pt_naive = self._last_pred_pt
            self._cached_point_1step = self._last_pred_pt; self._cached_len = len(y)
            return self._last_pred_pt
        if self._cached_len != len(y) or self._cached_point_1step is None:
            refit_every = max(1, int(self.cfg.stream_refit_every))
            need_full = (refit_every <= 1 or self._stream_steps_since_refit >= refit_every or self._last_shock or len(y) < 220)
            p_full, p_ts, p_gen, p_h, p_l, p_n = self._refresh_stream_cache(y) if need_full else self._fast_cached_step(y)
            self._cached_point_1step = p_full
            self._last_base_ts = p_ts; self._last_full_gen = p_gen
            self._last_pt_hier = p_h; self._last_pt_local = p_l; self._last_pt_naive = p_n
            self._cached_len = len(y)
        self._last_pred_pt = self._cached_point_1step
        return self._last_pred_pt

    def predict_interval(self, alpha: float = 0.05) -> tuple[float, float]:
        a = float(np.clip(alpha, 1e-4, 0.999))
        y = np.asarray(self._history, dtype=np.float64)
        pt = self.predict()
        if self._is_flat_tail(y):
            iv = (pt, pt); self._last_pred_iv[round(a, 6)] = iv; return iv
        sc = max(1e-8, float(self._err_ewma))
        buf = np.asarray(self._res_buf[-self.cfg.cal_pool_size :], dtype=np.float64)
        k = len(buf)
        if k < 4:
            z = 2.15 if a <= 0.06 else 1.35
            lo, hi = pt - z * sc, pt + z * sc
        else:
            key = round(a, 6)
            off = self._aci_offset.get(key, 0.0) if self.cfg.use_aci else 0.0
            a_eff = float(np.clip(a + off, max(1e-4, 0.12 * a), min(0.98, 2.2 * a)))
            w = self.cfg.cal_recency_decay ** np.arange(k - 1, -1, -1, dtype=np.float64)
            q_lo = _weighted_quantile(buf, w, max(0.0, 0.5 * a_eff * (1.0 - 1.0 / (k + 1.0))))
            q_hi = _weighted_quantile(buf, w, min(1.0, 1.0 - 0.5 * a_eff * (1.0 - 1.0 / (k + 1.0))))
            lo, hi = pt + q_lo * sc, pt + q_hi * sc
            if hi < lo:
                mid = 0.5 * (lo + hi); lo = hi = mid
        if self._nonneg:
            lo = max(0.0, lo); hi = max(lo, hi)
        iv = (float(lo), float(hi))
        self._last_pred_iv[round(a, 6)] = iv
        return iv

    def update(self, y_true: float) -> None:
        yt = float(y_true)
        if not math.isfinite(yt):
            return
        y_prev = np.asarray(self._history, dtype=np.float64)
        sc = max(1e-8, float(self._err_ewma))
        floor_sc = max(1e-8, 0.02 * float(np.std(y_prev[-min(len(y_prev), 128) :]))) if len(y_prev) >= 4 else 1e-8
        if self._last_pred_pt is not None:
            raw_e = yt - self._last_pred_pt
            norm_err = float(np.clip(raw_e / sc, -25.0, 25.0))
            if abs(norm_err) > 3.5:
                self._last_shock = True
            self._res_buf.append(norm_err)
            if len(self._res_buf) > self.cfg.cal_pool_size * 2:
                self._res_buf = self._res_buf[-self.cfg.cal_pool_size :]
            self._err_ewma = max(floor_sc, 0.18 * abs(raw_e) + 0.82 * sc)
        self._stream_steps_since_refit += 1
        if self._last_base_ts is not None and self._last_full_gen is not None:
            self._gen_loss_ts = 0.94 * self._gen_loss_ts + abs(yt - self._last_base_ts) / sc
            self._gen_loss_full = 0.94 * self._gen_loss_full + abs(yt - self._last_full_gen) / sc
            self._gen_k += 1
        if self._last_pt_hier is not None and self._last_pt_local is not None and self._last_pt_naive is not None:
            self._loss_hier = 0.92 * self._loss_hier + abs(yt - self._last_pt_hier) / sc
            self._loss_local = 0.92 * self._loss_local + abs(yt - self._last_pt_local) / sc
            self._loss_naive = 0.92 * self._loss_naive + abs(yt - self._last_pt_naive) / sc
            self._hedge_k += 1
        if self.cfg.use_aci and self._last_pred_iv:
            for key, (lo, hi) in self._last_pred_iv.items():
                miss = 1.0 if (yt < lo or yt > hi) else 0.0
                g = self.cfg.aci_gamma * (0.45 if key <= 0.10 else 0.70)
                off = self._aci_offset.get(key, 0.0) + g * (key - miss)
                self._aci_offset[key] = float(np.clip(off, -0.75 * key, 0.75 * key))
        self._history.append(yt)
        if self._nonneg and yt < 0.0:
            self._nonneg = False
        self._last_pred_pt = None
        self._last_pred_iv.clear()
        self._cached_len = -1

    def _ewma_vol_scale(self, y: np.ndarray) -> float:
        if len(y) < 3:
            return 1.0
        dy = np.abs(np.diff(y[-min(len(y), 128) :]))
        if len(dy) == 0:
            return 1.0
        v = float(dy[0])
        for d in dy[1:]:
            v = 0.16 * float(d) + 0.84 * v
        floor = max(1e-8, 0.05 * float(np.std(y[-min(len(y), 96) :])))
        return max(v, floor)

    def predict_quantiles(self, horizon: int, quantiles: Sequence[float] = DEFAULT_QUANTILES) -> dict[str, np.ndarray]:
        """Direct multi-horizon H-step probabilistic forecast with direct k-step volatility-normalized conformal pools."""
        H = int(horizon)
        qs = np.asarray(quantiles, dtype=np.float64)
        y = np.asarray(self._history, dtype=np.float64)
        point, comps = self._decompose_and_forecast(y, H)
        if self._is_flat_tail(y):
            return {"point": point, "quantiles": np.repeat(point[:, None], len(qs), axis=1), "components": comps}
        sc_now = self._ewma_vol_scale(y)
        n = len(y)
        n_origins = min(20, max(0, (n - H - 20) // max(1, H // 2)))
        res_by_h = [[] for _ in range(H)]
        if n_origins >= 6:
            origs = np.unique(np.linspace(max(20, n - H - min(240, max(48, 8 * H))), n - H, n_origins).astype(int))
            for t in origs:
                sub = y[:t]
                p_sub, _ = self._decompose_and_forecast(sub, H)
                sc_t = self._ewma_vol_scale(sub)
                err_h = (y[t : t + H] - p_sub) / sc_t
                for h_i in range(H):
                    if math.isfinite(float(err_h[h_i])):
                        res_by_h[h_i].append(float(err_h[h_i]))
        q_mat = np.zeros((H, len(qs)), dtype=np.float64)
        buf1 = np.asarray(self._res_buf[-self.cfg.cal_pool_size :], dtype=np.float64)
        for h_i in range(H):
            pool = np.asarray(res_by_h[h_i], dtype=np.float64)
            if len(pool) >= 6:
                k = len(pool)
                w = self.cfg.cal_recency_decay ** np.arange(k - 1, -1, -1, dtype=np.float64)
                for qi, q_lvl in enumerate(qs):
                    adj = max(0.0, q_lvl * (1.0 - 1.0 / (k + 1.0))) if q_lvl < 0.5 else (
                        min(1.0, 1.0 - (1.0 - q_lvl) * (1.0 - 1.0 / (k + 1.0))) if q_lvl > 0.5 else 0.5
                    )
                    q_mat[h_i, qi] = point[h_i] + _weighted_quantile(pool, w, adj) * sc_now
            elif len(buf1) >= 4:
                k = len(buf1)
                w = self.cfg.cal_recency_decay ** np.arange(k - 1, -1, -1, dtype=np.float64)
                h_mult = math.sqrt(float(h_i + 1))
                for qi, q_lvl in enumerate(qs):
                    q_mat[h_i, qi] = point[h_i] + _weighted_quantile(buf1, w, float(q_lvl)) * sc_now * h_mult
            else:
                h_mult = math.sqrt(float(h_i + 1))
                for qi, q_lvl in enumerate(qs):
                    z = math.sqrt(2.0) * _erfinv_approx(2.0 * float(q_lvl) - 1.0)
                    q_mat[h_i, qi] = point[h_i] + z * sc_now * h_mult
        if self._nonneg:
            q_mat = np.maximum(q_mat, 0.0); point = np.maximum(point, 0.0)
        q_mat = np.sort(q_mat, axis=1)
        return {"point": point, "quantiles": q_mat, "components": comps}
