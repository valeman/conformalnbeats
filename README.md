# `conformalnbeats` — Fast Analytical `ConformalNBEATS` & `ConformalNHITS`

Pure-NumPy, zero-SGD analytical realizations of **N-BEATS** (Oreshkin et al., ICLR 2020) and **N-HiTS** (Challu et al., AAAI 2023) with **native distribution-free Conformal Prediction** for both streaming 1-step (`H = 1`) and direct multi-horizon (`H > 1`) probabilistic forecasting.

## Why `conformalnbeats`?

Original PyTorch N-BEATS trains an ensemble of 180 deep FC residual networks per dataset, emits point forecasts only (no uncertainty intervals or coverage guarantees), and is prone to polynomial trend blowup. `conformalnbeats` solves all three in pure NumPy/BLAS:

- **Analytical Doubly-Residual Basis Stacks (Zero SGD, Zero GPU):**
  - **Stack 1 (Trend / Coarse Multi-Rate Envelope):** Recency-weighted damped orthogonal Legendre basis (`deg 0..2`) with GCV selection and shock-adaptive halflife (`ConformalNHITS` adds multi-rate AvgPool downsampling + linear knot interpolation).
  - **Stack 2 (Multi-Scale Seasonality):** Strictly causal auto-ACF period discovery + multi-harmonic Ridge Fourier basis + phase-aligned seasonal pool.
  - **Stack 3 (Generic Residual Block):** Shift-invariant level-centered direct multi-horizon Ridge + seasonal-lag (`t-m`, `t-2m`) + Random Fourier Feature (RFF) nonlinear residual block.
- **Native Conformal Probabilistic Layer:**
  - Direct $k$-step forecast-error-scaled conformal residual pools (zero recursive rollout collapse).
  - Online Adaptive Conformal Inference (ACI) for abrupt regime shifts.
  - Causal non-negativity clamping, flat-tail persistence guard, and strictly monotone multi-quantile output (`0.01..0.99`).

## Benchmark Highlights (UCFB Sealed Lockbox)

Evaluated on the [Unified Conformal Forecasting Benchmark (UCFB)](https://conformalbenchmark.org) Sealed Lockbox (7 domain pillars, strict `100×` fault penalty, `0` faults):

| Model | Protocol | Rel WIS (↓) | MASE (↓) | 95% Cov | Miscalibrated (`>5pp` off) | Speed |
|---|---|---:|---:|---:|---:|---:|
| **`ConformalNBEATS` (Pure CPU)** | 28-DS 7-Pillar H2H vs PyTorch N-BEATS | **0.7369** (`-22.5%`) | **0.7838** (`-24.1%`) | **94.6%** | **7.1%** (`-83.4%`) | **3.7× faster vs 1-model PyTorch** (`~670×` vs 180-model ensemble) |
| Original PyTorch N-BEATS (+SplitCP) | 28-DS 7-Pillar H2H | 0.9509 | 1.0326 | 86.7% | 42.9% | 1.0× (1-model, 120 epochs) |
| **`ConformalNHITS v0.3.0`** | **Blind 128-DS Sealed Lockbox** (`H=1` / `H=12`) | **0.6585** / 0.6625 | **0.5880** | **93.8%** | **6.2%** | **0.226s median CPU** (`9.1s` all 128 DS, `0` faults) |
| **`ConformalNBEATS v0.3.0`** | **Blind 128-DS Sealed Lockbox** (`H=1` / `H=12`) | 0.6729 / **0.6347** | 0.6025 | **93.9%** | **7.8%** | **0.240s median CPU** (`9.9s` all 128 DS, `0` faults) |

## Quickstart

```bash
pip install numpy
git clone https://github.com/valeman/conformalnbeats.git && pip install -e ./conformalnbeats
```

```python
import numpy as np
from conformalnbeats import ConformalNBEATS, ConformalNHITS

t = np.arange(300, dtype=float)
y = 20.0 + 0.05 * t + 4.0 * np.sin(2 * np.pi * t / 24.0) + np.random.default_rng(0).normal(0, 0.7, 300)

# 1. Direct multi-horizon probabilistic forecast (23 monotone quantiles)
model = ConformalNBEATS().fit(y[:240])
out = model.predict_quantiles(horizon=24)
point = out["point"]          # shape (24,)
quantiles = out["quantiles"]  # shape (24, 23) — 0.01..0.99, zero crossing

# 2. Streaming online 1-step conformal intervals (with ACI regime-shift tracking)
nhits = ConformalNHITS().fit(y[:240])
for y_true in y[240:]:
    pred = nhits.predict()
    lo, hi = nhits.predict_interval(alpha=0.05)  # 95% conformal interval
    nhits.update(y_true)
```

## License

MIT License — Copyright © 2026 Valery Manokhin.
