"""Traffic layer: flows behind each ONU, bursty arrivals, and the OLT's feature measurement."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CLASSES, SimConfig

# Two-state Markov rate modulation per class: (high level, low level, P(high), mean dwell ms).
# Levels satisfy p*hi + (1-p)*lo = 1, so the long-run mean rate equals the flow's rate.
BURST = {
    "gaming": (1.20, 0.80, 0.50, 20.0),    # steady, small jitter
    "video":  (1.50, 0.50, 0.50, 300.0),   # adaptive-bitrate segment bursts
    "web":    (4.00, 0.25, 0.20, 150.0),   # page loads: rare, large bursts
    "iot":    (1.00, 1.00, 0.50, 100.0),   # periodic telemetry
}


def build_flows(cfg: SimConfig, test_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Draw dataset flows until the offered load reaches target_load x usable capacity."""
    target_mbps = cfg.target_load * cfg.usable_mbps
    order = rng.permutation(len(test_df))
    rates = test_df["traffic_rate_mbps"].to_numpy()[order]
    n = int(np.searchsorted(np.cumsum(rates), target_mbps)) + 1
    flows = test_df.iloc[order[:n]].reset_index(drop=True).copy()
    flows["flow"] = np.arange(n)
    flows["onu"] = rng.integers(0, cfg.n_onus, n)
    flows["cls"] = flows["traffic_type"].map({c: i for i, c in enumerate(CLASSES)})
    return flows


def generate_arrivals(cfg: SimConfig, flows: pd.DataFrame, rng: np.random.Generator):
    """Bytes arriving per flow per cycle (F x T) and packet counts (F x T)."""
    F, T, dt = len(flows), cfg.n_cycles, cfg.cycle_s
    rate_Bps = flows["traffic_rate_mbps"].to_numpy() * 1e6 / 8
    pps = np.maximum(flows["packets_per_sec"].to_numpy(), 1.0)
    bytes_per_pkt = rate_Bps / pps

    hi = np.empty(F); lo = np.empty(F); a = np.empty(F); b = np.empty(F); p_on = np.empty(F)
    for c, (h, l, p, dwell) in BURST.items():
        m = (flows["traffic_type"] == c).to_numpy()
        hi[m], lo[m], p_on[m] = h, l, p
        a[m] = min(1.0, cfg.cycle_ms / dwell)          # P(high -> low) per cycle
        b[m] = min(1.0, a[m][0] * p / (1 - p)) if m.any() else 0.0

    state = rng.random(F) < p_on
    pkts = np.empty((F, T))
    for t in range(T):
        u = rng.random(F)
        state = np.where(state, u >= a, u < b)
        mod = np.where(state, hi, lo)
        pkts[:, t] = rng.poisson(pps * mod * dt)
    return pkts * bytes_per_pkt[:, None], pkts


def measure_features(cfg: SimConfig, flows: pd.DataFrame, arr_bytes: np.ndarray,
                     arr_pkts: np.ndarray, rng: np.random.Generator,
                     window_cycles: int | None = None) -> pd.DataFrame:
    """What the OLT observes for each flow over the first `window_cycles` cycles.

    Packet rate and bit rate are counted from the generated traffic, so burstiness and
    a short window make them noisy. Mean packet size is estimated from the observed
    packets (per-packet size spread of 15%).
    """
    W = window_cycles or cfg.warmup_cycles
    win_s = W * cfg.cycle_s
    n_pk = arr_pkts[:, :W].sum(axis=1)
    pps_meas = n_pk / win_s
    rate_meas = arr_bytes[:, :W].sum(axis=1) * 8 / win_s / 1e6
    size = flows["packet_size_bytes"].to_numpy()
    size_meas = size + rng.normal(0, 0.15 * size / np.sqrt(np.maximum(n_pk, 1)))
    return pd.DataFrame({
        "packet_size_bytes": np.clip(size_meas, 64, 1500),
        "packets_per_sec": np.maximum(pps_meas, 1.0),
        "traffic_rate_mbps": np.maximum(rate_meas, 0.05),
    })
