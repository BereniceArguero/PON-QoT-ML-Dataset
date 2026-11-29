"""Physical layer: per-ONU upstream link budget, BER and packet error rate."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import SimConfig

Q_AT_SENSITIVITY = 6.36  # Q giving BER = 1e-10


def _ber_from_q(q: np.ndarray) -> np.ndarray:
    return np.array([0.5 * math.erfc(x / math.sqrt(2)) for x in np.atleast_1d(q)])


def build_optical_plant(cfg: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Return one row per ONU with fibre length, received power, BER, PER and status."""
    n = cfg.n_onus
    fiber_km = rng.uniform(cfg.fiber_min_km, cfg.fiber_max_km, n).round(2)

    extra = np.zeros(n)
    if cfg.faulty_onus > 0:
        faulty = rng.choice(n, size=min(cfg.faulty_onus, n), replace=False)
        extra[faulty] = cfg.fault_extra_db

    split_loss = 10 * math.log10(cfg.n_onus) + cfg.splitter_excess_db
    total_loss = fiber_km * cfg.fiber_loss_db_per_km + split_loss + cfg.connector_loss_db + extra
    rx_dbm = cfg.tx_power_dbm - total_loss
    margin_db = rx_dbm - cfg.rx_sensitivity_dbm

    # Thermal-noise-limited receiver: Q scales linearly with received optical power.
    q = Q_AT_SENSITIVITY * 10 ** (margin_db / 10)
    ber = np.clip(_ber_from_q(q), 0, 0.5)

    status = np.where(margin_db < -4.0, "LOS",            # loss of signal: ONU drops out
             np.where(margin_db < 0.0, "Degraded",
             np.where(margin_db < 3.0, "Low margin", "OK")))

    return pd.DataFrame({
        "onu": np.arange(n),
        "fiber_km": fiber_km,
        "fault_db": extra,
        "link_loss_db": total_loss.round(2),
        "rx_power_dbm": rx_dbm.round(2),
        "margin_db": margin_db.round(2),
        "ber": ber,
        "prop_delay_ms": (fiber_km * 5e-3).round(4),   # 5 us/km in fibre
        "status": status,
    })


def packet_error_rate(ber: np.ndarray, packet_bytes: np.ndarray) -> np.ndarray:
    """Probability that a packet of the given size has at least one bit error (no FEC)."""
    bits = 8 * np.asarray(packet_bytes, dtype=float)
    return 1 - np.exp(bits * np.log1p(-np.minimum(ber, 0.5)))
