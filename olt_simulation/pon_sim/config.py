"""Simulation parameters for the end-to-end PON / OLT DBA simulation."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

# Service classes in strict priority order (highest first).
CLASSES = ["gaming", "video", "web", "iot"]
CLASS_COLORS = {"gaming": "#E4572E", "video": "#4C78A8", "web": "#54A24B", "iot": "#B279A2"}

SCHEMES = ["Static TDMA", "IPACT (class-blind)", "ML-QoS DBA", "Oracle-QoS DBA"]


@dataclass
class SimConfig:
    # --- PON / MAC layer -------------------------------------------------
    n_onus: int = 32                 # ONUs behind one 1:32 splitter
    upstream_gbps: float = 1.24416   # GPON upstream line rate
    cycle_ms: float = 1.0            # DBA cycle (report -> grant -> transmit)
    duration_s: float = 5.0          # simulated time
    target_load: float = 1.0         # offered load / usable upstream capacity
    overhead_frac: float = 0.05      # guard times, preambles, PLOu, DBRu
    onu_buffer_kb: float = 512.0     # upstream buffer per ONU
    warmup_ms: float = 500.0         # first classification after this; then re-classified
                                     # every warmup_ms on the growing observation window

    # --- Optical layer (link budget) --------------------------------------
    fiber_min_km: float = 1.0
    fiber_max_km: float = 20.0
    tx_power_dbm: float = 3.0           # ONU laser launch power
    fiber_loss_db_per_km: float = 0.35  # 1310 nm upstream
    splitter_excess_db: float = 1.5     # on top of 10*log10(32)
    connector_loss_db: float = 1.0
    rx_sensitivity_dbm: float = -28.0   # OLT APD sensitivity @ BER 1e-10 (class B+)
    faulty_onus: int = 0                # ONUs with an injected fibre fault
    fault_extra_db: float = 12.0        # extra attenuation on faulty ONUs (bend / dirty connector)

    # --- QoS policy for the class-aware DBA --------------------------------
    # Minimum guaranteed share per class (anti-starvation); the rest is strict priority.
    class_shares: dict = field(default_factory=lambda: {
        "gaming": 0.10, "video": 0.10, "web": 0.05, "iot": 0.10})
    sla_p95_ms: dict = field(default_factory=lambda: {
        "gaming": 10.0, "video": 50.0, "web": 100.0, "iot": 200.0})
    sla_max_loss: float = 0.01

    seed: int = 42

    # --- derived -----------------------------------------------------------
    @property
    def n_cycles(self) -> int:
        return int(round(self.duration_s * 1000 / self.cycle_ms))

    @property
    def warmup_cycles(self) -> int:
        return max(1, int(round(self.warmup_ms / self.cycle_ms)))

    @property
    def cycle_s(self) -> float:
        return self.cycle_ms / 1000.0

    @property
    def usable_mbps(self) -> float:
        return self.upstream_gbps * 1000 * (1 - self.overhead_frac)

    @property
    def bytes_per_cycle(self) -> float:
        return self.usable_mbps * 1e6 / 8 * self.cycle_s

    def to_dict(self) -> dict:
        return asdict(self)
