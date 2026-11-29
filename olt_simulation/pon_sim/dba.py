"""Dynamic Bandwidth Allocation algorithms run by the OLT once per cycle.

Every function takes the backlog each flow reported (bytes) and returns the bytes
granted to each flow for this cycle. In GPON terms a "class" maps to a T-CONT, so a
per-class grant inside an ONU is a per-T-CONT grant.
"""
from __future__ import annotations

import numpy as np

from .config import CLASSES


def _within_group(backlog, group, group_grant, n_groups):
    """Split each group's grant across its flows in proportion to their backlog."""
    demand = np.bincount(group, backlog, n_groups)
    ratio = np.divide(group_grant, demand, out=np.zeros(n_groups), where=demand > 0)
    return backlog * np.minimum(ratio, 1.0)[group]


def static_tdma(backlog, onu, n_onus, capacity, **_):
    """Fixed equal timeslot per ONU every cycle; unused slots are wasted."""
    return _within_group(backlog, onu, np.full(n_onus, capacity / n_onus), n_onus)


def ipact_limited(backlog, onu, n_onus, capacity, **_):
    """IPACT 'limited' service with excess redistribution. Class-blind."""
    demand = np.bincount(onu, backlog, n_onus)
    grant = np.minimum(demand, capacity / n_onus)
    residual = demand - grant
    left = capacity - grant.sum()
    if residual.sum() > 0 and left > 0:
        grant += residual * min(1.0, left / residual.sum())
    return _within_group(backlog, onu, grant, n_onus)


def qos_priority(backlog, cls, capacity, shares, **_):
    """Class-aware DBA: small guaranteed minimum per class, then strict priority.

    Pass 1 gives each class min(demand, share x capacity) so no class starves.
    Pass 2 hands the rest out by latency deadline: gaming, then video, web and IoT.
    Classes come from the ML classifier (ML-QoS) or from the true labels (Oracle-QoS).
    """
    k = len(CLASSES)
    demand = np.bincount(cls, backlog, k)
    share = np.array([shares[c] for c in CLASSES])
    grant = np.minimum(demand, share * capacity)
    left = capacity - grant.sum()
    for c in range(k):                    # CLASSES is already in priority order
        extra = min(demand[c] - grant[c], left)
        grant[c] += extra
        left -= extra
        if left <= 0:
            break
    return _within_group(backlog, cls, grant, k)
