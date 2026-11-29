"""Command-line runner for the end-to-end PON / OLT DBA simulation.

Examples
--------
    python run_simulation.py                     # default scenario (load 1.0, 5 s)
    python run_simulation.py --load 1.05 --faulty 3
    python run_simulation.py --sweep             # also run a load sweep

Results (CSV + PNG) are written to olt_simulation/output/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pon_sim import CLASSES, SCHEMES, SimConfig, classifier_report, run_all
from pon_sim.config import CLASS_COLORS

OUT = Path(__file__).resolve().parent / "output"
SCHEME_COLORS = dict(zip(SCHEMES, ["#9E9E9E", "#F58518", "#4C78A8", "#54A24B"]))


def save_fig(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_main(scn, res, cfg):
    # 1) SLA satisfaction per class and scheme
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.2
    x = np.arange(len(CLASSES))
    for i, s in enumerate(SCHEMES):
        v = res[s].per_class.set_index("class").loc[CLASSES, "sla_ok_pct"]
        ax.bar(x + (i - 1.5) * w, v, w, label=s, color=SCHEME_COLORS[s])
    ax.set_xticks(x, [f"{c}\n(p95 ≤ {cfg.sla_p95_ms[c]:g} ms)" for c in CLASSES])
    ax.set_ylabel("Flows meeting SLA (%)"); ax.set_ylim(0, 105)
    ax.set_title(f"SLA satisfaction per service class (load {cfg.target_load:.2f})")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    save_fig(fig, "sla_per_class.png")

    # 2) Delay CDF of gaming traffic
    fig, ax = plt.subplots(figsize=(7, 4))
    for s in SCHEMES:
        d = res[s].delays[res[s].delays["class"] == "gaming"]
        if d.empty:
            continue
        o = np.argsort(d["delay_ms"].to_numpy())
        cw = np.cumsum(d["weight"].to_numpy()[o]); cw /= cw[-1]
        ax.plot(d["delay_ms"].to_numpy()[o], cw, label=s, color=SCHEME_COLORS[s])
    ax.axvline(cfg.sla_p95_ms["gaming"], ls="--", c="k", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("Upstream delay (ms, log)"); ax.set_ylabel("CDF (bytes)")
    ax.set_title("Gaming traffic: delay distribution"); ax.legend(frameon=False, fontsize=8)
    save_fig(fig, "gaming_delay_cdf.png")

    # 3) Throughput by class over time for each scheme
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    t_ms = np.arange(cfg.n_cycles) * cfg.cycle_ms
    k = max(1, int(20 / cfg.cycle_ms))                # 20 ms smoothing
    for ax, s in zip(axes.ravel(), SCHEMES):
        mbps = res[s].served_by_class * 8 / cfg.cycle_s / 1e6
        sm = pd.DataFrame(mbps).rolling(k, min_periods=1).mean().to_numpy()
        ax.stackplot(t_ms, sm.T, colors=[CLASS_COLORS[c] for c in CLASSES], labels=CLASSES)
        ax.set_title(s, fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    for ax in axes[1]:
        ax.set_xlabel("time (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Upstream Mbps")
    save_fig(fig, "throughput_by_class.png")

    # 4) Online classifier
    acc, cm = classifier_report(scn)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    im = a1.imshow(cm.to_numpy(), cmap="Blues")
    a1.set_xticks(range(len(CLASSES)), CLASSES); a1.set_yticks(range(len(CLASSES)), CLASSES)
    a1.set_xlabel("predicted"); a1.set_ylabel("true")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            a1.text(j, i, cm.iat[i, j], ha="center", va="center", fontsize=9)
    a1.set_title(f"OLT online classification (final acc {acc:.2f})")
    a2.plot(scn.acc_history["time_ms"], scn.acc_history["accuracy"], marker="o")
    a2.axhline(0.8112, ls="--", c="grey", lw=0.8, label="offline test accuracy (paper)")
    a2.set_xlabel("observation time (ms)"); a2.set_ylabel("accuracy"); a2.legend(frameon=False)
    a2.set_title("Accuracy improves as the OLT observes longer")
    save_fig(fig, "online_classifier.png")

    # 5) Optical plant
    fig, ax = plt.subplots(figsize=(9, 3.6))
    colors = scn.plant["status"].map({"OK": "#54A24B", "Low margin": "#EECA3B",
                                      "Degraded": "#F58518", "LOS": "#E45756"})
    ax.bar(scn.plant["onu"], scn.plant["rx_power_dbm"] - cfg.rx_sensitivity_dbm,
           bottom=cfg.rx_sensitivity_dbm, color=colors)
    ax.axhline(cfg.rx_sensitivity_dbm, c="k", ls="--", lw=0.8, label="OLT sensitivity")
    ax.set_xlabel("ONU"); ax.set_ylabel("Received power at OLT (dBm)")
    ax.set_title("Upstream optical link budget per ONU"); ax.legend(frameon=False)
    save_fig(fig, "optical_power.png")


def load_sweep(base: SimConfig, loads):
    rows = []
    for L in loads:
        cfg = SimConfig(**{**base.to_dict(), "target_load": L})
        _, res = run_all(cfg)
        for s, r in res.items():
            pc = r.per_class.set_index("class")
            rows.append({"load": L, "scheme": s, **{k: v for k, v in r.summary.items() if k != "scheme"},
                         **{f"sla_{c}_pct": pc.at[c, "sla_ok_pct"] for c in CLASSES}})
        print(f"  load {L:.2f} done")
    df = pd.DataFrame(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for s in SCHEMES:
        d = df[df["scheme"] == s]
        a1.plot(d["load"], d["sla_gaming_pct"], marker="o", label=s, color=SCHEME_COLORS[s])
        a2.plot(d["load"], d["sla_ok_pct"], marker="o", label=s, color=SCHEME_COLORS[s])
    a1.set_title("Gaming flows meeting 10 ms SLA"); a2.set_title("All flows meeting SLA")
    for a in (a1, a2):
        a.set_xlabel("offered load"); a.set_ylabel("%"); a.set_ylim(-3, 103)
    a1.legend(frameon=False, fontsize=8)
    save_fig(fig, "load_sweep.png")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--load", type=float, default=SimConfig.target_load)
    ap.add_argument("--duration", type=float, default=SimConfig.duration_s, help="seconds")
    ap.add_argument("--onus", type=int, default=SimConfig.n_onus)
    ap.add_argument("--faulty", type=int, default=0, help="ONUs with an injected fibre fault")
    ap.add_argument("--seed", type=int, default=SimConfig.seed)
    ap.add_argument("--sweep", action="store_true", help="also run a load sweep 0.80-1.10")
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    cfg = SimConfig(target_load=a.load, duration_s=a.duration, n_onus=a.onus,
                    faulty_onus=a.faulty, seed=a.seed)
    print(f"Simulating {cfg.n_onus} ONUs, load {cfg.target_load}, {cfg.duration_s}s "
          f"({cfg.n_cycles} DBA cycles of {cfg.cycle_ms} ms)...")
    scn, res = run_all(cfg)
    acc, cm = classifier_report(scn)
    print(f"{len(scn.flows)} flows, OLT online classification accuracy {acc:.3f}\n")

    summary = pd.DataFrame([r.summary for r in res.values()]).round(3)
    per_class = pd.concat([r.per_class.assign(scheme=s) for s, r in res.items()]).round(3)
    per_flow = pd.concat([r.per_flow.assign(scheme=s) for s, r in res.items()]).round(4)
    summary.to_csv(OUT / "summary.csv", index=False)
    per_class.to_csv(OUT / "per_class.csv", index=False)
    per_flow.to_csv(OUT / "per_flow.csv", index=False)
    scn.plant.to_csv(OUT / "optical_plant.csv", index=False)
    cm.to_csv(OUT / "confusion_matrix.csv")
    scn.acc_history.to_csv(OUT / "classifier_accuracy_over_time.csv", index=False)
    (OUT / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.to_string(index=False), "\n")
        print(per_class.pivot(index="scheme", columns="class", values="sla_ok_pct")
              .loc[SCHEMES, CLASSES].round(1).to_string(), "\n(% of flows meeting SLA)\n")
    plot_main(scn, res, cfg)

    if a.sweep:
        print("Load sweep...")
        sweep_cfg = SimConfig(**{**cfg.to_dict(), "duration_s": min(cfg.duration_s, 3.0)})
        load_sweep(sweep_cfg, [0.80, 0.90, 0.95, 1.00, 1.05, 1.10]).round(3).to_csv(
            OUT / "load_sweep.csv", index=False)
    print(f"Saved results to {OUT}")


if __name__ == "__main__":
    main()
