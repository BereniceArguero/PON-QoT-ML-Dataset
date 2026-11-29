# End-to-end PON simulation with ML-based bandwidth allocation

This is an add-on to the paper's case study. The notebooks in `../netbooks/` show that a Random Forest can classify PON traffic with about 81% accuracy. This folder puts that classifier **inside an OLT** and simulates what happens to real upstream traffic when the OLT uses it to allocate bandwidth.

It is kept separate from the notebooks. It only reads `../data/pon_synthetic_dataset_50000_overlap.csv`, and its outputs go to `olt_simulation/output/`.

```
ONU flows ──► ONU buffers ──► fibre + 1:32 splitter ──► OLT
 (dataset)     (per class)    (link budget, BER)        │
                    ▲                                   │ ML classifier (Random Forest)
                    └──────── grants every 1 ms ◄────── DBA (4 schemes)
```

## What is simulated

| Layer | Model |
|---|---|
| Optical | Per-ONU fibre length (1–20 km). The link budget gives received power: 3 dBm launch, 0.35 dB/km, splitter 16.6 dB, connectors 1 dB, OLT sensitivity −28 dBm. Q-factor → BER → packet error rate. Optional fibre faults; an ONU whose margin is below −4 dB goes into LOS. |
| Traffic | Flows drawn from the dataset's **test split**, so the classifier never saw them, until the offered load reaches the target. Each flow keeps its packet size, packet rate and bit rate, plus class-specific ON/OFF burstiness. |
| ML | The OLT measures each flow's features from the traffic it actually receives. It classifies them with the notebook's Random Forest after 500 ms, then re-classifies every 500 ms on the growing window. |
| MAC / DBA | 1.244 Gbps GPON upstream with 5% overhead, 1 ms DBA cycles, per-class (T-CONT) reports, 512 KB buffer per ONU. |
| Metrics | Per-byte delay (queueing + propagation), jitter, loss (buffer overflow + bit errors), SLA per flow (p95 delay target and ≤1% loss), utilisation, online classifier accuracy. |

### DBA schemes compared

| Scheme | Idea |
|---|---|
| Static TDMA | Equal fixed slot per ONU; unused slots are wasted |
| IPACT (class-blind) | Grant = min(request, max) plus excess redistribution. Uses all capacity, but no QoS |
| **ML-QoS DBA** | Small minimum per class, then strict priority gaming > video > web > IoT, using the **predicted** class |
| Oracle-QoS DBA | The same policy using the **true** class: the upper bound for a perfect classifier |

SLA targets (p95 delay): gaming 10 ms, video 50 ms, web 100 ms, IoT 200 ms.

## Run it

From the repository root, with the venv active (`.venv\Scripts\activate`):

```bash
pip install -r olt_simulation/requirements.txt
cd olt_simulation

# Command line: writes CSVs and PNG figures to output/
python run_simulation.py                    # default: load 1.0, 32 ONUs, 5 s
python run_simulation.py --faulty 3 --sweep # inject 3 fibre faults and run a load sweep

# Interactive page: topology, live animation, results, ML, load sweep
streamlit run app.py
```

## Files

| File | Purpose |
|---|---|
| `pon_sim/config.py` | All parameters (`SimConfig`) |
| `pon_sim/optical.py` | Link budget, BER, packet error rate |
| `pon_sim/traffic.py` | Flow selection, bursty arrivals, OLT feature measurement |
| `pon_sim/classifier.py` | Trains the paper's Random Forest (same split and hyper-parameters) |
| `pon_sim/dba.py` | The four DBA algorithms |
| `pon_sim/simulator.py` | Cycle loop, delay/loss/SLA metrics |
| `run_simulation.py` | CLI runner and matplotlib figures |
| `app.py` | Streamlit dashboard with animation |

## Limits

This is a fluid, cycle-level model, not packet-by-packet. It models one OLT and one splitter, upstream only, with no FEC and no TCP feedback. The traffic is synthetic, as is the dataset. Treat it as a teaching and demonstration model, not a validated GPON implementation.
