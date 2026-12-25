# Lead-Time-Aware, Compute-Normalized Fault Detection — Reproduction Runbook (VS Code)

Reproduce every number, table, and figure in the paper **"How Early Can We See It
Coming? A Lead-Time-Aware, Compute-Normalized Benchmark for Predictive Fault
Detection"** entirely inside **Visual Studio Code**, on a commodity CPU, using only
the public, MIT-licensed **Server Machine Dataset (SMD)**. No GPU is needed; the
full run is ~4 minutes on 2 cores.

---

## 0. What you are reproducing

| Detector | CNE (min/µs) | EEW@1 (min) | F1 | F1-PA | PR-AUC | cost (µs/obs) |
|---|---|---|---|---|---|---|
| EWMA | 20.4 | 5.85 | 0.433 | 0.923 | 0.396 | 0.29 |
| PCA-recon | 13.0 | 5.54 | 0.449 | 0.884 | 0.400 | 0.43 |
| Matrix-profile | 0.19 | 3.06 | 0.261 | 0.714 | 0.183 | 16.18 |
| Grad-boosting | 0.16 | 5.33 | 0.450 | 0.926 | 0.410 | 33.72 |

The headline result: the detector with the best point-adjusted F1 (Grad-boosting)
has the **worst** cost-normalized earliness. `expected_results_summary.json` in this
folder is the exact output the paper was built from — compare your run against it.

---

## 1. Project layout

```
leadtime-benchmark/
├── data/                      # SMD is cloned here in Step 3 (git-ignored)
├── out/                       # all results + figures land here (git-ignored)
├── src/
│   ├── pilot2.py              # the experiment: lead-time / false-alarm / cost,
│   │                          # F1 / F1-PA / PR-AUC, AULFA, bootstrap CIs, W/B sweep
│   ├── figs.py                # Fig. 1 (lead-time concept)
│   └── figs2.py               # Figs. 2-4 (operating curve, efficiency, sensitivity)
├── expected_results_summary.json   # reference numbers from the paper
├── requirements.txt
└── .vscode/launch.json        # one-click run configs (Step 6)
```

---

## 2. Prerequisites

1. Install **Python 3.10+** (3.13 was used for the paper) and **VS Code**.
2. In VS Code open the Extensions panel (`Ctrl+Shift+X`) and install **Python**,
   **Pylance**, and **Jupyter**.
3. Open this folder in VS Code: `File > Open Folder…` → select `leadtime-benchmark`.

---

## 3. Get the data (public, MIT-licensed)

Open the VS Code terminal (`` Ctrl+` ``) and, from the project root, run:

```bash
git clone --depth 1 https://github.com/NetManAIOps/OmniAnomaly.git data/OmniAnomaly
```

SMD now lives at `data/OmniAnomaly/ServerMachineDataset/` with `train/`, `test/`,
and `test_label/` (28 server entities, 38 metrics, one sample per minute). This is
the only external download; the dataset is released under the MIT License.

> The paper's Backblaze Drive Stats extension is future work and is **not** needed
> to reproduce the results here.

---

## 4. Create the environment

In the VS Code terminal:

```bash
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Then `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `.venv`.

---

## 5. Run from the terminal (fastest)

```bash
# 1) the experiment  (~4 min; writes out/summary2.json and out/sweep2_*.csv)
python src/pilot2.py data/OmniAnomaly/ServerMachineDataset out

# 2) the figures     (writes out/figs/*.pdf and out/figs2/*.pdf)
python src/figs.py  out out/figs
python src/figs2.py out out/figs2
```

For faithful, machine-independent timing, pin BLAS threads first:

```bash
# macOS / Linux
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
# Windows PowerShell
$env:OMP_NUM_THREADS=2; $env:OPENBLAS_NUM_THREADS=2
```

---

## 6. Run with one click (VS Code Run & Debug)

Open the **Run and Debug** panel (`Ctrl+Shift+D`). The dropdown already has three
configs from `.vscode/launch.json`; run them in order with **F5**:

1. **1. Run pilot on SMD** — the experiment (sets the thread pins for you).
2. **2a. Build concept figure** — Fig. 1.
3. **2b. Build result figures** — Figs. 2–4.

You can set breakpoints in `src/pilot2.py` (e.g., in `score_machine` or
`eval_threshold`) and step through a single entity to inspect the scores, events,
and lead-time attribution.

---

## 7. Check your results

- `out/summary2.json` → `table` holds mean lead, detection rate, EEW@1, AULFA, F1,
  F1-PA, PR-AUC, cost, and CNE; `bootstrap` holds the 95% CIs; `sensitivity` holds
  the W/B sweep. Compare against `expected_results_summary.json`.
- `out/figs/fig_concept.pdf` and `out/figs2/fig_tradeoff2.pdf`,
  `fig_efficiency2.pdf`, `fig_sensitivity.pdf` are the paper's figures.
- Absolute µs/obs will vary with your CPU, but the **ordering** (EWMA ≈ PCA-recon ≫
  Matrix-profile ≈ Grad-boosting on CNE) and the accuracy-vs-CNE disagreement are
  hardware-independent.

---

## 8. Knobs worth turning (all in `src/pilot2.py`)

| Variable | Meaning | Paper value |
|---|---|---|
| `K` | shared PC-subspace dimensionality | 10 |
| `W_PRIMARY` | early-warning window (minutes) | 120 |
| `B_PRIMARY` | false-alarm budget per normal-day | 1.0 |
| `W_LIST`, `B_LIST` | sensitivity grid | {30,60,120,240}, {0.1,1,5} |
| `ALPHA` | EWMA smoothing | 0.1 |
| `LAG` | gradient-boosting lag window | 10 |
| `M`, `REF_CAP`, `MP_STRIDE` | matrix-profile subsequence / reference / stride | 20, 1500, 2 |

To plug in your own detector, add a `det_*` function that returns a per-timestamp
score and register it in the `score_machine` head list — the lead-time, cost, and
accuracy machinery applies to it unchanged.

---

## Notes

- **Timing is batched/vectorized and amortized per observation**, so the heavy
  detectors are not penalized by per-sample Python overhead (a true per-sample
  streaming loop would only widen their cost disadvantage).
- Dataset citation: Y. Su et al., "Robust anomaly detection for multivariate time
  series through stochastic recurrent neural network," *KDD* 2019 (SMD, MIT License).
