# Meridian Corp — Classical ML vs. NVIDIA CUDA-Q Machine Unlearning

**Complete Project Briefing, Runbook & Live Presentation Guide**

> **Who this document is for:** A mentor, evaluator, or teammate opening this repository for the first time. It explains *what* this project is, *why* every design choice exists (including the `8×8` grayscale images, Classical ML vs. Quantum ML, and statistical privacy auditing), *how* to run it locally in one command, and *how* to present it live.

---

## 1. Plain-English Overview: What Is This Project About?

### The Real-World Problem: "Ghost Memorization" After Data Deletion
Under modern privacy laws like **GDPR ("Right to be Forgotten")** and **CCPA**, an employee or customer can demand that a company delete their personal records.
- Deleting rows from a SQL database takes milliseconds.
- **Deleting their influence from an already-trained AI model is much harder.** Neural networks absorb quirks of individual training samples directly into their weights ("memorization"). Even after the database row is deleted, an attacker or auditor can still detect that the person's data was used to train the model.
- Retraining a production model completely from scratch on the remaining data every time one person asks to be forgotten is slow and expensive—so **Machine Unlearning** methods try to *surgically scrub* specific records (or entire categories) from a trained model in seconds, without ruining the model's accuracy on everything else.

### What This Project Builds
This repository extends the `unlearnbench` statistical auditing workbench into two tightly connected pieces:
1. **A Controlled Scientific Benchmark (`Classical ML` vs. `Quantum ML` on NVIDIA CUDA-Q):** Compares how Classical models and Quantum Machine Learning (QML) models behave when asked to forget the exact same data under the exact same statistical privacy auditor.
2. **A Playable Enterprise Web App ("Meridian Corp — AI Compliance & Right-to-be-Forgotten Portal"):** Wraps our real, live Classical and NVIDIA CUDA-Q models in an interactive **4-Act office compliance story** so anyone—technical or non-technical—can trigger realistic data-erasure tickets, draw on a live scanner pad, watch both AI engines unlearn side-by-side, and inspect a real statistical auditor's Pass/Fail verdict.

---

## 2. Core Concepts Explained Simply

### A. What Purpose Do the `8×8` Grayscale Images Serve?
The grayscale images you see throughout the portal come from `sklearn`'s standard **`digits` dataset** (`1,797` handwritten digits from `0` to `9`, each stored as an `8×8` grayscale grid where pixel ink ranges from `0` = blank to `16` = dark ink).

They serve **three deliberate purposes**:
1. **Exact Mathematical Fit for 6 Qubits (Zero Data Leakage):**
   - An `8×8` image flattens into **64 numbers**.
   - Because **$2^6 = 64$**, all 64 pixel intensities map *directly* onto the 64 quantum basis states (`|000000⟩` through `|111111⟩`) of a **6-qubit quantum circuit** using *amplitude encoding*.
   - Why does that matter scientifically? Larger images (like `28×28` MNIST) require dimensionality reduction (like PCA) to fit onto 6 qubits. Fitting PCA across the whole dataset would quietly leak information from the "forgotten" samples into the "retained" features, invalidating the privacy audit. `8×8` fits 6 qubits natively with **zero compression leakage**.
2. **Making Abstract Unlearning Visually Concrete (The Meridian Corp Story):**
   - In the portal, each `8×8` grayscale image represents a **handwritten department routing code (`0–9`) scanned from a Meridian Corp employee check or expense voucher** (`0: Executive`, `1: HR`, `2: Legal`, `3: Engineering`, `4: Payroll`, `5: Procurement`, `6: Facilities`, `7: External Contractors`, `8: Tax & Audit`, `9: Treasury`).
   - Because the inputs are visual, a reviewer can *literally see* what is being memorized and scrubbed:
     - **Ticket `#402`:** A distinct corner pixel signature watermark on former contractor *Alex Rivera's* Dept `7` vouchers.
     - **Ticket `#409`:** Visible horizontal smudge bands from a malfunctioning Finance scanner that caused misrouted payments.
     - **Interactive Voucher Pad:** You can hand-draw your own digit on a smooth `28×28` canvas (or stamp Alex's watermark / scanner smudge) and watch it downsample live to the exact `8×8` feed sent to both AI engines.
3. **Fast Enough for Rigorous Statistical Auditing:**
   - Proving whether a model truly forgot requires comparing it against a **clean retrained-from-scratch reference model** and running `1,999`-permutation statistical hypothesis tests. `8×8` inputs let both Classical and local Quantum simulations execute live in seconds during a demo.

---

### B. How Does Classical ML Come Into the Picture?
Quantum ML cannot be evaluated in a vacuum. Showing a quantum circuit unlearning by itself doesn't tell a mentor or engineer whether it is **more accurate, faster, or safer to scrub** than what companies already run today.

**Classical ML is our production baseline and scientific control.** Every single time a forget request is triggered, a Classical model and a Quantum model face the **exact same training split, the exact same forget set, the exact same unlearning algorithm, and the exact same independent privacy auditor**.

Classical ML appears in two complementary ways:

1. **Head-to-Head Enterprise Comparison (Interactive Meridian Corp Portal):**
   - **Classical Neural Network (MLP, 64 hidden units, `4,810` trainable parameters):** Represents a standard, high-accuracy production classifier (`98.3%` baseline mailroom accuracy).
   - **NVIDIA CUDA-Q 6-Qubit VQC (`178` trainable parameters):** Represents a compact experimental quantum classifier (`88.1%` baseline accuracy with **27× fewer parameters**).
   - **What comparing them reveals:** Classical ML is faster (`~0.05s` vs. `~2.5s`) and more accurate (`98.3%` vs. `88.1%`), **but** its high parameter capacity (`4,810` weights) makes it memorize specific outlier patterns much more stubbornly. On **Ticket `#402`** (Alex Rivera's watermarked vouchers), Classical MLP keeps `98.3%` accuracy after `NegGrad+` unlearning—yet the privacy auditor catches residual "ghost memory" (**`FAIL`**, `p = 0.012`), while the compact `178`-parameter CUDA-Q VQC passes (**`PASS`**, `p = 0.069`).
2. **Controlled Scientific Baselines (Technical Benchmarks Tab & CLI Runs):**
   - **Track A (Parametric Models):** Compares the **`178`-parameter CUDA-Q 6-Qubit VQC** against a **parameter-matched Classical MLP (`~170–200` params)** so differences in unlearning behavior can be attributed to quantum vs. classical inductive bias rather than raw parameter count.
   - **Track B (Kernel Models):** Compares a **6-Qubit Projected Quantum Kernel (PQK)** (depth-2 Pauli/IQP circuit with fold-safe retain-only PCA) against **Classical Logistic Regression (linear & RBF kernel)**.

---

### C. How Does the Statistical Privacy Auditor Work?
Simply checking whether accuracy went down is **not** a valid privacy check—a model can erase too little (*under-forgetting / residual membership*) OR erase so aggressively that the forgotten records stand out with abnormally high loss (*over-forgetting / the "Streisand effect"*).

Our independent auditor uses the repository's frozen **M3 Statistical Protocol** (`src/unlearnbench/audit_family.py`):
- Compares the unlearned model's per-sample loss on the **forgotten records** against **held-out never-seen records** and against an **exact retrained-from-scratch reference model** (which *genuinely* never saw the forgotten records).
- Runs **two-family Holm-adjusted permutation tests** (`1,999` permutations) at overall significance level `α = 0.05` (`α/2 = 0.025` per family) plus **Reference-Calibrated (RC)** difference checks and a **mailroom utility gate** (checking that accuracy on other departments didn't collapse).
- **Verdict interpretation:**
  - `p > 0.05` and utility intact → **`COMPLIANT — AUDIT PASSED`** (no statistically detectable ghost traces at `α = 0.05`).
  - `p ≤ 0.05` → **`NON-COMPLIANT — RESIDUAL MEMORY DETECTED`** (auditor statistically distinguished the erased records from genuinely unseen data).

### D. Why Include Noisy Quantum Simulation (`density-matrix-cpu`)?
Real near-term quantum processors (NISQ hardware) suffer from **gate noise** and **finite measurement shots**. Our portal lets you toggle CUDA-Q between:
- **Noiseless Statevector** (ideal zero-noise simulator — maximum audit sensitivity), and
- **Hardware Noise (`density-matrix-cpu`, depolarizing error `p = 0.005`, `1,024` shots)**.

**Key research insight demonstrated live in Act 4:** Hardware noise and finite shots add variance to model predictions and losses. That extra variance can *flatten* the statistical gap between forgotten and unseen samples—potentially making a noisy quantum model **pass** a privacy audit even when residual memorization still exists underneath. When that happens, the portal raises a **Hardware Noise Masking Alert** advising compliance officers to verify against the noiseless run before signing off.

---

## 3. Repository Map (Where Everything Lives)

| Component | Key Files | What It Does |
| --- | --- | --- |
| **CUDA-Q Quantum Engine** | `src/unlearnbench/qml_backend.py`, `qml_models.py`, `qml_unlearning.py` | Automatic CUDA-Q target selection (`nvidia` → `qpp-cpu` → `density-matrix-cpu`), 6-qubit VQC & PQK models, PyTorch autograd wrapper, gradient unlearning |
| **Statistical Auditing** | `src/unlearnbench/audit_family.py`, `controlled.py` | Frozen M3 two-family Holm permutation audit, Reference-Calibrated (RC) audit, utility gate |
| **Interactive Portal Backend** | `scripts/serve_dashboard.py`, `scripts/studio_engine.py` | Local HTTP server, warm baseline cache, 3 Meridian Corp incident tickets, `28×28 → 8×8` canvas downsampler, live unlearning & signed compliance receipts |
| **Interactive Portal Frontend** | `frontend/index.html`, `story.js`, `charts.js`, `app.js`, `styles.css` | Strict light-mode 4-Act Meridian Corp portal, Interactive Voucher Pad, and Technical Benchmarks Graphing Studio |
| **Experiment Configs** | `configs/qml/*.yaml`, `configs/qml/confirmatory/`, `configs/qml/exploratory/` | Reproducible YAML configs for Classical vs. QML pilots, confirmatory runs, and noisy ablations |
| **Reports & Tests** | `scripts/compare_classical_vs_qml.py`, `tests/test_qml.py` | Cross-run markdown/CSV/figure reports and automated unit + simulator equivalence tests |

---

## 4. Prerequisites & Setup

### Python Environment
Requires **Python 3.10+** (verified on Python `3.12` on Windows 11).

```powershell
cd c:\Users\Lenovo\Downloads\Machine_unlearning-dev-m3\Machine_unlearning-dev-m3

# Install package + testing & PyTorch dependencies
pip install -e ".[test]"
pip install torch
```

### NVIDIA CUDA-Q (`cudaq`) Execution Across Platforms
- **Linux / WSL2 with NVIDIA GPU:** Install `pip install cuda-quantum`. `qml_backend.py` automatically detects CUDA GPUs and runs `cudaq.set_target("nvidia")` (or `qpp-cpu` on CPU, and `density-matrix-cpu` when noise is enabled).
- **Native Windows (no WSL2):** Because `cuda-quantum` does not currently distribute native Windows wheels, `src/unlearnbench/qml_backend.py` transparently falls back to a **mathematically identical local PyTorch/NumPy statevector & Heisenberg-picture Kraus density-matrix simulator** (verified in `tests/test_qml.py` to `< 1e-12` numerical equivalence against Schrödinger density matrices and Qiskit `Statevector`). No external cloud accounts or API keys are ever required.

---

## 5. How to Run the Interactive Web Portal

### One-Command Launch
From the repository root (`Machine_unlearning-dev-m3`):

```powershell
python scripts/serve_dashboard.py --runs-root runs --port 8050
```

Open your browser to:

> **http://127.0.0.1:8050**

### What Happens at Startup
1. Aggregates all completed benchmark runs under `runs/` into `frontend/data/benchmark_data.js`.
2. Loads the warm pre-trained checkpoints (`Classical MLP`, `CUDA-Q Noiseless VQC`, `CUDA-Q Noisy VQC`) from `runs/studio_cache/studio_baselines_v1.joblib` in **~2 seconds** (if the cache is ever deleted, it automatically regenerates once in ~15 seconds).
3. Keep the terminal running while using the browser; press `Ctrl+C` to stop the server.

### Useful Flags & Quick Checks
- **Change port:** `python scripts/serve_dashboard.py --runs-root runs --port 8080`
- **Refresh static benchmark data only:** `python scripts/serve_dashboard.py --runs-root runs --export-only`
- **Health endpoint:** Open `http://127.0.0.1:8050/api/health` → expects `{"status": "ok", ..., "studio_ready": true}`.

---

## 6. How to Run CLI Benchmarks & Automated Tests

### Run Automated Verification & Equivalence Tests
```powershell
$env:PYTHONPATH = "src"
pytest tests/test_qml.py tests/test_qa_config.py tests/test_qa_static.py
```

### Run Controlled Classical vs. QML Experiments via CLI
```powershell
$env:PYTHONPATH = "src"

# Quick 6-qubit VQC smoke test
python -m unlearnbench.cli run --config configs/qml/demo_vqc.yaml

# Track A pilots (6-qubit VQC vs. parameter-matched Classical MLP)
python -m unlearnbench.cli run --config configs/qml/digits_vqc_pilot.yaml
python -m unlearnbench.cli run --config configs/qml/digits_mlp_matched_pilot.yaml

# Noisy CUDA-Q density-matrix ablation (p=0.005, shots=1024)
python -m unlearnbench.cli run --config configs/qml/digits_vqc_noisy_ablation.yaml
```

### Generate Cross-Run Comparison Reports & Figures
```powershell
python scripts/compare_classical_vs_qml.py --runs-root runs --out-dir reports/qml_comparison
```

---

## 7. How to Present It (7–10 Minute Live Demo Script)

### Pre-Demo Checklist (1 Minute Before Presenting)
1. Start the portal: `python scripts/serve_dashboard.py --runs-root runs --port 8050`.
2. Open **http://127.0.0.1:8050** in a browser at `100%` zoom (strict light mode is tuned for projectors and screen shares).
3. Ensure you are on **Compliance Story (4 Acts)** → **Act 1** (click **Reset** if you rehearsed earlier).

---

### Step-by-Step Live Walkthrough

#### Opening Hook (30 sec)
> *"When someone invokes the GDPR Right to be Forgotten, deleting their row from a database isn't enough—trained AI models still hold statistical 'ghost memories' of their records. Today I'll walk through a live compliance scenario at Meridian Corp, pitting a Classical Neural Network against an experimental NVIDIA CUDA-Q 6-qubit Quantum Classifier, and let an independent statistical privacy auditor verify whether both models truly forgot."*

#### Act 1 — The Office Pipeline (1 min)
- **Point out the grayscale images:** Explain that these `8×8` scanned digits represent handwritten department routing codes (`0–9`) on employee expense vouchers—and mathematically, `8×8 = 64 = 2^6` fits directly into 6 qubits via amplitude encoding with zero compression leakage.
- **Point out Classical vs. Quantum side-by-side:**
  - **Classical MLP:** `98.3%` accuracy (`4,810` parameters) — the enterprise baseline used today.
  - **CUDA-Q 6-Qubit VQC:** `88.1%` accuracy (`178` parameters — **27× fewer parameters**).
- **Click:** **Proceed to Act 2: Compliance Incident →**.

#### Act 2 — The Compliance Incident & Interactive Voucher Pad (2 min)
- **Introduce the 3 playable office tickets:**
  1. **Ticket `#402` (Primary Demo) — Employee Offboarding & GDPR Erasure:** Former contractor *Alex Rivera* (Dept `7`, signature pixel watermark) demands erasure.
  2. **Ticket `#409` — Corrupted Accounting Scanner:** Smudged, mislabeled Finance slips poisoning mailroom accuracy.
  3. **Ticket `#415` — Confidential M&A Audit:** Whole-department purge of `Dept 3: Engineering`.
- **Click `Load Incident Ticket` on Ticket `#402`.** Point to the **Incident Evidence File** showing both models are ~97–100% confident on Alex's watermarked vouchers.
- **Interactive audience moment:** Draw a `7` on the **`28×28` Interactive Voucher Pad**, click **★ Stamp Alex Rivera Signature**, and show the live `8×8` scanner preview + instant Classical vs. CUDA-Q probability bars updating in `< 20 ms`.
- **Click:** **Proceed to Act 3: Erasure Showdown →**.

#### Act 3 — The Erasure Showdown (1.5 min)
- Keep **`NegGrad+`** selected (fast approximate unlearning vs. expensive full retraining) and **Noiseless Statevector** mode.
- **Click `Execute Synchronized Erasure & Run Audit`** (~2.5 seconds).
- Highlight the live speedups (`~15×` vs. full retrain for Classical, `~2.5×` for CUDA-Q) and side-by-side confidence / utility shifts.
- **Click:** **View Act 4: Auditor's Verdict →**.

#### Act 4 — The Auditor's Verdict & Quantum Noise Masking (2.5 min)
- **Walk through the Verdict Cards (Ticket `#402`, Noiseless):**
  - **Classical MLP → `NON-COMPLIANT — RESIDUAL MEMORY DETECTED` (`p = 0.012 ≤ 0.05`):** Even though mailroom accuracy stayed `98.3%`, its high parameter capacity (`4,810` weights) kept subtle ghost traces of Alex's watermarked vouchers that the M3 auditor caught.
  - **CUDA-Q VQC → `COMPLIANT — AUDIT PASSED` (`p = 0.069 > 0.05`):** With `178` constrained parameters, the quantum model passed the statistical audit while keeping mailroom accuracy within `-1.94 pp`.
- **Research highlight (Noisy Quantum Mode):**
  - Go back to **Act 3**, switch CUDA-Q Execution Mode to **Hardware Noise (`density-matrix-cpu`, `p=0.005`, `1,024` shots)**, and re-run (~8–10 seconds).
  - In **Act 4**, read out the **Hardware Noise Masking Alert**: depolarizing gate noise + finite shot variance can mask subtle residual memory from statistical auditors—showing why noisy QML must always be benchmarked against noiseless statevectors before certifying compliance.
- **Download the Signed Compliance Certificate** (`.md` or `.json`, receipt ID `MERIDIAN-RTBF-*`) to show the tangible enterprise audit artifact, then click **Reset & Replay** (`< 30 ms` back to Act 1).

#### Optional Encore (1 min) — Ticket `#415` (Whole-Department M&A Purge)
- Load **Ticket `#415`** → Run `NegGrad+` (Noiseless):
  - Show **both** models cleanly purging `Dept 3: Engineering` (`100% → 0.0%` Classical, `89.0% → 3.7%` CUDA-Q) while preserving the other 9 departments (`0.00 pp` drop on Classical, `-2.17 pp` on CUDA-Q) — both **PASS**.

#### Technical Deep Dive (1–2 min) — "Technical Benchmarks" Tab
- Click **Technical Benchmarks** in the top header:
  - **Overview:** Multi-replicate controlled benchmark metrics across all 7 executed runs (including parameter-matched MLP and PQK vs. LogReg).
  - **Graphing Studio:** Interactive SVG charts (paired bars, privacy-utility Pareto scatter, p-value ECDF/histograms, runtime speedup).
  - **Protocol & Circuits:** Visual 6-qubit Amplitude-Encoded VQC & PQK circuit diagrams and the frozen M3 statistical protocol.

---

### Mentor & Judge Q&A Cheat Sheet

| Likely Question | Direct Answer |
| --- | --- |
| **Why `8×8` grayscale digits instead of a larger dataset?** | `64` pixels maps *exactly* to `6` qubits via amplitude encoding ($2^6 = 64$) with zero PCA leakage across forget/retain splits, while keeping `1,999`-permutation statistical auditing fast enough to run live. |
| **What role does Classical ML play here?** | It is our production baseline and scientific control—a `4,810`-param MLP in the live portal (showing the accuracy vs. over-memorization trade-off) plus parameter-matched MLP (~`170–200` params) and Logistic Regression baselines in the controlled Technical Benchmarks. |
| **Are these live models or mocked/pre-baked UI outputs?** | 100% live models in `scripts/studio_engine.py`. Only the Act 1 starting checkpoints are cached warm in memory; every canvas drawing, unlearning step, and permutation audit runs live on click. |
| **Does this require cloud quantum hardware or API keys?** | No. It uses NVIDIA CUDA-Q locally (`nvidia` GPU / `qpp-cpu` / `density-matrix-cpu` on Linux/WSL, with a verified `< 1e-12` equivalent local statevector & Heisenberg-Kraus density-matrix simulator on native Windows). |
| **Why did Classical MLP fail Ticket `#402` even with `98.3%` accuracy?** | High accuracy doesn't imply privacy. High-capacity classical weights memorized Alex's watermark pattern so strongly that gentle `NegGrad+` left a statistically detectable loss gap (`p = 0.012`) caught by the M3 auditor. |
| **What does the p-value bar actually measure?** | Two-family Holm-adjusted permutation tests (`1,999` permutations) checking both under-forgetting and over-forgetting plus Reference-Calibrated (RC) comparisons against a clean retrained model. `p > 0.05` indicates no statistically detectable ghost memory at `α = 0.05`. |
