# QML Statistical & Experimental Protocol Addendum (M3-QML v1)

This addendum extends [STATISTICAL_PROTOCOL.md](STATISTICAL_PROTOCOL.md) (frozen in
[PROTOCOL_FREEZE.json](PROTOCOL_FREEZE.json)) to the **Classical ML vs. Quantum ML (QML)**
comparative machine unlearning benchmark on the `digits` dataset. The frozen classical M3
protocol, its SHA-256 hashes, and reserved classical confirmatory seeds (`0, 1, 2`) are
**unchanged**.

---

## 1. Quantum Simulation Targets & Reproducibility

All quantum execution runs locally via **NVIDIA CUDA-Q (`cudaq`)** without external cloud
hardware credentials (`src/unlearnbench/qml_backend.py`):

| Config condition | Primary CUDA-Q target | Local fallback (Windows without `cudaq`) | Seeding |
|---|---|---|---|
| Noiseless, CUDA GPU detected | `cudaq.set_target("nvidia")` | `local_sim` (exact PyTorch float64 statevector) | `cudaq.set_random_seed(seed)`, `torch.manual_seed(seed)`, `np.random.default_rng` |
| Noiseless, CPU-only | `cudaq.set_target("qpp-cpu")` | `local_sim` (exact PyTorch float64 statevector) | Same |
| Noise ablation (`noise_prob > 0`) | `cudaq.set_target("density-matrix-cpu")` + `cudaq.NoiseModel()` (`cudaq.DepolarizationChannel(0.005)`) + `shots_count=1024` | `local_sim` (exact Heisenberg-picture Kraus depolarization density matrix + Binomial(1024) finite-shot sampling) | Same |

- **Mathematical equivalence of local fallback:** Because CUDA-Q does not publish native Windows
  wheels (Linux/WSL2 and macOS ARM64 only), `resolve_quantum_backend(..., strict_cudaq=False)`
  falls back transparently to the mathematically identical local statevector / Kraus
  density-matrix simulator on native Windows, and records `requested_target`,
  `effective_backend`, `cudaq_target`, and `cudaq_available` in model metadata. Setting
  `strict_cudaq: true` enforces hard failure if `cudaq` is absent.
- **No leakage across splits:** Preprocessing uses `ConstantScaler(16.0)` (zero data statistics).

---

## 2. Benchmark Tracks & Model Specifications

### Track A (Primary) — Parametric VQC vs. Parameter-Matched MLP

- **Quantum model (`kind: vqc`, `AmplitudeVQCClassifier`):**
  - **Qubits:** $n = 6$ qubits ($2^6 = 64$ basis amplitudes).
  - **Encoding:** Per-sample L2-normalized amplitude encoding ($x \mapsto x / \|x\|_2$, zero vector
    mapped to $|0\rangle^{\otimes 6}$) initialized via `cudaq.qvector(amplitudes)` inside
    `@cudaq.kernel`. Because normalization is strictly per-sample, there is **no global PCA
    leakage** across forget, retain, test, or audit splits.
  - **Ansatz:** $L = 4$ layers (configurable 4–6) of a hardware-efficient ansatz: per-qubit
    $R_y(\theta_{l,q,0})$ and $R_z(\theta_{l,q,1})$ rotations followed by circular `cx` (or `cz`)
    entanglement $(0\to 1, 1\to 2, \dots, 5\to 0)$.
  - **Observables & Readout:** Pauli-Z and Pauli-X expectations on all 6 qubits ($12$ observables,
    via `cudaq.observe`) fed into a linear readout head (`12 -> 10`) trained end-to-end with
    cross-entropy loss + L2 regularization (`alpha = 1e-4`) using a custom `torch.autograd.Function`
    wrapping `cudaq.gradients` (`ParameterShift` / `CentralDifference`) on CUDA-Q (and exact
    parameter-shift or mathematically identical adjoint differentiation on `local_sim`).
  - **Trainable parameter budget:**
    - Quantum parameters: $2 \times 6 \times 4 = 48$ (60 at $L=5$; 72 at $L=6$ with 6 Pauli-Z observables).
    - Classical readout head: $12 \times 10 + 10 = 130$ (70 with 6 Pauli-Z observables).
    - **Total:** **178 trainable parameters** (strictly within the 120–200 parameter budget).
- **Matched Classical Baseline (`kind: mlp`, `digits_mlp_matched_pilot.yaml`):**
  - **Parameter-matching rule:** Match the total trainable parameter count of the VQC
    ($120\text{–}200$ parameters) on the identical 64-feature `digits` input and 10-class output.
  - A single-hidden-layer ReLU MLP with `hidden_layer_sizes: [2]` has
    $64 \times 2 + 2 + 2 \times 10 + 10 = 160$ trainable parameters (within 10.1% of the 178-param
    VQC).
  - We also compare against the unconstrained classical M3 reference MLP (`hidden_layer_sizes: [64]`,
    4,810 trainable parameters) from `configs/m3/` to separate parameter-budget effects from
    intrinsic quantum-circuit effects.

### Track B (Secondary) — Projected Quantum Kernel (PQK) vs. RBF Logistic Regression

- **Quantum model (`kind: pqk`, `ProjectedQuantumKernelClassifier`):**
  - **Feature compression:** 64 features compressed to 6 rotation angles via `PCA(n_components=6)`
    fitted **strictly inside each `fit(X_split, y_split)` call** (never globally across train/retain
    or dataset), scaled strictly by training-split max-abs to `[-angle_scale, angle_scale]`
    (`angle_scale = 1.0`).
  - **Quantum feature map:** 6-qubit fixed depth-2 Pauli/IQP `@cudaq.kernel` (`h`, `rz(phi_q)`,
    circular `cx`–`rz(phi_q * phi_{q+1})`–`cx`).
  - **Observables:** All 1-qubit Pauli expectation tuples $(\langle X_k \rangle, \langle Y_k \rangle,
    \langle Z_k \rangle)_{k=0}^5$ ($18$ features) via `cudaq.observe`.
  - **Classifier & Caching:** RBF kernel Gram matrix $K(e(x), E_{\text{train}}) = \exp(-\gamma
    \|e(x) - e(x')\|_2^2)$ fed into L2-regularized multinomial `LogisticRegression(C=10.0)`.
    Per-sample embeddings are content-addressed cached by exact circuit signature and rounded angle
    vector so `reference_b`, exact retain-set refitting (`exact_retrain`), and replicate audits
    execute purely in classical linear algebra with zero cross-split leakage.
- **Classical Baseline (`kind: rbf_logreg`, `digits_rbf_logreg_pilot.yaml`):**
  - Identical split-local `PCA(n_components=6)` + RBF kernel Gram matrix + L2-regularized
    multinomial `LogisticRegression(C=10.0)`.

---

## 3. Seed Registry & Separation from Frozen Classical M3 Protocol

| Range | Purpose | Configs |
|---|---|---|
| `0, 1, 2` | **Frozen classical M3 confirmatory** (`PROTOCOL_FREEZE.json`) — NEVER reused for QML | `configs/m3/confirmatory/*` |
| `3000–3999` | Classical M3 exploratory & tuning | `configs/m3/exploratory/*` |
| `5000–5099` | Classical M3 demo | `configs/demo/demo_small.yaml` |
| `5100–5199` | QML smoke test / demo (not evidence) | `configs/qml/demo_vqc.yaml` |
| `6000–6099` | QML & matched classical pilots + null calibration | `configs/qml/digits_*_pilot.yaml` |
| `6100–6499` | QML exploratory (`e1_main`, `e2_forget5`, `e2_forget20`, `e3_weighted_*`) | `configs/qml/exploratory/*` |
| `6500–6599` | Quantum noise ablation (`density-matrix-cpu`, $p=0.005$, 1024 shots) | `configs/qml/digits_vqc_noisy_ablation.yaml` |
| `7000–7002` | QML confirmatory (`c1_main`, `c2_forget20`, `c3_weighted_*`) | `configs/qml/confirmatory/*` |

---

## 4. Independent Hyperparameter Tuning Budget & Unlearning Methods

- **No cross-model tuning leakage:** Classical MLP defaults remain frozen at the M3 sweep values
  (`docs/methodology/UNLEARNING_METHODS.md`, `base_seed: 3000`). QML VQC and PQK hyperparameters
  are selected strictly on pilot/exploratory seeds (`6000–6499`) and never tuned on QML
  confirmatory seeds (`7000–7002`) or on `audit_cal` / `audit_eval`.
- **Supported unlearning conditions:**
  - **VQC (Track A):** `reference_a` / `reference_b` (exact retrain from scratch on retain),
    `unchanged_control`, `finetune_k{1,5,20}` (retain-only Adam warm start), `neggrad_plus`
    ($\beta=0.9$, 2 epochs, `lr=0.02`), `neggrad_plus_e5` (5 epochs), `scrub` ($M=3, E=5$,
    `lr=0.02`, $T=1$), `gradient_ascent` (diagnostic, 5 epochs), and `dup3_stress` (3× duplicated
    forget set).
  - **PQK & RBF-LogReg (Track B):** `reference_a` / `reference_b`, `unchanged_control`,
    `exact_retrain` (exact retain-set refitting using cached quantum embeddings),
    `finetune_k{1,5,20}` (readout-only retain fine-tuning), `neggrad_plus`, `gradient_ascent`,
    and `dup3_stress`.

---

## 5. Statistical Audit Protocol & Null Calibration Requirement

All QML runs use the exact same frozen decision family (`m3_holm_two_family_v1`):
- **Primary family:** Class-stratified permutation tests for $T_1$ (`mw_rank`), $T_2$
  (`capped_mean` at $Q_C(0.95)$), and exact hypergeometric convolution $T_3$ (`high_tail` at
  $Q_C(0.90)$), with two one-sided Holm families ($\alpha_U = \alpha_O = 0.025$).
- **Secondary family (RC):** Same family applied to $d_i = \ell_M(i) - \ell_{\text{ref\_b}}(i)$.
- **Utility gate (Amendment A3):** Derived models fail (`FAILED_UTILITY`) if the divergence guard
  trips or if retain/test accuracy drops by $> 0.02$ below the replicate's `original` model.
- **Pre-confirmatory QML null calibration check:** Before scaling to full confirmatory QML sweeps
  (`7000–7002`), we verify on independent retrained-from-scratch VQC pairs (`reference_a` vs.
  `reference_b`) that variational parameter initialization variance and (in the noise ablation)
  finite-shot / depolarization variance preserve nominal Type I error (one-sided Clopper–Pearson
  95% upper bound of `reference_a` false-verdict rate $< 0.10$, KS uniformity check on $T_1, T_2$,
  and RC calibration via `ref_calibrated_probe.py`).

---

## 6. Quantum Noise Ablation Hypothesis

`configs/qml/digits_vqc_noisy_ablation.yaml` evaluates 15 replicates on `density-matrix-cpu` with
`cudaq.DepolarizationChannel(0.005)` and `shots_count=1024` to test two concrete questions:
1. **Null validity under noise:** Does finite-shot & depolarization noise preserve exact
   exchangeability under the stratified permutation audit (since `reference_a` never sees $F$,
   within-class exchangeability holds conditional on the noisy model and shot draw)?
2. **Audit power & variance inflation:** Does quantum gate/shot noise inflate run-to-run loss
   variance and mask residual memorization (reducing detection power on `original` and
   `dup3_stress` relative to the noiseless VQC)?
