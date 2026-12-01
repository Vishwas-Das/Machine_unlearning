"""Unit and integration tests for NVIDIA CUDA-Q (`cudaq`) QML models, local simulator,
and QML unlearning methods."""

from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest

from unlearnbench.checkpoint import load_checkpoint, save_checkpoint
from unlearnbench.config import DataConfig, ModelConfig
from unlearnbench.controlled import controlled_config_from_dict, run_controlled
from unlearnbench.data import load_dataset, make_splits
from unlearnbench.gradient_unlearning import DivergenceError, exact_retrain, gradient_ascent, neggrad_plus, scrub
from unlearnbench.metrics import aligned_proba
from unlearnbench.models import build_model, train_model
from unlearnbench.qml_backend import (
    QuantumBackendSpec,
    local_pqk_embeddings,
    local_vqc_density_matrix_forward,
    local_vqc_density_matrix_torch,
    local_vqc_statevector_forward,
    make_quantum_autograd_layer,
    normalize_amplitudes,
    resolve_quantum_backend,
)
from unlearnbench.qml_models import clear_pqk_cache
from unlearnbench.unlearning import finetune, unchanged_control

torch = pytest.importorskip("torch")


# ---------------------------------------------------------------- backend target selection


def test_resolve_backend_mocked_cudaq_target_selection(monkeypatch):
    """Verify automatic nvidia -> qpp-cpu -> density-matrix-cpu selection and seeding with cudaq."""
    calls = {"target": [], "seed": []}

    class _Target:
        def __init__(self, name):
            self.name = name

    fake_cudaq = types.ModuleType("cudaq")
    fake_cudaq.get_targets = lambda: [_Target("nvidia"), _Target("qpp-cpu"), _Target("density-matrix-cpu")]
    fake_cudaq.set_target = lambda name: calls["target"].append(name)
    fake_cudaq.set_random_seed = lambda s: calls["seed"].append(s)

    monkeypatch.setitem(sys.modules, "cudaq", fake_cudaq)
    monkeypatch.setattr("unlearnbench.qml_backend._is_cuda_gpu_available", lambda: True)

    s_gpu = resolve_quantum_backend(target="auto", noise_prob=0.0, seed=11)
    assert s_gpu.effective_backend == "cudaq" and s_gpu.cudaq_target == "nvidia"
    assert calls["target"][-1] == "nvidia" and calls["seed"][-1] == 11

    monkeypatch.setattr("unlearnbench.qml_backend._is_cuda_gpu_available", lambda: False)
    s_cpu = resolve_quantum_backend(target="auto", noise_prob=0.0, seed=22)
    assert s_cpu.effective_backend == "cudaq" and s_cpu.cudaq_target == "qpp-cpu"
    assert calls["target"][-1] == "qpp-cpu" and calls["seed"][-1] == 22

    s_dm = resolve_quantum_backend(target="auto", noise_prob=0.005, shots=1024, seed=33)
    assert s_dm.effective_backend == "cudaq" and s_dm.cudaq_target == "density-matrix-cpu"
    assert calls["target"][-1] == "density-matrix-cpu" and calls["seed"][-1] == 33


def test_resolve_backend_strict_cudaq_raises_when_missing(monkeypatch):
    monkeypatch.setattr("unlearnbench.qml_backend.is_cudaq_available", lambda: False)
    with pytest.raises(RuntimeError, match="cudaq"):
        resolve_quantum_backend(target="auto", strict_cudaq=True)
    spec = resolve_quantum_backend(target="auto", strict_cudaq=False)
    assert spec.effective_backend == "local_sim"


# ---------------------------------------------------------------- quantum circuit math checks


@pytest.mark.parametrize("entanglement", ["cx", "cz"])
@pytest.mark.parametrize("observables", ["z", "zx", "xyz"])
def test_statevector_and_density_matrix_agree_to_machine_precision(entanglement, observables):
    rng = np.random.default_rng(123)
    amps = normalize_amplitudes(rng.normal(size=(6, 64)), n_qubits=6)
    theta = rng.uniform(-1.0, 1.0, size=(2 * 6 * 4,))

    sv = local_vqc_statevector_forward(
        torch.tensor(amps), torch.tensor(theta),
        n_qubits=6, n_layers=4, entanglement=entanglement, observables=observables,
    ).numpy()
    dm0 = local_vqc_density_matrix_forward(
        amps, theta, n_qubits=6, n_layers=4,
        entanglement=entanglement, observables=observables, noise_prob=0.0,
    )
    dm5_schrodinger = local_vqc_density_matrix_forward(
        amps, theta, n_qubits=6, n_layers=4,
        entanglement=entanglement, observables=observables, noise_prob=0.005,
    )
    dm5_heisenberg = local_vqc_density_matrix_torch(
        torch.tensor(amps), torch.tensor(theta),
        n_qubits=6, n_layers=4, entanglement=entanglement,
        observables=observables, noise_prob=0.005,
    ).numpy()
    np.testing.assert_allclose(sv, dm0, atol=1e-12)
    np.testing.assert_allclose(dm5_schrodinger, dm5_heisenberg, atol=1e-12)
    # Depolarization noise must strictly contract expectations toward 0 in L2 norm.
    assert np.linalg.norm(dm5_heisenberg) < np.linalg.norm(dm0)


def test_cross_library_qiskit_statevector_equivalence():
    """Verify our 6-qubit VQC and depth-2 IQP PQK circuits against Qiskit Statevector."""
    qiskit = pytest.importorskip("qiskit")
    from qiskit.quantum_info import SparsePauliOp, Statevector

    rng = np.random.default_rng(77)
    n_qubits = 6
    # 1) Amplitude-encoded VQC (2 layers, CX)
    amps = normalize_amplitudes(rng.normal(size=(2, 64)), n_qubits=n_qubits)
    theta = rng.uniform(-0.8, 0.8, size=(2 * n_qubits * 2,))
    ours_vqc = local_vqc_statevector_forward(
        torch.tensor(amps), torch.tensor(theta),
        n_qubits=n_qubits, n_layers=2, entanglement="cx", observables="zx",
    ).numpy()

    for i in range(2):
        # Note: Qiskit uses little-endian bit order (qubit 0 = LSB), whereas CUDA-Q / ours
        # uses big-endian (qubit 0 = MSB); map qubit q -> n_qubits - 1 - q in Qiskit.
        qc = qiskit.QuantumCircuit(n_qubits)
        qc.initialize(amps[i], list(range(n_qubits)))
        idx = 0
        for _ in range(2):
            for q in range(n_qubits):
                qq = n_qubits - 1 - q
                qc.ry(float(theta[idx]), qq)
                idx += 1
                qc.rz(float(theta[idx]), qq)
                idx += 1
            for q in range(n_qubits):
                qc.cx(n_qubits - 1 - q, n_qubits - 1 - ((q + 1) % n_qubits))
        sv = Statevector.from_instruction(qc)
        qk_exp = []
        for pauli_ch in ("Z", "X"):
            for q in range(n_qubits):
                s = ["I"] * n_qubits
                s[q] = pauli_ch  # Qiskit Pauli string index 0 is MSB (qubit n-1)
                qk_exp.append(float(np.real(sv.expectation_value(SparsePauliOp("".join(s))))))
        np.testing.assert_allclose(ours_vqc[i], qk_exp, atol=1e-12)

    # 2) Depth-2 Pauli/IQP PQK circuit
    angles = rng.uniform(-1.0, 1.0, size=(2, n_qubits))
    ours_pqk = local_pqk_embeddings(angles, n_qubits=n_qubits, depth=2, noise_prob=0.0, shots=0)
    for i in range(2):
        qc = qiskit.QuantumCircuit(n_qubits)
        for _ in range(2):
            for q in range(n_qubits):
                qq = n_qubits - 1 - q
                qc.h(qq)
                qc.rz(float(angles[i, q]), qq)
            for q in range(n_qubits):
                nxt = (q + 1) % n_qubits
                qc.cx(n_qubits - 1 - q, n_qubits - 1 - nxt)
                qc.rz(float(angles[i, q] * angles[i, nxt]), n_qubits - 1 - nxt)
                qc.cx(n_qubits - 1 - q, n_qubits - 1 - nxt)
        sv = Statevector.from_instruction(qc)
        qk_emb = []
        for q in range(n_qubits):
            for pauli_ch in ("X", "Y", "Z"):
                s = ["I"] * n_qubits
                s[q] = pauli_ch
                qk_emb.append(float(np.real(sv.expectation_value(SparsePauliOp("".join(s))))))
        np.testing.assert_allclose(ours_pqk[i], qk_emb, atol=1e-12)


def test_parameter_shift_matches_adjoint_and_central_difference():
    rng = np.random.default_rng(99)
    amps = torch.tensor(normalize_amplitudes(rng.normal(size=(5, 64)), 6), dtype=torch.float64)
    w_out = torch.tensor(rng.normal(size=(5, 12)), dtype=torch.float64)
    theta0 = rng.uniform(-0.7, 0.7, size=(24,))  # 2 layers * 12 params

    grads = {}
    for gm in ("adjoint", "parameter_shift", "central_difference"):
        spec = QuantumBackendSpec(
            requested_target="local_sim", effective_backend="local_sim",
            noise_prob=0.0, shots=0, grad_method=gm,
        )
        counter = {"circuit_evals": 0, "gradient_evals": 0}
        layer = make_quantum_autograd_layer(
            spec, n_qubits=6, n_layers=2, entanglement="cx", observables="zx",
            counter=counter, shot_rng=np.random.default_rng(0),
        )
        th = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
        out = layer(amps, th)
        loss = (out * w_out).sum()
        loss.backward()
        grads[gm] = th.grad.detach().numpy().copy()

    np.testing.assert_allclose(grads["parameter_shift"], grads["adjoint"], atol=1e-10)
    np.testing.assert_allclose(grads["central_difference"], grads["adjoint"], atol=1e-5)


def test_amplitude_normalization_has_no_cross_sample_leakage():
    rng = np.random.default_rng(5)
    X1 = rng.uniform(0, 16, size=(20, 64))
    X2 = X1.copy()
    X2[1:] = 999.0
    np.testing.assert_allclose(normalize_amplitudes(X1, 6)[0], normalize_amplitudes(X2, 6)[0], atol=0.0)


# ---------------------------------------------------------------- VQC & PQK models + unlearning


def test_vqc_determinism_checkpoint_and_unlearning_invariants(tmp_path):
    X, y = load_dataset("digits")
    labels = np.unique(y)
    splits = make_splits(y, DataConfig(name="digits", test_size=0.2, audit_size=0.2, forget_fraction=0.1), seed=6001)

    cfg = ModelConfig(
        kind="vqc", preprocessing="constant", input_scale=16.0,
        params={"n_layers": 2, "observables": "zx", "lr": 0.08, "max_iter": 3, "batch_size": 128},
    )
    m1, _ = train_model(cfg, X, y, splits.train, seed=7)
    m2, _ = train_model(cfg, X, y, splits.train, seed=7)
    p1 = aligned_proba(m1, X[splits.test], labels)
    p2 = aligned_proba(m2, X[splits.test], labels)
    np.testing.assert_allclose(p1, p2, atol=1e-12)
    assert m1.named_steps["clf"].n_trainable_params_ == 24 + 130

    # Checkpoint round-trip
    ckpt = tmp_path / "vqc.joblib"
    save_checkpoint(m1, ckpt, {"role": "original", "seed": 7})
    m_loaded, _ = load_checkpoint(ckpt)
    np.testing.assert_allclose(aligned_proba(m_loaded, X[splits.test], labels), p1, atol=1e-12)

    # Poison all non-(retain u forget) rows to verify zero leakage in finetune/neggrad/scrub/ga
    X_poison = X.copy()
    y_poison = y.copy()
    forbidden = np.concatenate([splits.test, splits.audit_cal, splits.audit_eval])
    X_poison[forbidden] = np.nan
    y_poison[forbidden] = -999

    before = [a.copy() for a in m1.named_steps["clf"].get_param_arrays()]

    ft1, ft_info = finetune(m1, X, y, splits.retain, epochs=1, seed=11)
    ft2, _ = finetune(m1, X_poison, y_poison, splits.retain, epochs=1, seed=11)
    np.testing.assert_allclose(aligned_proba(ft1, X[splits.test], labels), aligned_proba(ft2, X[splits.test], labels), atol=1e-12)
    assert ft_info["circuit_evals"] > 0

    for fn, kwargs in [
        (neggrad_plus, {"epochs": 1, "lr": 0.02, "batch_size": 128}),
        (gradient_ascent, {"epochs": 1, "lr": 0.02, "batch_size": 64}),
        (scrub, {"epochs": 1, "max_epochs": 1, "lr": 0.02, "batch_size": 128, "forget_batch_size": 32}),
    ]:
        seen_roles = set()
        u1, info1 = fn(
            m1, X, y, splits.retain, splits.forget, seed=13,
            _batch_hook=lambda role, idx: seen_roles.add(role), **kwargs,
        )
        u2, _ = fn(m1, X_poison, y_poison, splits.retain, splits.forget, seed=13, **kwargs)
        np.testing.assert_allclose(aligned_proba(u1, X[splits.test], labels), aligned_proba(u2, X[splits.test], labels), atol=1e-12)
        assert info1["circuit_evals"] > 0 and info1["gradient_evals"] > 0
        assert seen_roles

    # Original model must never be mutated
    after = m1.named_steps["clf"].get_param_arrays()
    for a, b in zip(before, after):
        np.testing.assert_array_equal(a, b)

    # Divergence guard must trip cleanly when max_forget_loss is tiny
    _, div_info = gradient_ascent(m1, X, y, splits.retain, splits.forget, seed=13, epochs=2, lr=0.05, max_forget_loss=1e-6)
    assert div_info["diverged"] is True
    with pytest.raises(DivergenceError):
        gradient_ascent(m1, X, y, splits.retain, splits.forget, seed=13, epochs=2, lr=0.05, max_forget_loss=1e-6, on_divergence="raise")


def test_pqk_split_local_pca_caching_and_exact_retrain(tmp_path):
    clear_pqk_cache()
    X, y = load_dataset("digits")
    labels = np.unique(y)
    splits = make_splits(y, DataConfig(name="digits", test_size=0.2, audit_size=0.2, forget_fraction=0.1), seed=6011)

    cfg = ModelConfig(
        kind="pqk", preprocessing="constant", input_scale=16.0,
        params={"n_qubits": 6, "depth": 2, "feature_compression": "pca", "C": 5.0, "max_iter": 200},
    )
    orig, _ = train_model(cfg, X, y, splits.train, seed=1)
    ref_a, _ = train_model(cfg, X, y, splits.retain, seed=2)
    ref_b, _ = train_model(cfg, X, y, splits.retain, seed=3)

    # Split-local PCA: original (train) and reference_a (retain) must have distinct PCA subspaces
    pca_orig = orig.named_steps["clf"].angle_state_["pca"].components_
    pca_ref = ref_a.named_steps["clf"].angle_state_["pca"].components_
    assert not np.allclose(pca_orig, pca_ref)

    # Cache hit: reference_b trains on the exact same retain split -> 100% cache hit, 0 new circuit evals!
    assert ref_b.named_steps["clf"].cache_hits_ == len(splits.retain)
    assert ref_b.named_steps["clf"].circuit_evals_ == 0

    # exact_retrain on retain split also hits cache 100% and never reads test/audit/forget
    X_poison = X.copy()
    y_poison = y.copy()
    X_poison[splits.forget] = np.nan
    y_poison[splits.forget] = -999
    retrained, r_info = exact_retrain(orig, X_poison, y_poison, splits.retain, splits.forget, seed=2)
    assert r_info["cache_hits"] == len(splits.retain)
    assert r_info["circuit_evals"] == 0
    np.testing.assert_allclose(
        aligned_proba(retrained, X[splits.test], labels),
        aligned_proba(ref_a, X[splits.test], labels),
        atol=1e-12,
    )

    # Checkpoint round-trip
    ckpt = tmp_path / "pqk.joblib"
    save_checkpoint(ref_a, ckpt, {"role": "reference_a", "seed": 2})
    loaded, _ = load_checkpoint(ckpt)
    np.testing.assert_allclose(
        aligned_proba(loaded, X[splits.test], labels),
        aligned_proba(ref_a, X[splits.test], labels),
        atol=1e-12,
    )


@pytest.mark.parametrize("kind,params,methods", [
    ("vqc", {"n_layers": 2, "observables": "zx", "lr": 0.08, "max_iter": 2, "batch_size": 256},
     [{"name": "neggrad_plus", "function": "neggrad_plus", "params": {"epochs": 1, "lr": 0.02, "batch_size": 256}},
      {"name": "scrub", "function": "scrub", "params": {"epochs": 1, "max_epochs": 1, "lr": 0.02, "batch_size": 256, "forget_batch_size": 64}}]),
    ("pqk", {"depth": 2, "C": 5.0, "max_iter": 200},
     [{"name": "exact_retrain", "function": "exact_retrain", "params": {}},
      {"name": "neggrad_plus", "function": "neggrad_plus", "params": {"epochs": 1, "lr": 0.01}}]),
    ("rbf_logreg", {"pca_components": 6, "C": 5.0, "max_iter": 200},
     [{"name": "exact_retrain", "function": "exact_retrain", "params": {}}]),
])
def test_controlled_runner_end_to_end_qml(tmp_path, kind, params, methods):
    raw = {
        "name": f"qa_{kind}",
        "base_seed": 6900,
        "replicates": 1,
        "save_checkpoints": False,
        "bootstrap_samples": 100,
        "data": {"name": "digits", "test_size": 0.2, "audit_size": 0.2, "forget_fraction": 0.1},
        "model": {"kind": kind, "preprocessing": "constant", "input_scale": 16.0, "params": params},
        "unlearning": {"finetune_epochs": [1], "duplicate_factor": 2, "methods": methods},
        "audit": {"protocol": "m3_holm_two_family_v1", "n_permutations": 99, "reference_calibrated_family": True},
    }
    cfg = controlled_config_from_dict(raw)
    run_dir = run_controlled(cfg, tmp_path / f"run_{kind}", single_thread=True)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_replicates_ok"] == 1
    assert summary["failed_replicates"] == []
    assert "original" in summary["per_condition"]
    assert "reference_a" in summary["per_condition"]
    assert "family" in summary["per_condition"]["original"]
    assert "rc_family" in summary["per_condition"]["original"]
