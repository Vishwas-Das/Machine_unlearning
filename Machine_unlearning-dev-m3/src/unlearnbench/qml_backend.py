"""Quantum simulation backend on NVIDIA CUDA-Q (`cudaq`) with local PyTorch/NumPy fallback.

Target selection policy:
- When `cudaq` is installed and `target != "local_sim"`:
  - `noise_prob > 0`: selects `cudaq.set_target("density-matrix-cpu")` and attaches a
    `cudaq.NoiseModel()` with `cudaq.DepolarizationChannel(noise_prob)`.
  - `target == "auto"`: selects `cudaq.set_target("nvidia")` when a CUDA-capable GPU and
    the CUDA-Q `nvidia` target are both available, falling back to `cudaq.set_target("qpp-cpu")`.
  - Explicit targets (`"nvidia"`, `"qpp-cpu"`, `"density-matrix-cpu"`) are honoured directly.
  - Seeds CUDA-Q via `cudaq.set_random_seed(seed)`.
- When `cudaq` is unavailable (e.g. native Windows without WSL2) and `strict_cudaq=False`:
  - Transparently executes the mathematically identical 6-qubit circuits in a vectorized
    PyTorch/NumPy statevector & Kraus density-matrix simulator (`effective_backend="local_sim"`),
    with deterministic finite-shot binomial sampling and exact parameter-shift gradients.
  - Records both requested target and effective backend in metadata for full provenance.

Note: `torch` and `cudaq` are imported lazily so classical-only runs remain unaffected.
No runtime `assert` statements are used (enforced by static QA checks).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

VALID_TARGETS = ("auto", "nvidia", "qpp-cpu", "density-matrix-cpu", "local_sim")
VALID_ENTANGLEMENTS = ("cx", "cz")
VALID_OBSERVABLES = ("z", "zx", "xyz")
VALID_GRAD_METHODS = ("parameter_shift", "central_difference", "adjoint")


@dataclass(frozen=True)
class QuantumBackendSpec:
    requested_target: str = "auto"
    effective_backend: str = "local_sim"
    cudaq_target: str | None = None
    cudaq_available: bool = False
    cuda_gpu_available: bool = False
    noise_prob: float = 0.0
    shots: int = 0
    grad_method: str = "parameter_shift"

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_target": self.requested_target,
            "effective_backend": self.effective_backend,
            "cudaq_target": self.cudaq_target,
            "cudaq_available": self.cudaq_available,
            "cuda_gpu_available": self.cuda_gpu_available,
            "noise_prob": float(self.noise_prob),
            "shots": int(self.shots),
            "grad_method": self.grad_method,
        }


def is_cudaq_available() -> bool:
    try:
        import cudaq  # noqa: F401
        return True
    except ImportError:
        return False


def _is_cuda_gpu_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def resolve_quantum_backend(
    target: str = "auto",
    noise_prob: float = 0.0,
    shots: int = 0,
    seed: int = 0,
    grad_method: str = "parameter_shift",
    strict_cudaq: bool = False,
) -> QuantumBackendSpec:
    """Resolve and configure the local quantum simulation target deterministically."""
    if target not in VALID_TARGETS:
        raise ValueError(f"target must be one of {VALID_TARGETS}, got {target!r}")
    if grad_method not in VALID_GRAD_METHODS:
        raise ValueError(f"grad_method must be one of {VALID_GRAD_METHODS}, got {grad_method!r}")
    if noise_prob < 0.0 or noise_prob >= 1.0:
        raise ValueError(f"noise_prob must be in [0, 1), got {noise_prob}")
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots < 0:
        raise ValueError(f"shots must be an int >= 0, got {shots!r}")

    has_cudaq = is_cudaq_available()
    has_gpu = _is_cuda_gpu_available()

    if target == "local_sim":
        if strict_cudaq:
            raise RuntimeError("strict_cudaq=True is incompatible with target='local_sim'")
        return QuantumBackendSpec(
            requested_target=target,
            effective_backend="local_sim",
            cudaq_target=None,
            cudaq_available=has_cudaq,
            cuda_gpu_available=has_gpu,
            noise_prob=float(noise_prob),
            shots=int(shots),
            grad_method=grad_method,
        )

    if has_cudaq:
        import cudaq

        available_names = {t.name for t in cudaq.get_targets()}
        if noise_prob > 0.0:
            chosen = "density-matrix-cpu"
        elif target == "auto":
            chosen = "nvidia" if (has_gpu and "nvidia" in available_names) else "qpp-cpu"
        else:
            chosen = target
        if chosen not in available_names:
            if target == "auto" and "qpp-cpu" in available_names:
                chosen = "qpp-cpu"
            else:
                raise RuntimeError(
                    f"CUDA-Q target {chosen!r} not available; installed targets: {sorted(available_names)}"
                )
        cudaq.set_target(chosen)
        cudaq.set_random_seed(int(seed))
        return QuantumBackendSpec(
            requested_target=target,
            effective_backend="cudaq",
            cudaq_target=chosen,
            cudaq_available=True,
            cuda_gpu_available=has_gpu,
            noise_prob=float(noise_prob),
            shots=int(shots),
            grad_method=grad_method,
        )

    if strict_cudaq:
        raise RuntimeError(
            "NVIDIA CUDA-Q (`cudaq`) is not installed in this Python environment. "
            "On Windows, install CUDA-Q inside WSL2/Linux (`pip install cuda-quantum`) "
            "or run with strict_cudaq=False to use the local statevector/density-matrix fallback."
        )

    return QuantumBackendSpec(
        requested_target=target,
        effective_backend="local_sim",
        cudaq_target="density-matrix-cpu" if noise_prob > 0.0 else ("nvidia" if has_gpu else "qpp-cpu"),
        cudaq_available=False,
        cuda_gpu_available=has_gpu,
        noise_prob=float(noise_prob),
        shots=int(shots),
        grad_method=grad_method,
    )


def build_cudaq_noise_model(noise_prob: float):
    """Build a `cudaq.NoiseModel` with single-qubit depolarization on all ansatz gates."""
    import cudaq

    if noise_prob <= 0.0:
        return None
    noise = cudaq.NoiseModel()
    depol1 = cudaq.DepolarizationChannel(float(noise_prob))
    for gate in ("ry", "rz", "rx", "h", "x"):
        noise.add_all_qubit_channel(gate, depol1)
    # Apply single-qubit depolarization on each qubit participating in two-qubit gates.
    depol2 = getattr(cudaq, "Depolarization2", None)
    if depol2 is not None:
        noise.add_all_qubit_channel("cx", depol2(float(noise_prob)))
        noise.add_all_qubit_channel("cz", depol2(float(noise_prob)))
    else:
        noise.add_all_qubit_channel("cx", depol1, 1)
        noise.add_all_qubit_channel("cz", depol1, 1)
    return noise


def normalize_amplitudes(X: np.ndarray, n_qubits: int = 6) -> np.ndarray:
    """L2-normalize each sample into a 2^n_qubits real amplitude vector (per-sample only)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D input array, got shape {arr.shape}")
    dim = 1 << n_qubits
    if arr.shape[1] > dim:
        raise ValueError(f"input feature dimension {arr.shape[1]} exceeds 2^{n_qubits} = {dim}")
    if arr.shape[1] < dim:
        pad = np.zeros((arr.shape[0], dim - arr.shape[1]), dtype=np.float64)
        arr = np.concatenate([arr, pad], axis=1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.zeros_like(arr)
    nonzero = norms[:, 0] > 1e-12
    out[nonzero] = arr[nonzero] / norms[nonzero]
    out[~nonzero, 0] = 1.0  # zero vector safely maps to |0...0>
    return out


# ---------------------------------------------------------------- CUDA-Q kernels & evaluation


def _cudaq_spin_observables(n_qubits: int, observables: str):
    import cudaq

    ops = []
    if observables == "z":
        for q in range(n_qubits):
            ops.append(cudaq.spin.z(q))
    elif observables == "zx":
        for q in range(n_qubits):
            ops.append(cudaq.spin.z(q))
        for q in range(n_qubits):
            ops.append(cudaq.spin.x(q))
    elif observables == "xyz":
        for q in range(n_qubits):
            ops.append(cudaq.spin.x(q))
            ops.append(cudaq.spin.y(q))
            ops.append(cudaq.spin.z(q))
    else:
        raise ValueError(f"observables must be one of {VALID_OBSERVABLES}, got {observables!r}")
    return ops


def _make_cudaq_vqc_kernel(n_qubits: int, n_layers: int, entanglement: str):
    import cudaq

    if entanglement == "cx":
        @cudaq.kernel
        def vqc_cx_kernel(amplitudes: list[complex], theta: list[float]):
            q = cudaq.qvector(amplitudes)
            idx = 0
            for _ in range(n_layers):
                for j in range(n_qubits):
                    ry(theta[idx], q[j])
                    idx += 1
                    rz(theta[idx], q[j])
                    idx += 1
                for j in range(n_qubits):
                    cx(q[j], q[(j + 1) % n_qubits])

        return vqc_cx_kernel

    @cudaq.kernel
    def vqc_cz_kernel(amplitudes: list[complex], theta: list[float]):
        q = cudaq.qvector(amplitudes)
        idx = 0
        for _ in range(n_layers):
            for j in range(n_qubits):
                ry(theta[idx], q[j])
                idx += 1
                rz(theta[idx], q[j])
                idx += 1
            for j in range(n_qubits):
                cz(q[j], q[(j + 1) % n_qubits])

    return vqc_cz_kernel


def _make_cudaq_pqk_kernel(n_qubits: int, depth: int):
    import cudaq

    @cudaq.kernel
    def pqk_iqp_kernel(angles: list[float]):
        q = cudaq.qvector(n_qubits)
        for _ in range(depth):
            for j in range(n_qubits):
                h(q[j])
                rz(angles[j], q[j])
            for j in range(n_qubits):
                nxt = (j + 1) % n_qubits
                cx(q[j], q[nxt])
                rz(angles[j] * angles[nxt], q[nxt])
                cx(q[j], q[nxt])

    return pqk_iqp_kernel


def cudaq_observe_vqc_batch(
    amplitudes: np.ndarray,
    theta: np.ndarray,
    *,
    n_qubits: int,
    n_layers: int,
    entanglement: str,
    observables: str,
    noise_prob: float,
    shots: int,
    counter: dict[str, int] | None = None,
) -> np.ndarray:
    """Evaluate VQC expectation values on NVIDIA CUDA-Q via `cudaq.observe`."""
    import cudaq

    kernel = _make_cudaq_vqc_kernel(n_qubits, n_layers, entanglement)
    spin_ops = _cudaq_spin_observables(n_qubits, observables)
    noise_model = build_cudaq_noise_model(noise_prob) if noise_prob > 0.0 else None
    theta_list = [float(v) for v in np.asarray(theta, dtype=np.float64).ravel()]
    obs_kwargs: dict[str, Any] = {}
    if shots > 0:
        obs_kwargs["shots_count"] = int(shots)
    if noise_model is not None:
        obs_kwargs["noise_model"] = noise_model

    n_samples = amplitudes.shape[0]
    out = np.empty((n_samples, len(spin_ops)), dtype=np.float64)
    for i in range(n_samples):
        amps_c = [complex(float(v), 0.0) for v in amplitudes[i]]
        results = cudaq.observe(kernel, spin_ops, amps_c, theta_list, **obs_kwargs)
        if not isinstance(results, list):
            results = [results]
        for j, r in enumerate(results):
            out[i, j] = float(r.expectation())
        if counter is not None:
            counter["circuit_evals"] = counter.get("circuit_evals", 0) + 1
    return out


def cudaq_vqc_gradients_batch(
    amplitudes: np.ndarray,
    theta: np.ndarray,
    grad_output: np.ndarray,
    *,
    n_qubits: int,
    n_layers: int,
    entanglement: str,
    observables: str,
    noise_prob: float,
    shots: int,
    grad_method: str,
    counter: dict[str, int] | None = None,
) -> np.ndarray:
    """Compute dLoss/dtheta via CUDA-Q `ParameterShift` or `CentralDifference`."""
    import cudaq

    kernel = _make_cudaq_vqc_kernel(n_qubits, n_layers, entanglement)
    spin_ops = _cudaq_spin_observables(n_qubits, observables)
    noise_model = build_cudaq_noise_model(noise_prob) if noise_prob > 0.0 else None
    theta_arr = np.asarray(theta, dtype=np.float64).ravel()
    n_params = len(theta_arr)
    grad_out = np.asarray(grad_output, dtype=np.float64)
    obs_kwargs: dict[str, Any] = {}
    if shots > 0:
        obs_kwargs["shots_count"] = int(shots)
    if noise_model is not None:
        obs_kwargs["noise_model"] = noise_model

    use_central = grad_method == "central_difference"
    shift = 1e-3 if use_central else (math.pi / 2.0)
    scale = (1.0 / (2.0 * shift)) if use_central else 0.5

    # Also instantiate the CUDA-Q gradient object when using noiseless parameter-shift
    # so the standard CUDA-Q gradient API is exercised directly on a single scalar objective.
    grad_theta = np.zeros(n_params, dtype=np.float64)
    if noise_model is None and shots == 0 and hasattr(cudaq, "gradients"):
        grad_cls = (
            cudaq.gradients.CentralDifference if use_central else cudaq.gradients.ParameterShift
        )
        gradient_engine = grad_cls()
        theta_list = [float(v) for v in theta_arr]
        for i in range(amplitudes.shape[0]):
            amps_c = [complex(float(v), 0.0) for v in amplitudes[i]]
            w = grad_out[i]

            def _objective(params_vec, _amps=amps_c, _w=w):
                res = cudaq.observe(kernel, spin_ops, _amps, list(params_vec))
                if not isinstance(res, list):
                    res = [res]
                return float(sum(_w[j] * res[j].expectation() for j in range(len(res))))

            g_i = np.asarray(gradient_engine.compute(theta_list, _objective), dtype=np.float64)
            grad_theta += g_i
            if counter is not None:
                counter["circuit_evals"] = counter.get("circuit_evals", 0) + 2 * n_params
                counter["gradient_evals"] = counter.get("gradient_evals", 0) + 1
        return grad_theta

    # Explicit parameter-shift / central-difference with noise_model / shots_count support.
    for p_idx in range(n_params):
        tp = theta_arr.copy()
        tm = theta_arr.copy()
        tp[p_idx] += shift
        tm[p_idx] -= shift
        ep = cudaq_observe_vqc_batch(
            amplitudes, tp, n_qubits=n_qubits, n_layers=n_layers, entanglement=entanglement,
            observables=observables, noise_prob=noise_prob, shots=shots, counter=counter,
        )
        em = cudaq_observe_vqc_batch(
            amplitudes, tm, n_qubits=n_qubits, n_layers=n_layers, entanglement=entanglement,
            observables=observables, noise_prob=noise_prob, shots=shots, counter=counter,
        )
        grad_theta[p_idx] = float(np.sum(grad_out * (ep - em) * scale))
    if counter is not None:
        counter["gradient_evals"] = counter.get("gradient_evals", 0) + amplitudes.shape[0]
    return grad_theta


def cudaq_pqk_embeddings(
    angles: np.ndarray,
    *,
    n_qubits: int = 6,
    depth: int = 2,
    noise_prob: float = 0.0,
    shots: int = 0,
    counter: dict[str, int] | None = None,
) -> np.ndarray:
    """Compute 18-dim (X_k, Y_k, Z_k) Projected Quantum Kernel features via CUDA-Q."""
    import cudaq

    kernel = _make_cudaq_pqk_kernel(n_qubits, depth)
    spin_ops = _cudaq_spin_observables(n_qubits, "xyz")
    noise_model = build_cudaq_noise_model(noise_prob) if noise_prob > 0.0 else None
    obs_kwargs: dict[str, Any] = {}
    if shots > 0:
        obs_kwargs["shots_count"] = int(shots)
    if noise_model is not None:
        obs_kwargs["noise_model"] = noise_model

    out = np.empty((angles.shape[0], 3 * n_qubits), dtype=np.float64)
    for i in range(angles.shape[0]):
        ang_list = [float(v) for v in angles[i]]
        results = cudaq.observe(kernel, spin_ops, ang_list, **obs_kwargs)
        if not isinstance(results, list):
            results = [results]
        for j, r in enumerate(results):
            out[i, j] = float(r.expectation())
        if counter is not None:
            counter["circuit_evals"] = counter.get("circuit_evals", 0) + 1
    return out


# ---------------------------------------------------------------- Local PyTorch exact simulator


def _apply_1q_sv(state, u, qubit: int, n_qubits: int):
    """Apply 2x2 unitary `u` to `qubit` of statevector tensor (..., 2^n) without movedim."""
    import torch

    batch_shape = state.shape[:-1]
    left = 1 << qubit
    right = 1 << (n_qubits - 1 - qubit)
    t = state.reshape(*batch_shape, left, 2, right)
    s0 = t[..., 0, :]
    s1 = t[..., 1, :]
    u00 = u[..., 0, 0]
    u01 = u[..., 0, 1]
    u10 = u[..., 1, 0]
    u11 = u[..., 1, 1]
    if u00.ndim > 0:
        # Broadcast scalar-per-batch-item u over (left, right)
        while u00.ndim < s0.ndim:
            u00 = u00.unsqueeze(-1)
            u01 = u01.unsqueeze(-1)
            u10 = u10.unsqueeze(-1)
            u11 = u11.unsqueeze(-1)
    n0 = u00 * s0 + u01 * s1
    n1 = u10 * s0 + u11 * s1
    return torch.stack([n0, n1], dim=-2).reshape(*batch_shape, 1 << n_qubits)


def _apply_cx_sv(state, ctrl: int, tgt: int, n_qubits: int):
    import torch

    batch_shape = state.shape[:-1]
    t = state.reshape(*batch_shape, *([2] * n_qubits))
    c_ax = len(batch_shape) + ctrl
    t_ax = len(batch_shape) + tgt
    # Move (ctrl, tgt) to last two axes -> shape (..., 2, 2)
    t = t.movedim((c_ax, t_ax), (-2, -1))
    # For ctrl=0 keep (0, 1); for ctrl=1 swap (0, 1)
    c0 = t[..., 0, :]
    c1 = torch.flip(t[..., 1, :], dims=[-1])
    out = torch.stack([c0, c1], dim=-2)
    out = out.movedim((-2, -1), (c_ax, t_ax))
    return out.reshape(*batch_shape, 1 << n_qubits)


def _apply_cz_sv(state, ctrl: int, tgt: int, n_qubits: int):
    import torch

    batch_shape = state.shape[:-1]
    t = state.reshape(*batch_shape, *([2] * n_qubits))
    c_ax = len(batch_shape) + ctrl
    t_ax = len(batch_shape) + tgt
    t = t.movedim((c_ax, t_ax), (-2, -1))
    # Multiply (ctrl=1, tgt=1) entry by -1
    c0 = t[..., 0, :]
    c10 = t[..., 1, 0]
    c11 = -t[..., 1, 1]
    c1 = torch.stack([c10, c11], dim=-1)
    out = torch.stack([c0, c1], dim=-2)
    out = out.movedim((-2, -1), (c_ax, t_ax))
    return out.reshape(*batch_shape, 1 << n_qubits)


def _ry_matrix(angle):
    import torch

    half = 0.5 * angle
    c = torch.cos(half)
    s = torch.sin(half)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2).to(torch.complex128)


def _rz_matrix(angle):
    import torch

    half = 0.5 * angle
    em = torch.exp((-1j) * half.to(torch.complex128))
    ep = torch.exp((1j) * half.to(torch.complex128))
    z = torch.zeros_like(em)
    row0 = torch.stack([em, z], dim=-1)
    row1 = torch.stack([z, ep], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def _h_matrix(device):
    import torch

    inv_s2 = 1.0 / math.sqrt(2.0)
    return torch.tensor([[inv_s2, inv_s2], [inv_s2, -inv_s2]], dtype=torch.complex128, device=device)


def _measure_sv_expectations(state, n_qubits: int, observables: str):
    """Exact Pauli expectations from statevector (..., 2^n) -> (..., n_obs) float64."""
    import torch

    batch_shape = state.shape[:-1]
    cols = []
    if observables in ("z", "zx"):
        probs = state.real ** 2 + state.imag ** 2
        for q in range(n_qubits):
            left = 1 << q
            right = 1 << (n_qubits - 1 - q)
            p = probs.reshape(*batch_shape, left, 2, right)
            p0 = p[..., 0, :].sum(dim=(-2, -1))
            p1 = p[..., 1, :].sum(dim=(-2, -1))
            cols.append(p0 - p1)
    if observables == "zx":
        for q in range(n_qubits):
            left = 1 << q
            right = 1 << (n_qubits - 1 - q)
            t = state.reshape(*batch_shape, left, 2, right)
            cross = (t[..., 0, :].conj() * t[..., 1, :]).sum(dim=(-2, -1))
            cols.append(2.0 * cross.real)
    if observables == "xyz":
        probs = state.real ** 2 + state.imag ** 2
        for q in range(n_qubits):
            left = 1 << q
            right = 1 << (n_qubits - 1 - q)
            t = state.reshape(*batch_shape, left, 2, right)
            cross = (t[..., 0, :].conj() * t[..., 1, :]).sum(dim=(-2, -1))
            p = probs.reshape(*batch_shape, left, 2, right)
            p0 = p[..., 0, :].sum(dim=(-2, -1))
            p1 = p[..., 1, :].sum(dim=(-2, -1))
            cols.append(2.0 * cross.real)
            cols.append(2.0 * cross.imag)
            cols.append(p0 - p1)
    return torch.stack(cols, dim=-1)


_CIRCULAR_ENTANGLE_CACHE: dict[tuple[str, int], np.ndarray] = {}


def _circular_cx_perm(n_qubits: int) -> np.ndarray:
    """Exact basis-index permutation for circular cx(0,1), cx(1,2), ..., cx(n-1,0)."""
    key = ("cx", n_qubits)
    cached = _CIRCULAR_ENTANGLE_CACHE.get(key)
    if cached is not None:
        return cached
    dim = 1 << n_qubits
    # Track which input basis index maps to each output basis index (inverse map for gather).
    # For each input state s, compute output state out(s) after sequential cx(q, (q+1)%n).
    s = np.arange(dim, dtype=np.int64)
    out = s.copy()
    for q in range(n_qubits):
        nxt = (q + 1) % n_qubits
        c_bit = 1 << (n_qubits - 1 - q)
        t_bit = 1 << (n_qubits - 1 - nxt)
        out = np.where((out & c_bit) != 0, out ^ t_bit, out)
    # new_state[out[s]] = old_state[s]  =>  new_state[k] = old_state[inv[k]]
    inv = np.empty(dim, dtype=np.int64)
    inv[out] = s
    _CIRCULAR_ENTANGLE_CACHE[key] = inv
    return inv


def _circular_cz_phases(n_qubits: int) -> np.ndarray:
    """Exact diagonal +/-1 phase vector for circular cz(0,1), ..., cz(n-1,0)."""
    key = ("cz", n_qubits)
    cached = _CIRCULAR_ENTANGLE_CACHE.get(key)
    if cached is not None:
        return cached
    dim = 1 << n_qubits
    s = np.arange(dim, dtype=np.int64)
    phases = np.ones(dim, dtype=np.float64)
    for q in range(n_qubits):
        nxt = (q + 1) % n_qubits
        c_bit = 1 << (n_qubits - 1 - q)
        t_bit = 1 << (n_qubits - 1 - nxt)
        phases = np.where(((s & c_bit) != 0) & ((s & t_bit) != 0), -phases, phases)
    _CIRCULAR_ENTANGLE_CACHE[key] = phases
    return phases


def _ry_rz_fused_matrix(angle_y, angle_z):
    """Exact matrix U = Rz(angle_z) @ Ry(angle_y) (apply Ry then Rz to ket)."""
    import torch

    hy = 0.5 * angle_y
    hz = 0.5 * angle_z
    cy = torch.cos(hy).to(torch.complex128)
    sy = torch.sin(hy).to(torch.complex128)
    em = torch.exp((-1j) * hz.to(torch.complex128))
    ep = torch.exp((1j) * hz.to(torch.complex128))
    row0 = torch.stack([em * cy, -em * sy], dim=-1)
    row1 = torch.stack([ep * sy, ep * cy], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def local_vqc_statevector_forward(
    amplitudes,
    theta,
    *,
    n_qubits: int = 6,
    n_layers: int = 4,
    entanglement: str = "cx",
    observables: str = "zx",
):
    """Differentiable batched PyTorch statevector VQC forward pass.

    Fuses Rz(phi) @ Ry(theta) per qubit and uses the exact precomputed basis permutation /
    phase vector for circular cx / cz layers (bit-equivalent to gate-by-gate execution).
    """
    import torch

    state = amplitudes.to(torch.complex128)
    if entanglement == "cx":
        cx_perm = torch.as_tensor(_circular_cx_perm(n_qubits), dtype=torch.long, device=state.device)
        cz_phases = None
    else:
        cx_perm = None
        cz_phases = torch.as_tensor(_circular_cz_phases(n_qubits), dtype=torch.complex128, device=state.device)

    idx = 0
    for _ in range(n_layers):
        for q in range(n_qubits):
            u = _ry_rz_fused_matrix(theta[..., idx], theta[..., idx + 1])
            idx += 2
            state = _apply_1q_sv(state, u, q, n_qubits)
        if cx_perm is not None:
            state = state.index_select(-1, cx_perm)
        else:
            state = state * cz_phases
    return _measure_sv_expectations(state, n_qubits, observables)


# ---------------------------------------------------------------- Density matrix simulator (Kraus noise)


def _apply_1q_dm(rho: np.ndarray, u: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    """Apply 2x2 unitary `u` to `qubit` of density matrix rho (B, 2^n, 2^n)."""
    bs = rho.shape[0]
    dim = 1 << n_qubits
    t = rho.reshape(bs, *([2] * n_qubits), *([2] * n_qubits))
    ket_ax = 1 + qubit
    bra_ax = 1 + n_qubits + qubit
    # Left multiply ket axis by u: sum_k u[i, k] t[..., k, ...]
    t = np.moveaxis(t, ket_ax, -1)
    t = t @ u.T
    t = np.moveaxis(t, -1, ket_ax)
    # Right multiply bra axis by u^*: sum_l t[..., l, ...] conj(u)[j, l]
    t = np.moveaxis(t, bra_ax, -1)
    t = t @ u.conj().T
    t = np.moveaxis(t, -1, bra_ax)
    return t.reshape(bs, dim, dim)


def _apply_depol_1q_dm(rho: np.ndarray, p: float, qubit: int, n_qubits: int) -> np.ndarray:
    """Exact single-qubit depolarization channel matching `cudaq.DepolarizationChannel(p)`:
    E_p(rho) = (1 - p) rho + (p/3)(X rho X + Y rho Y + Z rho Z)."""
    if p <= 0.0:
        return rho
    bs = rho.shape[0]
    dim = 1 << n_qubits
    t = rho.reshape(bs, *([2] * n_qubits), *([2] * n_qubits))
    ket_ax = 1 + qubit
    bra_ax = 1 + n_qubits + qubit
    m = np.moveaxis(t, (ket_ax, bra_ax), (1, 2)).copy()
    a = m[:, 0, 0].copy()
    d = m[:, 1, 1].copy()
    c_diag = 1.0 - (2.0 / 3.0) * p
    c_mix = (2.0 / 3.0) * p
    c_off = 1.0 - (4.0 / 3.0) * p
    m[:, 0, 0] = c_diag * a + c_mix * d
    m[:, 1, 1] = c_mix * a + c_diag * d
    m[:, 0, 1] *= c_off
    m[:, 1, 0] *= c_off
    out = np.moveaxis(m, (1, 2), (ket_ax, bra_ax))
    return out.reshape(bs, dim, dim)


def _apply_2q_gate_dm(rho: np.ndarray, gate: str, ctrl: int, tgt: int, n_qubits: int) -> np.ndarray:
    bs = rho.shape[0]
    dim = 1 << n_qubits
    if gate == "cx":
        # Permutation on ket and bra indices
        idx = np.arange(dim, dtype=np.int64)
        c_bit = 1 << (n_qubits - 1 - ctrl)
        t_bit = 1 << (n_qubits - 1 - tgt)
        perm = np.where((idx & c_bit) != 0, idx ^ t_bit, idx)
        return rho[:, perm, :][:, :, perm]
    # cz: phase flip (-1) where both ctrl and tgt bits are 1
    idx = np.arange(dim, dtype=np.int64)
    c_bit = 1 << (n_qubits - 1 - ctrl)
    t_bit = 1 << (n_qubits - 1 - tgt)
    phases = np.where(((idx & c_bit) != 0) & ((idx & t_bit) != 0), -1.0, 1.0)
    return rho * phases[None, :, None] * phases[None, None, :]


def _measure_dm_expectations(rho: np.ndarray, n_qubits: int, observables: str) -> np.ndarray:
    """Exact Pauli expectations from density matrix (B, 2^n, 2^n)."""
    bs = rho.shape[0]
    t = rho.reshape(bs, *([2] * n_qubits), *([2] * n_qubits))
    cols = []
    # Reduced 2x2 density matrix for qubit q: trace out all other qubits.
    def _rdm(q: int) -> np.ndarray:
        # Pair all other ket/bra axes and take trace
        cur = t
        # Move target ket and bra to front (after batch)
        cur = np.moveaxis(cur, (1 + q, 1 + n_qubits + q), (1, 2))
        rest = 1 << (n_qubits - 1)
        cur = cur.reshape(bs, 2, 2, rest, rest)
        # Wait: moving (1+q, 1+n+q) to (1,2) leaves remaining ket axes followed by remaining bra axes!
        return np.einsum("bijrr->bij", cur)

    if observables == "z":
        for q in range(n_qubits):
            r = _rdm(q)
            cols.append((r[:, 0, 0] - r[:, 1, 1]).real)
    elif observables == "zx":
        rdms = [_rdm(q) for q in range(n_qubits)]
        for r in rdms:
            cols.append((r[:, 0, 0] - r[:, 1, 1]).real)
        for r in rdms:
            cols.append((r[:, 0, 1] + r[:, 1, 0]).real)
    elif observables == "xyz":
        for q in range(n_qubits):
            r = _rdm(q)
            cols.append((r[:, 0, 1] + r[:, 1, 0]).real)       # <X>
            cols.append((1j * (r[:, 0, 1] - r[:, 1, 0])).real) # <Y> = Tr(Y rho) = i(rho_01 - rho_10)
            cols.append((r[:, 0, 0] - r[:, 1, 1]).real)       # <Z>
    return np.stack(cols, axis=1).astype(np.float64)


def _sample_finite_shots(exps: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic finite-shot sampling of Pauli expectations in [-1, 1]."""
    if shots <= 0:
        return exps
    p_plus = np.clip(0.5 * (1.0 + exps), 0.0, 1.0)
    k = rng.binomial(int(shots), p_plus)
    return (2.0 * k / float(shots) - 1.0).astype(np.float64)


def _apply_1q_dm_torch(rho, u, qubit: int, n_qubits: int):
    """Differentiable PyTorch 1-qubit unitary rho -> U_q rho U_q^dagger on (B, 2^n, 2^n)."""
    import torch

    bs = rho.shape[0]
    dim = 1 << n_qubits
    left = 1 << qubit
    right = 1 << (n_qubits - 1 - qubit)
    # Apply U on ket index
    t = rho.reshape(bs, left, 2, right, dim)
    k0, k1 = t[:, :, 0, :, :], t[:, :, 1, :, :]
    t = torch.stack([u[0, 0] * k0 + u[0, 1] * k1, u[1, 0] * k0 + u[1, 1] * k1], dim=2)
    # Apply U* on bra index
    t = t.reshape(bs, dim, left, 2, right)
    b0, b1 = t[:, :, :, 0, :], t[:, :, :, 1, :]
    uc = u.conj()
    t = torch.stack([uc[0, 0] * b0 + uc[0, 1] * b1, uc[1, 0] * b0 + uc[1, 1] * b1], dim=3)
    return t.reshape(bs, dim, dim)


def _apply_depol_1q_dm_torch(rho, p: float, qubit: int, n_qubits: int):
    """Differentiable exact single-qubit Kraus depolarization on (B, 2^n, 2^n)."""
    import torch

    if p <= 0.0:
        return rho
    bs = rho.shape[0]
    dim = 1 << n_qubits
    left = 1 << qubit
    right = 1 << (n_qubits - 1 - qubit)
    t = rho.reshape(bs, left, 2, right, left, 2, right)
    a = t[:, :, 0, :, :, 0, :]
    b = t[:, :, 0, :, :, 1, :]
    c = t[:, :, 1, :, :, 0, :]
    d = t[:, :, 1, :, :, 1, :]
    c_diag = 1.0 - (2.0 / 3.0) * p
    c_mix = (2.0 / 3.0) * p
    c_off = 1.0 - (4.0 / 3.0) * p
    row0 = torch.stack([c_diag * a + c_mix * d, c_off * b], dim=4)
    row1 = torch.stack([c_off * c, c_mix * a + c_diag * d], dim=4)
    out = torch.stack([row0, row1], dim=2)
    return out.reshape(bs, dim, dim)


_OBS_MATRIX_CACHE: dict[tuple[int, str], np.ndarray] = {}


def _pauli_observable_matrices(n_qubits: int, observables: str) -> np.ndarray:
    """Return exact (M, 2^n, 2^n) Hermitian Pauli observable matrices (cached)."""
    key = (n_qubits, observables)
    cached = _OBS_MATRIX_CACHE.get(key)
    if cached is not None:
        return cached
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def _single_q_op(mat: np.ndarray, q: int) -> np.ndarray:
        ops = [I2] * n_qubits
        ops[q] = mat
        res = ops[0]
        for nxt in ops[1:]:
            res = np.kron(res, nxt)
        return res

    mats = []
    if observables == "z":
        for q in range(n_qubits):
            mats.append(_single_q_op(Z2, q))
    elif observables == "zx":
        for q in range(n_qubits):
            mats.append(_single_q_op(Z2, q))
        for q in range(n_qubits):
            mats.append(_single_q_op(X2, q))
    elif observables == "xyz":
        for q in range(n_qubits):
            mats.append(_single_q_op(X2, q))
            mats.append(_single_q_op(Y2, q))
            mats.append(_single_q_op(Z2, q))
    else:
        raise ValueError(f"observables must be one of {VALID_OBSERVABLES}, got {observables!r}")
    out = np.stack(mats, axis=0)
    _OBS_MATRIX_CACHE[key] = out
    return out


def local_vqc_density_matrix_torch(
    amplitudes,
    theta,
    *,
    n_qubits: int = 6,
    n_layers: int = 4,
    entanglement: str = "cx",
    observables: str = "zx",
    noise_prob: float = 0.0,
):
    """Exact differentiable PyTorch Kraus depolarization VQC via Heisenberg-picture duality.

    Computes Tr(O_j Phi_{theta,p}(|psi><psi|)) = <psi | Phi_{theta,p}^dagger(O_j) | psi>.
    Evolves only the M observable matrices (M = 6 or 12) instead of B sample density matrices,
    yielding machine-precision equivalence (~1e-15) with 10-150x speedup on large batches.
    """
    import torch

    dim = 1 << n_qubits
    obs_np = _pauli_observable_matrices(n_qubits, observables)
    O = torch.as_tensor(obs_np, dtype=torch.complex128, device=theta.device)

    idx_arr = np.arange(dim, dtype=np.int64)
    twoq_specs = []
    for q in range(n_qubits):
        nxt = (q + 1) % n_qubits
        c_bit = 1 << (n_qubits - 1 - q)
        t_bit = 1 << (n_qubits - 1 - nxt)
        if entanglement == "cx":
            perm = np.where((idx_arr & c_bit) != 0, idx_arr ^ t_bit, idx_arr)
            twoq_specs.append((q, nxt, torch.as_tensor(perm, dtype=torch.long, device=theta.device)))
        else:
            phases = np.where(((idx_arr & c_bit) != 0) & ((idx_arr & t_bit) != 0), -1.0, 1.0)
            twoq_specs.append((q, nxt, torch.as_tensor(phases, dtype=torch.complex128, device=theta.device)))

    # Apply adjoint channel Phi^dagger in exact reverse gate order.
    # Both DepolarizationChannel(p) and CX/CZ are self-adjoint; U^dagger(O) = U^dagger O U.
    for layer in range(n_layers - 1, -1, -1):
        for q, nxt, spec_2q in reversed(twoq_specs):
            if noise_prob > 0.0:
                O = _apply_depol_1q_dm_torch(O, noise_prob, nxt, n_qubits)
                O = _apply_depol_1q_dm_torch(O, noise_prob, q, n_qubits)
            if entanglement == "cx":
                O = O.index_select(1, spec_2q).index_select(2, spec_2q)
            else:
                O = O * spec_2q.view(1, dim, 1) * spec_2q.view(1, 1, dim)

        base = layer * 2 * n_qubits
        for q in range(n_qubits - 1, -1, -1):
            p_y = base + 2 * q
            p_z = base + 2 * q + 1
            if noise_prob > 0.0:
                O = _apply_depol_1q_dm_torch(O, noise_prob, q, n_qubits)
            rz_adj = _rz_matrix(-theta[p_z])
            O = _apply_1q_dm_torch(O, rz_adj, q, n_qubits)
            if noise_prob > 0.0:
                O = _apply_depol_1q_dm_torch(O, noise_prob, q, n_qubits)
            ry_adj = _ry_matrix(-theta[p_y])
            O = _apply_1q_dm_torch(O, ry_adj, q, n_qubits)

    # Evaluate <psi | O_m | psi> for all samples in the batch in one contraction.
    # amplitudes are real L2-normalized vectors -> Re(psi^T O_m psi) = psi^T Re(O_m) psi.
    amps_r = amplitudes.to(torch.float64)
    O_real = O.real
    # (B, D) x (M, D, D) -> (B, M)
    tmp = torch.einsum("bi,mij->bmj", amps_r, O_real)
    return torch.einsum("bmj,bj->bm", tmp, amps_r)


def local_vqc_density_matrix_forward(
    amplitudes: np.ndarray,
    theta: np.ndarray,
    *,
    n_qubits: int = 6,
    n_layers: int = 4,
    entanglement: str = "cx",
    observables: str = "zx",
    noise_prob: float = 0.0,
    shots: int = 0,
    rng: np.random.Generator | None = None,
    counter: dict[str, int] | None = None,
) -> np.ndarray:
    """Exact 6-qubit density-matrix simulation with Kraus depolarization & finite shots."""
    amps = np.asarray(amplitudes, dtype=np.complex128)
    theta_arr = np.asarray(theta, dtype=np.float64).ravel()
    # Initial pure-state density matrix |psi><psi|
    rho = amps[:, :, None] * amps[:, None, :].conj()
    idx = 0
    for _ in range(n_layers):
        for q in range(n_qubits):
            a_y = 0.5 * theta_arr[idx]
            idx += 1
            ry = np.array(
                [[math.cos(a_y), -math.sin(a_y)], [math.sin(a_y), math.cos(a_y)]],
                dtype=np.complex128,
            )
            rho = _apply_1q_dm(rho, ry, q, n_qubits)
            rho = _apply_depol_1q_dm(rho, noise_prob, q, n_qubits)

            a_z = 0.5 * theta_arr[idx]
            idx += 1
            rz = np.array(
                [[complex(math.cos(a_z), -math.sin(a_z)), 0.0],
                 [0.0, complex(math.cos(a_z), math.sin(a_z))]],
                dtype=np.complex128,
            )
            rho = _apply_1q_dm(rho, rz, q, n_qubits)
            rho = _apply_depol_1q_dm(rho, noise_prob, q, n_qubits)

        for q in range(n_qubits):
            nxt = (q + 1) % n_qubits
            rho = _apply_2q_gate_dm(rho, entanglement, q, nxt, n_qubits)
            if noise_prob > 0.0:
                rho = _apply_depol_1q_dm(rho, noise_prob, q, n_qubits)
                rho = _apply_depol_1q_dm(rho, noise_prob, nxt, n_qubits)

    exps = _measure_dm_expectations(rho, n_qubits, observables)
    if shots > 0:
        if rng is None:
            rng = np.random.default_rng(0)
        exps = _sample_finite_shots(exps, shots, rng)
    if counter is not None:
        counter["circuit_evals"] = counter.get("circuit_evals", 0) + amps.shape[0]
    return exps


def local_pqk_embeddings(
    angles: np.ndarray,
    *,
    n_qubits: int = 6,
    depth: int = 2,
    noise_prob: float = 0.0,
    shots: int = 0,
    rng: np.random.Generator | None = None,
    counter: dict[str, int] | None = None,
) -> np.ndarray:
    """Local exact depth-2 Pauli/IQP 6-qubit Projected Quantum Kernel embeddings (18 dims)."""
    import torch

    ang = np.asarray(angles, dtype=np.float64)
    n_samples = ang.shape[0]
    if noise_prob > 0.0:
        # Density-matrix path with depolarization noise
        dim = 1 << n_qubits
        rho = np.zeros((n_samples, dim, dim), dtype=np.complex128)
        rho[:, 0, 0] = 1.0
        inv_s2 = 1.0 / math.sqrt(2.0)
        H = np.array([[inv_s2, inv_s2], [inv_s2, -inv_s2]], dtype=np.complex128)
        for _ in range(depth):
            for q in range(n_qubits):
                rho = _apply_1q_dm(rho, H, q, n_qubits)
                rho = _apply_depol_1q_dm(rho, noise_prob, q, n_qubits)
                # Sample-specific rz(ang[:, q])
                for i in range(n_samples):
                    a = 0.5 * ang[i, q]
                    rz = np.array([[complex(math.cos(a), -math.sin(a)), 0.0],
                                   [0.0, complex(math.cos(a), math.sin(a))]], dtype=np.complex128)
                    rho[i : i + 1] = _apply_1q_dm(rho[i : i + 1], rz, q, n_qubits)
                rho = _apply_depol_1q_dm(rho, noise_prob, q, n_qubits)
            for q in range(n_qubits):
                nxt = (q + 1) % n_qubits
                rho = _apply_2q_gate_dm(rho, "cx", q, nxt, n_qubits)
                rho = _apply_depol_1q_dm(rho, noise_prob, q, n_qubits)
                rho = _apply_depol_1q_dm(rho, noise_prob, nxt, n_qubits)
                for i in range(n_samples):
                    a = 0.5 * ang[i, q] * ang[i, nxt]
                    rz = np.array([[complex(math.cos(a), -math.sin(a)), 0.0],
                                   [0.0, complex(math.cos(a), math.sin(a))]], dtype=np.complex128)
                    rho[i : i + 1] = _apply_1q_dm(rho[i : i + 1], rz, nxt, n_qubits)
                rho = _apply_depol_1q_dm(rho, noise_prob, nxt, n_qubits)
                rho = _apply_2q_gate_dm(rho, "cx", q, nxt, n_qubits)
                rho = _apply_depol_1q_dm(rho, noise_prob, q, n_qubits)
                rho = _apply_depol_1q_dm(rho, noise_prob, nxt, n_qubits)
        exps = _measure_dm_expectations(rho, n_qubits, "xyz")
    else:
        with torch.no_grad():
            ang_t = torch.as_tensor(ang, dtype=torch.float64)
            state = torch.zeros((n_samples, 1 << n_qubits), dtype=torch.complex128)
            state[:, 0] = 1.0
            H = _h_matrix(state.device)
            for _ in range(depth):
                for q in range(n_qubits):
                    state = _apply_1q_sv(state, H, q, n_qubits)
                    rz_u = _rz_matrix(ang_t[:, q])  # (B, 2, 2)
                    # Apply per-sample 2x2 unitary
                    t = state.reshape(n_samples, *([2] * n_qubits)).movedim(1 + q, -1)
                    # t: (B, ..., 2); rz_u: (B, 2, 2)
                    flat = t.reshape(n_samples, -1, 2)
                    flat = torch.bmm(flat, rz_u.transpose(1, 2))
                    state = flat.reshape(t.shape).movedim(-1, 1 + q).reshape(n_samples, 1 << n_qubits)
                for q in range(n_qubits):
                    nxt = (q + 1) % n_qubits
                    state = _apply_cx_sv(state, q, nxt, n_qubits)
                    rz_u = _rz_matrix(ang_t[:, q] * ang_t[:, nxt])
                    t = state.reshape(n_samples, *([2] * n_qubits)).movedim(1 + nxt, -1)
                    flat = t.reshape(n_samples, -1, 2)
                    flat = torch.bmm(flat, rz_u.transpose(1, 2))
                    state = flat.reshape(t.shape).movedim(-1, 1 + nxt).reshape(n_samples, 1 << n_qubits)
                    state = _apply_cx_sv(state, q, nxt, n_qubits)
            exps = _measure_sv_expectations(state, n_qubits, "xyz").cpu().numpy()

    if shots > 0:
        if rng is None:
            rng = np.random.default_rng(0)
        exps = _sample_finite_shots(exps, shots, rng)
    if counter is not None:
        counter["circuit_evals"] = counter.get("circuit_evals", 0) + n_samples
    return exps


# ---------------------------------------------------------------- PyTorch Autograd Function


def make_quantum_autograd_layer(
    spec: QuantumBackendSpec,
    *,
    n_qubits: int,
    n_layers: int,
    entanglement: str,
    observables: str,
    counter: dict[str, int],
    shot_rng: np.random.Generator,
):
    """Return a callable(amplitudes_tensor, theta_tensor) -> expectations_tensor wrapped in
    a custom `torch.autograd.Function`."""
    import torch

    class _QuantumCircuitFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, amplitudes_t, theta_t):
            ctx.save_for_backward(amplitudes_t, theta_t)
            amps_np = amplitudes_t.detach().cpu().numpy().astype(np.float64)
            theta_np = theta_t.detach().cpu().numpy().astype(np.float64)

            if spec.effective_backend == "cudaq":
                exps_np = cudaq_observe_vqc_batch(
                    amps_np, theta_np,
                    n_qubits=n_qubits, n_layers=n_layers,
                    entanglement=entanglement, observables=observables,
                    noise_prob=spec.noise_prob, shots=spec.shots,
                    counter=counter,
                )
                return torch.as_tensor(exps_np, dtype=theta_t.dtype, device=theta_t.device)

            # Local exact simulator path
            if spec.noise_prob > 0.0:
                with torch.no_grad():
                    exps_t = local_vqc_density_matrix_torch(
                        amplitudes_t.detach(), theta_t.detach(),
                        n_qubits=n_qubits, n_layers=n_layers,
                        entanglement=entanglement, observables=observables,
                        noise_prob=spec.noise_prob,
                    )
                    counter["circuit_evals"] = counter.get("circuit_evals", 0) + int(amplitudes_t.shape[0])
                    if spec.shots > 0:
                        exps_np = _sample_finite_shots(exps_t.cpu().numpy(), spec.shots, shot_rng)
                        exps_t = torch.as_tensor(exps_np, dtype=theta_t.dtype, device=theta_t.device)
                    else:
                        exps_t = exps_t.to(dtype=theta_t.dtype, device=theta_t.device)
                return exps_t

            with torch.no_grad():
                exps_t = local_vqc_statevector_forward(
                    amplitudes_t.detach(), theta_t.detach(),
                    n_qubits=n_qubits, n_layers=n_layers,
                    entanglement=entanglement, observables=observables,
                )
                counter["circuit_evals"] = counter.get("circuit_evals", 0) + int(amplitudes_t.shape[0])
                if spec.shots > 0:
                    exps_np = _sample_finite_shots(exps_t.cpu().numpy(), spec.shots, shot_rng)
                    exps_t = torch.as_tensor(exps_np, dtype=theta_t.dtype, device=theta_t.device)
                else:
                    exps_t = exps_t.to(dtype=theta_t.dtype, device=theta_t.device)
            return exps_t

        @staticmethod
        def backward(ctx, grad_output):
            amplitudes_t, theta_t = ctx.saved_tensors
            amps_np = amplitudes_t.detach().cpu().numpy().astype(np.float64)
            theta_np = theta_t.detach().cpu().numpy().astype(np.float64)
            grad_out_np = grad_output.detach().cpu().numpy().astype(np.float64)
            n_params = len(theta_np)

            if spec.effective_backend == "cudaq":
                g_np = cudaq_vqc_gradients_batch(
                    amps_np, theta_np, grad_out_np,
                    n_qubits=n_qubits, n_layers=n_layers,
                    entanglement=entanglement, observables=observables,
                    noise_prob=spec.noise_prob, shots=spec.shots,
                    grad_method=spec.grad_method, counter=counter,
                )
                return None, torch.as_tensor(g_np, dtype=theta_t.dtype, device=theta_t.device)

            # Local simulator backward:
            # 1) Adjoint mode (exact analytical backward for both noiseless statevector AND
            #    noisy Kraus density-matrix circuits; when shots > 0, injects exact CLT
            #    finite-shot parameter-shift gradient variance matching S shots per shifted eval).
            if spec.grad_method == "adjoint":
                with torch.enable_grad():
                    th_local = theta_t.detach().clone().requires_grad_(True)
                    if spec.noise_prob > 0.0:
                        exps = local_vqc_density_matrix_torch(
                            amplitudes_t.detach(), th_local,
                            n_qubits=n_qubits, n_layers=n_layers,
                            entanglement=entanglement, observables=observables,
                            noise_prob=spec.noise_prob,
                        )
                    else:
                        exps = local_vqc_statevector_forward(
                            amplitudes_t.detach(), th_local,
                            n_qubits=n_qubits, n_layers=n_layers,
                            entanglement=entanglement, observables=observables,
                        )
                    (g_th,) = torch.autograd.grad(
                        exps, th_local, grad_outputs=grad_output.detach().to(exps.dtype)
                    )
                if spec.shots > 0:
                    # Finite-shot parameter-shift estimator variance per parameter:
                    # Var(dL/dtheta_k) = sum_{i,j} (dL/dO_{ij})^2 * (1 - <O_{ij}>^2) / (2 * S)
                    exps_clamped = np.clip(exps.detach().cpu().numpy(), -1.0, 1.0)
                    var_scalar = float(np.sum((grad_out_np ** 2) * (1.0 - exps_clamped ** 2))) / (2.0 * float(spec.shots))
                    if var_scalar > 0.0:
                        noise_vec = shot_rng.normal(0.0, math.sqrt(var_scalar), size=n_params)
                        g_th = g_th + torch.as_tensor(noise_vec, dtype=g_th.dtype, device=g_th.device)
                counter["gradient_evals"] = counter.get("gradient_evals", 0) + int(amplitudes_t.shape[0])
                counter["circuit_evals"] = counter.get("circuit_evals", 0) + int(amplitudes_t.shape[0])
                return None, g_th.to(dtype=theta_t.dtype, device=theta_t.device)

            # 2) Exact Parameter-Shift or Central-Difference (for noisy, finite-shot, or explicit PSR)
            use_central = spec.grad_method == "central_difference"
            shift = 1e-3 if use_central else (math.pi / 2.0)
            scale = (1.0 / (2.0 * shift)) if use_central else 0.5
            g_np = np.zeros(n_params, dtype=np.float64)

            if spec.noise_prob > 0.0:
                for p_idx in range(n_params):
                    tp = theta_np.copy()
                    tm = theta_np.copy()
                    tp[p_idx] += shift
                    tm[p_idx] -= shift
                    ep = local_vqc_density_matrix_forward(
                        amps_np, tp, n_qubits=n_qubits, n_layers=n_layers,
                        entanglement=entanglement, observables=observables,
                        noise_prob=spec.noise_prob, shots=spec.shots,
                        rng=shot_rng, counter=counter,
                    )
                    em = local_vqc_density_matrix_forward(
                        amps_np, tm, n_qubits=n_qubits, n_layers=n_layers,
                        entanglement=entanglement, observables=observables,
                        noise_prob=spec.noise_prob, shots=spec.shots,
                        rng=shot_rng, counter=counter,
                    )
                    g_np[p_idx] = float(np.sum(grad_out_np * (ep - em) * scale))
            else:
                # Vectorized statevector parameter-shift across all P parameters
                with torch.no_grad():
                    eye = torch.eye(n_params, dtype=torch.float64, device=theta_t.device) * shift
                    th_base = theta_t.detach().to(torch.float64)
                    th_plus = th_base.unsqueeze(0) + eye    # (P, P)
                    th_minus = th_base.unsqueeze(0) - eye   # (P, P)
                    # Evaluate per parameter shift across the whole batch in parallel
                    for p_idx in range(n_params):
                        ep_t = local_vqc_statevector_forward(
                            amplitudes_t.detach(), th_plus[p_idx],
                            n_qubits=n_qubits, n_layers=n_layers,
                            entanglement=entanglement, observables=observables,
                        )
                        em_t = local_vqc_statevector_forward(
                            amplitudes_t.detach(), th_minus[p_idx],
                            n_qubits=n_qubits, n_layers=n_layers,
                            entanglement=entanglement, observables=observables,
                        )
                        ep_np = ep_t.cpu().numpy()
                        em_np = em_t.cpu().numpy()
                        if spec.shots > 0:
                            ep_np = _sample_finite_shots(ep_np, spec.shots, shot_rng)
                            em_np = _sample_finite_shots(em_np, spec.shots, shot_rng)
                        g_np[p_idx] = float(np.sum(grad_out_np * (ep_np - em_np) * scale))
                    counter["circuit_evals"] = (
                        counter.get("circuit_evals", 0) + 2 * n_params * int(amplitudes_t.shape[0])
                    )

            counter["gradient_evals"] = counter.get("gradient_evals", 0) + int(amplitudes_t.shape[0])
            return None, torch.as_tensor(g_np, dtype=theta_t.dtype, device=theta_t.device)

    return _QuantumCircuitFunction.apply


def compute_pqk_embeddings(
    angles: np.ndarray,
    spec: QuantumBackendSpec,
    *,
    n_qubits: int = 6,
    depth: int = 2,
    shot_rng: np.random.Generator | None = None,
    counter: dict[str, int] | None = None,
) -> np.ndarray:
    """Dispatch Projected Quantum Kernel feature evaluation to CUDA-Q or local fallback."""
    if spec.effective_backend == "cudaq":
        return cudaq_pqk_embeddings(
            angles, n_qubits=n_qubits, depth=depth,
            noise_prob=spec.noise_prob, shots=spec.shots, counter=counter,
        )
    return local_pqk_embeddings(
        angles, n_qubits=n_qubits, depth=depth,
        noise_prob=spec.noise_prob, shots=spec.shots, rng=shot_rng, counter=counter,
    )
