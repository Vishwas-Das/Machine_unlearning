"""Quantum Machine Learning (QML) and matched kernel classifiers for `unlearnbench`.

Track A (Primary — Parametric VQC vs. Parameter-Matched MLP):
- `AmplitudeVQCClassifier`: 6-qubit Amplitude-Encoded Variational Quantum Classifier
  (2^6 = 64 features, L2-normalized per sample with zero global data statistics),
  hardware-efficient ansatz (ry + rz + circular cx/cz), Pauli-Z or Pauli-Z/X expectations
  measured via `cudaq.observe` (or local fallback), and a linear readout head trained
  end-to-end in PyTorch via a custom `torch.autograd.Function`.

Track B (Secondary — Projected Quantum Kernel vs. Logistic Regression):
- `ProjectedQuantumKernelClassifier`: 6-qubit fixed angle-encoded depth-2 Pauli/IQP
  feature map with split-local PCA (fitted strictly inside `fit`, never globally),
  18-dim 1-qubit Pauli expectation tuple (<X_k>, <Y_k>, <Z_k>) per qubit with content-
  addressed embedding caching, and an RBF-kernel L2-regularized multinomial logistic
  regression classifier.
- `RBFKernelLogRegClassifier`: Classical counterpart to PQK using the exact same
  split-local PCA and RBF-kernel L2-regularized multinomial logistic regression pipeline.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel

from .qml_backend import (
    VALID_ENTANGLEMENTS,
    VALID_GRAD_METHODS,
    VALID_OBSERVABLES,
    VALID_TARGETS,
    compute_pqk_embeddings,
    make_quantum_autograd_layer,
    normalize_amplitudes,
    resolve_quantum_backend,
)

# Content-addressed cache for fixed PQK embeddings:
# key = (circuit_signature, sha256(rounded_angles)) -> 18-dim float64 expectation vector.
# Because keys are computed from the exact angle vector presented to the fixed quantum
# circuit, identical samples under the same split-local PCA (e.g. reference_a and
# reference_b on the same retain split, or audit/eval/test passes, or retain refits)
# never leak information across splits and reuse embeddings purely in classical algebra.
_PQK_EMBEDDING_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_PQK_CACHE_MAX_SIZE = 50_000


def clear_pqk_cache() -> None:
    """Clear the in-memory PQK quantum embedding cache."""
    _PQK_EMBEDDING_CACHE.clear()


def _n_observables(n_qubits: int, observables: str) -> int:
    if observables == "z":
        return n_qubits
    if observables == "zx":
        return 2 * n_qubits
    if observables == "xyz":
        return 3 * n_qubits
    raise ValueError(f"unknown observables {observables!r}; expected one of {VALID_OBSERVABLES}")


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class AmplitudeVQCClassifier(ClassifierMixin, BaseEstimator):
    """6-qubit Amplitude-Encoded Variational Quantum Classifier (CUDA-Q + PyTorch).

    Parameter budget (digits: 64 features -> 6 qubits, 10 classes):
    - n_layers=4, observables="zx": 4*12 = 48 quantum + (12*10 + 10) = 130 readout = 178 params.
    - n_layers=5, observables="zx": 5*12 = 60 quantum + 130 readout = 190 params.
    - n_layers=6, observables="z":  6*12 = 72 quantum + (6*10 + 10) = 70 readout = 142 params.
    """

    def __init__(
        self,
        n_qubits: int = 6,
        n_layers: int = 4,
        entanglement: str = "cx",
        observables: str = "zx",
        lr: float = 0.05,
        max_iter: int = 40,
        batch_size: int = 64,
        alpha: float = 1e-4,
        target: str = "auto",
        noise_prob: float = 0.0,
        shots: int = 0,
        grad_method: str = "adjoint",
        strict_cudaq: bool = False,
        random_state: int = 0,
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.entanglement = entanglement
        self.observables = observables
        self.lr = lr
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.alpha = alpha
        self.target = target
        self.noise_prob = noise_prob
        self.shots = shots
        self.grad_method = grad_method
        self.strict_cudaq = strict_cudaq
        self.random_state = random_state

    def _validate_hyperparams(self) -> None:
        if self.n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if self.entanglement not in VALID_ENTANGLEMENTS:
            raise ValueError(f"entanglement must be one of {VALID_ENTANGLEMENTS}")
        if self.observables not in VALID_OBSERVABLES:
            raise ValueError(f"observables must be one of {VALID_OBSERVABLES}")
        if self.target not in VALID_TARGETS:
            raise ValueError(f"target must be one of {VALID_TARGETS}")
        if self.grad_method not in VALID_GRAD_METHODS:
            raise ValueError(f"grad_method must be one of {VALID_GRAD_METHODS}")
        if self.lr <= 0:
            raise ValueError("lr must be > 0")
        if self.max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0")

    def _init_params(self, n_classes: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(int(seed))
        n_q_params = 2 * self.n_qubits * self.n_layers
        n_obs = _n_observables(self.n_qubits, self.observables)
        # Small symmetric initialization mitigates barren-plateau gradient collapse.
        theta = rng.uniform(-0.25, 0.25, size=(n_q_params,)).astype(np.float64)
        bound = math.sqrt(6.0 / (n_obs + n_classes))
        W = rng.uniform(-bound, bound, size=(n_obs, n_classes)).astype(np.float64)
        b = np.zeros((n_classes,), dtype=np.float64)
        return theta, W, b

    def get_param_arrays(self) -> list[np.ndarray]:
        """Return copies of [theta, W, b] as float64 NumPy arrays."""
        if not hasattr(self, "theta_"):
            raise ValueError("AmplitudeVQCClassifier is not fitted")
        return [
            np.array(self.theta_, dtype=np.float64, copy=True),
            np.array(self.readout_weight_, dtype=np.float64, copy=True),
            np.array(self.readout_bias_, dtype=np.float64, copy=True),
        ]

    def set_param_arrays(self, params: list[np.ndarray]) -> None:
        if len(params) != 3:
            raise ValueError("expected [theta, W, b]")
        for arr in params:
            if not np.all(np.isfinite(arr)):
                raise ValueError("refusing to write non-finite parameters into AmplitudeVQCClassifier")
        self.theta_ = np.array(params[0], dtype=np.float64, copy=True)
        self.readout_weight_ = np.array(params[1], dtype=np.float64, copy=True)
        self.readout_bias_ = np.array(params[2], dtype=np.float64, copy=True)

    def _effective_grad_method(self) -> str:
        if self.grad_method == "central_difference":
            return "central_difference"
        return self.grad_method

    def fit(self, X: np.ndarray, y: np.ndarray):
        import torch

        self._validate_hyperparams()
        seed = int(self.random_state)
        torch.manual_seed(seed)
        np_rng = np.random.default_rng([seed, 101])
        shot_rng = np.random.default_rng([seed, 202])

        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        n_classes = len(self.classes_)
        y_idx = np.searchsorted(self.classes_, y_arr).astype(np.int64)
        amps = normalize_amplitudes(X_arr, self.n_qubits)

        spec = resolve_quantum_backend(
            target=self.target,
            noise_prob=self.noise_prob,
            shots=self.shots,
            seed=seed,
            grad_method=self._effective_grad_method(),
            strict_cudaq=self.strict_cudaq,
        )
        self.backend_spec_ = spec.to_dict()
        self.backend_used_ = spec.effective_backend
        self.cudaq_target_ = spec.cudaq_target

        theta_np, W_np, b_np = self._init_params(n_classes, seed)
        theta_t = torch.nn.Parameter(torch.tensor(theta_np, dtype=torch.float64))
        W_t = torch.nn.Parameter(torch.tensor(W_np, dtype=torch.float64))
        b_t = torch.nn.Parameter(torch.tensor(b_np, dtype=torch.float64))

        counter = {"circuit_evals": 0, "gradient_evals": 0}
        q_apply = make_quantum_autograd_layer(
            spec,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
            entanglement=self.entanglement,
            observables=self.observables,
            counter=counter,
            shot_rng=shot_rng,
        )

        optimizer = torch.optim.Adam([theta_t, W_t, b_t], lr=float(self.lr))
        ce_fn = torch.nn.CrossEntropyLoss()

        n_samples = len(y_idx)
        bs = min(int(self.batch_size), n_samples)
        amps_all_t = torch.as_tensor(amps, dtype=torch.float64)
        y_all_t = torch.as_tensor(y_idx, dtype=torch.long)

        self.loss_curve_ = []
        t_seen = 0
        for _ in range(int(self.max_iter)):
            perm = np_rng.permutation(n_samples)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n_samples, bs):
                b_idx = perm[start : start + bs]
                optimizer.zero_grad()
                exps = q_apply(amps_all_t[b_idx], theta_t)
                logits = exps @ W_t + b_t
                loss = ce_fn(logits, y_all_t[b_idx])
                if self.alpha > 0.0:
                    l2 = 0.5 * float(self.alpha) * (
                        torch.sum(theta_t ** 2) + torch.sum(W_t ** 2)
                    ) / float(len(b_idx))
                    loss = loss + l2
                loss.backward()
                optimizer.step()
                ep_loss += float(loss.item())
                n_batches += 1
                t_seen += len(b_idx)
            self.loss_curve_.append(ep_loss / max(1, n_batches))

        self.theta_ = theta_t.detach().cpu().numpy().astype(np.float64)
        self.readout_weight_ = W_t.detach().cpu().numpy().astype(np.float64)
        self.readout_bias_ = b_t.detach().cpu().numpy().astype(np.float64)
        self.n_iter_ = int(self.max_iter)
        self.t_ = int(t_seen)
        self.n_features_in_ = int(X_arr.shape[1])
        self.n_quantum_params_ = int(self.theta_.size)
        self.n_readout_params_ = int(self.readout_weight_.size + self.readout_bias_.size)
        self.n_trainable_params_ = self.n_quantum_params_ + self.n_readout_params_
        self.circuit_evals_ = int(counter["circuit_evals"])
        self.gradient_evals_ = int(counter["gradient_evals"])
        return self

    def quantum_features(self, X: np.ndarray, *, eval_seed: int | None = None) -> np.ndarray:
        """Compute Pauli expectations for X under current parameters."""
        import torch

        if not hasattr(self, "theta_"):
            raise ValueError("AmplitudeVQCClassifier is not fitted")
        amps = normalize_amplitudes(np.asarray(X, dtype=np.float64), self.n_qubits)
        seed = int(self.random_state if eval_seed is None else eval_seed)
        shot_rng = np.random.default_rng([seed, 909])
        spec = resolve_quantum_backend(
            target=self.target,
            noise_prob=self.noise_prob,
            shots=self.shots,
            seed=seed,
            grad_method=self._effective_grad_method(),
            strict_cudaq=self.strict_cudaq,
        )
        counter: dict[str, int] = {"circuit_evals": 0, "gradient_evals": 0}
        q_apply = make_quantum_autograd_layer(
            spec,
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
            entanglement=self.entanglement,
            observables=self.observables,
            counter=counter,
            shot_rng=shot_rng,
        )
        with torch.no_grad():
            exps = q_apply(
                torch.as_tensor(amps, dtype=torch.float64),
                torch.as_tensor(self.theta_, dtype=torch.float64),
            )
            return exps.detach().cpu().numpy().astype(np.float64)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        exps = self.quantum_features(X)
        return exps @ self.readout_weight_ + self.readout_bias_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax_np(self.decision_function(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


# ---------------------------------------------------------------- Track B: Projected Quantum Kernel


def _compress_to_angles_fit(
    X: np.ndarray, n_qubits: int, method: str, seed: int, angle_scale: float = 1.0
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compress features to `n_qubits` angles in [-angle_scale, angle_scale] strictly on train."""
    X_arr = np.asarray(X, dtype=np.float64)
    if method == "pca":
        n_comp = min(n_qubits, X_arr.shape[1], X_arr.shape[0])
        pca = PCA(n_components=n_comp, svd_solver="full", random_state=int(seed))
        Z = pca.fit_transform(X_arr)
        if n_comp < n_qubits:
            Z = np.pad(Z, ((0, 0), (0, n_qubits - n_comp)))
        scale = np.maximum(np.max(np.abs(Z), axis=0), 1e-8)
        angles = np.clip((Z / scale) * float(angle_scale), -float(angle_scale), float(angle_scale))
        state = {
            "method": "pca",
            "pca": pca,
            "scale": scale,
            "n_qubits": n_qubits,
            "angle_scale": float(angle_scale),
        }
        return angles, state
    if method == "patch_pool":
        angles = _patch_pool_angles(X_arr, n_qubits, angle_scale=angle_scale)
        return angles, {"method": "patch_pool", "n_qubits": n_qubits, "angle_scale": float(angle_scale)}
    raise ValueError(f"feature_compression must be 'pca' or 'patch_pool', got {method!r}")


def _compress_to_angles_transform(X: np.ndarray, state: dict[str, Any]) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    n_qubits = int(state["n_qubits"])
    angle_scale = float(state.get("angle_scale", 1.0))
    if state["method"] == "pca":
        Z = state["pca"].transform(X_arr)
        if Z.shape[1] < n_qubits:
            Z = np.pad(Z, ((0, 0), (0, n_qubits - Z.shape[1])))
        return np.clip((Z / state["scale"]) * angle_scale, -angle_scale, angle_scale)
    return _patch_pool_angles(X_arr, n_qubits, angle_scale=angle_scale)


def _patch_pool_angles(X: np.ndarray, n_qubits: int, angle_scale: float = 1.0) -> np.ndarray:
    """Data-independent pooling of features into n_qubits angles in [-angle_scale, angle_scale]."""
    chunks = np.array_split(X, n_qubits, axis=1)
    pooled = np.stack([c.mean(axis=1) for c in chunks], axis=1)
    return np.clip(pooled * float(angle_scale), -float(angle_scale), float(angle_scale))


def _cached_pqk_embeddings(
    angles: np.ndarray,
    spec,
    *,
    n_qubits: int,
    depth: int,
    use_cache: bool,
    shot_rng: np.random.Generator,
    counter: dict[str, int],
) -> tuple[np.ndarray, int, int]:
    """Compute or retrieve per-sample 18-dim PQK embeddings from content-addressed cache."""
    if not use_cache or spec.shots > 0:
        emb = compute_pqk_embeddings(
            angles, spec, n_qubits=n_qubits, depth=depth, shot_rng=shot_rng, counter=counter
        )
        return emb, 0, int(len(angles))

    sig = (spec.effective_backend, int(n_qubits), int(depth), round(float(spec.noise_prob), 8))
    keys = []
    missing_pos = []
    out = np.empty((len(angles), 3 * n_qubits), dtype=np.float64)
    hits = 0
    for i in range(len(angles)):
        rounded = np.round(angles[i], 10)
        h = hashlib.sha256(np.ascontiguousarray(rounded, dtype="<f8").tobytes()).hexdigest()
        k = (sig, h)
        keys.append(k)
        cached = _PQK_EMBEDDING_CACHE.get(k)
        if cached is not None:
            out[i] = cached
            hits += 1
        else:
            missing_pos.append(i)

    misses = len(missing_pos)
    if misses:
        computed = compute_pqk_embeddings(
            angles[missing_pos], spec, n_qubits=n_qubits, depth=depth,
            shot_rng=shot_rng, counter=counter,
        )
        if len(_PQK_EMBEDDING_CACHE) + misses > _PQK_CACHE_MAX_SIZE:
            _PQK_EMBEDDING_CACHE.clear()
        for local_i, global_i in enumerate(missing_pos):
            vec = computed[local_i]
            out[global_i] = vec
            _PQK_EMBEDDING_CACHE[keys[global_i]] = vec.copy()
    return out, hits, misses


class ProjectedQuantumKernelClassifier(ClassifierMixin, BaseEstimator):
    """6-qubit fixed angle-encoded Projected Quantum Kernel (PQK) + RBF Logistic Regression.

    - Compresses 64 features -> 6 angles via split-local PCA (fitted strictly inside `fit`).
    - Runs a depth-2 Pauli/IQP 6-qubit circuit and measures 1-qubit (<X_k>, <Y_k>, <Z_k>)
      expectations (18 features).
    - Computes the RBF Projected Quantum Kernel Gram matrix K(z, Z_train) = exp(-gamma ||z - z'||^2)
      and fits L2-regularized multinomial LogisticRegression.
    - Caches per-sample embeddings by exact angle content hash so retain-set refitting and
      replicate audits run purely in classical linear algebra.
    """

    def __init__(
        self,
        n_qubits: int = 6,
        depth: int = 2,
        feature_compression: str = "pca",
        angle_scale: float = 1.0,
        gamma: float | str = "scale",
        C: float = 10.0,
        max_iter: int = 1000,
        target: str = "auto",
        noise_prob: float = 0.0,
        shots: int = 0,
        use_cache: bool = True,
        strict_cudaq: bool = False,
        random_state: int = 0,
    ):
        self.n_qubits = n_qubits
        self.depth = depth
        self.feature_compression = feature_compression
        self.angle_scale = angle_scale
        self.gamma = gamma
        self.C = C
        self.max_iter = max_iter
        self.target = target
        self.noise_prob = noise_prob
        self.shots = shots
        self.use_cache = use_cache
        self.strict_cudaq = strict_cudaq
        self.random_state = random_state

    def _resolve_gamma(self, E: np.ndarray) -> float:
        if isinstance(self.gamma, str):
            if self.gamma == "scale":
                var = float(np.var(E))
                return 1.0 / max(E.shape[1] * var, 1e-8)
            if self.gamma == "auto":
                return 1.0 / float(E.shape[1])
            raise ValueError(f"unknown gamma string {self.gamma!r}")
        if self.gamma <= 0:
            raise ValueError("gamma must be > 0")
        return float(self.gamma)

    def _embed(self, X: np.ndarray, *, seed: int) -> tuple[np.ndarray, int, int, int]:
        angles = _compress_to_angles_transform(X, self.angle_state_)
        spec = resolve_quantum_backend(
            target=self.target,
            noise_prob=self.noise_prob,
            shots=self.shots,
            seed=seed,
            grad_method="parameter_shift",
            strict_cudaq=self.strict_cudaq,
        )
        counter = {"circuit_evals": 0}
        shot_rng = np.random.default_rng([seed, 303])
        emb, hits, misses = _cached_pqk_embeddings(
            angles, spec, n_qubits=self.n_qubits, depth=self.depth,
            use_cache=self.use_cache, shot_rng=shot_rng, counter=counter,
        )
        return emb, int(counter["circuit_evals"]), hits, misses

    def fit(self, X: np.ndarray, y: np.ndarray):
        seed = int(self.random_state)
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)

        # Split-local angle compression (PCA fitted strictly on X_train — never globally).
        angles, self.angle_state_ = _compress_to_angles_fit(
            X_arr, self.n_qubits, self.feature_compression, seed, angle_scale=self.angle_scale
        )
        spec = resolve_quantum_backend(
            target=self.target,
            noise_prob=self.noise_prob,
            shots=self.shots,
            seed=seed,
            grad_method="parameter_shift",
            strict_cudaq=self.strict_cudaq,
        )
        self.backend_spec_ = spec.to_dict()
        self.backend_used_ = spec.effective_backend
        self.cudaq_target_ = spec.cudaq_target

        counter = {"circuit_evals": 0}
        shot_rng = np.random.default_rng([seed, 303])
        E_train, hits, misses = _cached_pqk_embeddings(
            angles, spec, n_qubits=self.n_qubits, depth=self.depth,
            use_cache=self.use_cache, shot_rng=shot_rng, counter=counter,
        )
        self.train_embeddings_ = E_train
        self.gamma_ = self._resolve_gamma(E_train)
        K_train = rbf_kernel(E_train, E_train, gamma=self.gamma_)

        self.logreg_ = LogisticRegression(
            C=float(self.C), max_iter=int(self.max_iter), random_state=seed
        )
        self.logreg_.fit(K_train, y_arr)
        self.classes_ = self.logreg_.classes_
        self.n_iter_ = int(np.max(self.logreg_.n_iter_))
        self.n_features_in_ = int(X_arr.shape[1])
        self.circuit_evals_ = int(counter["circuit_evals"])
        self.gradient_evals_ = 0
        self.cache_hits_ = int(hits)
        self.cache_misses_ = int(misses)
        self.n_trainable_params_ = int(self.logreg_.coef_.size + self.logreg_.intercept_.size)
        return self

    def kernel_features(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "train_embeddings_"):
            raise ValueError("ProjectedQuantumKernelClassifier is not fitted")
        E, _, _, _ = self._embed(X, seed=int(self.random_state) + 17)
        return rbf_kernel(E, self.train_embeddings_, gamma=self.gamma_)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        K = self.kernel_features(X)
        return self.logreg_.predict_proba(K)

    def predict(self, X: np.ndarray) -> np.ndarray:
        K = self.kernel_features(X)
        return self.logreg_.predict(K)


class RBFKernelLogRegClassifier(ClassifierMixin, BaseEstimator):
    """Classical Track B baseline: split-local PCA + RBF-kernel L2 Logistic Regression."""

    def __init__(
        self,
        pca_components: int | None = 6,
        gamma: float | str = "scale",
        C: float = 10.0,
        max_iter: int = 1000,
        random_state: int = 0,
    ):
        self.pca_components = pca_components
        self.gamma = gamma
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state

    def _resolve_gamma(self, Z: np.ndarray) -> float:
        if isinstance(self.gamma, str):
            if self.gamma == "scale":
                var = float(np.var(Z))
                return 1.0 / max(Z.shape[1] * var, 1e-8)
            if self.gamma == "auto":
                return 1.0 / float(Z.shape[1])
            raise ValueError(f"unknown gamma string {self.gamma!r}")
        if self.gamma <= 0:
            raise ValueError("gamma must be > 0")
        return float(self.gamma)

    def fit(self, X: np.ndarray, y: np.ndarray):
        seed = int(self.random_state)
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if self.pca_components is not None:
            n_comp = min(int(self.pca_components), X_arr.shape[1], X_arr.shape[0])
            self.pca_ = PCA(n_components=n_comp, svd_solver="full", random_state=seed)
            Z = self.pca_.fit_transform(X_arr)
        else:
            self.pca_ = None
            Z = X_arr
        self.train_features_ = Z
        self.gamma_ = self._resolve_gamma(Z)
        K_train = rbf_kernel(Z, Z, gamma=self.gamma_)
        self.logreg_ = LogisticRegression(
            C=float(self.C), max_iter=int(self.max_iter), random_state=seed
        )
        self.logreg_.fit(K_train, y_arr)
        self.classes_ = self.logreg_.classes_
        self.n_iter_ = int(np.max(self.logreg_.n_iter_))
        self.n_features_in_ = int(X_arr.shape[1])
        self.n_trainable_params_ = int(self.logreg_.coef_.size + self.logreg_.intercept_.size)
        return self

    def kernel_features(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        Z = self.pca_.transform(X_arr) if self.pca_ is not None else X_arr
        return rbf_kernel(Z, self.train_features_, gamma=self.gamma_)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.logreg_.predict_proba(self.kernel_features(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.logreg_.predict(self.kernel_features(X))
