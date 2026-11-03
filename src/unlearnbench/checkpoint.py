"""Model checkpoints: joblib file + JSON sidecar with SHA-256 and metadata.

joblib uses pickle: loading a checkpoint can execute arbitrary code. Only load
checkpoints produced by this workbench. The hash check detects corruption or
accidental modification; it is not a defence against a malicious file whose
sidecar was also replaced.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import sklearn


class ChecksumError(RuntimeError):
    pass


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sidecar(path: Path) -> Path:
    return path.with_suffix(".json")


def save_checkpoint(model: Any, path: str | Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Write model to `path` (.joblib) and metadata + hash to the .json sidecar."""
    path = Path(path)
    if path.suffix != ".joblib":
        raise ValueError("checkpoint path must end with .joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    meta = {
        **metadata,
        "file": path.name,
        "sha256": file_sha256(path),
        "sklearn_version": sklearn.__version__,
    }
    _sidecar(path).write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def load_checkpoint(path: str | Path, expected_sha256: str | None = None) -> tuple[Any, dict]:
    """Load a checkpoint after verifying its hash against the sidecar (and optional expected hash)."""
    path = Path(path)
    meta = json.loads(_sidecar(path).read_text(encoding="utf-8"))
    actual = file_sha256(path)
    if actual != meta["sha256"]:
        raise ChecksumError(f"{path}: sha256 mismatch with sidecar")
    if expected_sha256 is not None and actual != expected_sha256:
        raise ChecksumError(f"{path}: sha256 mismatch with manifest")
    if meta.get("sklearn_version") != sklearn.__version__:
        warnings.warn(
            f"{path} saved with scikit-learn {meta.get('sklearn_version')}, "
            f"loading with {sklearn.__version__}",
            stacklevel=2,
        )
    return joblib.load(path), meta
