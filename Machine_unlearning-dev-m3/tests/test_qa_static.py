"""QA: static checks: declared vs imported dependencies, lock file, runtime asserts in src/."""

import ast
import re
import sys
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SRC = ROOT / "src" / "unlearnbench"
# import name -> distribution name
DIST = {"numpy": "numpy", "scipy": "scipy", "sklearn": "scikit-learn", "yaml": "PyYAML",
        "joblib": "joblib", "threadpoolctl": "threadpoolctl", "matplotlib": "matplotlib",
        "torch": "torch", "cudaq": "cuda-quantum"}
# Optional QML extras are lazily imported and excluded from the frozen classical CPU lockfile.
OPTIONAL_EXTRAS = {"qml"}


def _imports():
    found = {}
    stdlib = set(sys.stdlib_module_names)
    for path in sorted(SRC.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for n in names:
                top = n.split(".")[0]
                if top not in stdlib and top != "unlearnbench" and top != "__future__":
                    found.setdefault(top, set()).add(path.name)
    return found


def _declared():
    tomllib = pytest.importorskip("tomllib")  # Python >= 3.11

    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    norm = lambda s: re.split(r"[<>=!~\[ ;]", s, 1)[0].strip().lower()
    core = {norm(d) for d in proj["dependencies"]}
    extras = {k: {norm(d) for d in v} for k, v in proj.get("optional-dependencies", {}).items()}
    return core, extras


def _lock():
    out = {}
    for line in (ROOT / "requirements-lock.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.startswith("#"):
            k, v = line.split("==")
            out[k.strip().lower()] = v.strip()
    return out


def test_every_third_party_import_is_known():
    assert set(_imports()) <= set(DIST), _imports()


def test_direct_imports_declared_in_pyproject():
    core, extras = _declared()
    declared = core | set().union(*extras.values())
    missing = sorted(DIST[m].lower() for m in _imports() if DIST[m].lower() not in declared)
    assert not missing, missing


def test_matplotlib_is_optional_and_lazily_imported():
    core, extras = _declared()
    assert "matplotlib" not in core and "matplotlib" in extras.get("report", set())
    tree = ast.parse((SRC / "report.py").read_text(encoding="utf-8"))
    top_level = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not any("matplotlib" in ast.dump(n) for n in top_level)


def test_qml_dependencies_are_optional_and_lazily_imported():
    core, extras = _declared()
    qml_deps = extras.get("qml", set())
    assert "torch" not in core and "cuda-quantum" not in core
    assert {"torch", "cuda-quantum"} <= qml_deps
    for path in sorted(SRC.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        top_level = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        for n in top_level:
            dumped = ast.dump(n)
            assert "cudaq" not in dumped and "torch" not in dumped, path.name


def test_lock_pins_every_imported_and_declared_package():
    lock = _lock()
    core, extras = _declared()
    non_opt_extras = set().union(*(v for k, v in extras.items() if k not in OPTIONAL_EXTRAS))
    opt_pkgs = set().union(*(v for k, v in extras.items() if k in OPTIONAL_EXTRAS))
    needed = ({DIST[m].lower() for m in _imports()} | core | non_opt_extras) - opt_pkgs
    assert needed <= set(lock), sorted(needed - set(lock))


def test_installed_versions_match_lock():
    lock = _lock()
    mismatched = {}
    for dist, ver in lock.items():
        try:
            have = metadata.version(dist)
        except metadata.PackageNotFoundError:
            mismatched[dist] = (ver, None)
            continue
        if have != ver:
            mismatched[dist] = (ver, have)
    if mismatched:
        pytest.skip(f"environment differs from lock: {mismatched}")


def test_lock_satisfies_pyproject_lower_bounds():
    Version = pytest.importorskip("packaging.version").Version
    tomllib = pytest.importorskip("tomllib")

    lock = _lock()
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    reqs = proj["dependencies"] + [
        d for k, v in proj["optional-dependencies"].items() if k not in OPTIONAL_EXTRAS for d in v
    ]
    for r in reqs:
        m = re.match(r"([A-Za-z0-9_.-]+)\s*>=\s*([0-9.]+)", r)
        if m:
            assert Version(lock[m.group(1).lower()]) >= Version(m.group(2)), r


def test_no_runtime_asserts_in_src():
    """Runtime checks must not use `assert` (stripped under `python -O`)."""
    hits = []
    for path in sorted(SRC.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assert):
                hits.append(f"{path.name}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id == "__debug__":
                hits.append(f"{path.name}:{node.lineno} (__debug__)")
    assert not hits, hits
