"""Lightweight local FastAPI server for the Classical ML vs. QML Unlearning Dashboard.

Serves the light-mode frontend (`frontend/`) and live JSON data aggregated directly from
controlled benchmark runs under `runs/` (including per-replicate p-value distributions).

Usage:
    python scripts/serve_dashboard.py --runs-root runs --port 8050
    python scripts/serve_dashboard.py --export-only   # writes frontend/data/benchmark_data.js
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from compare_classical_vs_qml import _load_run, discover_runs  # noqa: E402


def _extract_replicate_distributions(run_dir: Path) -> dict[str, dict[str, list[float]]]:
    """Extract per-replicate p-values and losses per condition for interactive histograms/ECDF."""
    rows_path = run_dir / "results.jsonl"
    if not rows_path.exists():
        return {}
    out: dict[str, dict[str, list[float]]] = {}
    for line in rows_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        cond = r["condition"]
        bucket = out.setdefault(
            cond,
            {
                "p_mw_under": [],
                "p_capped_under": [],
                "p_mw_over": [],
                "rc_p_mw_under": [],
                "forget_mean_loss": [],
                "test_accuracy": [],
                "mia_auc": [],
            },
        )
        pu = r.get("family_p_under") or {}
        po = r.get("family_p_over") or {}
        rcu = r.get("rc_p_under") or {}
        if "mw_rank" in pu:
            bucket["p_mw_under"].append(float(pu["mw_rank"]))
        if "capped_mean" in pu:
            bucket["p_capped_under"].append(float(pu["capped_mean"]))
        if "mw_rank" in po:
            bucket["p_mw_over"].append(float(po["mw_rank"]))
        if "mw_rank" in rcu:
            bucket["rc_p_mw_under"].append(float(rcu["mw_rank"]))
        if r.get("forget_mean_loss") is not None:
            bucket["forget_mean_loss"].append(float(r["forget_mean_loss"]))
        if r.get("test_accuracy") is not None:
            bucket["test_accuracy"].append(float(r["test_accuracy"]))
        if r.get("mia_auc") is not None:
            bucket["mia_auc"].append(float(r["mia_auc"]))
    return out


def build_dashboard_payload(runs_root: Path) -> dict[str, Any]:
    """Discover all controlled runs under `runs_root` and enrich with replicate distributions."""
    discovered = discover_runs(runs_root)
    runs: list[dict[str, Any]] = []
    for label, run_dir in discovered:
        entry = _load_run(label, run_dir)
        entry["distributions"] = _extract_replicate_distributions(run_dir)
        runs.append(entry)

    # Sort nicely: Track A Classical -> Track A Quantum -> Noise Ablation -> Track B Classical -> Track B Quantum
    track_order = {
        "Classical Reference (MLP-64)": 0,
        "Track A (Matched MLP)": 1,
        "Track A (VQC)": 2,
        "Noise Ablation (VQC)": 3,
        "Track B (RBF-LogReg)": 4,
        "Track B (PQK)": 5,
    }
    runs.sort(key=lambda r: (track_order.get(r["track"], 99), -int(r["n_replicates_ok"]), r["label"]))
    return {
        "runs_root": str(runs_root),
        "n_runs": len(runs),
        "runs": runs,
    }


def export_static_snapshot(runs_root: Path, out_js: Path) -> dict[str, Any]:
    payload = build_dashboard_payload(runs_root)
    out_js.parent.mkdir(parents=True, exist_ok=True)
    out_js.write_text(
        "window.__BENCHMARK_DATA__ = " + json.dumps(payload, indent=2, sort_keys=True) + ";\n",
        encoding="utf-8",
    )
    return payload


def make_handler(runs_root: Path, frontend_dir: Path, engine=None):
    from http.server import SimpleHTTPRequestHandler
    from urllib.parse import parse_qs, urlparse

    class DashboardHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(frontend_dir), **kwargs)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path == "/api/health":
                    self._send_json({"status": "ok", "runs_root": str(runs_root), "studio_ready": engine is not None})
                    return
                if path == "/api/data":
                    self._send_json(build_dashboard_payload(runs_root))
                    return
                if path == "/api/status":
                    if engine is None:
                        self._send_json({"error": "Studio engine not initialized"}, 503)
                        return
                    self._send_json(engine.status())
                    return
                if path == "/api/samples":
                    if engine is None:
                        self._send_json({"error": "Studio engine not initialized"}, 503)
                        return
                    qmode = (qs.get("quantum_mode") or [None])[0]
                    self._send_json(engine.get_samples(quantum_mode=qmode))
                    return
                if path == "/api/story/scenarios":
                    if engine is None:
                        self._send_json({"error": "Studio engine not initialized"}, 503)
                        return
                    qmode = (qs.get("quantum_mode") or [None])[0]
                    self._send_json(engine.get_story_scenarios(quantum_mode=qmode))
                    return
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
                return

            if path == "/":
                self.path = "/index.html"
            super().do_GET()

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if engine is None:
                self._send_json({"error": "Studio engine not initialized"}, 503)
                return
            try:
                body = self._read_json_body()
                if path == "/api/story/load_scenario":
                    res = engine.load_story_scenario(
                        scenario_id=body.get("scenario_id", ""),
                        quantum_mode=body.get("quantum_mode", "noiseless"),
                    )
                    self._send_json(res)
                    return
                if path == "/api/predict":
                    res = engine.predict(
                        sample_id=body.get("sample_id"),
                        pixels=body.get("pixels"),
                        canvas_pixels=body.get("canvas_pixels"),
                        quantum_mode=body.get("quantum_mode"),
                    )
                    self._send_json(res)
                    return
                if path == "/api/unlearn":
                    res = engine.unlearn(
                        scenario_id=body.get("scenario_id"),
                        sample_ids=body.get("sample_ids"),
                        target_class=body.get("target_class"),
                        method=body.get("method", "neggrad_plus"),
                        quantum_mode=body.get("quantum_mode", "noiseless"),
                    )
                    self._send_json(res)
                    return
                if path == "/api/reset":
                    res = engine.reset(quantum_mode=body.get("quantum_mode"))
                    self._send_json(res)
                    return
                self._send_json({"error": f"unknown endpoint {path}"}, 404)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"error": repr(exc)}, 500)

        def log_message(self, fmt: str, *args) -> None:
            sys.stdout.write(f"[dashboard] {self.address_string()} - {fmt % args}\n")
            sys.stdout.flush()

    return DashboardHandler


def start_server(runs_root: Path, frontend_dir: Path, host: str = "127.0.0.1", port: int = 8050, with_studio: bool = True):
    from http.server import ThreadingHTTPServer

    engine = None
    if with_studio:
        from studio_engine import UnlearningStudioEngine

        engine = UnlearningStudioEngine(runs_root / "studio_cache")
    return ThreadingHTTPServer((host, port), make_handler(runs_root, frontend_dir, engine=engine))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    p.add_argument("--frontend-dir", type=Path, default=ROOT / "frontend")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--export-only", action="store_true", help="Write static frontend/data/benchmark_data.js and exit")
    args = p.parse_args(argv)

    snapshot_path = args.frontend_dir / "data" / "benchmark_data.js"
    payload = export_static_snapshot(args.runs_root, snapshot_path)
    print(f"Exported {payload['n_runs']} run(s) to {snapshot_path}", flush=True)
    if args.export_only:
        return

    httpd = start_server(args.runs_root, args.frontend_dir, args.host, args.port)
    print(f"Serving Classical vs. QML Dashboard at http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
