/* Dashboard controller: data loading, page routing, filters, tables, and exports */
(function () {
  "use strict";

  const C = window.UnlearnCharts;

  const state = {
    runs: [],
    activeRunLabels: new Set(),
    family: "primary", // "primary" | "rc"
    customCondition: "original",
    customMetric: "test_acc_mean",
    costBasis: "rel_runtime_vs_retrain",
    ecdfRunLabel: "",
    explorerSort: { key: "test_acc_mean", asc: false },
    explorerSearch: "",
    explorerParadigm: "all",
    explorerTruth: "all",
  };

  async function loadData(preferApi = true) {
    const badge = document.getElementById("data-status-badge");
    let payload = null;
    if (preferApi && window.location.protocol.startsWith("http")) {
      try {
        const res = await fetch("/api/data", { cache: "no-store" });
        if (res.ok) payload = await res.json();
      } catch (_) {
        // Fall through to static snapshot
      }
    }
    if (!payload && window.__BENCHMARK_DATA__) {
      payload = window.__BENCHMARK_DATA__;
    }
    if (!payload || !Array.isArray(payload.runs)) {
      if (badge) badge.textContent = "No benchmark data";
      return;
    }

    state.runs = payload.runs;
    state.activeRunLabels = new Set(state.runs.map((r) => r.label));
    if (!state.ecdfRunLabel || !state.runs.some((r) => r.label === state.ecdfRunLabel)) {
      const vqc = state.runs.find((r) => r.label === "qml_vqc_pilot");
      state.ecdfRunLabel = vqc ? vqc.label : (state.runs[0]?.label || "");
    }

    const totalReps = state.runs.reduce((s, r) => s + (r.n_replicates_ok || 0), 0);
    if (badge) badge.textContent = `${state.runs.length} runs · ${totalReps} replicates`;

    populateControls();
    renderAll();
  }

  function activeRuns() {
    return state.runs.filter((r) => state.activeRunLabels.has(r.label));
  }

  function populateControls() {
    // Run toggle pills
    const pillHost = document.getElementById("run-toggle-pills");
    pillHost.innerHTML = "";
    state.runs.forEach((run, i) => {
      const btn = document.createElement("button");
      btn.className = "pill" + (state.activeRunLabels.has(run.label) ? " active" : "");
      btn.dataset.runLabel = run.label;
      btn.innerHTML = `<span class="dot" style="background:${C.runColor(run, i)}"></span>${C.shortLabel(run)}`;
      btn.addEventListener("click", () => {
        if (state.activeRunLabels.has(run.label)) {
          if (state.activeRunLabels.size > 1) state.activeRunLabels.delete(run.label);
        } else {
          state.activeRunLabels.add(run.label);
        }
        syncRunPills();
        renderGraphs();
      });
      pillHost.appendChild(btn);
    });

    // Condition select for custom plot
    const conds = new Set();
    state.runs.forEach((r) => Object.keys(r.conditions).forEach((k) => conds.add(k)));
    const orderedConds = [
      "original", "reference_a", "reference_b", "dup3_stress",
      "finetune_k1", "finetune_k5", "finetune_k20",
      "neggrad_plus", "neggrad_plus_e5", "scrub", "exact_retrain", "gradient_ascent", "unchanged_control",
    ].filter((c) => conds.has(c));
    for (const c of conds) if (!orderedConds.includes(c)) orderedConds.push(c);

    const condSel = document.getElementById("custom-condition");
    condSel.innerHTML = "";
    orderedConds.forEach((cn) => {
      const opt = document.createElement("option");
      opt.value = cn;
      opt.textContent = cn;
      condSel.appendChild(opt);
    });
    condSel.value = orderedConds.includes(state.customCondition) ? state.customCondition : orderedConds[0];
    state.customCondition = condSel.value;

    // ECDF run select
    const ecdfSel = document.getElementById("ecdf-run-select");
    ecdfSel.innerHTML = "";
    state.runs.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.label;
      opt.textContent = `${C.shortLabel(r)} — ${r.track}`;
      ecdfSel.appendChild(opt);
    });
    ecdfSel.value = state.ecdfRunLabel;
  }

  function syncRunPills() {
    document.querySelectorAll("#run-toggle-pills .pill").forEach((el) => {
      el.classList.toggle("active", state.activeRunLabels.has(el.dataset.runLabel));
    });
  }

  function applyTrackPreset(preset) {
    const pick = new Set();
    state.runs.forEach((r) => {
      if (preset === "all") pick.add(r.label);
      else if (preset === "track_a" && (r.track.includes("Track A") || r.track.includes("MLP-64"))) pick.add(r.label);
      else if (preset === "track_b" && r.track.includes("Track B")) pick.add(r.label);
      else if (preset === "noise" && (r.track.includes("Noise") || r.label === "qml_vqc_pilot" || r.label === "qml_demo_vqc")) pick.add(r.label);
      else if (preset === "pilots" && r.n_replicates_ok >= 15) pick.add(r.label);
    });
    if (pick.size) {
      state.activeRunLabels = pick;
      syncRunPills();
      renderGraphs();
    }
  }

  // ---------------- Overview Rendering ----------------
  function renderOverview() {
    const vqc = state.runs.find((r) => r.label === "qml_vqc_pilot");
    const mlpMatch = state.runs.find((r) => r.label === "classical_mlp_matched_pilot");
    const mlp64 = state.runs.find((r) => r.label === "classical_demo_mlp64");
    const pqk = state.runs.find((r) => r.label === "qml_pqk_pilot");
    const rbf = state.runs.find((r) => r.label === "classical_rbf_logreg_pilot");
    const noisy = state.runs.find((r) => r.track === "Noise Ablation (VQC)");

    const kpiHost = document.getElementById("kpi-grid");
    const accGain = vqc && mlpMatch
      ? ((vqc.conditions.original.test_acc_mean - mlpMatch.conditions.original.test_acc_mean) * 100).toFixed(1)
      : "—";
    const refFalse = vqc ? `${Math.round((vqc.null_calibration.primary_ref_a_false_rate || 0) * vqc.n_replicates_ok)}/${vqc.n_replicates_ok}` : "—";
    const pqkExactCirc = pqk?.conditions.exact_retrain?.rel_circuit_evals_vs_retrain;
    const noisyAcc = noisy ? `${(noisy.conditions.original.test_acc_mean * 100).toFixed(1)}%` : "—";
    const cleanAcc = vqc ? `${(vqc.conditions.original.test_acc_mean * 100).toFixed(1)}%` : "—";

    kpiHost.innerHTML = `
      <div class="kpi-card violet">
        <div class="kpi-label">Track A Parameter-Matched Gain</div>
        <div class="kpi-value">+${accGain} pp</div>
        <div class="kpi-detail">VQC (178p: ${cleanAcc}) vs. Matched MLP (160p: ${mlpMatch ? (mlpMatch.conditions.original.test_acc_mean * 100).toFixed(1) + "%" : "—"})</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">VQC Null Calibration (Ref-A)</div>
        <div class="kpi-value">${refFalse}</div>
        <div class="kpi-detail">False verdicts on both Primary &amp; RC families (KS p = ${C.fmtNum(vqc?.null_calibration?.ks_uniformity?.capped_mean_under, 3)})</div>
      </div>
      <div class="kpi-card emerald">
        <div class="kpi-label">Track B PQK Exact Refit Cost</div>
        <div class="kpi-value">${pqkExactCirc !== undefined && pqkExactCirc !== null ? pqkExactCirc.toFixed(2) + "×" : "0.00×"}</div>
        <div class="kpi-detail">Quantum circuits on cached <code>exact_retrain</code>; drops RC detection 73.3% → 0.0%</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label">Quantum Noise Ablation Impact</div>
        <div class="kpi-value">${cleanAcc} → ${noisyAcc}</div>
        <div class="kpi-detail">Depolarizing p=0.005, S=1024 masks primary <code>dup3_stress</code> detection (26.7% → 0.0%)</div>
      </div>
    `;

    // Track Cards
    const trackHost = document.getElementById("track-cards");
    trackHost.innerHTML = `
      <div class="track-card">
        <div class="track-badge-row">
          <h3>Track A: Parametric VQC vs. MLP</h3>
          <span class="badge badge-quantum">178p vs 160p / 4810p</span>
        </div>
        <p class="muted">6-qubit Amplitude-Encoded VQC vs. parameter-matched MLP [2] and unconstrained MLP [64].</p>
        <div class="track-metrics">
          <div class="metric-chip"><div class="lbl">VQC Test Acc (R=15)</div><div class="val">${cleanAcc}</div></div>
          <div class="metric-chip"><div class="lbl">Matched MLP Test Acc</div><div class="val">${mlpMatch ? (mlpMatch.conditions.original.test_acc_mean * 100).toFixed(1) + "%" : "—"}</div></div>
          <div class="metric-chip"><div class="lbl">VQC NegGrad+ Speedup</div><div class="val">${vqc ? C.fmtNum(vqc.conditions.neggrad_plus?.rel_runtime_vs_retrain, 2) + "×" : "—"}</div></div>
          <div class="metric-chip"><div class="lbl">MLP-64 Test Acc (Ref)</div><div class="val">${mlp64 ? (mlp64.conditions.original.test_acc_mean * 100).toFixed(1) + "%" : "—"}</div></div>
        </div>
      </div>
      <div class="track-card">
        <div class="track-badge-row">
          <h3>Track B: PQK vs. RBF-LogReg</h3>
          <span class="badge badge-pqk">6-Qubit Depth-2 IQP</span>
        </div>
        <p class="muted">Split-local PCA-6 + 18-dim Pauli expectation kernel with content-addressed caching vs. classical RBF kernel.</p>
        <div class="track-metrics">
          <div class="metric-chip"><div class="lbl">PQK Test Acc (R=15)</div><div class="val">${pqk ? (pqk.conditions.original.test_acc_mean * 100).toFixed(1) + "%" : "—"}</div></div>
          <div class="metric-chip"><div class="lbl">RBF-LogReg Test Acc</div><div class="val">${rbf ? (rbf.conditions.original.test_acc_mean * 100).toFixed(1) + "%" : "—"}</div></div>
          <div class="metric-chip"><div class="lbl">PQK Orig RC Power</div><div class="val">${pqk ? (pqk.conditions.original.rc_any_verdict_rate * 100).toFixed(1) + "%" : "—"}</div></div>
          <div class="metric-chip"><div class="lbl">PQK Dup3 RC Power</div><div class="val">${pqk ? (pqk.conditions.dup3_stress.rc_any_verdict_rate * 100).toFixed(1) + "%" : "—"}</div></div>
        </div>
      </div>
      <div class="track-card">
        <div class="track-badge-row">
          <h3>Noise Ablation (Density Matrix)</h3>
          <span class="badge badge-noise">p=0.005 · 1024 shots</span>
        </div>
        <p class="muted">Exact Kraus depolarization + finite-shot sampling on <code>density-matrix-cpu</code> to test variance &amp; masking.</p>
        <div class="track-metrics">
          <div class="metric-chip"><div class="lbl">Noisy Orig Test Acc</div><div class="val">${noisyAcc}</div></div>
          <div class="metric-chip"><div class="lbl">Noisy Test Log-Loss</div><div class="val">${noisy ? C.fmtNum(noisy.conditions.original.test_logloss_mean, 3) : "—"}</div></div>
          <div class="metric-chip"><div class="lbl">Noisy NegGrad+ Δ Acc</div><div class="val">${noisy ? C.fmtNum((noisy.conditions.neggrad_plus?.delta_test_acc_vs_orig || 0) * 100, 2, true) + " pp" : "—"}</div></div>
          <div class="metric-chip"><div class="lbl">Ref-A Primary False</div><div class="val">${noisy ? (noisy.null_calibration.primary_ref_a_false_rate * 100).toFixed(1) + "%" : "—"}</div></div>
        </div>
      </div>
    `;

    C.renderOverviewHeadline(document.getElementById("chart-overview-headline"), state.runs);
    renderNullCalTable();
  }

  function renderNullCalTable() {
    const tbl = document.getElementById("table-null-cal");
    const rowsHtml = state.runs.map((r) => {
      const nc = r.null_calibration || {};
      const ks = nc.ks_uniformity || {};
      const badgeCls = r.paradigm === "Quantum"
        ? (r.track.includes("Noise") ? "badge-noise" : r.track.includes("PQK") ? "badge-pqk" : "badge-quantum")
        : "badge-classical";
      return `
        <tr>
          <td><code>${r.label}</code></td>
          <td><span class="badge ${badgeCls}">${r.track}</span></td>
          <td class="num">${r.n_trainable_params ?? "—"}</td>
          <td>${r.backend_used || "classical"}${r.cudaq_target ? ` (${r.cudaq_target})` : ""}</td>
          <td class="num">${r.n_replicates_ok}</td>
          <td class="num">${C.fmtNum(nc.primary_ref_a_false_rate, 3)}</td>
          <td class="num">${C.fmtNum(nc.primary_ref_a_cp95_upper, 3)}</td>
          <td class="num">${C.fmtNum(nc.primary_ref_b_false_rate, 3)}</td>
          <td class="num">${C.fmtNum(nc.rc_ref_a_false_rate, 3)}</td>
          <td class="num">${C.fmtNum(ks.mw_rank_under, 3)} / ${C.fmtNum(ks.capped_mean_under, 3)}</td>
        </tr>
      `;
    }).join("");

    tbl.innerHTML = `
      <thead>
        <tr>
          <th>Run</th><th>Track</th><th class="num">Params</th><th>Backend / Target</th>
          <th class="num">R</th><th class="num">Ref-A False (Prim)</th><th class="num">CP95 Upper</th>
          <th class="num">Ref-B False</th><th class="num">Ref-A False (RC)</th><th class="num">KS p (MW / Cap)</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    `;
  }

  // ---------------- Graphing Studio Rendering ----------------
  function renderGraphs() {
    const runs = activeRuns();
    const metricSel = document.getElementById("custom-metric");
    const metricLabel = metricSel.options[metricSel.selectedIndex]?.textContent || state.customMetric;

    C.renderCustomComparison(
      document.getElementById("chart-custom"),
      runs, state.customCondition, state.customMetric, metricLabel
    );
    C.renderTradeoffScatter(document.getElementById("chart-tradeoff"), runs);
    C.renderAuditPowerBars(document.getElementById("chart-power"), runs, state.family);
    C.renderUtilityDeltaBars(document.getElementById("chart-utility-delta"), runs);
    C.renderComputeCostBars(document.getElementById("chart-compute"), runs, state.costBasis);

    const ecdfRun = state.runs.find((r) => r.label === state.ecdfRunLabel) || runs[0];
    C.renderPValueECDF(document.getElementById("chart-ecdf"), ecdfRun, state.family);
    C.renderNoiseAblationChart(document.getElementById("chart-noise"), state.runs);
  }

  // ---------------- Data Explorer Rendering ----------------
  function flatExplorerRows() {
    const out = [];
    const q = state.explorerSearch.trim().toLowerCase();
    for (const r of state.runs) {
      if (state.explorerParadigm !== "all" && r.paradigm !== state.explorerParadigm) continue;
      for (const [cond, c] of Object.entries(r.conditions)) {
        if (state.explorerTruth !== "all" && c.ground_truth !== state.explorerTruth) continue;
        if (q) {
          const hay = `${r.label} ${r.track} ${r.model_kind} ${cond} ${c.ground_truth}`.toLowerCase();
          if (!hay.includes(q)) continue;
        }
        out.push({
          label: r.label,
          paradigm: r.paradigm,
          track: r.track,
          model_kind: r.model_kind,
          n_replicates: r.n_replicates_ok,
          condition: cond,
          ground_truth: c.ground_truth,
          gated_pass_rate: c.gated_pass_rate,
          primary_any_verdict_rate: c.primary_any_verdict_rate,
          rc_any_verdict_rate: c.rc_any_verdict_rate,
          failed_utility_rate: c.failed_utility_rate,
          test_acc_mean: c.test_acc_mean,
          delta_test_acc_vs_orig: c.delta_test_acc_vs_orig,
          test_logloss_mean: c.test_logloss_mean,
          forget_logloss_mean: c.forget_logloss_mean,
          fit_seconds_mean: c.fit_seconds_mean,
          rel_runtime_vs_retrain: c.rel_runtime_vs_retrain,
          circuit_evals_mean: c.circuit_evals_mean,
        });
      }
    }
    const { key, asc } = state.explorerSort;
    out.sort((a, b) => {
      const va = a[key], vb = b[key];
      if (va === vb) return 0;
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      if (typeof va === "string") return asc ? va.localeCompare(vb) : vb.localeCompare(va);
      return asc ? va - vb : vb - va;
    });
    return out;
  }

  function renderExplorer() {
    const rows = flatExplorerRows();
    document.getElementById("explorer-count").textContent = `${rows.length} rows`;
    const cols = [
      { key: "label", label: "Run", num: false },
      { key: "track", label: "Track", num: false },
      { key: "condition", label: "Condition", num: false },
      { key: "ground_truth", label: "Truth", num: false },
      { key: "gated_pass_rate", label: "Gated Pass", num: true },
      { key: "primary_any_verdict_rate", label: "Prim Detect", num: true },
      { key: "rc_any_verdict_rate", label: "RC Detect", num: true },
      { key: "failed_utility_rate", label: "Fail Util", num: true },
      { key: "test_acc_mean", label: "Test Acc", num: true },
      { key: "delta_test_acc_vs_orig", label: "Δ Acc (pp)", num: true },
      { key: "forget_logloss_mean", label: "Forget Loss", num: true },
      { key: "fit_seconds_mean", label: "Fit (s)", num: true },
      { key: "rel_runtime_vs_retrain", label: "× Retrain", num: true },
      { key: "circuit_evals_mean", label: "Circuits", num: true },
    ];

    const thead = cols.map((c) => {
      const arrow = state.explorerSort.key === c.key ? (state.explorerSort.asc ? " ▲" : " ▼") : "";
      return `<th data-sort="${c.key}" class="${c.num ? "num" : ""}">${c.label}${arrow}</th>`;
    }).join("");

    const tbody = rows.map((r) => {
      const dpp = r.delta_test_acc_vs_orig !== null && r.delta_test_acc_vs_orig !== undefined
        ? r.delta_test_acc_vs_orig * 100 : null;
      const dCls = dpp === null ? "" : (dpp < -2 ? "delta-neg" : dpp >= 0 ? "delta-pos" : "");
      const failBadge = (r.failed_utility_rate || 0) > 0
        ? `<span class="badge badge-fail">${(r.failed_utility_rate * 100).toFixed(0)}%</span>`
        : `<span class="badge badge-pass">0%</span>`;
      const pCls = r.paradigm === "Quantum" ? "badge-quantum" : "badge-classical";
      return `
        <tr>
          <td><code>${r.label}</code></td>
          <td><span class="badge ${pCls}">${r.track}</span></td>
          <td><code>${r.condition}</code></td>
          <td><span class="badge badge-neutral">${r.ground_truth}</span></td>
          <td class="num">${C.fmtNum(r.gated_pass_rate, 3)}</td>
          <td class="num">${C.fmtNum(r.primary_any_verdict_rate, 3)}</td>
          <td class="num">${C.fmtNum(r.rc_any_verdict_rate, 3)}</td>
          <td class="num">${failBadge}</td>
          <td class="num">${C.fmtNum(r.test_acc_mean, 4)}</td>
          <td class="num ${dCls}">${dpp !== null ? C.fmtNum(dpp, 2, true) : "—"}</td>
          <td class="num">${C.fmtNum(r.forget_logloss_mean, 4)}</td>
          <td class="num">${C.fmtNum(r.fit_seconds_mean, 2)}</td>
          <td class="num">${r.rel_runtime_vs_retrain !== null ? C.fmtNum(r.rel_runtime_vs_retrain, 2) + "×" : "—"}</td>
          <td class="num">${r.circuit_evals_mean !== null ? Math.round(r.circuit_evals_mean).toLocaleString() : "—"}</td>
        </tr>
      `;
    }).join("");

    const tbl = document.getElementById("table-explorer");
    tbl.innerHTML = `<thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody>`;
    tbl.querySelectorAll("th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const k = th.dataset.sort;
        if (state.explorerSort.key === k) state.explorerSort.asc = !state.explorerSort.asc;
        else state.explorerSort = { key: k, asc: false };
        renderExplorer();
      });
    });
  }

  function renderAll() {
    renderOverview();
    renderGraphs();
    renderExplorer();
    C.renderCircuitDiagrams();
  }

  // ---------------- Downloads ----------------
  function downloadBlob(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function exportSvg(targetId) {
    const svg = document.querySelector(`#${targetId} svg`);
    if (!svg) return;
    const xml = new XMLSerializer().serializeToString(svg);
    downloadBlob(`${targetId}.svg`, xml, "image/svg+xml;charset=utf-8");
  }

  // ---------------- Wiring ----------------
  function switchWorkspace(wsId) {
    document.querySelectorAll(".ws-tab").forEach((t) => {
      const on = t.dataset.workspace === wsId;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", String(on));
    });
    document.querySelectorAll(".workspace").forEach((w) => {
      w.classList.toggle("active", w.id === `workspace-${wsId}`);
    });
    const subnav = document.getElementById("analytics-subnav");
    if (subnav) subnav.hidden = wsId !== "analytics";
  }

  function switchPage(pageId) {
    switchWorkspace("analytics");
    document.querySelectorAll(".nav-tab").forEach((t) => {
      const on = t.dataset.page === pageId;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", String(on));
    });
    document.querySelectorAll(".page").forEach((p) => {
      p.classList.toggle("active", p.id === `page-${pageId}`);
    });
  }

  function initEvents() {
    document.querySelectorAll(".ws-tab").forEach((t) => {
      t.addEventListener("click", () => switchWorkspace(t.dataset.workspace));
    });
    document.querySelectorAll(".nav-tab").forEach((t) => {
      t.addEventListener("click", () => switchPage(t.dataset.page));
    });
    document.querySelectorAll("[data-jump]").forEach((b) => {
      b.addEventListener("click", () => switchPage(b.dataset.jump));
    });
    document.getElementById("btn-refresh").addEventListener("click", () => {
      loadData(true);
      if (window.MeridianStory) window.MeridianStory.refresh();
    });

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.family = btn.dataset.family;
        renderGraphs();
      });
    });

    document.querySelectorAll("#track-preset-pills .pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#track-preset-pills .pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        applyTrackPreset(btn.dataset.preset);
      });
    });

    document.getElementById("btn-reset-filters").addEventListener("click", () => {
      document.querySelectorAll("#track-preset-pills .pill").forEach((b) => b.classList.toggle("active", b.dataset.preset === "all"));
      applyTrackPreset("all");
    });

    document.getElementById("custom-condition").addEventListener("change", (e) => {
      state.customCondition = e.target.value;
      renderGraphs();
    });
    document.getElementById("custom-metric").addEventListener("change", (e) => {
      state.customMetric = e.target.value;
      renderGraphs();
    });
    document.getElementById("cost-basis").addEventListener("change", (e) => {
      state.costBasis = e.target.value;
      renderGraphs();
    });
    document.getElementById("ecdf-run-select").addEventListener("change", (e) => {
      state.ecdfRunLabel = e.target.value;
      renderGraphs();
    });

    document.querySelectorAll(".btn-export-svg").forEach((btn) => {
      btn.addEventListener("click", () => exportSvg(btn.dataset.target));
    });

    document.getElementById("explorer-search").addEventListener("input", (e) => {
      state.explorerSearch = e.target.value;
      renderExplorer();
    });
    document.getElementById("explorer-paradigm").addEventListener("change", (e) => {
      state.explorerParadigm = e.target.value;
      renderExplorer();
    });
    document.getElementById("explorer-truth").addEventListener("change", (e) => {
      state.explorerTruth = e.target.value;
      renderExplorer();
    });

    document.getElementById("btn-export-csv").addEventListener("click", () => {
      const rows = flatExplorerRows();
      if (!rows.length) return;
      const keys = Object.keys(rows[0]);
      const lines = [keys.join(",")].concat(
        rows.map((r) => keys.map((k) => JSON.stringify(r[k] ?? "")).join(","))
      );
      downloadBlob("classical_vs_qml_filtered.csv", lines.join("\n"), "text/csv;charset=utf-8");
    });

    document.getElementById("btn-export-json").addEventListener("click", () => {
      downloadBlob("classical_vs_qml_summary.json", JSON.stringify({ runs: state.runs }, null, 2), "application/json");
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initEvents();
    loadData(true);
    if (window.MeridianStory) window.MeridianStory.init();
  });
})();
