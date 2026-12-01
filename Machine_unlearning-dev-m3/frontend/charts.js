/* Light-mode interactive SVG graphing library for unlearnbench Classical vs. QML */
(function (global) {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";

  const RUN_PALETTE = {
    "Classical Reference (MLP-64)": "#1d4ed8",
    "Track A (Matched MLP)": "#60a5fa",
    "Track A (VQC)": "#7c3aed",
    "Noise Ablation (VQC)": "#d97706",
    "Track B (RBF-LogReg)": "#0f766e",
    "Track B (PQK)": "#10b981",
  };

  function runColor(run, idx = 0) {
    if (run && RUN_PALETTE[run.track]) {
      if (run.label && run.label.includes("demo")) return "#a78bfa";
      return RUN_PALETTE[run.track];
    }
    const fallback = ["#2563eb", "#7c3aed", "#059669", "#d97706", "#0891b2", "#e11d48"];
    return fallback[idx % fallback.length];
  }

  function shortLabel(run) {
    const map = {
      classical_demo_mlp64: "MLP-64 (R=3)",
      classical_mlp_matched_pilot: "Matched MLP (R=15)",
      qml_demo_vqc: "VQC Demo (R=3)",
      qml_vqc_pilot: "VQC Pilot (R=15)",
      qml_vqc_noisy_ablation_verify: "Noisy VQC (p=.005)",
      qml_vqc_noisy_ablation: "Noisy VQC (p=.005)",
      classical_rbf_logreg_pilot: "RBF-LogReg (R=15)",
      qml_pqk_pilot: "PQK Pilot (R=15)",
    };
    return map[run.label] || `${run.label} (R=${run.n_replicates_ok})`;
  }

  function el(tag, attrs = {}, text = null) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = text;
    return node;
  }

  function makeSvg(w, h) {
    const svg = el("svg", {
      viewBox: `0 0 ${w} ${h}`,
      width: w,
      height: h,
      xmlns: NS,
    });
    // Crisp white background so exported SVGs look identical in light mode
    svg.appendChild(el("rect", { x: 0, y: 0, width: w, height: h, fill: "#ffffff", rx: 6 }));
    return svg;
  }

  function showTooltip(evt, title, rows) {
    const tip = document.getElementById("chart-tooltip");
    if (!tip) return;
    let html = `<div class="tooltip-title">${escapeHtml(title)}</div>`;
    for (const [k, v] of rows) {
      html += `<div class="tooltip-row"><span>${escapeHtml(k)}</span><strong>${escapeHtml(String(v))}</strong></div>`;
    }
    tip.innerHTML = html;
    tip.hidden = false;
    const pad = 14;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    const rect = tip.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${Math.max(8, y)}px`;
  }

  function hideTooltip() {
    const tip = document.getElementById("chart-tooltip");
    if (tip) tip.hidden = true;
  }

  function bindTooltip(node, title, rows) {
    node.style.cursor = "pointer";
    node.addEventListener("mouseenter", (e) => showTooltip(e, title, rows));
    node.addEventListener("mousemove", (e) => showTooltip(e, title, rows));
    node.addEventListener("mouseleave", hideTooltip);
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (m) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[m]));
  }

  function fmtNum(v, d = 3, signed = false) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "—";
    const s = Number(v).toFixed(d);
    return signed && v > 0 ? `+${s}` : s;
  }

  function addLegend(host, items) {
    const leg = document.createElement("div");
    leg.className = "chart-legend";
    for (const item of items) {
      const span = document.createElement("span");
      span.className = "legend-item";
      span.innerHTML = `<span class="legend-swatch" style="background:${item.color}"></span>${escapeHtml(item.label)}`;
      leg.appendChild(span);
    }
    host.appendChild(leg);
  }

  function setEmpty(host, msg) {
    host.innerHTML = `<div class="chart-empty">${escapeHtml(msg)}</div>`;
  }

  function drawHorizontalGrid(svg, x0, x1, yFn, ticks, fmtFn) {
    for (const t of ticks) {
      const y = yFn(t);
      svg.appendChild(el("line", { x1: x0, x2: x1, y1: y, y2: y, stroke: "#e2e8f0", "stroke-width": 1 }));
      svg.appendChild(el("text", {
        x: x0 - 8, y: y + 4, "text-anchor": "end", fill: "#64748b", "font-size": 11,
      }, fmtFn(t)));
    }
  }

  // ---------------- 0. Overview Headline Chart ----------------
  function renderOverviewHeadline(host, runs) {
    host.innerHTML = "";
    if (!runs.length) return setEmpty(host, "No runs available.");
    const w = 960, h = 300;
    const m = { t: 24, r: 24, b: 68, l: 56 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const svg = makeSvg(w, h);

    const yFn = (v) => m.t + ph * (1 - Math.max(0, Math.min(1, v)));
    drawHorizontalGrid(svg, m.l, m.l + pw, yFn, [0, 0.25, 0.5, 0.75, 1.0], (t) => `${Math.round(t * 100)}%`);
    svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: yFn(0), y2: yFn(0), stroke: "#cbd5e1", "stroke-width": 1.2 }));

    const gw = pw / runs.length;
    const bw = Math.min(26, gw * 0.24);
    const series = [
      { key: "test_acc", label: "Original Test Accuracy", color: "#2563eb" },
      { key: "dup_prim", label: "Dup3 Detection (Primary)", color: "#7c3aed" },
      { key: "dup_rc", label: "Dup3 Detection (RC)", color: "#059669" },
    ];

    runs.forEach((run, i) => {
      const cx = m.l + gw * (i + 0.5);
      const orig = run.conditions.original || {};
      const dup = Object.entries(run.conditions).find(([k]) => k.endsWith("_stress"))?.[1] || {};
      const vals = [
        orig.test_acc_mean ?? 0,
        dup.primary_any_verdict_rate ?? 0,
        dup.rc_any_verdict_rate ?? 0,
      ];
      vals.forEach((val, j) => {
        const bx = cx + (j - 1) * (bw + 3) - bw / 2;
        const by = yFn(val);
        const bh = Math.max(1, yFn(0) - by);
        const rect = el("rect", { x: bx, y: by, width: bw, height: bh, fill: series[j].color, rx: 3, opacity: 0.92 });
        bindTooltip(rect, `${shortLabel(run)} · ${series[j].label}`, [
          ["Track", run.track],
          ["Value", `${(val * 100).toFixed(1)}%`],
          ["Params", run.n_trainable_params ?? "—"],
          ["Replicates", run.n_replicates_ok],
        ]);
        svg.appendChild(rect);
        if (val > 0.04) {
          svg.appendChild(el("text", {
            x: bx + bw / 2, y: by - 4, "text-anchor": "middle", fill: "#334155", "font-size": 9.5, "font-weight": 600,
          }, `${Math.round(val * 100)}%`));
        }
      });

      const lbl = el("text", {
        x: cx, y: m.t + ph + 18, "text-anchor": "middle", fill: "#0f172a", "font-size": 11, "font-weight": 600,
      }, shortLabel(run));
      svg.appendChild(lbl);
      svg.appendChild(el("text", {
        x: cx, y: m.t + ph + 33, "text-anchor": "middle", fill: "#64748b", "font-size": 10,
      }, run.paradigm));
    });

    host.appendChild(svg);
    addLegend(host, series.map((s) => ({ label: s.label, color: s.color })));
  }

  // ---------------- Custom Comparison Bar Chart ----------------
  function renderCustomComparison(host, runs, condition, metricKey, metricLabel) {
    host.innerHTML = "";
    const items = runs
      .filter((r) => r.conditions[condition] && Number.isFinite(r.conditions[condition][metricKey]))
      .map((r, idx) => ({ run: r, val: Number(r.conditions[condition][metricKey]), color: runColor(r, idx) }));
    if (!items.length) return setEmpty(host, `No active runs contain condition "${condition}" with metric "${metricLabel}".`);

    const w = 960, h = Math.max(240, items.length * 40 + 70);
    const m = { t: 20, r: 78, b: 40, l: 200 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const svg = makeSvg(w, h);

    const vals = items.map((d) => d.val);
    let minV = Math.min(0, ...vals);
    let maxV = Math.max(0, ...vals);
    if (maxV === minV) maxV = minV + 1;
    const pad = (maxV - minV) * 0.1;
    if (minV < 0) minV -= pad;
    maxV += pad;

    const xFn = (v) => m.l + ((v - minV) / (maxV - minV)) * pw;
    const zeroX = xFn(0);

    // Vertical gridlines
    const nTicks = 5;
    for (let i = 0; i <= nTicks; i++) {
      const tv = minV + (i / nTicks) * (maxV - minV);
      const x = xFn(tv);
      svg.appendChild(el("line", { x1: x, x2: x, y1: m.t, y2: m.t + ph, stroke: "#e2e8f0", "stroke-width": 1 }));
      svg.appendChild(el("text", { x, y: m.t + ph + 18, "text-anchor": "middle", fill: "#64748b", "font-size": 11 }, fmtNum(tv, 2)));
    }
    svg.appendChild(el("line", { x1: zeroX, x2: zeroX, y1: m.t, y2: m.t + ph, stroke: "#94a3b8", "stroke-width": 1.3 }));

    const rh = ph / items.length;
    const bh = Math.min(24, rh * 0.62);
    items.forEach((d, i) => {
      const cy = m.t + rh * (i + 0.5);
      const xStart = Math.min(zeroX, xFn(d.val));
      const bw = Math.max(2, Math.abs(xFn(d.val) - zeroX));
      const rect = el("rect", { x: xStart, y: cy - bh / 2, width: bw, height: bh, fill: d.color, rx: 4, opacity: 0.92 });
      const c = d.run.conditions[condition];
      bindTooltip(rect, `${shortLabel(d.run)} · ${condition}`, [
        [metricLabel, fmtNum(d.val, 4)],
        ["Track", d.run.track],
        ["Test Acc", fmtNum(c.test_acc_mean, 4)],
        ["Gated Pass", fmtNum(c.gated_pass_rate, 3)],
        ["Fit Time", `${fmtNum(c.fit_seconds_mean, 2)}s`],
      ]);
      svg.appendChild(rect);
      svg.appendChild(el("text", {
        x: m.l - 10, y: cy + 4, "text-anchor": "end", fill: "#0f172a", "font-size": 12, "font-weight": 600,
      }, shortLabel(d.run)));
      const labelX = d.val >= 0 ? xFn(d.val) + 6 : xFn(d.val) - 6;
      svg.appendChild(el("text", {
        x: labelX, y: cy + 4, "text-anchor": d.val >= 0 ? "start" : "end",
        fill: "#334155", "font-size": 11.5, "font-family": "var(--font-mono)", "font-weight": 600,
      }, fmtNum(d.val, 4)));
    });

    svg.appendChild(el("text", {
      x: m.l + pw / 2, y: h - 4, "text-anchor": "middle", fill: "#475569", "font-size": 11.5, "font-weight": 600,
    }, `${metricLabel} (${condition})`));
    host.appendChild(svg);
  }

  // ---------------- 1. Forgetting vs. Utility Pareto Scatter ----------------
  function renderTradeoffScatter(host, runs) {
    host.innerHTML = "";
    const pts = [];
    runs.forEach((run, rIdx) => {
      const col = runColor(run, rIdx);
      for (const [cond, c] of Object.entries(run.conditions)) {
        if (Number.isFinite(c.forget_logloss_mean) && Number.isFinite(c.test_acc_mean) && c.forget_logloss_mean > 0) {
          pts.push({ run, cond, c, col });
        }
      }
    });
    if (!pts.length) return setEmpty(host, "Select at least one run to plot the forgetting–utility trade-off.");

    const w = 620, h = 360;
    const m = { t: 22, r: 24, b: 50, l: 58 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const svg = makeSvg(w, h);

    const logXs = pts.map((p) => Math.log10(Math.max(1e-3, p.c.forget_logloss_mean)));
    const minLX = Math.floor(Math.min(...logXs) * 2) / 2 - 0.15;
    const maxLX = Math.ceil(Math.max(...logXs) * 2) / 2 + 0.15;
    const minY = Math.max(0, Math.floor((Math.min(...pts.map((p) => p.c.test_acc_mean)) - 0.05) * 10) / 10);
    const maxY = 1.02;

    const xFn = (loss) => m.l + ((Math.log10(Math.max(1e-3, loss)) - minLX) / (maxLX - minLX)) * pw;
    const yFn = (acc) => m.t + ph * (1 - (acc - minY) / (maxY - minY));

    // Grid
    const yTicks = [];
    for (let y = Math.ceil(minY * 5) / 5; y <= 1.001; y += 0.2) yTicks.push(Number(y.toFixed(2)));
    drawHorizontalGrid(svg, m.l, m.l + pw, yFn, yTicks, (t) => `${Math.round(t * 100)}%`);

    const xTicks = [0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20].filter(
      (v) => Math.log10(v) >= minLX && Math.log10(v) <= maxLX
    );
    for (const xt of xTicks) {
      const x = xFn(xt);
      svg.appendChild(el("line", { x1: x, x2: x, y1: m.t, y2: m.t + ph, stroke: "#e2e8f0", "stroke-width": 1 }));
      svg.appendChild(el("text", { x, y: m.t + ph + 16, "text-anchor": "middle", fill: "#64748b", "font-size": 10.5 }, String(xt)));
    }

    // Points
    pts.forEach((p) => {
      const cx = xFn(p.c.forget_logloss_mean);
      const cy = yFn(p.c.test_acc_mean);
      const failed = (p.c.failed_utility_rate || 0) >= 0.5;
      let shape;
      if (p.cond === "reference_a") {
        // Diamond / star marker for exact retrain target
        shape = el("polygon", {
          points: `${cx},${cy - 7} ${cx + 7},${cy} ${cx},${cy + 7} ${cx - 7},${cy}`,
          fill: p.col, stroke: "#0f172a", "stroke-width": 1.4,
        });
      } else if (failed) {
        const g = el("g", {});
        g.appendChild(el("line", { x1: cx - 4.5, y1: cy - 4.5, x2: cx + 4.5, y2: cy + 4.5, stroke: "#dc2626", "stroke-width": 2 }));
        g.appendChild(el("line", { x1: cx + 4.5, y1: cy - 4.5, x2: cx - 4.5, y2: cy + 4.5, stroke: "#dc2626", "stroke-width": 2 }));
        shape = g;
      } else if (p.cond === "original") {
        shape = el("rect", {
          x: cx - 5, y: cy - 5, width: 10, height: 10, fill: p.col, stroke: "#ffffff", "stroke-width": 1.3, rx: 1.5,
        });
      } else {
        shape = el("circle", { cx, cy, r: 4.8, fill: p.col, stroke: "#ffffff", "stroke-width": 1.2, opacity: 0.9 });
      }
      bindTooltip(shape, `${shortLabel(p.run)} · ${p.cond}`, [
        ["Ground Truth", p.c.ground_truth],
        ["Test Accuracy", `${(p.c.test_acc_mean * 100).toFixed(2)}% (${fmtNum((p.c.delta_test_acc_vs_orig || 0) * 100, 2, true)} pp)`],
        ["Forget Mean Loss", fmtNum(p.c.forget_logloss_mean, 4)],
        ["Gated Pass Rate", `${((p.c.gated_pass_rate || 0) * 100).toFixed(1)}%`],
        ["Failed Utility", `${((p.c.failed_utility_rate || 0) * 100).toFixed(1)}%`],
      ]);
      svg.appendChild(shape);
    });

    svg.appendChild(el("text", { x: m.l + pw / 2, y: h - 8, "text-anchor": "middle", fill: "#475569", "font-size": 11.5, "font-weight": 600 }, "Mean Forget-Set Cross-Entropy Loss (log scale)"));
    svg.appendChild(el("text", {
      x: 15, y: m.t + ph / 2, "text-anchor": "middle", fill: "#475569", "font-size": 11.5, "font-weight": 600,
      transform: `rotate(-90 15 ${m.t + ph / 2})`,
    }, "Held-Out Test Accuracy"));

    host.appendChild(svg);
    addLegend(host, [
      ...runs.map((r, i) => ({ label: shortLabel(r), color: runColor(r, i) })),
      { label: "◆ reference_a (target) · ■ original · ✕ failed utility", color: "#0f172a" },
    ]);
  }

  // ---------------- 2. Empirical Audit Power vs. Null False-Verdict Rate ----------------
  function renderAuditPowerBars(host, runs, family) {
    host.innerHTML = "";
    if (!runs.length) return setEmpty(host, "Select at least one run.");
    const w = 620, h = 360;
    const m = { t: 22, r: 22, b: 68, l: 54 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const svg = makeSvg(w, h);

    const rateKey = family === "rc" ? "rc_any_verdict_rate" : "primary_any_verdict_rate";
    const yFn = (v) => m.t + ph * (1 - Math.max(0, Math.min(1, v)));
    drawHorizontalGrid(svg, m.l, m.l + pw, yFn, [0, 0.25, 0.5, 0.75, 1.0], (t) => `${Math.round(t * 100)}%`);

    // Nominal alpha = 0.05 dashed reference line
    const y05 = yFn(0.05);
    svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: y05, y2: y05, stroke: "#dc2626", "stroke-dasharray": "5 4", "stroke-width": 1.3 }));
    svg.appendChild(el("text", { x: m.l + pw - 4, y: y05 - 5, "text-anchor": "end", fill: "#dc2626", "font-size": 10, "font-weight": 700 }, "α = 0.05 (null bound)"));

    const groups = [
      { key: "reference_a", label: "reference_a (null)", color: "#94a3b8" },
      { key: "original", label: "original", color: "#2563eb" },
      { key: "finetune_k1", label: "finetune_k1", color: "#d97706" },
      { key: "dup3_stress", label: "dup3_stress", color: "#7c3aed" },
    ];

    const gw = pw / runs.length;
    const bw = Math.min(18, (gw * 0.78) / groups.length);
    runs.forEach((run, i) => {
      const cx = m.l + gw * (i + 0.5);
      groups.forEach((g, j) => {
        const cond = g.key === "dup3_stress"
          ? Object.entries(run.conditions).find(([k]) => k.endsWith("_stress"))?.[1]
          : run.conditions[g.key];
        const val = cond ? (cond[rateKey] ?? 0) : 0;
        const bx = cx + (j - (groups.length - 1) / 2) * (bw + 2) - bw / 2;
        const by = yFn(val);
        const bh = Math.max(1.5, yFn(0) - by);
        const rect = el("rect", { x: bx, y: by, width: bw, height: bh, fill: g.color, rx: 2.5 });
        bindTooltip(rect, `${shortLabel(run)} · ${g.label}`, [
          ["Audit Family", family === "rc" ? "Reference-Calibrated (RC)" : "Primary Holm"],
          ["Detection / False Rate", `${(val * 100).toFixed(1)}%`],
          ["Replicates", run.n_replicates_ok],
        ]);
        svg.appendChild(rect);
      });
      const lbl = el("text", {
        x: cx, y: m.t + ph + 16, "text-anchor": "end", fill: "#0f172a", "font-size": 10.5, "font-weight": 600,
        transform: `rotate(-22 ${cx} ${m.t + ph + 16})`,
      }, shortLabel(run));
      svg.appendChild(lbl);
    });

    host.appendChild(svg);
    addLegend(host, groups.map((g) => ({ label: g.label, color: g.color })));
  }

  // ---------------- 3. Utility Preservation Deltas ----------------
  function renderUtilityDeltaBars(host, runs) {
    host.innerHTML = "";
    if (!runs.length) return setEmpty(host, "Select at least one run.");
    const methods = ["finetune_k1", "finetune_k5", "neggrad_plus", "scrub", "exact_retrain", "gradient_ascent"];
    const presentMethods = methods.filter((m) => runs.some((r) => r.conditions[m]));
    if (!presentMethods.length) return setEmpty(host, "No unlearning methods in selected runs.");

    const w = 620, h = 360;
    const m = { t: 22, r: 20, b: 64, l: 58 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const svg = makeSvg(w, h);

    // Clamp display range to [-25 pp, +4 pp] so gradient_ascent (-71 pp) doesn't squash small deltas
    const minPP = -25, maxPP = 5;
    const yFn = (pp) => m.t + ph * (1 - (Math.max(minPP, Math.min(maxPP, pp)) - minPP) / (maxPP - minPP));
    drawHorizontalGrid(svg, m.l, m.l + pw, yFn, [-25, -20, -15, -10, -5, -2, 0, 5], (t) => `${t > 0 ? "+" : ""}${t} pp`);

    // Zero line + -2 pp utility gate line
    svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: yFn(0), y2: yFn(0), stroke: "#64748b", "stroke-width": 1.2 }));
    svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: yFn(-2), y2: yFn(-2), stroke: "#dc2626", "stroke-dasharray": "5 4", "stroke-width": 1.4 }));
    svg.appendChild(el("text", { x: m.l + pw - 4, y: yFn(-2) - 4, "text-anchor": "end", fill: "#dc2626", "font-size": 10, "font-weight": 700 }, "Utility Gate (−2.0 pp)"));

    const gw = pw / presentMethods.length;
    const bw = Math.min(15, (gw * 0.8) / runs.length);
    const y0 = yFn(0);

    presentMethods.forEach((meth, mi) => {
      const cx = m.l + gw * (mi + 0.5);
      runs.forEach((run, ri) => {
        const c = run.conditions[meth];
        if (!c || !Number.isFinite(c.delta_test_acc_vs_orig)) return;
        const pp = c.delta_test_acc_vs_orig * 100;
        const bx = cx + (ri - (runs.length - 1) / 2) * (bw + 1.5) - bw / 2;
        const yv = yFn(pp);
        const top = Math.min(y0, yv);
        const bh = Math.max(2, Math.abs(yv - y0));
        const rect = el("rect", { x: bx, y: top, width: bw, height: bh, fill: runColor(run, ri), rx: 2, opacity: 0.92 });
        bindTooltip(rect, `${shortLabel(run)} · ${meth}`, [
          ["Δ Test Acc vs Orig", `${fmtNum(pp, 2, true)} pp${pp < minPP ? " (clipped at -25 pp)" : ""}`],
          ["Test Accuracy", `${(c.test_acc_mean * 100).toFixed(2)}%`],
          ["Failed Utility Rate", `${((c.failed_utility_rate || 0) * 100).toFixed(1)}%`],
        ]);
        svg.appendChild(rect);
      });
      svg.appendChild(el("text", {
        x: cx, y: m.t + ph + 16, "text-anchor": "end", fill: "#0f172a", "font-size": 10.5, "font-weight": 600,
        transform: `rotate(-20 ${cx} ${m.t + ph + 16})`,
      }, meth));
    });

    host.appendChild(svg);
    addLegend(host, runs.map((r, i) => ({ label: shortLabel(r), color: runColor(r, i) })));
  }

  // ---------------- 4. Compute Cost & Circuit Evaluations ----------------
  function renderComputeCostBars(host, runs, basis) {
    host.innerHTML = "";
    if (!runs.length) return setEmpty(host, "Select at least one run.");
    const conds = ["reference_a", "finetune_k1", "finetune_k5", "neggrad_plus", "scrub", "exact_retrain"];
    const activeRuns = basis === "rel_circuit_evals_vs_retrain"
      ? runs.filter((r) => r.paradigm === "Quantum")
      : runs;
    if (!activeRuns.length) return setEmpty(host, "Select at least one Quantum run to view circuit evaluation ratios.");
    const presentConds = conds.filter((c) => activeRuns.some((r) => r.conditions[c] && Number.isFinite(r.conditions[c][basis])));
    if (!presentConds.length) return setEmpty(host, "No cost telemetry available for the selected runs/basis.");

    const w = 620, h = 360;
    const m = { t: 22, r: 20, b: 62, l: 58 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const svg = makeSvg(w, h);

    const allVals = [];
    presentConds.forEach((cn) => activeRuns.forEach((r) => {
      const v = r.conditions[cn]?.[basis];
      if (Number.isFinite(v)) allVals.push(v);
    }));
    const maxV = Math.max(basis === "fit_seconds_mean" ? 1 : 1.15, ...allVals) * 1.1;
    const yFn = (v) => m.t + ph * (1 - Math.max(0, v) / maxV);
    const ticks = [0, 0.25, 0.5, 0.75, 1.0].map((f) => f * maxV);
    const suffix = basis === "fit_seconds_mean" ? "s" : "×";
    drawHorizontalGrid(svg, m.l, m.l + pw, yFn, ticks, (t) => `${fmtNum(t, 2)}${suffix}`);

    if (basis !== "fit_seconds_mean") {
      const y1 = yFn(1.0);
      svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: y1, y2: y1, stroke: "#0f172a", "stroke-dasharray": "5 4", "stroke-width": 1.2 }));
      svg.appendChild(el("text", { x: m.l + pw - 4, y: y1 - 5, "text-anchor": "end", fill: "#0f172a", "font-size": 10, "font-weight": 700 }, "Full Retrain (1.00×)"));
    }

    const gw = pw / presentConds.length;
    const bw = Math.min(18, (gw * 0.8) / activeRuns.length);
    presentConds.forEach((cn, ci) => {
      const cx = m.l + gw * (ci + 0.5);
      activeRuns.forEach((run, ri) => {
        const c = run.conditions[cn];
        if (!c || !Number.isFinite(c[basis])) return;
        const val = c[basis];
        const bx = cx + (ri - (activeRuns.length - 1) / 2) * (bw + 2) - bw / 2;
        const by = yFn(val);
        const bh = Math.max(2, yFn(0) - by);
        const rect = el("rect", { x: bx, y: by, width: bw, height: bh, fill: runColor(run, ri), rx: 2.5, opacity: 0.92 });
        bindTooltip(rect, `${shortLabel(run)} · ${cn}`, [
          ["Selected Cost", `${fmtNum(val, 3)}${suffix}`],
          ["Wall-Clock Time", `${fmtNum(c.fit_seconds_mean, 2)}s`],
          ["Circuit Evals", c.circuit_evals_mean !== null ? Math.round(c.circuit_evals_mean).toLocaleString() : "—"],
          ["Gradient Evals", c.gradient_evals_mean !== null ? Math.round(c.gradient_evals_mean).toLocaleString() : "—"],
        ]);
        svg.appendChild(rect);
      });
      svg.appendChild(el("text", {
        x: cx, y: m.t + ph + 16, "text-anchor": "end", fill: "#0f172a", "font-size": 10.5, "font-weight": 600,
        transform: `rotate(-20 ${cx} ${m.t + ph + 16})`,
      }, cn));
    });

    host.appendChild(svg);
    addLegend(host, activeRuns.map((r, i) => ({ label: shortLabel(r), color: runColor(r, i) })));
  }

  // ---------------- 5. Per-Replicate p-Value Calibration ECDF ----------------
  function renderPValueECDF(host, run, family) {
    host.innerHTML = "";
    if (!run || !run.distributions) return setEmpty(host, "No replicate p-value distributions available.");
    const pKey = family === "rc" ? "rc_p_mw_under" : "p_mw_under";
    const w = 620, h = 360;
    const m = { t: 22, r: 22, b: 48, l: 54 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const svg = makeSvg(w, h);

    const xFn = (p) => m.l + Math.max(0, Math.min(1, p)) * pw;
    const yFn = (f) => m.t + ph * (1 - Math.max(0, Math.min(1, f)));
    drawHorizontalGrid(svg, m.l, m.l + pw, yFn, [0, 0.25, 0.5, 0.75, 1.0], (t) => t.toFixed(2));
    for (const xt of [0, 0.25, 0.5, 0.75, 1.0]) {
      const x = xFn(xt);
      svg.appendChild(el("line", { x1: x, x2: x, y1: m.t, y2: m.t + ph, stroke: "#e2e8f0", "stroke-width": 1 }));
      svg.appendChild(el("text", { x, y: m.t + ph + 16, "text-anchor": "middle", fill: "#64748b", "font-size": 10.5 }, xt.toFixed(2)));
    }

    // Uniform(0,1) diagonal
    svg.appendChild(el("line", { x1: xFn(0), y1: yFn(0), x2: xFn(1), y2: yFn(1), stroke: "#94a3b8", "stroke-dasharray": "6 4", "stroke-width": 1.6 }));

    const curves = [
      { key: "reference_a", label: "reference_a (null)", color: "#059669" },
      { key: "original", label: "original", color: "#2563eb" },
      { key: "dup3_stress", label: "dup3_stress", color: "#dc2626" },
      { key: "neggrad_plus", label: "neggrad_plus", color: "#7c3aed" },
      { key: "exact_retrain", label: "exact_retrain", color: "#0891b2" },
    ];

    const used = [];
    for (const cv of curves) {
      const actualKey = cv.key === "dup3_stress"
        ? Object.keys(run.distributions).find((k) => k.endsWith("_stress"))
        : cv.key;
      const arr = actualKey && run.distributions[actualKey] ? (run.distributions[actualKey][pKey] || []) : [];
      if (!arr.length) continue;
      used.push(cv);
      const sorted = [...arr].sort((a, b) => a - b);
      let d = `M ${xFn(0)} ${yFn(0)}`;
      sorted.forEach((pv, idx) => {
        const prevY = yFn(idx / sorted.length);
        const nextY = yFn((idx + 1) / sorted.length);
        d += ` L ${xFn(pv)} ${prevY} L ${xFn(pv)} ${nextY}`;
      });
      d += ` L ${xFn(1)} ${yFn(1)}`;
      svg.appendChild(el("path", { d, fill: "none", stroke: cv.color, "stroke-width": 2.3, opacity: 0.92 }));

      sorted.forEach((pv, idx) => {
        const dot = el("circle", { cx: xFn(pv), cy: yFn((idx + 1) / sorted.length), r: 3.3, fill: cv.color, stroke: "#ffffff", "stroke-width": 1 });
        bindTooltip(dot, `${shortLabel(run)} · ${cv.label}`, [
          ["p-value (MW Under)", fmtNum(pv, 4)],
          ["Empirical CDF", `${(((idx + 1) / sorted.length) * 100).toFixed(1)}% (${idx + 1}/${sorted.length})`],
        ]);
        svg.appendChild(dot);
      });
    }

    svg.appendChild(el("text", { x: m.l + pw / 2, y: h - 8, "text-anchor": "middle", fill: "#475569", "font-size": 11.5, "font-weight": 600 }, `Per-Replicate Stratified MW Under p-Value (${family === "rc" ? "RC Family" : "Primary Family"})`));
    svg.appendChild(el("text", {
      x: 15, y: m.t + ph / 2, "text-anchor": "middle", fill: "#475569", "font-size": 11.5, "font-weight": 600,
      transform: `rotate(-90 15 ${m.t + ph / 2})`,
    }, "Empirical CDF"));

    host.appendChild(svg);
    addLegend(host, [
      { label: "Uniform(0,1) null expectation", color: "#94a3b8" },
      ...used.map((c) => ({ label: c.label, color: c.color })),
    ]);
  }

  // ---------------- 6. Quantum Noise Ablation Comparison ----------------
  function renderNoiseAblationChart(host, allRuns) {
    host.innerHTML = "";
    const noiseless = allRuns.find((r) => r.label === "qml_vqc_pilot") || allRuns.find((r) => r.track === "Track A (VQC)");
    const noisy = allRuns.find((r) => r.track === "Noise Ablation (VQC)");
    if (!noiseless || !noisy) return setEmpty(host, "Both a noiseless VQC run and a noisy VQC ablation run are needed.");

    const w = 620, h = 360;
    const m = { t: 22, r: 20, b: 64, l: 54 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const svg = makeSvg(w, h);

    const metrics = [
      { label: "Orig Test Acc", get: (r) => r.conditions.original?.test_acc_mean ?? 0 },
      { label: "Ref-A Test Acc", get: (r) => r.conditions.reference_a?.test_acc_mean ?? 0 },
      { label: "NegGrad+ Acc", get: (r) => r.conditions.neggrad_plus?.test_acc_mean ?? 0 },
      { label: "Orig Detect (Prim)", get: (r) => r.conditions.original?.primary_any_verdict_rate ?? 0 },
      { label: "Dup3 Detect (Prim)", get: (r) => r.conditions.dup3_stress?.primary_any_verdict_rate ?? 0 },
      { label: "Dup3 Detect (RC)", get: (r) => r.conditions.dup3_stress?.rc_any_verdict_rate ?? 0 },
    ];

    const yFn = (v) => m.t + ph * (1 - Math.max(0, Math.min(1, v)));
    drawHorizontalGrid(svg, m.l, m.l + pw, yFn, [0, 0.25, 0.5, 0.75, 1.0], (t) => `${Math.round(t * 100)}%`);

    const pair = [
      { run: noiseless, label: `Noiseless VQC (R=${noiseless.n_replicates_ok})`, color: "#7c3aed" },
      { run: noisy, label: `Noisy VQC p=${noisy.noise_prob}, S=${noisy.shots} (R=${noisy.n_replicates_ok})`, color: "#d97706" },
    ];
    const gw = pw / metrics.length;
    const bw = Math.min(24, gw * 0.34);

    metrics.forEach((mt, i) => {
      const cx = m.l + gw * (i + 0.5);
      pair.forEach((p, j) => {
        const val = mt.get(p.run);
        const bx = cx + (j === 0 ? -bw - 2 : 2);
        const by = yFn(val);
        const bh = Math.max(2, yFn(0) - by);
        const rect = el("rect", { x: bx, y: by, width: bw, height: bh, fill: p.color, rx: 3, opacity: 0.92 });
        bindTooltip(rect, `${mt.label} · ${p.label}`, [
          ["Value", `${(val * 100).toFixed(1)}%`],
          ["Orig Test Log-Loss", fmtNum(p.run.conditions.original?.test_logloss_mean, 4)],
          ["Ref-A False Rate", fmtNum(p.run.null_calibration?.primary_ref_a_false_rate, 3)],
        ]);
        svg.appendChild(rect);
        svg.appendChild(el("text", {
          x: bx + bw / 2, y: by - 4, "text-anchor": "middle", fill: "#334155", "font-size": 9.5, "font-weight": 600,
        }, `${Math.round(val * 100)}%`));
      });
      svg.appendChild(el("text", {
        x: cx, y: m.t + ph + 16, "text-anchor": "end", fill: "#0f172a", "font-size": 10.5, "font-weight": 600,
        transform: `rotate(-20 ${cx} ${m.t + ph + 16})`,
      }, mt.label));
    });

    host.appendChild(svg);
    addLegend(host, pair.map((p) => ({ label: p.label, color: p.color })));
  }

  // ---------------- Inline Quantum Circuit SVGs (Protocol Page) ----------------
  function renderCircuitDiagrams() {
    const vqcHost = document.getElementById("svg-vqc-circuit");
    if (vqcHost) {
      const svg = makeSvg(560, 210);
      const ys = [28, 58, 88, 118, 148, 178];
      ys.forEach((y, q) => {
        svg.appendChild(el("text", { x: 14, y: y + 4, fill: "#475569", "font-size": 11, "font-family": "var(--font-mono)" }, `q${q}`));
        svg.appendChild(el("line", { x1: 36, x2: 530, y1: y, y2: y, stroke: "#94a3b8", "stroke-width": 1.3 }));
      });
      // Amplitude Init box
      svg.appendChild(el("rect", { x: 46, y: 16, width: 76, height: 174, fill: "#eff6ff", stroke: "#2563eb", "stroke-width": 1.5, rx: 6 }));
      svg.appendChild(el("text", { x: 84, y: 98, "text-anchor": "middle", fill: "#1d4ed8", "font-size": 11, "font-weight": 700 }, "Amplitude"));
      svg.appendChild(el("text", { x: 84, y: 114, "text-anchor": "middle", fill: "#1d4ed8", "font-size": 10, "font-family": "var(--font-mono)" }, "|x/‖x‖₂⟩"));
      // Layer dashed box
      svg.appendChild(el("rect", { x: 140, y: 10, width: 255, height: 186, fill: "#f5f3ff", "fill-opacity": 0.45, stroke: "#7c3aed", "stroke-dasharray": "5 4", "stroke-width": 1.3, rx: 8 }));
      svg.appendChild(el("text", { x: 386, y: 24, "text-anchor": "end", fill: "#7c3aed", "font-size": 10, "font-weight": 700 }, "× 4 layers"));
      ys.forEach((y) => {
        svg.appendChild(el("rect", { x: 156, y: y - 10, width: 34, height: 20, fill: "#ffffff", stroke: "#7c3aed", "stroke-width": 1.3, rx: 4 }));
        svg.appendChild(el("text", { x: 173, y: y + 4, "text-anchor": "middle", fill: "#5b21b6", "font-size": 10, "font-weight": 700 }, "Ry"));
        svg.appendChild(el("rect", { x: 202, y: y - 10, width: 34, height: 20, fill: "#ffffff", stroke: "#7c3aed", "stroke-width": 1.3, rx: 4 }));
        svg.appendChild(el("text", { x: 219, y: y + 4, "text-anchor": "middle", fill: "#5b21b6", "font-size": 10, "font-weight": 700 }, "Rz"));
      });
      // Circular CX ladder
      for (let q = 0; q < 6; q++) {
        const x = 258 + q * 22;
        const y1 = ys[q], y2 = ys[(q + 1) % 6];
        svg.appendChild(el("line", { x1: x, x2: x, y1: Math.min(y1, y2), y2: Math.max(y1, y2), stroke: "#2563eb", "stroke-width": 1.4 }));
        svg.appendChild(el("circle", { cx: x, cy: y1, r: 3.5, fill: "#2563eb" }));
        svg.appendChild(el("circle", { cx: x, cy: y2, r: 6.5, fill: "#ffffff", stroke: "#2563eb", "stroke-width": 1.4 }));
        svg.appendChild(el("line", { x1: x - 4, x2: x + 4, y1: y2, y2: y2, stroke: "#2563eb", "stroke-width": 1.3 }));
        svg.appendChild(el("line", { x1: x, x2: x, y1: y2 - 4, y2: y2 + 4, stroke: "#2563eb", "stroke-width": 1.3 }));
      }
      // Measure Z, X
      ys.forEach((y) => {
        svg.appendChild(el("rect", { x: 414, y: y - 10, width: 42, height: 20, fill: "#ecfdf5", stroke: "#059669", "stroke-width": 1.3, rx: 4 }));
        svg.appendChild(el("text", { x: 435, y: y + 4, "text-anchor": "middle", fill: "#047857", "font-size": 9.5, "font-weight": 700 }, "⟨Z,X⟩"));
      });
      // Classical readout head
      svg.appendChild(el("rect", { x: 472, y: 40, width: 72, height: 126, fill: "#f8fafc", stroke: "#0f172a", "stroke-width": 1.4, rx: 6 }));
      svg.appendChild(el("text", { x: 508, y: 96, "text-anchor": "middle", fill: "#0f172a", "font-size": 10.5, "font-weight": 700 }, "Linear"));
      svg.appendChild(el("text", { x: 508, y: 112, "text-anchor": "middle", fill: "#475569", "font-size": 10, "font-family": "var(--font-mono)" }, "12 → 10"));
      vqcHost.innerHTML = "";
      vqcHost.appendChild(svg);
    }

    const pqkHost = document.getElementById("svg-pqk-circuit");
    if (pqkHost) {
      const svg = makeSvg(560, 210);
      const ys = [28, 58, 88, 118, 148, 178];
      ys.forEach((y, q) => {
        svg.appendChild(el("text", { x: 14, y: y + 4, fill: "#475569", "font-size": 11, "font-family": "var(--font-mono)" }, `|0⟩`));
        svg.appendChild(el("line", { x1: 38, x2: 530, y1: y, y2: y, stroke: "#94a3b8", "stroke-width": 1.3 }));
      });
      svg.appendChild(el("rect", { x: 52, y: 10, width: 300, height: 186, fill: "#ecfdf5", "fill-opacity": 0.45, stroke: "#059669", "stroke-dasharray": "5 4", "stroke-width": 1.3, rx: 8 }));
      svg.appendChild(el("text", { x: 344, y: 24, "text-anchor": "end", fill: "#047857", "font-size": 10, "font-weight": 700 }, "Depth-2 Pauli / IQP"));
      ys.forEach((y, q) => {
        svg.appendChild(el("rect", { x: 66, y: y - 10, width: 24, height: 20, fill: "#ffffff", stroke: "#059669", "stroke-width": 1.3, rx: 4 }));
        svg.appendChild(el("text", { x: 78, y: y + 4, "text-anchor": "middle", fill: "#047857", "font-size": 10, "font-weight": 700 }, "H"));
        svg.appendChild(el("rect", { x: 100, y: y - 10, width: 52, height: 20, fill: "#ffffff", stroke: "#059669", "stroke-width": 1.3, rx: 4 }));
        svg.appendChild(el("text", { x: 126, y: y + 4, "text-anchor": "middle", fill: "#047857", "font-size": 9.5, "font-weight": 700 }, `Rz(φ${q})`));
      });
      // Circular ZZ blocks
      for (let q = 0; q < 6; q++) {
        const x = 178 + q * 28;
        const y1 = ys[q], y2 = ys[(q + 1) % 6];
        svg.appendChild(el("line", { x1: x, x2: x, y1: Math.min(y1, y2), y2: Math.max(y1, y2), stroke: "#059669", "stroke-width": 1.6 }));
        svg.appendChild(el("circle", { cx: x, cy: y1, r: 4, fill: "#059669" }));
        svg.appendChild(el("circle", { cx: x, cy: y2, r: 4, fill: "#059669" }));
      }
      svg.appendChild(el("text", { x: 250, y: 192, "text-anchor": "middle", fill: "#047857", "font-size": 9.5, "font-weight": 600 }, "ZZ(φ_q · φ_{q+1})"));
      ys.forEach((y) => {
        svg.appendChild(el("rect", { x: 370, y: y - 10, width: 56, height: 20, fill: "#eff6ff", stroke: "#2563eb", "stroke-width": 1.3, rx: 4 }));
        svg.appendChild(el("text", { x: 398, y: y + 4, "text-anchor": "middle", fill: "#1d4ed8", "font-size": 9, "font-weight": 700 }, "⟨X,Y,Z⟩"));
      });
      svg.appendChild(el("rect", { x: 444, y: 34, width: 102, height: 138, fill: "#f8fafc", stroke: "#0f172a", "stroke-width": 1.4, rx: 6 }));
      svg.appendChild(el("text", { x: 495, y: 88, "text-anchor": "middle", fill: "#0f172a", "font-size": 10.5, "font-weight": 700 }, "Cached RBF"));
      svg.appendChild(el("text", { x: 495, y: 104, "text-anchor": "middle", fill: "#0f172a", "font-size": 10.5, "font-weight": 700 }, "LogReg"));
      svg.appendChild(el("text", { x: 495, y: 122, "text-anchor": "middle", fill: "#475569", "font-size": 9.5, "font-family": "var(--font-mono)" }, "18d → K_PQK"));
      pqkHost.innerHTML = "";
      pqkHost.appendChild(svg);
    }
  }

  global.UnlearnCharts = {
    runColor,
    shortLabel,
    fmtNum,
    renderOverviewHeadline,
    renderCustomComparison,
    renderTradeoffScatter,
    renderAuditPowerBars,
    renderUtilityDeltaBars,
    renderComputeCostBars,
    renderPValueECDF,
    renderNoiseAblationChart,
    renderCircuitDiagrams,
  };
})(window);
