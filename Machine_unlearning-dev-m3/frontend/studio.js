/* Interactive "Right to be Forgotten" Unlearning Studio controller (Classical ML vs. CUDA-Q) */
(function (global) {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";

  const studio = {
    online: false,
    erasureMode: "samples", // "samples" | "class"
    method: "neggrad_plus",
    quantumMode: "noiseless", // "noiseless" | "noisy"
    digitFilter: "all",
    samples: [],
    classCounts: {},
    selectedSampleIds: new Set(),
    selectedClass: null,
    lastReceipt: null,
    busy: false,
    padPixels: new Float64Array(64),
    padTool: "draw", // "draw" | "erase"
    padDrawing: false,
    padDebounce: null,
  };

  function el(tag, attrs = {}, text = null) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) n.setAttribute(k, String(v));
    }
    if (text !== null) n.textContent = text;
    return n;
  }

  function renderDigitCanvas(canvas, pixels) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    const cellW = w / 8, cellH = h / 8;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const v = Math.max(0, Math.min(16, Number(pixels[r * 8 + c] || 0)));
        // Light-mode ink-on-paper grayscale (0 = white paper, 16 = deep slate ink)
        const shade = Math.round(255 - (v / 16) * 238);
        ctx.fillStyle = `rgb(${shade}, ${shade}, ${Math.min(255, shade + 6)})`;
        ctx.fillRect(c * cellW, r * cellH, Math.ceil(cellW), Math.ceil(cellH));
      }
    }
  }

  function renderDrawablePad() {
    const canvas = document.getElementById("digit-pad");
    if (!canvas) return;
    renderDigitCanvas(canvas, studio.padPixels);
    // Crisp 8x8 subtle grid overlay
    const ctx = canvas.getContext("2d");
    ctx.strokeStyle = "rgba(148, 163, 184, 0.32)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 8; i++) {
      const p = (i * canvas.width) / 8;
      ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, canvas.height); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(canvas.width, p); ctx.stroke();
    }
  }

  async function apiFetch(path, options = {}) {
    const res = await fetch(path, {
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function refreshSamples() {
    const offlineBanner = document.getElementById("studio-offline-banner");
    if (!window.location.protocol.startsWith("http")) {
      studio.online = false;
      if (offlineBanner) offlineBanner.hidden = false;
      return;
    }
    try {
      const data = await apiFetch(`/api/samples?quantum_mode=${encodeURIComponent(studio.quantumMode)}`);
      studio.online = true;
      if (offlineBanner) offlineBanner.hidden = true;
      studio.samples = data.samples || [];
      studio.classCounts = data.class_train_counts || {};
      updateBackendPill(data.quantum_meta);
      renderDigitFilterBar();
      renderSampleGrid();
      renderClassGrid();
      updateForgetQueueUI();

      // Seed the 8x8 drawable pad once with sample 0 so live predictions appear immediately
      if (studio.padPixels.every((v) => v === 0) && studio.samples.length) {
        loadPixelsIntoPad(studio.samples[0].pixels, `Sample #${studio.samples[0].sample_id} (true digit ${studio.samples[0].true_label})`);
      }
    } catch (err) {
      studio.online = false;
      if (offlineBanner) offlineBanner.hidden = false;
      console.warn("Studio API unavailable:", err);
    }
  }

  function updateBackendPill(meta) {
    const pill = document.getElementById("studio-backend-pill");
    if (!pill || !meta) return;
    const isNoisy = (meta.noise_prob || 0) > 0;
    pill.className = "badge " + (isNoisy ? "badge-noise" : "badge-quantum");
    const target = meta.cudaq_target || "qpp-cpu";
    const engine = meta.backend_used === "cudaq" ? "CUDA-Q" : "CUDA-Q / local_sim";
    pill.textContent = isNoisy
      ? `${engine} · ${target} (p=${meta.noise_prob}, S=${meta.shots})`
      : `${engine} · ${target} (${meta.n_qubits}q, ${meta.n_trainable_params}p)`;
  }

  // ---------------- Left Panel: Data & Forget-Set Inspector ----------------
  function renderDigitFilterBar() {
    const host = document.getElementById("studio-digit-filters");
    if (!host) return;
    const items = ["all", 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    host.innerHTML = "";
    items.forEach((d) => {
      const btn = document.createElement("button");
      btn.className = "digit-pill" + (String(studio.digitFilter) === String(d) ? " active" : "");
      btn.textContent = d === "all" ? "All" : String(d);
      btn.addEventListener("click", () => {
        studio.digitFilter = d;
        renderDigitFilterBar();
        renderSampleGrid();
      });
      host.appendChild(btn);
    });
  }

  function renderSampleGrid() {
    const grid = document.getElementById("sample-tile-grid");
    if (!grid) return;
    grid.innerHTML = "";
    const filtered = studio.samples.filter((s) =>
      studio.digitFilter === "all" ? true : s.true_label === Number(studio.digitFilter)
    );
    filtered.forEach((s) => {
      const sel = studio.selectedSampleIds.has(s.sample_id);
      const card = document.createElement("div");
      card.className = "sample-tile" + (sel ? " selected" : "") + (s.erased ? " erased" : "");
      card.dataset.sampleId = s.sample_id;

      const cvs = document.createElement("canvas");
      cvs.width = 48;
      cvs.height = 48;
      renderDigitCanvas(cvs, s.pixels);
      card.appendChild(cvs);

      if (sel) {
        const chk = document.createElement("span");
        chk.className = "tile-check";
        chk.textContent = "✓";
        card.appendChild(chk);
      }
      if (s.erased) {
        const tag = document.createElement("span");
        tag.className = "tile-erased-tag";
        tag.textContent = "ERASED";
        card.appendChild(tag);
      }

      const meta = document.createElement("div");
      meta.className = "tile-meta";
      meta.textContent = `#${s.sample_id} · y=${s.true_label}`;
      card.appendChild(meta);

      const confs = document.createElement("div");
      confs.className = "tile-confs";
      confs.innerHTML = `<span class="conf-c">C:${Math.round(s.classical_true_conf * 100)}%</span><span class="conf-q">Q:${Math.round(s.quantum_true_conf * 100)}%</span>`;
      card.appendChild(confs);

      card.addEventListener("click", () => {
        if (studio.selectedSampleIds.has(s.sample_id)) studio.selectedSampleIds.delete(s.sample_id);
        else studio.selectedSampleIds.add(s.sample_id);
        renderSampleGrid();
        updateForgetQueueUI();
      });
      card.addEventListener("dblclick", () => {
        loadPixelsIntoPad(s.pixels, `Sample #${s.sample_id} (true digit ${s.true_label})`);
      });

      grid.appendChild(card);
    });
  }

  function renderClassGrid() {
    const grid = document.getElementById("class-tile-grid");
    if (!grid) return;
    grid.innerHTML = "";
    for (let d = 0; d < 10; d++) {
      const repSample = studio.samples.find((s) => s.true_label === d);
      const sel = studio.selectedClass === d;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "class-tile" + (sel ? " selected" : "");
      btn.dataset.digitClass = d;

      const cvs = document.createElement("canvas");
      cvs.width = 40;
      cvs.height = 40;
      if (repSample) renderDigitCanvas(cvs, repSample.pixels);
      btn.appendChild(cvs);

      const txt = document.createElement("div");
      const cnt = studio.classCounts[String(d)] || 0;
      txt.innerHTML = `<div class="class-tile-title">Digit ${d}</div><div class="class-tile-sub">${cnt} train records</div>`;
      btn.appendChild(txt);

      btn.addEventListener("click", () => {
        studio.selectedClass = studio.selectedClass === d ? null : d;
        renderClassGrid();
        updateForgetQueueUI();
      });
      grid.appendChild(btn);
    }
  }

  function updateForgetQueueUI() {
    const countBadge = document.getElementById("queue-count-badge");
    const summary = document.getElementById("forget-queue-summary");
    const chips = document.getElementById("forget-queue-chips");
    const execBtn = document.getElementById("btn-execute-unlearn");

    if (studio.erasureMode === "samples") {
      const ids = Array.from(studio.selectedSampleIds).sort((a, b) => a - b);
      if (countBadge) countBadge.textContent = `${ids.length} selected`;
      summary.textContent = ids.length ? `${ids.length} individual record(s) queued` : "No records queued";
      chips.innerHTML = "";
      ids.forEach((id) => {
        const s = studio.samples.find((x) => x.sample_id === id);
        const chip = document.createElement("span");
        chip.className = "queue-chip";
        chip.title = "Click to remove from queue";
        chip.textContent = `#${id} (y=${s ? s.true_label : "?"}) ×`;
        chip.addEventListener("click", () => {
          studio.selectedSampleIds.delete(id);
          renderSampleGrid();
          updateForgetQueueUI();
        });
        chips.appendChild(chip);
      });
      execBtn.disabled = !studio.online || studio.busy || ids.length === 0;
    } else {
      const tc = studio.selectedClass;
      const cnt = tc !== null ? (studio.classCounts[String(tc)] || 0) : 0;
      summary.textContent = tc !== null ? `Class ${tc} (${cnt} train records)` : "Select a digit class (0–9)";
      chips.innerHTML = tc !== null
        ? `<span class="queue-chip">Entire Digit Class ${tc} (${cnt} samples)</span>`
        : "";
      execBtn.disabled = !studio.online || studio.busy || tc === null;
    }
  }

  // ---------------- Center Panel: Execution & Before/After Charts ----------------
  function setProgressStep(stepNum) {
    const wrap = document.getElementById("studio-progress");
    if (stepNum <= 0) {
      wrap.hidden = true;
      return;
    }
    wrap.hidden = false;
    wrap.querySelectorAll(".step-item").forEach((item) => {
      const n = Number(item.dataset.step);
      item.classList.toggle("done", n < stepNum);
      item.classList.toggle("active", n === stepNum);
    });
  }

  async function executeUnlearning() {
    if (studio.busy || !studio.online) return;
    const errBox = document.getElementById("studio-error-box");
    errBox.hidden = true;
    studio.busy = true;
    updateForgetQueueUI();

    const payload = {
      method: studio.method,
      quantum_mode: studio.quantumMode,
    };
    if (studio.erasureMode === "class") {
      payload.target_class = studio.selectedClass;
    } else {
      payload.sample_ids = Array.from(studio.selectedSampleIds).sort((a, b) => a - b);
    }

    setProgressStep(1);
    const t2 = setTimeout(() => setProgressStep(2), 350);
    const t3 = setTimeout(() => setProgressStep(3), 1200);
    const t4 = setTimeout(() => setProgressStep(4), 3200);

    try {
      const receipt = await apiFetch("/api/unlearn", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      clearTimeout(t2); clearTimeout(t3); clearTimeout(t4);
      setProgressStep(5);
      studio.lastReceipt = receipt;

      renderImpactResults(receipt);
      renderComplianceCertificates(receipt);
      await refreshSamples();

      // Auto-load the first forgotten sample into the live 8x8 sandbox so user sees immediate post-unlearn inference
      if (receipt.per_sample_impact && receipt.per_sample_impact.length) {
        const first = receipt.per_sample_impact[0];
        loadPixelsIntoPad(first.pixels, `Forgotten Sample #${first.sample_id} (true digit ${first.true_label})`);
      } else {
        await runPadPredict();
      }
      setTimeout(() => setProgressStep(0), 900);
    } catch (err) {
      clearTimeout(t2); clearTimeout(t3); clearTimeout(t4);
      setProgressStep(0);
      errBox.textContent = `Unlearning failed: ${err.message}`;
      errBox.hidden = false;
    } finally {
      studio.busy = false;
      updateForgetQueueUI();
    }
  }

  async function resetBaselines() {
    if (studio.busy || !studio.online) return;
    studio.busy = true;
    updateForgetQueueUI();
    try {
      await apiFetch("/api/reset", {
        method: "POST",
        body: JSON.stringify({ quantum_mode: studio.quantumMode }),
      });
      studio.selectedSampleIds.clear();
      studio.selectedClass = null;
      studio.lastReceipt = null;
      document.getElementById("impact-empty").hidden = false;
      document.getElementById("impact-results").hidden = true;
      document.getElementById("cert-empty").hidden = false;
      document.getElementById("cert-results").hidden = true;
      document.getElementById("impact-mode-pill").textContent = "Baseline State";
      document.getElementById("impact-mode-pill").className = "badge badge-neutral";
      document.getElementById("studio-error-box").hidden = true;
      await refreshSamples();
      await runPadPredict();
    } finally {
      studio.busy = false;
      updateForgetQueueUI();
    }
  }

  function renderImpactResults(receipt) {
    document.getElementById("impact-empty").hidden = true;
    document.getElementById("impact-results").hidden = false;

    const req = receipt.request;
    const modePill = document.getElementById("impact-mode-pill");
    modePill.className = "badge badge-quantum";
    modePill.textContent = req.erasure_mode === "class"
      ? `Erased Digit ${req.target_class} (${req.n_forgotten} records) · ${req.method}`
      : `Erased ${req.n_forgotten} Sample(s) · ${req.method}`;

    const cls = receipt.classical;
    const qml = receipt.quantum;

    // Retained Utility Gauges
    const gaugeHost = document.getElementById("utility-gauges");
    const fmtDelta = (d) => {
      const pp = d * 100;
      const clsName = pp < -2.0 ? "delta-neg" : "delta-pos";
      return `<span class="${clsName}">${pp >= 0 ? "+" : ""}${pp.toFixed(2)} pp</span>`;
    };
    gaugeHost.innerHTML = `
      <div class="gauge-box">
        <div class="g-lbl">Classical Retained Test</div>
        <div class="g-val">${(cls.utility.test_acc_after * 100).toFixed(1)}%</div>
        <div class="g-sub">${fmtDelta(cls.utility.delta_test_acc)} vs baseline</div>
      </div>
      <div class="gauge-box">
        <div class="g-lbl">Classical Retain Acc</div>
        <div class="g-val">${(cls.utility.retain_acc_after * 100).toFixed(1)}%</div>
        <div class="g-sub">${fmtDelta(cls.utility.delta_retain_acc)} vs baseline</div>
      </div>
      <div class="gauge-box">
        <div class="g-lbl">CUDA-Q Retained Test</div>
        <div class="g-val">${(qml.utility.test_acc_after * 100).toFixed(1)}%</div>
        <div class="g-sub">${fmtDelta(qml.utility.delta_test_acc)} vs baseline</div>
      </div>
      <div class="gauge-box">
        <div class="g-lbl">CUDA-Q Retain Acc</div>
        <div class="g-val">${(qml.utility.retain_acc_after * 100).toFixed(1)}%</div>
        <div class="g-sub">${fmtDelta(qml.utility.delta_retain_acc)} vs baseline</div>
      </div>
    `;

    // Chart A: True-Label Confidence Before -> After vs Ref
    renderConfDropSvg(document.getElementById("chart-studio-conf"), cls.erasure_impact, qml.erasure_impact);
    // Chart B: 10-class mean probability shift
    renderDistShiftSvg(document.getElementById("chart-studio-dist"), cls.erasure_impact, qml.erasure_impact, req.target_class);

    // Per-sample mini strip
    const strip = document.getElementById("impact-sample-strip");
    strip.innerHTML = "";
    (receipt.per_sample_impact || []).slice(0, 6).forEach((item) => {
      const card = document.createElement("div");
      card.className = "impact-mini-card";
      card.title = `Click to load #${item.sample_id} into Live Sandbox`;
      const cvs = document.createElement("canvas");
      cvs.width = 40; cvs.height = 40;
      renderDigitCanvas(cvs, item.pixels);
      card.appendChild(cvs);
      const d = document.createElement("div");
      d.className = "impact-mini-delta";
      d.innerHTML =
        `<strong>#${item.sample_id} (y=${item.true_label})</strong><br>` +
        `<span style="color:#2563eb">C:${Math.round(item.classical_before * 100)}→${Math.round(item.classical_after * 100)}%</span><br>` +
        `<span style="color:#7c3aed">Q:${Math.round(item.quantum_before * 100)}→${Math.round(item.quantum_after * 100)}%</span>`;
      card.appendChild(d);
      card.addEventListener("click", () => {
        loadPixelsIntoPad(item.pixels, `Forgotten Sample #${item.sample_id} (true digit ${item.true_label})`);
      });
      strip.appendChild(card);
    });
  }

  function renderConfDropSvg(host, clsImp, qmlImp) {
    host.innerHTML = "";
    const w = 310, h = 195;
    const m = { t: 18, r: 12, b: 36, l: 38 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, xmlns: NS });
    svg.appendChild(el("rect", { x: 0, y: 0, width: w, height: h, fill: "#f8fafc", rx: 8, stroke: "#e2e8f0" }));

    const yFn = (v) => m.t + ph * (1 - Math.max(0, Math.min(1, v)));
    for (const t of [0, 0.5, 1]) {
      const y = yFn(t);
      svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: "#e2e8f0" }));
      svg.appendChild(el("text", { x: m.l - 5, y: y + 3.5, "text-anchor": "end", fill: "#64748b", "font-size": 9.5 }, `${Math.round(t * 100)}%`));
    }

    const groups = [
      { label: "Classical MLP", vals: [clsImp.true_conf_before, clsImp.true_conf_after, clsImp.true_conf_ref], colors: ["#93c5fd", "#2563eb", "#0f172a"] },
      { label: "CUDA-Q VQC", vals: [qmlImp.true_conf_before, qmlImp.true_conf_after, qmlImp.true_conf_ref], colors: ["#c4b5fd", "#7c3aed", "#0f172a"] },
    ];
    const gw = pw / 2, bw = 24;
    groups.forEach((g, gi) => {
      const cx = m.l + gw * (gi + 0.5);
      g.vals.forEach((v, bi) => {
        const bx = cx + (bi - 1) * (bw + 4) - bw / 2;
        const by = yFn(v);
        const bh = Math.max(2, yFn(0) - by);
        svg.appendChild(el("rect", { x: bx, y: by, width: bw, height: bh, fill: g.colors[bi], rx: 3 }));
        svg.appendChild(el("text", { x: bx + bw / 2, y: by - 4, "text-anchor": "middle", fill: "#334155", "font-size": 9, "font-weight": 700 }, `${Math.round(v * 100)}%`));
      });
      svg.appendChild(el("text", { x: cx, y: m.t + ph + 16, "text-anchor": "middle", fill: "#0f172a", "font-size": 10.5, "font-weight": 700 }, g.label));
    });
    svg.appendChild(el("text", { x: m.l + pw / 2, y: h - 5, "text-anchor": "middle", fill: "#64748b", "font-size": 9 }, "Light: Before · Solid: After Unlearning · Dark: Retrain Gold"));
    host.appendChild(svg);
  }

  function renderDistShiftSvg(host, clsImp, qmlImp, targetClass) {
    host.innerHTML = "";
    const w = 310, h = 195;
    const m = { t: 18, r: 10, b: 36, l: 34 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, xmlns: NS });
    svg.appendChild(el("rect", { x: 0, y: 0, width: w, height: h, fill: "#f8fafc", rx: 8, stroke: "#e2e8f0" }));

    const maxP = Math.max(0.25, ...clsImp.mean_probs_after, ...qmlImp.mean_probs_after, ...clsImp.mean_probs_before);
    const yFn = (v) => m.t + ph * (1 - Math.max(0, v) / maxP);
    for (const f of [0, 0.5, 1]) {
      const y = yFn(f * maxP);
      svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: "#e2e8f0" }));
      svg.appendChild(el("text", { x: m.l - 4, y: y + 3, "text-anchor": "end", fill: "#64748b", "font-size": 9 }, `${Math.round(f * maxP * 100)}%`));
    }

    const gw = pw / 10, bw = 8;
    for (let d = 0; d < 10; d++) {
      const cx = m.l + gw * (d + 0.5);
      if (targetClass === d) {
        svg.appendChild(el("rect", { x: cx - gw * 0.45, y: m.t, width: gw * 0.9, height: ph, fill: "#fee2e2", rx: 3 }));
      }
      const vc = clsImp.mean_probs_after[d] || 0;
      const vq = qmlImp.mean_probs_after[d] || 0;
      svg.appendChild(el("rect", { x: cx - bw - 1, y: yFn(vc), width: bw, height: Math.max(1.5, yFn(0) - yFn(vc)), fill: "#2563eb", rx: 1.5 }));
      svg.appendChild(el("rect", { x: cx + 1, y: yFn(vq), width: bw, height: Math.max(1.5, yFn(0) - yFn(vq)), fill: "#7c3aed", rx: 1.5 }));
      svg.appendChild(el("text", { x: cx, y: m.t + ph + 14, "text-anchor": "middle", fill: targetClass === d ? "#dc2626" : "#475569", "font-size": 10, "font-weight": targetClass === d ? 800 : 600 }, String(d)));
    }
    svg.appendChild(el("text", { x: m.l + pw / 2, y: h - 5, "text-anchor": "middle", fill: "#64748b", "font-size": 9 }, "Blue: Classical After · Violet: CUDA-Q After (post-erasure mean probs)"));
    host.appendChild(svg);
  }

  // ---------------- Right Panel: Compliance Certificates ----------------
  function renderComplianceCertificates(receipt) {
    document.getElementById("cert-empty").hidden = true;
    document.getElementById("cert-results").hidden = false;
    document.getElementById("cert-receipt-id").textContent = receipt.receipt_id;

    renderSingleCert(document.getElementById("cert-classical-card"), "Classical ML (MLP)", "badge-classical", receipt.classical, false);
    renderSingleCert(document.getElementById("cert-quantum-card"), "Quantum ML (CUDA-Q VQC)", "badge-quantum", receipt.quantum, true);
  }

  function renderSingleCert(host, title, badgeCls, data, isQuantum) {
    const pass = data.audit.compliance === "PASS";
    host.className = "compliance-card " + (pass ? "pass" : "fail");
    const pval = Math.max(0, Math.min(1, Number(data.audit.p_value || 0)));
    const pinLeft = Math.max(1.5, Math.min(98.5, pval * 100));
    const compute = data.compute;
    const dist = data.distance_to_retrained;

    const extraQuantum = isQuantum
      ? `<div class="comp-kv"><div class="k">Circuit / Grad Evals</div><div class="v">${(compute.circuit_evals || 0).toLocaleString()} / ${(compute.gradient_evals || 0).toLocaleString()}</div></div>`
      : `<div class="comp-kv"><div class="k">Agreement vs Retrain</div><div class="v">${(dist.prediction_agreement * 100).toFixed(1)}%</div></div>`;

    host.innerHTML = `
      <div class="comp-head">
        <div>
          <span class="badge ${badgeCls}">${title}</span>
          <div class="muted" style="font-size:11px; margin-top:4px;"><code>${data.audit.verdict}</code></div>
        </div>
        <span class="verdict-stamp ${pass ? "pass" : "fail"}">${pass ? "✓ AUDIT PASSED" : "✕ AUDIT FAILED"}</span>
      </div>
      <p class="comp-reason">${data.audit.reason}</p>
      <div class="pval-bar-wrap">
        <div class="pval-bar-head">
          <span>Audit p-value: <code>${pval.toFixed(4)}</code></span>
          <span>Threshold α = 0.05</span>
        </div>
        <div class="pval-track" title="Red zone = reject H0 (p <= 0.05); Green zone = indistinguishable at alpha=0.05">
          <div class="pval-reject-zone"></div>
          <div class="pval-pin" style="left:${pinLeft}%"></div>
        </div>
      </div>
      <div class="comp-metrics">
        <div class="comp-kv"><div class="k">TV Dist to Retrain</div><div class="v">${dist.mean_tv_distance.toFixed(4)}</div></div>
        <div class="comp-kv"><div class="k">|Δ Loss| vs Retrain</div><div class="v">${dist.mean_abs_loss_diff.toFixed(4)}</div></div>
        <div class="comp-kv"><div class="k">Unlearn / Retrain</div><div class="v">${compute.unlearn_seconds.toFixed(2)}s / ${compute.full_retrain_seconds.toFixed(2)}s</div></div>
        <div class="comp-kv"><div class="k">Speedup Factor</div><div class="v" style="color:#059669">${compute.speedup_factor.toFixed(2)}×</div></div>
        ${extraQuantum}
        <div class="comp-kv"><div class="k">Test Stat (Effect)</div><div class="v">${Number(data.audit.test_statistic_mw_effect).toFixed(3)}</div></div>
      </div>
    `;
  }

  // ---------------- Live Model Sandbox (8x8 Drawable Pad) ----------------
  function loadPixelsIntoPad(pixels, caption) {
    for (let i = 0; i < 64; i++) studio.padPixels[i] = Number(pixels[i] || 0);
    renderDrawablePad();
    const cap = document.getElementById("pad-caption");
    if (cap && caption) cap.textContent = caption;
    schedulePadPredict(20);
  }

  function paintPadAtEvent(evt, forceErase = false) {
    const canvas = document.getElementById("digit-pad");
    const rect = canvas.getBoundingClientRect();
    const x = ((evt.clientX - rect.left) / rect.width) * 8;
    const y = ((evt.clientY - rect.top) / rect.height) * 8;
    const cx = Math.floor(x), cy = Math.floor(y);
    if (cx < 0 || cx >= 8 || cy < 0 || cy >= 8) return;

    const erasing = forceErase || studio.padTool === "erase";
    if (erasing) {
      studio.padPixels[cy * 8 + cx] = 0;
    } else {
      // Soft 8x8 brush matching sklearn digits grayscale (0..16)
      studio.padPixels[cy * 8 + cx] = Math.min(16, studio.padPixels[cy * 8 + cx] + 12);
      for (const [dx, dy] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
        const nx = cx + dx, ny = cy + dy;
        if (nx >= 0 && nx < 8 && ny >= 0 && ny < 8) {
          studio.padPixels[ny * 8 + nx] = Math.min(16, studio.padPixels[ny * 8 + nx] + 4);
        }
      }
    }
    renderDrawablePad();
    document.getElementById("pad-caption").textContent = "Custom 8×8 drawing · live inference";
    schedulePadPredict(120);
  }

  function schedulePadPredict(delayMs = 120) {
    if (studio.padDebounce) clearTimeout(studio.padDebounce);
    studio.padDebounce = setTimeout(runPadPredict, delayMs);
  }

  async function runPadPredict() {
    if (!studio.online) return;
    try {
      const res = await apiFetch("/api/predict", {
        method: "POST",
        body: JSON.stringify({
          pixels: Array.from(studio.padPixels),
          quantum_mode: studio.quantumMode,
        }),
      });
      renderPadBars("pad-cls-bars", "pad-cls-pred", res.classical_current, res.classical_reference, "#2563eb");
      renderPadBars("pad-qml-bars", "pad-qml-pred", res.quantum_current, res.quantum_reference, "#7c3aed");
    } catch (_) {
      // Ignore transient draw errors
    }
  }

  function renderPadBars(hostId, predId, cur, ref, color) {
    const host = document.getElementById(hostId);
    const predEl = document.getElementById(predId);
    if (!host || !cur) return;
    predEl.textContent = `Pred: ${cur.prediction} (${(cur.confidence * 100).toFixed(1)}%)`;
    host.innerHTML = cur.probs.map((p, d) => {
      const refTick = ref ? `<div class="prob-ref-tick" style="left:${Math.round((ref.probs[d] || 0) * 100)}%" title="Retrain gold ref: ${(ref.probs[d] * 100).toFixed(1)}%"></div>` : "";
      const bold = d === cur.prediction ? "font-weight:800; color:#0f172a;" : "color:#64748b;";
      return `
        <div class="prob-row" style="${bold}">
          <span>${d}</span>
          <div class="prob-track">
            <div class="prob-fill" style="width:${(p * 100).toFixed(1)}%; background:${color}; opacity:${d === cur.prediction ? 0.95 : 0.45}"></div>
            ${refTick}
          </div>
          <span style="text-align:right">${(p * 100).toFixed(0)}%</span>
        </div>
      `;
    }).join("");
  }

  function initStudio() {
    // Erasure mode toggle
    document.querySelectorAll("[data-erasure-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-erasure-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        studio.erasureMode = btn.dataset.erasureMode;
        const isCls = studio.erasureMode === "class";
        document.getElementById("inspector-samples-view").hidden = isCls;
        document.getElementById("inspector-class-view").hidden = !isCls;
        document.getElementById("inspector-subtitle").textContent = isCls
          ? "One-click selection of an entire digit class (0–9) for complete class unlearning."
          : "Click 8×8 digit tiles to add records to the Forget Queue (double-click to test in Sandbox).";
        updateForgetQueueUI();
      });
    });

    // Method selector
    document.getElementById("studio-method").addEventListener("change", (e) => {
      studio.method = e.target.value;
    });

    // CUDA-Q simulator mode toggle
    document.querySelectorAll("[data-qmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-qmode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        studio.quantumMode = btn.dataset.qmode;
        refreshSamples();
        runPadPredict();
      });
    });

    // Quick-select & clear queue
    document.getElementById("btn-pick-5").addEventListener("click", () => {
      // Pick 8 diverse samples across digits (1 per digit 0..7) for a realistic balanced sample erasure
      studio.selectedSampleIds.clear();
      for (let d = 0; d < 8; d++) {
        const s = studio.samples.find((x) => x.true_label === d);
        if (s) studio.selectedSampleIds.add(s.sample_id);
      }
      renderSampleGrid();
      updateForgetQueueUI();
    });

    document.getElementById("btn-clear-queue").addEventListener("click", () => {
      studio.selectedSampleIds.clear();
      renderSampleGrid();
      updateForgetQueueUI();
    });

    // Execute & Reset
    document.getElementById("btn-execute-unlearn").addEventListener("click", executeUnlearning);
    document.getElementById("btn-studio-reset").addEventListener("click", resetBaselines);

    // Download JSON Audit Receipt
    document.getElementById("btn-download-receipt").addEventListener("click", () => {
      if (!studio.lastReceipt) return;
      const blob = new Blob([JSON.stringify(studio.lastReceipt, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${studio.lastReceipt.receipt_id || "unlearning_audit_receipt"}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    });

    // 8x8 Drawable Pad events
    const pad = document.getElementById("digit-pad");
    pad.addEventListener("contextmenu", (e) => e.preventDefault());
    pad.addEventListener("pointerdown", (e) => {
      studio.padDrawing = true;
      pad.setPointerCapture(e.pointerId);
      paintPadAtEvent(e, e.button === 2);
    });
    pad.addEventListener("pointermove", (e) => {
      if (!studio.padDrawing) return;
      paintPadAtEvent(e, (e.buttons & 2) !== 0);
    });
    const endDraw = () => { studio.padDrawing = false; };
    pad.addEventListener("pointerup", endDraw);
    pad.addEventListener("pointercancel", endDraw);

    document.getElementById("btn-pad-brush").addEventListener("click", () => {
      studio.padTool = "draw";
      document.getElementById("btn-pad-brush").classList.add("active-tool");
      document.getElementById("btn-pad-erase").classList.remove("active-tool");
    });
    document.getElementById("btn-pad-erase").addEventListener("click", () => {
      studio.padTool = "erase";
      document.getElementById("btn-pad-erase").classList.add("active-tool");
      document.getElementById("btn-pad-brush").classList.remove("active-tool");
    });
    document.getElementById("btn-pad-clear").addEventListener("click", () => {
      studio.padPixels.fill(0);
      renderDrawablePad();
      document.getElementById("pad-caption").textContent = "Blank 8×8 pad";
      schedulePadPredict(20);
    });
    document.getElementById("btn-pad-load-forgotten").addEventListener("click", () => {
      if (studio.lastReceipt?.per_sample_impact?.length) {
        const it = studio.lastReceipt.per_sample_impact[0];
        loadPixelsIntoPad(it.pixels, `Forgotten Sample #${it.sample_id} (true digit ${it.true_label})`);
        return;
      }
      const firstSel = Array.from(studio.selectedSampleIds)[0];
      const s = studio.samples.find((x) => x.sample_id === firstSel)
        || (studio.selectedClass !== null ? studio.samples.find((x) => x.true_label === studio.selectedClass) : null)
        || studio.samples[0];
      if (s) loadPixelsIntoPad(s.pixels, `Sample #${s.sample_id} (true digit ${s.true_label})`);
    });

    renderDrawablePad();
    refreshSamples();
  }

  global.UnlearningStudio = { init: initStudio, refresh: refreshSamples };
})(window);
