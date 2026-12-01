/* Meridian Corp — AI Compliance & Right-to-be-Forgotten Portal (4-Act Playable Story) */
(function (global) {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";

  const state = {
    online: false,
    currentAct: 1,
    maxUnlockedAct: 4,
    quantumMode: "noiseless", // "noiseless" | "noisy"
    method: "neggrad_plus",
    departments: {},
    scenarios: [],
    mailroomStream: [],
    mailroomOffset: 0,
    activeScenarioId: null,
    loadedScenarioData: null,
    lastReceipt: null,
    busy: false,
    // 28x28 smooth drawing pad state (784 floats in 0..1)
    pad28: new Float64Array(28 * 28),
    padTool: "draw",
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

  function render8x8Canvas(canvas, pixels64) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    const cw = w / 8, ch = h / 8;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const v = Math.max(0, Math.min(16, Number(pixels64[r * 8 + c] || 0)));
        const shade = Math.round(255 - (v / 16) * 238);
        ctx.fillStyle = `rgb(${shade}, ${shade}, ${Math.min(255, shade + 6)})`;
        ctx.fillRect(c * cw, r * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
  }

  function render28x28Pad() {
    const canvas = document.getElementById("voucher-pad-28");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    const cw = w / 28, ch = h / 28;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        const v = Math.max(0, Math.min(1, state.pad28[r * 28 + c]));
        if (v <= 0.01) continue;
        const shade = Math.round(255 - v * 238);
        ctx.fillStyle = `rgb(${shade}, ${shade}, ${Math.min(255, shade + 6)})`;
        ctx.fillRect(c * cw, r * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
    // Light scanner guide box
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(18, 18, w - 36, h - 36);
    ctx.setLineDash([]);
  }

  function load8x8Into28x28Pad(pixels64, caption) {
    state.pad28.fill(0);
    for (let r = 0; r < 28; r++) {
      const sr = Math.min(7, Math.floor((r / 28) * 8));
      for (let c = 0; c < 28; c++) {
        const sc = Math.min(7, Math.floor((c / 28) * 8));
        state.pad28[r * 28 + c] = Math.max(0, Math.min(1, Number(pixels64[sr * 8 + sc] || 0) / 16.0));
      }
    }
    render28x28Pad();
    const prev = document.getElementById("voucher-preview-8");
    if (prev) render8x8Canvas(prev, pixels64);
    const cap = document.getElementById("vpad-caption");
    if (cap && caption) cap.textContent = caption;
    schedulePadPredict(20);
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

  // ---------------- Stepper Navigation ----------------
  function goToAct(actNum) {
    state.currentAct = Number(actNum);
    document.querySelectorAll(".act-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `act-panel-${state.currentAct}`);
    });
    document.querySelectorAll(".act-step").forEach((btn) => {
      const n = Number(btn.dataset.act);
      btn.classList.toggle("active", n === state.currentAct);
      btn.classList.toggle("completed", n < state.currentAct);
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ---------------- Initial Load (Act 1 + Scenarios) ----------------
  async function loadScenariosAndMailroom() {
    const offline = document.getElementById("story-offline-banner");
    const badge = document.getElementById("story-backend-badge");
    if (!window.location.protocol.startsWith("http")) {
      state.online = false;
      if (offline) offline.hidden = false;
      if (badge) badge.textContent = "Offline Snapshot";
      return;
    }
    try {
      const data = await apiFetch(`/api/story/scenarios?quantum_mode=${encodeURIComponent(state.quantumMode)}`);
      state.online = true;
      if (offline) offline.hidden = true;
      state.departments = data.departments || {};
      state.scenarios = data.scenarios || [];
      state.mailroomStream = data.mailroom_stream || [];

      const qm = data.quantum_meta || {};
      const engineLbl = qm.backend_used === "cudaq" ? "CUDA-Q" : "CUDA-Q / local_sim";
      if (badge) {
        badge.textContent = `${engineLbl} · ${qm.cudaq_target || "qpp-cpu"}`;
      }

      renderAct1(data);
      renderScenarioCards();

      if (state.pad28.every((v) => v === 0) && state.mailroomStream.length) {
        const first = state.mailroomStream[0];
        load8x8Into28x28Pad(first.pixels, `${first.voucher_id} · Dept ${first.true_label}: ${first.department}`);
      }
    } catch (err) {
      state.online = false;
      if (offline) offline.hidden = false;
      if (badge) badge.textContent = "Backend Offline";
      console.warn("Story API unavailable:", err);
    }
  }

  function renderAct1(data) {
    const mm = data.mailroom_metrics || {};
    const statsHost = document.getElementById("act1-engine-stats");
    if (statsHost) {
      statsHost.innerHTML = `
        <div class="hero-stat"><div class="k">Daily Volume</div><div class="v">${(mm.n_daily_vouchers_simulated || 4820).toLocaleString()}</div></div>
        <div class="hero-stat"><div class="k">Classical MLP Acc</div><div class="v" style="color:#2563eb">${((mm.classical_test_accuracy || 0) * 100).toFixed(1)}%</div></div>
        <div class="hero-stat"><div class="k">CUDA-Q VQC Acc</div><div class="v" style="color:#7c3aed">${((mm.quantum_test_accuracy || 0) * 100).toFixed(1)}%</div></div>
        <div class="hero-stat"><div class="k">VQC Param Footprint</div><div class="v" style="color:#059669">${mm.quantum_params || 178}p</div></div>
      `;
    }

    const dirHost = document.getElementById("dept-directory-pills");
    if (dirHost) {
      dirHost.innerHTML = Object.entries(state.departments).map(
        ([code, name]) => `<span class="dept-pill"><code>${code}</code>${name}</span>`
      ).join("");
    }

    renderMailroomStream();
  }

  function renderMailroomStream() {
    const grid = document.getElementById("mailroom-stream-grid");
    if (!grid || !state.mailroomStream.length) return;
    grid.innerHTML = "";
    const n = state.mailroomStream.length;
    for (let i = 0; i < Math.min(10, n); i++) {
      const item = state.mailroomStream[(state.mailroomOffset + i) % n];
      const card = document.createElement("div");
      card.className = "voucher-card";

      const cvs = document.createElement("canvas");
      cvs.width = 56; cvs.height = 56;
      render8x8Canvas(cvs, item.pixels);
      card.appendChild(cvs);

      const vid = document.createElement("div");
      vid.className = "voucher-id";
      vid.textContent = `${item.voucher_id} · Code ${item.true_label}`;
      card.appendChild(vid);

      const dept = document.createElement("div");
      dept.className = "voucher-dept";
      dept.textContent = item.department;
      card.appendChild(dept);

      const routes = document.createElement("div");
      routes.className = "voucher-routes";
      routes.innerHTML = `
        <div class="route-row ${item.classical_correct ? "ok" : "err"}">
          <span>Classical</span><strong>${item.classical_pred} (${Math.round(item.classical_conf * 100)}%)</strong>
        </div>
        <div class="route-row ${item.quantum_correct ? "ok" : "err"}">
          <span>CUDA-Q</span><strong>${item.quantum_pred} (${Math.round(item.quantum_conf * 100)}%)</strong>
        </div>
      `;
      card.appendChild(routes);
      grid.appendChild(card);
    }
  }

  // ---------------- Act 2: Compliance Incidents & Interactive Voucher Pad ----------------
  function renderScenarioCards() {
    const grid = document.getElementById("scenario-cards-grid");
    if (!grid) return;
    grid.innerHTML = "";
    state.scenarios.forEach((sc) => {
      const isActive = state.activeScenarioId === sc.id;
      const card = document.createElement("div");
      card.className = "ticket-card" + (isActive ? " active-ticket" : "");
      const sevClass = sc.id === "ticket_409" ? "badge-fail" : sc.id === "ticket_415" ? "badge-quantum" : "badge-noise";
      card.innerHTML = `
        <div>
          <div class="ticket-top">
            <span class="ticket-num">${sc.ticket_number}</span>
            <span class="badge ${sevClass}">${sc.severity}</span>
          </div>
          <h3 style="margin:6px 0 6px;">${sc.title}</h3>
          <p class="ticket-desc">${sc.summary}</p>
        </div>
        <div>
          <div class="ticket-meta">
            <div><strong>Requester:</strong> ${sc.requester}</div>
            <div><strong>Scope:</strong> ${sc.department_focus} · <code>${sc.n_affected} vouchers</code></div>
          </div>
          <button class="btn ${isActive ? "btn-primary" : "btn-secondary"}" style="width:100%; margin-top:10px;" data-load-scenario="${sc.id}">
            ${isActive ? "✓ Ticket Loaded — Inspect Below" : `Load ${sc.ticket_number}`}
          </button>
        </div>
      `;
      card.querySelector("[data-load-scenario]").addEventListener("click", () => loadScenario(sc.id));
      grid.appendChild(card);
    });
  }

  async function loadScenario(scenarioId) {
    if (state.busy || !state.online) return;
    state.busy = true;
    const badge = document.getElementById("evidence-badge");
    if (badge) { badge.textContent = "Loading Incident…"; badge.className = "badge badge-noise"; }
    try {
      const res = await apiFetch("/api/story/load_scenario", {
        method: "POST",
        body: JSON.stringify({ scenario_id: scenarioId, quantum_mode: state.quantumMode }),
      });
      state.activeScenarioId = scenarioId;
      state.loadedScenarioData = res;
      state.lastReceipt = null;

      renderScenarioCards();
      renderEvidencePanel(res);
      document.getElementById("btn-goto-act3").disabled = false;
      document.getElementById("btn-exec-corporate-erasure").disabled = false;
      document.getElementById("btn-goto-act4").disabled = true;
      document.getElementById("showdown-empty").hidden = false;
      document.getElementById("showdown-results").hidden = true;
      document.getElementById("verdict-empty").hidden = false;
      document.getElementById("verdict-content").hidden = true;

      const sc = res.scenario;
      document.getElementById("act3-ticket-banner").innerHTML =
        `Active Incident: <strong>${sc.ticket_number} — ${sc.title}</strong> (${res.n_forgotten} targeted vouchers · ${sc.department_focus}).`;

      if (res.affected_vouchers && res.affected_vouchers.length) {
        const first = res.affected_vouchers[0];
        load8x8Into28x28Pad(first.pixels, `${first.voucher_id} (${sc.ticket_number} · Dept ${first.session_label}: ${first.session_department})`);
      }
    } catch (err) {
      if (badge) { badge.textContent = `Error: ${err.message}`; badge.className = "badge badge-fail"; }
    } finally {
      state.busy = false;
    }
  }

  function renderEvidencePanel(res) {
    const sc = res.scenario;
    document.getElementById("evidence-empty").hidden = true;
    document.getElementById("evidence-loaded").hidden = false;
    document.getElementById("evidence-title").textContent = `${sc.ticket_number}: ${sc.title}`;
    document.getElementById("evidence-subtitle").textContent = sc.objective;
    const badge = document.getElementById("evidence-badge");
    badge.className = "badge badge-fail";
    badge.textContent = `${res.n_forgotten} Memorized Vouchers Loaded (${res.load_seconds}s)`;

    const bs = res.before_summary;
    document.getElementById("evidence-before-metrics").innerHTML = `
      <div class="metric-chip">
        <div class="lbl">Classical Pre-Erasure Memorization</div>
        <div class="val" style="color:#2563eb">${(bs.classical_incident_conf * 100).toFixed(1)}% conf · ${(bs.classical_mailroom_acc * 100).toFixed(1)}% mailroom</div>
      </div>
      <div class="metric-chip">
        <div class="lbl">CUDA-Q Pre-Erasure Memorization</div>
        <div class="val" style="color:#7c3aed">${(bs.quantum_incident_conf * 100).toFixed(1)}% conf · ${(bs.quantum_mailroom_acc * 100).toFixed(1)}% mailroom</div>
      </div>
    `;

    const grid = document.getElementById("evidence-voucher-grid");
    grid.innerHTML = "";
    (res.affected_vouchers || []).slice(0, 8).forEach((v) => {
      const tile = document.createElement("div");
      tile.className = "evidence-tile";
      const cvs = document.createElement("canvas");
      cvs.width = 48; cvs.height = 48;
      render8x8Canvas(cvs, v.pixels);
      tile.appendChild(cvs);

      const lbl = document.createElement("div");
      lbl.className = "tile-meta";
      lbl.textContent = v.mislabeled
        ? `${v.voucher_id} (${v.true_label}→${v.session_label}!)`
        : `${v.voucher_id} · Dept ${v.session_label}`;
      tile.appendChild(lbl);

      const c = document.createElement("div");
      c.className = "tile-confs";
      c.innerHTML = `<span class="conf-c">C:${Math.round(v.classical_conf_on_target * 100)}%</span><span class="conf-q">Q:${Math.round(v.quantum_conf_on_target * 100)}%</span>`;
      tile.appendChild(c);

      tile.addEventListener("click", () => {
        load8x8Into28x28Pad(v.pixels, `${v.voucher_id} · Dept ${v.session_label}: ${v.session_department}`);
      });
      grid.appendChild(tile);
    });
  }

  // ---------------- Interactive 28x28 Voucher Pad ----------------
  function paintPad28(evt, forceErase = false) {
    const canvas = document.getElementById("voucher-pad-28");
    const rect = canvas.getBoundingClientRect();
    const x = ((evt.clientX - rect.left) / rect.width) * 28;
    const y = ((evt.clientY - rect.top) / rect.height) * 28;
    const cx = Math.floor(x), cy = Math.floor(y);
    if (cx < 0 || cx >= 28 || cy < 0 || cy >= 28) return;

    const erasing = forceErase || state.padTool === "erase";
    const radius = erasing ? 2 : 1.7;
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        const nx = cx + dx, ny = cy + dy;
        if (nx < 0 || nx >= 28 || ny < 0 || ny >= 28) continue;
        const dist = Math.hypot(dx, dy);
        if (dist > radius) continue;
        const idx = ny * 28 + nx;
        if (erasing) state.pad28[idx] = 0;
        else state.pad28[idx] = Math.min(1, state.pad28[idx] + (1 - dist / (radius + 0.5)) * 0.65);
      }
    }
    render28x28Pad();
    document.getElementById("vpad-caption").textContent = "Custom hand-drawn 28×28 voucher";
    schedulePadPredict(110);
  }

  function schedulePadPredict(delayMs = 110) {
    if (state.padDebounce) clearTimeout(state.padDebounce);
    state.padDebounce = setTimeout(runPadPredict, delayMs);
  }

  async function runPadPredict() {
    if (!state.online) return;
    try {
      const res = await apiFetch("/api/predict", {
        method: "POST",
        body: JSON.stringify({
          canvas_pixels: Array.from(state.pad28),
          quantum_mode: state.quantumMode,
        }),
      });
      if (res.downsampled_8x8) {
        render8x8Canvas(document.getElementById("voucher-preview-8"), res.downsampled_8x8);
      }
      renderRoutingBars("vpad-cls-bars", "vpad-cls-pred", res.classical_current, res.classical_reference, "#2563eb");
      renderRoutingBars("vpad-qml-bars", "vpad-qml-pred", res.quantum_current, res.quantum_reference, "#7c3aed");
    } catch (_) {
      // Ignore transient draw noise
    }
  }

  function renderRoutingBars(hostId, predId, cur, ref, color) {
    const host = document.getElementById(hostId);
    const predEl = document.getElementById(predId);
    if (!host || !cur) return;
    predEl.textContent = `${cur.prediction}: ${cur.department} (${(cur.confidence * 100).toFixed(1)}%)`;
    host.innerHTML = cur.probs.map((p, d) => {
      const refTick = ref ? `<div class="prob-ref-tick" style="left:${Math.round((ref.probs[d] || 0) * 100)}%" title="Clean retrain ref: ${(ref.probs[d] * 100).toFixed(1)}%"></div>` : "";
      const bold = d === cur.prediction ? "font-weight:800; color:#0f172a;" : "color:#64748b;";
      return `
        <div class="prob-row" style="${bold}">
          <span>${d}</span>
          <div class="prob-track">
            <div class="prob-fill" style="width:${(p * 100).toFixed(1)}%; background:${color}; opacity:${d === cur.prediction ? 0.95 : 0.42}"></div>
            ${refTick}
          </div>
          <span style="text-align:right">${(p * 100).toFixed(0)}%</span>
        </div>
      `;
    }).join("");
  }

  // ---------------- Act 3: The Erasure Showdown ----------------
  function setStoryProgress(stepNum) {
    const wrap = document.getElementById("story-progress");
    if (stepNum <= 0) { wrap.hidden = true; return; }
    wrap.hidden = false;
    wrap.querySelectorAll(".step-item").forEach((it) => {
      const n = Number(it.dataset.step);
      it.classList.toggle("done", n < stepNum);
      it.classList.toggle("active", n === stepNum);
    });
  }

  async function executeCorporateErasure() {
    if (state.busy || !state.online || !state.activeScenarioId) return;
    const errBox = document.getElementById("story-error-box");
    errBox.hidden = true;
    state.busy = true;
    document.getElementById("btn-exec-corporate-erasure").disabled = true;

    setStoryProgress(1);
    const t2 = setTimeout(() => setStoryProgress(2), 350);
    const t3 = setTimeout(() => setStoryProgress(3), 1200);
    const t4 = setTimeout(() => setStoryProgress(4), 3000);

    try {
      const receipt = await apiFetch("/api/unlearn", {
        method: "POST",
        body: JSON.stringify({
          scenario_id: state.activeScenarioId,
          method: state.method,
          quantum_mode: state.quantumMode,
        }),
      });
      clearTimeout(t2); clearTimeout(t3); clearTimeout(t4);
      setStoryProgress(5);
      state.lastReceipt = receipt;

      renderShowdownResults(receipt);
      renderAct4Verdict(receipt);
      document.getElementById("btn-goto-act4").disabled = false;

      // Refresh mailroom & voucher pad so post-erasure inference reflects scrubbed models
      await loadScenariosAndMailroom();
      if (receipt.per_sample_impact && receipt.per_sample_impact.length) {
        const first = receipt.per_sample_impact[0];
        load8x8Into28x28Pad(first.pixels, `Post-Erasure Check: ${first.voucher_id} (Dept ${first.true_label})`);
      }
      setTimeout(() => setStoryProgress(0), 800);
    } catch (err) {
      clearTimeout(t2); clearTimeout(t3); clearTimeout(t4);
      setStoryProgress(0);
      errBox.textContent = `Corporate erasure error: ${err.message}`;
      errBox.hidden = false;
    } finally {
      state.busy = false;
      document.getElementById("btn-exec-corporate-erasure").disabled = !state.activeScenarioId;
    }
  }

  function renderConfDropBars(host, imp, color) {
    const rows = [
      { label: "Before", val: imp.true_conf_before, fill: "#94a3b8" },
      { label: "After Erase", val: imp.true_conf_after, fill: color },
      { label: "Clean Retrain", val: imp.true_conf_ref, fill: "#0f172a" },
    ];
    host.innerHTML = `<div class="conf-drop-visual">` + rows.map((r) => `
      <div class="conf-drop-row">
        <span>${r.label}</span>
        <div class="prob-track" style="height:13px;">
          <div class="prob-fill" style="width:${(r.val * 100).toFixed(1)}%; background:${r.fill}"></div>
        </div>
        <strong style="text-align:right">${(r.val * 100).toFixed(1)}%</strong>
      </div>
    `).join("") + `</div>`;
  }

  function renderShowdownResults(receipt) {
    document.getElementById("showdown-empty").hidden = true;
    document.getElementById("showdown-results").hidden = false;

    const cls = receipt.classical;
    const qml = receipt.quantum;
    document.getElementById("sd-cls-time").textContent = `${cls.compute.unlearn_seconds.toFixed(2)}s (${cls.compute.speedup_factor.toFixed(1)}× vs retrain)`;
    document.getElementById("sd-qml-time").textContent = `${qml.compute.unlearn_seconds.toFixed(2)}s (${qml.compute.speedup_factor.toFixed(1)}× vs retrain)`;
    document.getElementById("sd-qml-title").textContent = receipt.request.quantum_mode === "noisy"
      ? "NVIDIA CUDA-Q VQC (density-matrix · p=0.005 · 1024 shots)"
      : "NVIDIA CUDA-Q 6-Qubit VQC (Noiseless Statevector · 178 params)";

    document.getElementById("sd-cls-metrics").innerHTML = `
      <div class="comp-kv"><div class="k">Target Conf Shift</div><div class="v">${(cls.erasure_impact.true_conf_before * 100).toFixed(0)}% → ${(cls.erasure_impact.true_conf_after * 100).toFixed(0)}%</div></div>
      <div class="comp-kv"><div class="k">Mailroom Test Acc</div><div class="v">${(cls.utility.test_acc_after * 100).toFixed(1)}% (${(cls.utility.delta_test_acc * 100).toFixed(1)}pp)</div></div>
      <div class="comp-kv"><div class="k">Audit Status</div><div class="v" style="color:${cls.audit.compliance === "PASS" ? "#059669" : "#dc2626"}">${cls.audit.compliance}</div></div>
    `;
    document.getElementById("sd-qml-metrics").innerHTML = `
      <div class="comp-kv"><div class="k">Target Conf Shift</div><div class="v">${(qml.erasure_impact.true_conf_before * 100).toFixed(0)}% → ${(qml.erasure_impact.true_conf_after * 100).toFixed(0)}%</div></div>
      <div class="comp-kv"><div class="k">Mailroom Test Acc</div><div class="v">${(qml.utility.test_acc_after * 100).toFixed(1)}% (${(qml.utility.delta_test_acc * 100).toFixed(1)}pp)</div></div>
      <div class="comp-kv"><div class="k">Circuit Evals</div><div class="v">${(qml.compute.circuit_evals || 0).toLocaleString()}</div></div>
    `;

    renderConfDropBars(document.getElementById("sd-cls-conf-bar"), cls.erasure_impact, "#2563eb");
    renderConfDropBars(document.getElementById("sd-qml-conf-bar"), qml.erasure_impact, "#7c3aed");

    renderStoryConfSvg(document.getElementById("chart-story-conf"), cls.erasure_impact, qml.erasure_impact);
    renderStoryDistSvg(document.getElementById("chart-story-dist"), cls.erasure_impact, qml.erasure_impact, receipt.request.target_class);

    const strip = document.getElementById("story-voucher-strip");
    strip.innerHTML = "";
    (receipt.per_sample_impact || []).slice(0, 6).forEach((item) => {
      const card = document.createElement("div");
      card.className = "impact-mini-card";
      const cvs = document.createElement("canvas");
      cvs.width = 40; cvs.height = 40;
      render8x8Canvas(cvs, item.pixels);
      card.appendChild(cvs);
      const d = document.createElement("div");
      d.className = "impact-mini-delta";
      d.innerHTML =
        `<strong>${item.voucher_id} (Dept ${item.true_label})</strong><br>` +
        `<span style="color:#2563eb">C:${Math.round(item.classical_before * 100)}→${Math.round(item.classical_after * 100)}%</span><br>` +
        `<span style="color:#7c3aed">Q:${Math.round(item.quantum_before * 100)}→${Math.round(item.quantum_after * 100)}%</span>`;
      card.appendChild(d);
      card.addEventListener("click", () => {
        load8x8Into28x28Pad(item.pixels, `Post-Erasure: ${item.voucher_id} (Dept ${item.true_label})`);
        goToAct(2);
      });
      strip.appendChild(card);
    });
  }

  function renderStoryConfSvg(host, clsImp, qmlImp) {
    host.innerHTML = "";
    const w = 320, h = 195, m = { t: 18, r: 12, b: 36, l: 38 };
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
        svg.appendChild(el("rect", { x: bx, y: by, width: bw, height: Math.max(2, yFn(0) - by), fill: g.colors[bi], rx: 3 }));
        svg.appendChild(el("text", { x: bx + bw / 2, y: by - 4, "text-anchor": "middle", fill: "#334155", "font-size": 9, "font-weight": 700 }, `${Math.round(v * 100)}%`));
      });
      svg.appendChild(el("text", { x: cx, y: m.t + ph + 16, "text-anchor": "middle", fill: "#0f172a", "font-size": 10.5, "font-weight": 700 }, g.label));
    });
    svg.appendChild(el("text", { x: m.l + pw / 2, y: h - 5, "text-anchor": "middle", fill: "#64748b", "font-size": 9 }, "Light: Before · Solid: After Erasure · Dark: Clean Retrain"));
    host.appendChild(svg);
  }

  function renderStoryDistSvg(host, clsImp, qmlImp, targetClass) {
    host.innerHTML = "";
    const w = 320, h = 195, m = { t: 18, r: 10, b: 36, l: 34 };
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, xmlns: NS });
    svg.appendChild(el("rect", { x: 0, y: 0, width: w, height: h, fill: "#f8fafc", rx: 8, stroke: "#e2e8f0" }));
    const maxP = Math.max(0.25, ...clsImp.mean_probs_after, ...qmlImp.mean_probs_after);
    const yFn = (v) => m.t + ph * (1 - Math.max(0, v) / maxP);
    for (const f of [0, 0.5, 1]) {
      const y = yFn(f * maxP);
      svg.appendChild(el("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: "#e2e8f0" }));
      svg.appendChild(el("text", { x: m.l - 4, y: y + 3, "text-anchor": "end", fill: "#64748b", "font-size": 9 }, `${Math.round(f * maxP * 100)}%`));
    }
    const gw = pw / 10, bw = 8.5;
    for (let d = 0; d < 10; d++) {
      const cx = m.l + gw * (d + 0.5);
      if (targetClass === d) svg.appendChild(el("rect", { x: cx - gw * 0.45, y: m.t, width: gw * 0.9, height: ph, fill: "#fee2e2", rx: 3 }));
      const vc = clsImp.mean_probs_after[d] || 0;
      const vq = qmlImp.mean_probs_after[d] || 0;
      svg.appendChild(el("rect", { x: cx - bw - 1, y: yFn(vc), width: bw, height: Math.max(1.5, yFn(0) - yFn(vc)), fill: "#2563eb", rx: 1.5 }));
      svg.appendChild(el("rect", { x: cx + 1, y: yFn(vq), width: bw, height: Math.max(1.5, yFn(0) - yFn(vq)), fill: "#7c3aed", rx: 1.5 }));
      svg.appendChild(el("text", { x: cx, y: m.t + ph + 14, "text-anchor": "middle", fill: targetClass === d ? "#dc2626" : "#475569", "font-size": 10, "font-weight": targetClass === d ? 800 : 600 }, String(d)));
    }
    svg.appendChild(el("text", { x: m.l + pw / 2, y: h - 5, "text-anchor": "middle", fill: "#64748b", "font-size": 9 }, "Blue: Classical After · Violet: CUDA-Q After (Dept 0–9)"));
    host.appendChild(svg);
  }

  // ---------------- Act 4: The Auditor's Verdict ----------------
  function renderAct4Verdict(receipt) {
    document.getElementById("verdict-empty").hidden = true;
    document.getElementById("verdict-content").hidden = false;

    const sc = receipt.scenario;
    document.getElementById("act4-receipt-id").textContent = receipt.receipt_id;
    document.getElementById("act4-ticket-title").textContent = sc ? `${sc.ticket_number}: ${sc.title}` : "Custom Erasure Request";
    document.getElementById("act4-meta-line").textContent =
      `Issued ${receipt.timestamp_utc} · Strategy: ${receipt.request.method} · CUDA-Q Mode: ${receipt.request.quantum_mode} · Forget Hash: ${receipt.request.forget_indices_sha256.slice(0, 16)}…`;

    renderVerdictCard(document.getElementById("act4-classical-verdict"), "Classical Neural Network (MLP)", "badge-classical", receipt.classical, false);
    renderVerdictCard(document.getElementById("act4-quantum-verdict"), "NVIDIA CUDA-Q 6-Qubit VQC", "badge-quantum", receipt.quantum, true);

    // Quantum Noise Insight Callout
    const ni = receipt.quantum_noise_insight;
    const callout = document.getElementById("act4-noise-callout");
    callout.className = "noise-insight-box " + (ni.alert_level || "neutral");
    const toggleTarget = receipt.request.quantum_mode === "noisy" ? "noiseless" : "noisy";
    const toggleBtnLabel = toggleTarget === "noisy"
      ? "Compare with Noisy CUDA-Q Hardware (p=0.005, 1024 shots)"
      : "Compare with Noiseless Statevector";
    callout.innerHTML = `
      <div style="flex:1; min-width:260px;">
        <div style="font-weight:800; font-size:13.5px; margin-bottom:4px;">⚛ Quantum Noise Insight: ${ni.headline}</div>
        <div style="font-size:12.5px; line-height:1.5;">${ni.detail}</div>
      </div>
      <button class="btn btn-secondary btn-sm" id="btn-rerun-opposite-qmode">${toggleBtnLabel}</button>
    `;
    document.getElementById("btn-rerun-opposite-qmode").addEventListener("click", async () => {
      state.quantumMode = toggleTarget;
      syncQuantumModeButtons();
      goToAct(3);
      await loadScenario(state.activeScenarioId);
      await executeCorporateErasure();
      goToAct(4);
    });

    // Business Impact Summary
    const cls = receipt.classical, qml = receipt.quantum;
    const fmtDelta = (d) => {
      const pp = d * 100;
      const c = pp < -2.0 ? "delta-neg" : "delta-pos";
      return `<span class="${c}">${pp >= 0 ? "+" : ""}${pp.toFixed(2)} pp</span>`;
    };
    document.getElementById("act4-business-impact").innerHTML = `
      <div class="gauge-box">
        <div class="g-lbl">Classical Mailroom Accuracy</div>
        <div class="g-val">${(cls.utility.test_acc_after * 100).toFixed(1)}%</div>
        <div class="g-sub">${fmtDelta(cls.utility.delta_test_acc)} (${cls.utility.test_scope})</div>
      </div>
      <div class="gauge-box">
        <div class="g-lbl">CUDA-Q Mailroom Accuracy</div>
        <div class="g-val">${(qml.utility.test_acc_after * 100).toFixed(1)}%</div>
        <div class="g-sub">${fmtDelta(qml.utility.delta_test_acc)} (${qml.utility.test_scope})</div>
      </div>
      <div class="gauge-box">
        <div class="g-lbl">Classical Erasure Speedup</div>
        <div class="g-val" style="color:#059669">${cls.compute.speedup_factor.toFixed(1)}×</div>
        <div class="g-sub">${cls.compute.unlearn_seconds.toFixed(2)}s vs ${cls.compute.full_retrain_seconds.toFixed(2)}s retrain</div>
      </div>
      <div class="gauge-box">
        <div class="g-lbl">CUDA-Q Erasure Speedup</div>
        <div class="g-val" style="color:#059669">${qml.compute.speedup_factor.toFixed(1)}×</div>
        <div class="g-sub">${qml.compute.unlearn_seconds.toFixed(2)}s vs ${qml.compute.full_retrain_seconds.toFixed(2)}s · ${(qml.compute.circuit_evals || 0).toLocaleString()} circuits</div>
      </div>
    `;
  }

  function renderVerdictCard(host, title, badgeCls, data, isQuantum) {
    const pass = data.audit.compliance === "PASS";
    host.className = "verdict-hero-card " + (pass ? "pass" : "fail");
    const pval = Math.max(0, Math.min(1, Number(data.audit.p_value || 0)));
    const pinLeft = Math.max(1.5, Math.min(98.5, pval * 100));
    const dist = data.distance_to_retrained;
    const comp = data.compute;
    host.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
        <span class="badge ${badgeCls}">${title}</span>
        <span class="muted" style="font-size:11px; font-family:var(--font-mono);">${data.audit.audit_type}</span>
      </div>
      <div class="verdict-hero-stamp ${pass ? "pass" : "fail"}">
        ${pass ? "✓" : "✕"} ${data.audit.verdict}
      </div>
      <p class="comp-reason">${data.audit.reason}</p>
      <div class="pval-bar-wrap">
        <div class="pval-bar-head">
          <span>Statistical Audit p-value: <code>${pval.toFixed(4)}</code></span>
          <span>Significance Threshold α = 0.05</span>
        </div>
        <div class="pval-track">
          <div class="pval-reject-zone"></div>
          <div class="pval-pin" style="left:${pinLeft}%"></div>
        </div>
      </div>
      <div class="comp-metrics">
        <div class="comp-kv"><div class="k">TV Dist to Clean Retrain</div><div class="v">${dist.mean_tv_distance.toFixed(4)}</div></div>
        <div class="comp-kv"><div class="k">|Δ Loss| vs Retrain</div><div class="v">${dist.mean_abs_loss_diff.toFixed(4)}</div></div>
        <div class="comp-kv"><div class="k">Erased Conf (Before→After)</div><div class="v">${(data.erasure_impact.true_conf_before * 100).toFixed(0)}% → ${(data.erasure_impact.true_conf_after * 100).toFixed(0)}%</div></div>
        <div class="comp-kv"><div class="k">${isQuantum ? "Quantum Circuits" : "Agreement vs Retrain"}</div><div class="v">${isQuantum ? (comp.circuit_evals || 0).toLocaleString() : (dist.prediction_agreement * 100).toFixed(1) + "%"}</div></div>
      </div>
    `;
  }

  // ---------------- Downloads & Reset ----------------
  function downloadFile(filename, text, mime) {
    const blob = new Blob([text], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function buildExecutiveMarkdown(r) {
    const sc = r.scenario || {};
    return [
      `# Meridian Corp — Signed AI Unlearning Compliance Certificate`,
      ``,
      `- **Certificate ID:** \`${r.receipt_id}\``,
      `- **Issued (UTC):** ${r.timestamp_utc}`,
      `- **Incident:** ${sc.ticket_number || "Custom"} — ${sc.title || r.request.erasure_mode}`,
      `- **Unlearning Strategy:** \`${r.request.method}\` | **CUDA-Q Mode:** \`${r.request.quantum_mode}\``,
      `- **Forgotten Records:** ${r.request.n_forgotten} (SHA-256: \`${r.request.forget_indices_sha256}\`)`,
      ``,
      `## Independent Privacy Auditor Verdicts`,
      ``,
      `| Engine | Verdict | Audit p-value | TV Dist to Retrain | Erased Conf (Before → After) | Mailroom Acc (Δ) | Speedup |`,
      `|---|---|---:|---:|---|---|---:|`,
      `| Classical MLP (4,810p) | **${r.classical.audit.verdict}** | ${r.classical.audit.p_value} | ${r.classical.distance_to_retrained.mean_tv_distance} | ${(r.classical.erasure_impact.true_conf_before * 100).toFixed(1)}% → ${(r.classical.erasure_impact.true_conf_after * 100).toFixed(1)}% | ${(r.classical.utility.test_acc_after * 100).toFixed(1)}% (${(r.classical.utility.delta_test_acc * 100).toFixed(2)} pp) | ${r.classical.compute.speedup_factor}× |`,
      `| NVIDIA CUDA-Q VQC (178p) | **${r.quantum.audit.verdict}** | ${r.quantum.audit.p_value} | ${r.quantum.distance_to_retrained.mean_tv_distance} | ${(r.quantum.erasure_impact.true_conf_before * 100).toFixed(1)}% → ${(r.quantum.erasure_impact.true_conf_after * 100).toFixed(1)}% | ${(r.quantum.utility.test_acc_after * 100).toFixed(1)}% (${(r.quantum.utility.delta_test_acc * 100).toFixed(2)} pp) | ${r.quantum.compute.speedup_factor}× |`,
      ``,
      `## Quantum Noise Insight`,
      `> **${r.quantum_noise_insight.headline}:** ${r.quantum_noise_insight.detail}`,
      ``,
    ].join("\n");
  }

  async function resetPortal(returnToAct = 1) {
    if (!state.online) return;
    try {
      await apiFetch("/api/reset", { method: "POST", body: JSON.stringify({ quantum_mode: state.quantumMode }) });
    } catch (_) {}
    state.activeScenarioId = null;
    state.loadedScenarioData = null;
    state.lastReceipt = null;
    document.getElementById("btn-goto-act3").disabled = true;
    document.getElementById("btn-exec-corporate-erasure").disabled = true;
    document.getElementById("btn-goto-act4").disabled = true;
    document.getElementById("evidence-empty").hidden = false;
    document.getElementById("evidence-loaded").hidden = true;
    document.getElementById("evidence-badge").textContent = "No Ticket Loaded";
    document.getElementById("evidence-badge").className = "badge badge-neutral";
    document.getElementById("showdown-empty").hidden = false;
    document.getElementById("showdown-results").hidden = true;
    document.getElementById("verdict-empty").hidden = false;
    document.getElementById("verdict-content").hidden = true;
    await loadScenariosAndMailroom();
    await runPadPredict();
    goToAct(returnToAct);
  }

  function syncQuantumModeButtons() {
    document.querySelectorAll("[data-story-qmode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.storyQmode === state.quantumMode);
    });
  }

  function init() {
    // Act Stepper & Navigation buttons
    document.querySelectorAll(".act-step").forEach((btn) => {
      btn.addEventListener("click", () => goToAct(btn.dataset.act));
    });
    document.querySelectorAll("[data-nav-act]").forEach((btn) => {
      btn.addEventListener("click", () => goToAct(btn.dataset.navAct));
    });
    document.getElementById("btn-goto-act2").addEventListener("click", () => goToAct(2));
    document.getElementById("btn-goto-act3").addEventListener("click", () => goToAct(3));
    document.getElementById("btn-goto-act4").addEventListener("click", () => goToAct(4));
    document.getElementById("btn-showdown-to-act4").addEventListener("click", () => goToAct(4));
    document.getElementById("btn-test-in-pad").addEventListener("click", () => goToAct(2));

    document.getElementById("btn-cycle-mailroom").addEventListener("click", () => {
      state.mailroomOffset = (state.mailroomOffset + 5) % Math.max(1, state.mailroomStream.length);
      renderMailroomStream();
    });

    document.getElementById("story-method").addEventListener("change", (e) => {
      state.method = e.target.value;
    });
    document.querySelectorAll("[data-story-qmode]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        state.quantumMode = btn.dataset.storyQmode;
        syncQuantumModeButtons();
        if (state.activeScenarioId) {
          await loadScenario(state.activeScenarioId);
        } else {
          await loadScenariosAndMailroom();
        }
      });
    });

    document.getElementById("btn-exec-corporate-erasure").addEventListener("click", executeCorporateErasure);
    document.getElementById("btn-global-reset").addEventListener("click", () => resetPortal(1));
    document.getElementById("btn-replay-incident").addEventListener("click", () => resetPortal(2));

    document.getElementById("btn-download-cert-json").addEventListener("click", () => {
      if (!state.lastReceipt) return;
      downloadFile(`${state.lastReceipt.receipt_id}.json`, JSON.stringify(state.lastReceipt, null, 2), "application/json");
    });
    document.getElementById("btn-download-cert-md").addEventListener("click", () => {
      if (!state.lastReceipt) return;
      downloadFile(`${state.lastReceipt.receipt_id}.md`, buildExecutiveMarkdown(state.lastReceipt), "text/markdown;charset=utf-8");
    });

    // 28x28 Voucher Pad controls
    const pad = document.getElementById("voucher-pad-28");
    pad.addEventListener("contextmenu", (e) => e.preventDefault());
    pad.addEventListener("pointerdown", (e) => {
      state.padDrawing = true;
      pad.setPointerCapture(e.pointerId);
      paintPad28(e, e.button === 2);
    });
    pad.addEventListener("pointermove", (e) => {
      if (!state.padDrawing) return;
      paintPad28(e, (e.buttons & 2) !== 0);
    });
    const endDraw = () => { state.padDrawing = false; };
    pad.addEventListener("pointerup", endDraw);
    pad.addEventListener("pointercancel", endDraw);

    document.getElementById("btn-vpad-draw").addEventListener("click", () => {
      state.padTool = "draw";
      document.getElementById("btn-vpad-draw").classList.add("active-tool");
      document.getElementById("btn-vpad-erase").classList.remove("active-tool");
    });
    document.getElementById("btn-vpad-erase").addEventListener("click", () => {
      state.padTool = "erase";
      document.getElementById("btn-vpad-erase").classList.add("active-tool");
      document.getElementById("btn-vpad-draw").classList.remove("active-tool");
    });
    document.getElementById("btn-vpad-clear").addEventListener("click", () => {
      state.pad28.fill(0);
      render28x28Pad();
      document.getElementById("vpad-caption").textContent = "Blank voucher pad";
      schedulePadPredict(20);
    });
    document.getElementById("btn-stamp-alex").addEventListener("click", () => {
      // Stamp Alex Rivera's distinct top-left corner signature on the 28x28 canvas
      for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) state.pad28[r * 28 + c] = Math.max(state.pad28[r * 28 + c], 0.95);
      render28x28Pad();
      document.getElementById("vpad-caption").textContent = "Stamped Alex Rivera corner signature";
      schedulePadPredict(20);
    });
    document.getElementById("btn-stamp-smudge").addEventListener("click", () => {
      // Apply Finance scanner horizontal smudge across center rows
      for (let r = 11; r <= 16; r++) for (let c = 0; c < 28; c++) state.pad28[r * 28 + c] = Math.min(1, state.pad28[r * 28 + c] * 0.5 + 0.72);
      render28x28Pad();
      document.getElementById("vpad-caption").textContent = "Applied Finance scanner horizontal smudge";
      schedulePadPredict(20);
    });
    document.getElementById("btn-vpad-load-incident").addEventListener("click", () => {
      const av = state.loadedScenarioData?.affected_vouchers;
      if (av && av.length) {
        load8x8Into28x28Pad(av[0].pixels, `${av[0].voucher_id} (Dept ${av[0].session_label}: ${av[0].session_department})`);
      } else if (state.mailroomStream.length) {
        const m = state.mailroomStream[0];
        load8x8Into28x28Pad(m.pixels, `${m.voucher_id} (Dept ${m.true_label}: ${m.department})`);
      }
    });

    render28x28Pad();
    loadScenariosAndMailroom();
  }

  global.MeridianStory = { init, refresh: loadScenariosAndMailroom };
})(window);
