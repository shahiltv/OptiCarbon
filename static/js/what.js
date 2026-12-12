(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const metaNode = $("whatif-meta");
  if (!metaNode) {
    console.error(
      "Module 11: <script id='whatif-meta'> is missing from what.html",
    );
    return;
  }
  let meta;
  try {
    meta = JSON.parse(metaNode.textContent);
  } catch (e) {
    console.error("Invalid Module 11 metadata", e);
    return;
  }

  // slider element id -> lever name used by module_11.py
  const SLIDERS = {
    wfLoad: "load_change",
    wfTemperature: "temperature_change",
    wfEfficiency: "efficiency_improvement",
    wfAir: "compressed_air_reduction",
    wfIdle: "idle_energy_reduction",
    wfPeak: "peak_load_shifting",
    wfEmission: "emission_factor_reduction",
  };
  const sliders = Object.entries(SLIDERS)
    .map(([id, name]) => ({ id, name, el: $(id), out: $(id + "Value") }))
    .filter((s) => s.el);
  const state = { result: null, saved: [], busy: false };

  const num = (v, d = 2) =>
    v == null || !Number.isFinite(Number(v))
      ? "—"
      : Number(v).toLocaleString("en-IN", { maximumFractionDigits: d });
  const money = (v) => (v == null ? "—" : "₹" + num(v, 2));
  const esc = (s) =>
    String(s ?? "").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );

  // CSS display rules (e.g. .wf-loading {display:flex}) override the `hidden`
  // attribute, so toggle inline display as well.
  const toggle = (el, on) => {
    if (!el) return;
    el.hidden = !on;
    el.style.display = on ? "" : "none";
  };
  function showError(msg) {
    const box = $("wfError");
    if (!box) return alert(msg);
    box.textContent = msg || "";
    toggle(box, !!msg);
  }
  function pill(value) {
    const good = ["Feasible", "High"];
    const bad = ["Outside Historical Support", "Low"];
    const color = good.includes(value)
      ? "#4ADE80"
      : bad.includes(value)
        ? "#F18B9B"
        : "#FBBF24";
    return `<span style="color:${color};font-weight:600">${esc(value || "—")}</span>`;
  }
  async function api(url, options = {}) {
    const res = await fetch(url, {
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.ok === false)
      throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  }

  // ---------- sliders ----------
  function leverText(name, v) {
    const l = (meta.levers || {})[name] || {};
    const unit = l.unit === "°C" ? " °C" : l.unit || "";
    return `${v > 0 && l.min < 0 ? "+" : ""}${num(v, 2)}${unit}`;
  }
  function updateLabels() {
    sliders.forEach((s) => {
      const l = (meta.levers || {})[s.name];
      if (l && !l.available) return;
      if (s.out) s.out.textContent = leverText(s.name, Number(s.el.value));
    });
  }
  function initSliders() {
    sliders.forEach((s) => {
      const l = (meta.levers || {})[s.name];
      if (!l) return;
      s.el.min = l.min;
      s.el.max = l.max;
      s.el.step = l.step;
      if (!l.available) {
        s.el.disabled = true;
        s.el.title = l.reason || "Unavailable";
        if (s.out) s.out.textContent = "n/a";
        s.el
          .closest(".wf-lever")
          ?.setAttribute("title", l.reason || "Unavailable");
      }
      s.el.addEventListener("input", () => {
        if ($("wfPreset")) $("wfPreset").value = "";
        updateLabels();
      });
    });
    updateLabels();
  }
  function setLevers(map = {}) {
    sliders.forEach((s) => {
      if (!s.el.disabled) s.el.value = map[s.name] ?? 0;
    });
    updateLabels();
  }
  function leverValues() {
    const out = {};
    sliders.forEach((s) => {
      if (!s.el.disabled) out[s.name] = Number(s.el.value);
    });
    return out;
  }
  function payload() {
    const levers = leverValues();
    if (!Object.values(levers).some((v) => v !== 0))
      throw new Error("Move at least one parameter away from zero.");
    return {
      source: $("wfSource").value,
      machine_id: $("wfMachine").value || "all",
      levers,
      economics: {
        energy_price_inr_per_kwh: Number($("wfEnergyPrice").value),
        carbon_price_inr_per_tonne: Number($("wfCarbonPrice").value),
      },
    };
  }

  // ---------- rendering ----------
  function render(r) {
    state.result = r;
    toggle($("wfEmpty"), false);
    toggle($("wfResultsContent"), true);
    const c = r.comparison,
      b = r.baseline,
      s = r.scenario;

    $("wfEnergySaving").textContent = `${num(c.energy_reduction_kwh)} kWh`;
    $("wfEnergyPercent").textContent =
      `${num(c.energy_reduction_percent)}% vs predicted baseline`;
    $("wfCo2Saving").textContent = `${num(c.co2_reduction_kg)} kg`;
    $("wfCo2Percent").textContent =
      `${num(c.co2_reduction_percent)}% vs predicted baseline`;
    $("wfCostSaving").textContent = money(c.cost_savings_inr);
    const pc = r.production?.change_percent;
    $("wfProductionImpact").textContent =
      pc == null ? "—" : `${pc > 0 ? "+" : ""}${num(pc)}%`;

    $("wfFeasibility").innerHTML = pill(r.feasibility);
    $("wfConfidence").innerHTML = pill(r.confidence);
    $("wfModelQuality").textContent = r.model_quality || "—";
    $("wfDataSupport").textContent = r.data_support || "—";

    const row = (label, x, y, f) =>
      `<tr><td>${esc(label)}</td><td>${f(x)}</td><td>${f(y)}</td><td>${f(y == null || x == null ? null : y - x)}</td></tr>`;
    $("wfComparisonTable").innerHTML = [
      row("Energy (kWh)", b.energy_kwh, s.energy_kwh, num),
      row("CO₂ (kg)", b.co2_kg, s.co2_kg, num),
      row("Energy cost", b.energy_cost, s.energy_cost, money),
      row("Carbon cost", b.carbon_cost, s.carbon_cost, money),
      row("Total cost", b.total_cost, s.total_cost, money),
      row("Units produced", b.units, s.units, num),
      row("Energy per unit (kWh)", b.energy_per_unit, s.energy_per_unit, (v) =>
        num(v, 4),
      ),
    ].join("");

    $("wfMachineTable").innerHTML =
      (r.machines || [])
        .map(
          (m) =>
            `<tr><td>${esc(m.machine_id)}</td><td>${num(m.baseline_energy_kwh)}</td><td>${num(m.scenario_energy_kwh)}</td><td>${num(m.energy_savings_kwh)}</td><td>${num(m.co2_savings_kg)}</td></tr>`,
        )
        .join("") || `<tr><td colspan="5">No machine results.</td></tr>`;

    drawWaterfall(r.waterfall || []);
    $("wfWarnings").innerHTML = (r.warnings || []).length
      ? r.warnings.map((w) => `<div>⚠ ${esc(w)}</div>`).join("")
      : "No warnings reported.";
    $("wfAssumptions").innerHTML = (r.assumptions || [])
      .map((a) => `<li>${esc(a)}</li>`)
      .join("");
    $("wfDecisionReport").innerHTML =
      (r.report || []).map((l) => `<p>${esc(l)}</p>`).join("") +
      `<p><em>${esc(r.disclaimer || "")}</em></p>`;
  }

  function drawWaterfall(items) {
    const host = $("wfWaterfall");
    if (!items.length) {
      host.textContent = "No breakdown available.";
      return;
    }
    const max = Math.max(...items.map((i) => Math.abs(i.energy_kwh)), 1e-9);
    host.innerHTML = items
      .map((i) => {
        const w = Math.max(2, (Math.abs(i.energy_kwh) / max) * 100);
        const color = i.energy_kwh >= 0 ? "#4ADE80" : "#F18B9B";
        return `<div style="margin:8px 0"><div style="display:flex;justify-content:space-between;font-size:13px"><span>${esc(i.label)}</span><span>${num(i.energy_kwh)} kWh · ${num(i.co2_kg)} kg · ${money(i.cost_inr)}</span></div><div style="background:rgba(255,255,255,.08);border-radius:4px;height:8px"><div style="width:${w}%;height:8px;border-radius:4px;background:${color}"></div></div></div>`;
      })
      .join("");
  }

  function drawSweep(data) {
    const host = $("wfSensitivity");
    const rows = data.results || [];
    if (!rows.length) {
      host.textContent = "No sensitivity results.";
      return;
    }
    const xs = rows.map((r) => r.value),
      ys = rows.map((r) => r.energy_reduction_kwh);
    const W = 560,
      H = 240,
      P = 46;
    const minX = Math.min(...xs),
      maxX = Math.max(...xs);
    const minY = Math.min(0, ...ys),
      maxY = Math.max(0, ...ys);
    const X = (v) => P + ((v - minX) / (maxX - minX || 1)) * (W - 2 * P);
    const Y = (v) => H - P - ((v - minY) / (maxY - minY || 1)) * (H - 2 * P);
    const pts = rows
      .map((r) => `${X(r.value)},${Y(r.energy_reduction_kwh)}`)
      .join(" ");
    host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto" role="img" aria-label="Sensitivity of energy reduction to ${esc(data.label)}">
      <line x1="${P}" y1="${Y(0)}" x2="${W - P}" y2="${Y(0)}" stroke="#625A70" stroke-dasharray="4 4"/>
      <line x1="${P}" y1="${P}" x2="${P}" y2="${H - P}" stroke="#625A70"/>
      <polyline points="${pts}" fill="none" stroke="#C084FC" stroke-width="3" stroke-linejoin="round"/>
      ${rows.map((r) => `<circle cx="${X(r.value)}" cy="${Y(r.energy_reduction_kwh)}" r="4" fill="#A78BFA"><title>${num(r.value)} → ${num(r.energy_reduction_kwh)} kWh</title></circle>`).join("")}
      <text x="${P}" y="${H - 22}" font-size="11" fill="#AAA5B8">${num(minX)}</text>
      <text x="${W - P}" y="${H - 22}" font-size="11" fill="#AAA5B8" text-anchor="end">${num(maxX)}</text>
      <text x="${W / 2}" y="${H - 6}" font-size="12" fill="#AAA5B8" text-anchor="middle">${esc(data.label)} (${esc(data.unit)})</text>
      <text x="${P + 4}" y="${P - 8}" font-size="11" fill="#AAA5B8">Energy reduction (kWh)</text></svg>`;
  }

  async function runSweep(r, p) {
    const host = $("wfSensitivity");
    const levers = Object.keys(r.levers || {});
    if (!levers.length) return;
    // sweep the lever with the biggest standalone energy effect
    const label2name = Object.fromEntries(
      Object.entries(meta.levers).map(([n, l]) => [l.label, n]),
    );
    const top = [...(r.waterfall || [])]
      .filter((w) => label2name[w.label])
      .sort((a, b) => Math.abs(b.energy_kwh) - Math.abs(a.energy_kwh))[0];
    const lever = top ? label2name[top.label] : levers[0];
    host.textContent = "Calculating sensitivity…";
    try {
      const data = await api("/what-if/sweep", {
        method: "POST",
        body: JSON.stringify({
          lever,
          source: p.source,
          machine_id: p.machine_id,
          base_levers: p.levers,
          economics: p.economics,
        }),
      });
      drawSweep(data);
    } catch (e) {
      host.textContent = e.message;
    }
  }

  // ---------- actions ----------
  async function runSimulation() {
    if (state.busy) return;
    showError("");
    let p;
    try {
      p = payload();
    } catch (e) {
      return showError(e.message);
    }
    state.busy = true;
    $("wfRun").disabled = true;
    toggle($("wfLoading"), true);
    try {
      const result = await api("/what-if/simulate", {
        method: "POST",
        body: JSON.stringify(p),
      });
      render(result);
      runSweep(result, p);
    } catch (e) {
      showError(e.message);
    } finally {
      state.busy = false;
      $("wfRun").disabled = false;
      toggle($("wfLoading"), false);
    }
  }

  function resetAll() {
    setLevers({});
    if ($("wfPreset")) $("wfPreset").value = "";
    showError("");
    state.result = null;
    toggle($("wfResultsContent"), false);
    toggle($("wfEmpty"), true);
  }

  async function saveScenario() {
    try {
      if (!state.result) throw new Error("Run a simulation before saving.");
      const name = (prompt("Scenario name:") || "").trim();
      if (!name) return;
      await api("/what-if/saved", {
        method: "POST",
        body: JSON.stringify({ ...payload(), name }),
      });
      await refreshSaved();
    } catch (e) {
      showError(e.message);
    }
  }

  function exportCsv() {
    const r = state.result;
    if (!r) return showError("Run a simulation before exporting.");
    const lines = [["section", "name", "baseline", "scenario", "difference"]];
    const add = (n, b, s) => lines.push(["summary", n, b, s, s - b]);
    add("energy_kwh", r.baseline.energy_kwh, r.scenario.energy_kwh);
    add("co2_kg", r.baseline.co2_kg, r.scenario.co2_kg);
    add("total_cost_inr", r.baseline.total_cost, r.scenario.total_cost);
    Object.entries(r.levers).forEach(([k, v]) =>
      lines.push(["lever", k, "", v, ""]),
    );
    (r.machines || []).forEach((m) =>
      lines.push([
        "machine",
        m.machine_id,
        m.baseline_energy_kwh,
        m.scenario_energy_kwh,
        -m.energy_savings_kwh,
      ]),
    );
    const csv = lines
      .map((l) => l.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(","))
      .join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = `whatif_${r.scenario_id.slice(0, 8)}.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  async function refreshSaved() {
    try {
      const data = await api("/what-if/saved");
      state.saved = data.items || [];
      const body = $("wfSavedTable");
      if (!state.saved.length) {
        body.innerHTML = `<tr><td colspan="5" class="wf-table-empty">No saved scenarios available.</td></tr>`;
        return;
      }
      body.innerHTML = state.saved
        .map((it) => {
          const c = it.result?.comparison || {};
          return `<tr><td>${esc(it.name)}<br><small>${esc(it.machine_id)}</small></td><td>${num(c.energy_reduction_kwh)} kWh</td><td>${num(c.co2_reduction_kg)} kg</td><td>${money(c.cost_savings_inr)}</td><td><button type="button" class="wf-btn wf-btn-outline" data-load="${esc(it.saved_id)}">Load</button> <button type="button" class="wf-btn wf-btn-outline" data-del="${esc(it.saved_id)}">Delete</button></td></tr>`;
        })
        .join("");
    } catch (e) {
      showError(e.message);
    }
  }

  $("wfSavedTable").addEventListener("click", async (ev) => {
    const load = ev.target.closest("[data-load]");
    const del = ev.target.closest("[data-del]");
    if (load) {
      const it = state.saved.find((x) => x.saved_id === load.dataset.load);
      if (!it) return;
      const p = it.payload || {};
      if (p.source) $("wfSource").value = p.source;
      $("wfMachine").value = p.machine_id || "all";
      setLevers(p.levers || {});
      runSimulation();
    } else if (del && confirm("Delete this saved scenario?")) {
      try {
        await api(`/what-if/saved/${encodeURIComponent(del.dataset.del)}`, {
          method: "DELETE",
        });
        await refreshSaved();
      } catch (e) {
        showError(e.message);
      }
    }
  });

  $("wfPreset")?.addEventListener("change", (ev) => {
    const preset = (meta.presets || []).find(
      (p) => p.value === ev.target.value,
    );
    setLevers(preset ? preset.levers : {});
  });
  $("wfRun").addEventListener("click", runSimulation);
  $("wfReset").addEventListener("click", resetAll);
  $("wfSave").addEventListener("click", saveScenario);
  $("wfExport").addEventListener("click", exportCsv);
  $("wfRefreshSaved").addEventListener("click", refreshSaved);

  toggle($("wfLoading"), false);
  toggle($("wfError"), false);
  toggle($("wfResultsContent"), false);
  initSliders();
  refreshSaved();
  if (meta.status !== "ready")
    showError(
      meta.message || "Module 11 is not ready. Check the application logs.",
    );
})();
