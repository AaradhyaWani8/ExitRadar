import {
  FEATURE_LABELS,
  parseCsvText,
  scoreBatch,
  scoreEmployee,
} from "./scorer.js";
import {
  renderFairnessChart,
  renderGlobalShapChart,
  renderHorizontalRateChart,
  renderMetricCurveChart,
  renderVerticalRateChart,
} from "./charts.js";

const state = {
  model: null,
  dashboard: null,
  edaDim: "overtime",
  modelSplit: "oof",
  curveType: "pr",
  fairnessGroup: "Gender",
  playbookTier: "all",
  simInput: {},
  activeWhatIf: new Set(),
  batchResult: null,
};

function escapeHtml(val) {
  return String(val)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtUsd(val, withSign = false) {
  const abs = Math.abs(Math.round(val)).toLocaleString("en-US");
  if (val < 0) return `-$${abs}`;
  return withSign && val > 0 ? `+$${abs}` : `$${abs}`;
}

function fmtPct(val, digits = 1) {
  return `${(val * 100).toFixed(digits)}%`;
}

function setStatus(message) {
  const el = document.getElementById("app-status");
  if (!el) return;
  if (!message) {
    el.hidden = true;
    el.textContent = "";
  } else {
    el.textContent = message;
    el.hidden = false;
  }
}

/* ==========================================================================
   Theme, Scroll Progress, Subtle Parallax, Reveals & Animated KPI Counters
   ========================================================================== */
function initTheme() {
  const saved = localStorage.getItem("exitradar-theme");
  const initial = saved === "light" ? "light" : "dark";
  applyTheme(initial);

  document.getElementById("theme-toggle").addEventListener("click", () => {
    const next =
      document.documentElement.getAttribute("data-theme") === "dark"
        ? "light"
        : "dark";
    applyTheme(next);
    localStorage.setItem("exitradar-theme", next);
  });
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const btn = document.getElementById("theme-toggle");
  if (btn) {
    btn.setAttribute(
      "aria-label",
      theme === "dark" ? "Switch to light mode" : "Switch to dark mode"
    );
  }
}

function initScrollEffects() {
  const bar = document.getElementById("scroll-progress");
  const glow = document.querySelector(".hero-glow");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const onScroll = () => {
    const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
    const pct = maxScroll > 0 ? (window.scrollY / maxScroll) * 100 : 0;
    if (bar) bar.style.width = `${Math.min(100, Math.max(0, pct))}%`;
    if (glow && !reduceMotion) {
      glow.style.transform = `translate3d(0, ${Math.min(120, window.scrollY * 0.16)}px, 0)`;
    }
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Scroll-triggered reveal observer
  const reveals = document.querySelectorAll(".reveal");
  if (reduceMotion || !("IntersectionObserver" in window)) {
    reveals.forEach((el) => el.classList.add("in-view"));
  } else {
    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("in-view");
            obs.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08 }
    );
    reveals.forEach((el) => obs.observe(el));
  }

  // Active nav highlight
  const sections = document.querySelectorAll("main section[id]");
  const navLinks = document.querySelectorAll(".nav-links a");
  if ("IntersectionObserver" in window) {
    const navObs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = entry.target.id;
            navLinks.forEach((a) =>
              a.classList.toggle("active", a.getAttribute("href") === `#${id}`)
            );
          }
        });
      },
      { rootMargin: "-35% 0px -55% 0px" }
    );
    sections.forEach((s) => navObs.observe(s));
  }

  // Animated KPI counters
  const kpiNums = document.querySelectorAll("[data-count]");
  if (!reduceMotion && "IntersectionObserver" in window) {
    const counterObs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          animateCounter(entry.target);
          counterObs.unobserve(entry.target);
        });
      },
      { threshold: 0.4 }
    );
    kpiNums.forEach((el) => counterObs.observe(el));
  }
}

function animateCounter(el) {
  const target = Number(el.dataset.count);
  const prefix = el.dataset.prefix || "";
  const suffix = el.dataset.suffix || "";
  const isInt = Number.isInteger(target);
  const duration = 720;
  const start = performance.now();

  const tick = (now) => {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    const cur = target * eased;
    el.textContent = `${prefix}${
      isInt ? Math.round(cur).toLocaleString("en-US") : cur.toFixed(1)
    }${suffix}`;
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

/* ==========================================================================
   Section 3: Cross-Filtered Interactive EDA + Global TreeSHAP
   ========================================================================== */
function initEdaSection() {
  const { filters, shap } = state.dashboard;
  const deptSel = document.getElementById("filter-dept");
  const roleSel = document.getElementById("filter-role");
  const otSel = document.getElementById("filter-ot");

  filters.departments.forEach((d) => {
    deptSel.appendChild(new Option(d, d));
  });

  const populateRoles = (dept) => {
    const prev = roleSel.value;
    roleSel.innerHTML = "";
    roleSel.appendChild(new Option("All Job Roles", "ALL"));
    const list = dept === "ALL" ? filters.roles : filters.roles_by_dept[dept] || [];
    list.forEach((r) => roleSel.appendChild(new Option(r, r)));
    roleSel.value = list.includes(prev) ? prev : "ALL";
  };
  populateRoles("ALL");

  deptSel.addEventListener("change", () => {
    populateRoles(deptSel.value);
    updateEdaCharts();
  });
  roleSel.addEventListener("change", updateEdaCharts);
  otSel.addEventListener("change", updateEdaCharts);

  document.getElementById("filter-reset").addEventListener("click", () => {
    deptSel.value = "ALL";
    populateRoles("ALL");
    otSel.value = "ALL";
    updateEdaCharts();
  });

  document.querySelectorAll("#eda-dim-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll("#eda-dim-toggle .seg-btn")
        .forEach((b) => b.classList.toggle("active", b === btn));
      state.edaDim = btn.dataset.dim;
      updateEdaCharts();
    });
  });

  updateEdaCharts();
  renderGlobalShapChart(
    document.getElementById("chart-global-shap"),
    shap.global_top12,
    FEATURE_LABELS
  );
}

function updateEdaCharts() {
  const dept = document.getElementById("filter-dept").value;
  const role = document.getElementById("filter-role").value;
  const ot = document.getElementById("filter-ot").value;
  const baseRate = state.dashboard.meta.attrition_rate;

  const filtered = state.dashboard.eda_records.filter((r) => {
    if (dept !== "ALL" && r.d !== dept) return false;
    if (role !== "ALL" && r.r !== role) return false;
    if (ot !== "ALL" && String(r.o) !== ot) return false;
    return true;
  });

  const leavers = filtered.reduce((acc, r) => acc + r.y, 0);
  const rate = filtered.length ? leavers / filtered.length : 0;
  document.getElementById("eda-cohort-summary").textContent =
    `Showing ${filtered.length.toLocaleString("en-US")} employees | ${leavers} leavers (${fmtPct(rate)} attrition)`;

  // Role breakdown
  const byRole = new Map();
  filtered.forEach((r) => {
    const cur = byRole.get(r.r) || { label: r.r, count: 0, leavers: 0 };
    cur.count += 1;
    cur.leavers += r.y;
    byRole.set(r.r, cur);
  });
  const roleItems = [...byRole.values()]
    .map((x) => ({ ...x, rate: x.count ? x.leavers / x.count : 0 }))
    .sort((a, b) => b.rate - a.rate);

  renderHorizontalRateChart(
    document.getElementById("chart-role-attrition"),
    roleItems,
    baseRate
  );

  // Secondary dimension breakdown
  let secondaryItems = [];
  if (state.edaDim === "overtime") {
    const specs = [
      { key: 0, label: "No Overtime" },
      { key: 1, label: "Works Overtime" },
    ];
    secondaryItems = specs
      .map((s) => {
        const sub = filtered.filter((r) => r.o === s.key);
        const l = sub.reduce((a, r) => a + r.y, 0);
        return { label: s.label, count: sub.length, leavers: l, rate: sub.length ? l / sub.length : 0 };
      })
      .filter((x) => x.count > 0);
  } else if (state.edaDim === "satisfaction") {
    const labels = { 1: "1 Low", 2: "2 Med", 3: "3 High", 4: "4 V.High" };
    secondaryItems = [1, 2, 3, 4]
      .map((k) => {
        const sub = filtered.filter((r) => r.s === k);
        const l = sub.reduce((a, r) => a + r.y, 0);
        return { label: labels[k], count: sub.length, leavers: l, rate: sub.length ? l / sub.length : 0 };
      })
      .filter((x) => x.count > 0);
  } else {
    const labels = { 1: "1 Bad", 2: "2 Good", 3: "3 Better", 4: "4 Best" };
    secondaryItems = [1, 2, 3, 4]
      .map((k) => {
        const sub = filtered.filter((r) => r.w === k);
        const l = sub.reduce((a, r) => a + r.y, 0);
        return { label: labels[k], count: sub.length, leavers: l, rate: sub.length ? l / sub.length : 0 };
      })
      .filter((x) => x.count > 0);
  }

  renderVerticalRateChart(
    document.getElementById("chart-secondary-eda"),
    secondaryItems,
    baseRate
  );
}

/* ==========================================================================
   Section 4: Model Comparison Table, PR/ROC Curve & Confusion Matrices
   ========================================================================== */
function initModelSection() {
  document.querySelectorAll("#model-split-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll("#model-split-toggle .seg-btn")
        .forEach((b) => b.classList.toggle("active", b === btn));
      state.modelSplit = btn.dataset.split;
      renderModelTable();
    });
  });

  document.querySelectorAll("#curve-type-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll("#curve-type-toggle .seg-btn")
        .forEach((b) => b.classList.toggle("active", b === btn));
      state.curveType = btn.dataset.curve;
      renderModelCurve();
    });
  });

  renderModelTable();
  renderModelCurve();
  renderConfusionMatrixBlock(
    document.getElementById("cm-default"),
    "Default Threshold (t = 0.50)",
    state.dashboard.model_results.winner_test_default
  );
  renderConfusionMatrixBlock(
    document.getElementById("cm-optimal"),
    `Business-Cost Optimal (t* = ${state.dashboard.meta.optimal_threshold.toFixed(2)})`,
    state.dashboard.model_results.winner_test_optimal
  );
}

function renderModelTable() {
  const { oof_comparison, test_comparison } = state.dashboard.model_results;
  const rows = state.modelSplit === "oof" ? oof_comparison : test_comparison;
  const winner = state.dashboard.meta.winner_model;

  const tbody = document.getElementById("model-table-body");
  tbody.innerHTML = rows
    .map((r) => {
      const isWinner = r.model === winner;
      return `
        <tr class="${isWinner ? "winner-row" : ""}">
          <td><strong>${escapeHtml(r.model)}</strong>${isWinner ? ' <span class="tier-badge tier-high" style="margin-left:6px;">Selected</span>' : ""}</td>
          <td class="num">${r.threshold.toFixed(2)}</td>
          <td class="num">${fmtPct(r.recall)}</td>
          <td class="num">${fmtPct(r.precision)}</td>
          <td class="num">${r.f1.toFixed(3)}</td>
          <td class="num"><strong>${r.pr_auc.toFixed(3)}</strong></td>
          <td class="num">${r.roc_auc.toFixed(3)}</td>
          <td class="num">${r.brier.toFixed(4)}</td>
          <td class="num">${fmtPct(r.flagged_rate)}</td>
          <td class="num">${fmtUsd(r.net_savings_usd, true)}</td>
        </tr>
      `;
    })
    .join("");
}

function renderModelCurve() {
  renderMetricCurveChart(
    document.getElementById("chart-model-curves"),
    state.curveType,
    state.dashboard.model_results.winner_curves,
    state.dashboard.meta,
    state.dashboard.model_results.winner_test_optimal
  );
}

function renderConfusionMatrixBlock(container, title, m) {
  container.innerHTML = `
    <div class="cm-title">
      <span>${escapeHtml(title)}</span>
      <span>${fmtUsd(m.net_savings_usd, true)}</span>
    </div>
    <div class="cm-grid">
      <div class="cm-cell"><strong>${m.tn}</strong><span>True Negative (Stayed)</span></div>
      <div class="cm-cell"><strong>${m.fp}</strong><span>False Positive (False Alarm)</span></div>
      <div class="cm-cell cm-cell-fn"><strong>${m.fn}</strong><span>False Negative (Missed Exit)</span></div>
      <div class="cm-cell cm-cell-tp"><strong>${m.tp}</strong><span>True Positive (Caught Exit)</span></div>
    </div>
    <div class="cm-foot">
      Recall ${fmtPct(m.recall)} | Precision ${fmtPct(m.precision)} | F1 ${m.f1.toFixed(3)} | Flagged ${m.flagged_count}/294
    </div>
  `;
}

/* ==========================================================================
   Section 5: Centerpiece Live Risk Simulator + What-If + Batch CSV Triage
   ========================================================================== */
function initSimulatorSection() {
  // Populate dynamic categorical selects from model OHE schema
  const schemaMap = Object.fromEntries(
    state.model.ohe_schema.map((s) => [s.column, s.categories])
  );
  ["Department", "JobRole", "EducationField"].forEach((col) => {
    const sel = document.getElementById(`in-${col}`);
    if (!sel || !schemaMap[col]) return;
    sel.innerHTML = "";
    schemaMap[col].forEach((cat) => sel.appendChild(new Option(cat, cat)));
  });

  // Position threshold tick mark dynamically on semicircle arc (center 140,150, r=108)
  positionThresholdTick(state.model.threshold);

  // Mode tab switching
  const tabSingle = document.getElementById("mode-tab-single");
  const tabBatch = document.getElementById("mode-tab-batch");
  const panelSingle = document.getElementById("panel-single");
  const panelBatch = document.getElementById("panel-batch");

  const setMode = (mode) => {
    const isSingle = mode === "single";
    tabSingle.classList.toggle("active", isSingle);
    tabBatch.classList.toggle("active", !isSingle);
    tabSingle.setAttribute("aria-selected", String(isSingle));
    tabBatch.setAttribute("aria-selected", String(!isSingle));
    panelSingle.hidden = !isSingle;
    panelBatch.hidden = isSingle;
  };

  tabSingle.addEventListener("click", () => setMode("single"));
  tabBatch.addEventListener("click", () => setMode("batch"));
  document.getElementById("hero-batch-jump").addEventListener("click", () => setMode("batch"));

  // Preset chips (exact Phase 4 High / Medium / Low test profiles)
  const presetHost = document.getElementById("sim-presets");
  state.dashboard.shap.presets.forEach((p, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-chip";
    btn.textContent = `${p.label} (${fmtPct(p.predicted_prob)})`;
    btn.title = p.subtitle;
    btn.addEventListener("click", () => {
      document
        .querySelectorAll(".preset-chip")
        .forEach((c) => c.classList.toggle("active", c === btn));
      loadSimulatorProfile(p.features);
    });
    presetHost.appendChild(btn);
    if (idx === 0) {
      btn.classList.add("active");
    }
  });

  document.getElementById("sim-reset").addEventListener("click", () => {
    document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
    loadSimulatorProfile(state.model.defaults);
  });

  // Bind all form controls for live <1ms scoring
  const form = document.getElementById("sim-form");
  form.querySelectorAll("[data-field]").forEach((input) => {
    const handler = () => {
      const field = input.dataset.field;
      const isNum = state.model.base_numeric_cols.includes(field);
      state.simInput[field] = isNum ? Number(input.value) : input.value;
      syncControlOutputs();
      runLiveSimulation();
    };
    input.addEventListener("input", handler);
    input.addEventListener("change", handler);
  });

  // Bind What-If action toggles
  document.querySelectorAll("#whatif-grid .whatif-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const action = btn.dataset.action;
      if (state.activeWhatIf.has(action)) {
        state.activeWhatIf.delete(action);
        btn.setAttribute("aria-pressed", "false");
      } else {
        state.activeWhatIf.add(action);
        btn.setAttribute("aria-pressed", "true");
      }
      runLiveSimulation();
    });
  });

  // Initialize with the High Risk showcase case so the gauge immediately feels alive
  const initialProfile =
    state.dashboard.shap.presets[0]?.features || state.model.defaults;
  loadSimulatorProfile(initialProfile);

  // Batch CSV Triage handlers
  initBatchTriage(setMode);
}

function positionThresholdTick(t) {
  const tickG = document.getElementById("gauge-threshold-tick");
  if (!tickG) return;
  const angle = Math.PI * (1 - t);
  const cx = 140;
  const cy = 150;
  const x1 = cx + 115 * Math.cos(angle);
  const y1 = cy - 115 * Math.sin(angle);
  const x2 = cx + 99 * Math.cos(angle);
  const y2 = cy - 99 * Math.sin(angle);
  const tx = cx + 128 * Math.cos(angle);
  const ty = cy - 125 * Math.sin(angle);

  tickG.innerHTML = `
    <line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="var(--text-primary)" stroke-width="2" stroke-linecap="round" />
    <text x="${tx.toFixed(1)}" y="${ty.toFixed(1)}" fill="var(--text-muted)" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="middle">t* ${Math.round(t * 100)}%</text>
  `;
}

function loadSimulatorProfile(profile) {
  state.simInput = { ...state.model.defaults, ...profile };
  const form = document.getElementById("sim-form");
  form.querySelectorAll("[data-field]").forEach((input) => {
    const field = input.dataset.field;
    if (state.simInput[field] !== undefined) {
      input.value = String(state.simInput[field]);
    }
  });
  syncControlOutputs();
  runLiveSimulation();
}

function syncControlOutputs() {
  const incomeOut = document.getElementById("out-MonthlyIncome");
  if (incomeOut) incomeOut.textContent = fmtUsd(state.simInput.MonthlyIncome);

  const numericOutputs = [
    "DistanceFromHome",
    "Age",
    "YearsAtCompany",
    "TotalWorkingYears",
    "NumCompaniesWorked",
    "YearsWithCurrManager",
    "YearsSinceLastPromotion",
    "JobSatisfaction",
    "WorkLifeBalance",
    "EnvironmentSatisfaction",
    "RelationshipSatisfaction",
    "YearsInCurrentRole",
    "PercentSalaryHike",
    "TrainingTimesLastYear",
  ];
  numericOutputs.forEach((col) => {
    const out = document.getElementById(`out-${col}`);
    if (out) out.textContent = String(state.simInput[col]);
  });

  const roleMed =
    state.model.role_income_medians[state.simInput.JobRole] ||
    state.model.global_income_median;
  const ratio = state.simInput.MonthlyIncome / roleMed;
  document.getElementById("peer-pay-hint").textContent =
    `Peer pay ratio: ${ratio.toFixed(2)}x ${state.simInput.JobRole} median (${fmtUsd(roleMed)})`;
}

function runLiveSimulation() {
  const res = scoreEmployee(state.simInput, state.model);
  const probPct = res.probability * 100;

  // Update radar gauge arc & badge
  const arc = document.getElementById("gauge-arc");
  const arcColor =
    res.riskTier === "High"
      ? "var(--accent)"
      : res.riskTier === "Medium"
      ? "var(--amber)"
      : "var(--teal)";
  arc.style.stroke = arcColor;
  arc.setAttribute("stroke-dasharray", `${Math.min(100, Math.max(0.5, probPct)).toFixed(2)} 100`);

  const badge = document.getElementById("gauge-tier-badge");
  badge.textContent = `${res.riskTier} Risk`;
  badge.className = `tier-badge tier-${res.riskTier.toLowerCase()}`;

  document.getElementById("gauge-prob").textContent = `${probPct.toFixed(1)}%`;
  document.getElementById("gauge-flag-status").textContent = res.flagged
    ? `Above action threshold (t* = ${Math.round(state.model.threshold * 100)}%) — HR outreach recommended`
    : res.riskTier === "Medium"
    ? "Monitoring zone — preventive manager check-in"
    : "Below action threshold — standard cadence";

  document.getElementById("gauge-meta-line").textContent =
    `Engineered: Peer Pay ${res.engineered.IncomeVsRoleMedian.toFixed(2)}x | SatIdx ${res.engineered.SatisfactionIndex.toFixed(2)} | Yrs/Co ${res.engineered.YearsPerCompany.toFixed(1)} | OT-Diseng ${res.engineered.OverTimeDisengagement.toFixed(2)}`;

  // Render top 6 Why This Score drivers
  const top6 = res.contributions.slice(0, 6);
  const maxAbs = Math.max(0.25, ...top6.map((c) => Math.abs(c.logOddsDelta)));
  const whyHost = document.getElementById("why-bars");

  whyHost.innerHTML = top6
    .map((c) => {
      const up = c.logOddsDelta >= 0;
      const pctW = Math.min(50, (Math.abs(c.logOddsDelta) / maxAbs) * 48);
      const leftPos = up ? 50 : 50 - pctW;
      const color = up ? "var(--accent)" : "var(--teal)";
      const signStr = `${up ? "+" : ""}${c.logOddsDelta.toFixed(2)}`;
      return `
        <div class="why-row">
          <div class="why-label">${escapeHtml(c.label)} <span class="why-val">(${escapeHtml(c.displayValue)})</span></div>
          <div class="why-delta" style="color:${color}">${signStr}</div>
          <div class="why-track">
            <div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:var(--border-strong);"></div>
            <div class="why-fill" style="left:${leftPos.toFixed(1)}%;width:${pctW.toFixed(1)}%;background:${color};"></div>
          </div>
        </div>
      `;
    })
    .join("");

  // Evaluate active What-If counterfactual actions
  updateWhatIfReadout(res);
}

function updateWhatIfReadout(baseRes) {
  const host = document.getElementById("whatif-summary");
  if (state.activeWhatIf.size === 0) {
    host.textContent =
      "Toggle any action above to compare current vs. post-intervention exit risk.";
    return;
  }

  const modified = { ...state.simInput };
  const notes = [];

  if (state.activeWhatIf.has("no_overtime")) {
    modified.OverTime = "No";
    notes.push("OverTime = No");
  }
  if (state.activeWhatIf.has("raise_15")) {
    modified.MonthlyIncome = Math.round(modified.MonthlyIncome * 1.15);
    notes.push(`Income -> ${fmtUsd(modified.MonthlyIncome)}`);
  }
  if (state.activeWhatIf.has("stock_1")) {
    modified.StockOptionLevel = Math.max(Number(modified.StockOptionLevel), 1);
    notes.push(`Equity -> L${modified.StockOptionLevel}`);
  }
  if (state.activeWhatIf.has("boost_sat")) {
    modified.JobSatisfaction = Math.min(4, Number(modified.JobSatisfaction) + 1);
    modified.WorkLifeBalance = Math.min(4, Number(modified.WorkLifeBalance) + 1);
    notes.push(`Sat/WLB -> ${modified.JobSatisfaction}/${modified.WorkLifeBalance}`);
  }

  const after = scoreEmployee(modified, state.model);
  const deltaPp = (after.probability - baseRes.probability) * 100;
  const deltaColor = deltaPp < -0.05 ? "var(--teal)" : deltaPp > 0.05 ? "var(--accent)" : "var(--text-muted)";
  const sign = deltaPp > 0 ? "+" : "";

  host.innerHTML = `
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;align-items:center;">
      <div>
        <strong>Projected Risk:</strong>
        <span class="mono-value">${fmtPct(baseRes.probability)}</span>
        &rarr;
        <strong class="mono-value" style="color:${deltaColor}">${fmtPct(after.probability)}</strong>
        <span class="mono-value" style="color:${deltaColor}">(${sign}${deltaPp.toFixed(1)} pp)</span>
      </div>
      <span class="tier-badge tier-${after.riskTier.toLowerCase()}">Post-Action: ${after.riskTier}</span>
    </div>
    <div class="panel-caption" style="margin-top:6px;">Applied: ${escapeHtml(notes.join(" | "))}</div>
  `;
}

function initBatchTriage(setMode) {
  const dropzone = document.getElementById("batch-dropzone");
  const fileInput = document.getElementById("batch-file-input");
  const sampleBtn = document.getElementById("batch-load-sample");
  const exportBtn = document.getElementById("batch-export-csv");
  const tierSel = document.getElementById("batch-tier-filter");

  const handleFile = (file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const rows = parseCsvText(String(reader.result || ""));
      if (!rows.length) {
        setStatus("Could not parse any data rows from that CSV file.");
        return;
      }
      setStatus("");
      state.batchResult = scoreBatch(rows, state.model);
      renderBatchTable(setMode);
    };
    reader.readAsText(file);
  };

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => handleFile(fileInput.files?.[0]));

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    handleFile(e.dataTransfer?.files?.[0]);
  });

  sampleBtn.addEventListener("click", async () => {
    sampleBtn.disabled = true;
    sampleBtn.textContent = "Scoring 20 rows...";
    try {
      const resp = await fetch("./data/parity_samples.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const samples = await resp.json();
      const rows = samples.map((s) => ({
        EmployeeNumber: `TEST-${s.test_row_index}`,
        ...s.features,
      }));
      state.batchResult = scoreBatch(rows, state.model);
      renderBatchTable(setMode);
    } catch (err) {
      setStatus(`Failed to load sample audit rows: ${err.message}`);
    } finally {
      sampleBtn.disabled = false;
      sampleBtn.textContent = "Load 20 Held-Out Audit Rows";
    }
  });

  tierSel.addEventListener("change", () => renderBatchTable(setMode));

  exportBtn.addEventListener("click", () => {
    if (!state.batchResult) return;
    const headers = [
      "EmployeeID",
      "Department",
      "JobRole",
      "OverTime",
      "MonthlyIncome",
      "YearsAtCompany",
      "ExitProbability",
      "RiskTier",
      "PrimaryDriver",
    ];
    const csvEscape = (v) => {
      const s = String(v);
      return s.includes(",") || s.includes('"') ? `"${s.replaceAll('"', '""')}"` : s;
    };
    const lines = [
      headers.join(","),
      ...state.batchResult.rows.map((r) =>
        [
          r.employeeId,
          r.department,
          r.jobRole,
          r.overTime,
          r.monthlyIncome,
          r.yearsAtCompany,
          r.probability.toFixed(6),
          r.riskTier,
          r.topDriver,
        ]
          .map(csvEscape)
          .join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "exitradar_scored_workforce.csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  });
}

function renderBatchTable(setMode) {
  const res = state.batchResult;
  if (!res) return;

  document.getElementById("batch-kpi-total").textContent = res.total.toLocaleString("en-US");
  document.getElementById("batch-kpi-high").textContent = res.counts.High.toLocaleString("en-US");
  document.getElementById("batch-kpi-med").textContent = res.counts.Medium.toLocaleString("en-US");
  document.getElementById("batch-kpi-avg").textContent = fmtPct(res.avgRisk);
  document.getElementById("batch-export-csv").disabled = res.total === 0;

  const filter = document.getElementById("batch-tier-filter").value;
  const rows = filter === "ALL" ? res.rows : res.rows.filter((r) => r.riskTier === filter);

  const tbody = document.getElementById("batch-table-body");
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="empty-row">No employees in this risk tier.</td></tr>';
    return;
  }

  tbody.innerHTML = rows
    .slice(0, 150)
    .map(
      (r, idx) => `
      <tr data-row-idx="${idx}" tabindex="0">
        <td class="mono-value">${escapeHtml(r.employeeId)}</td>
        <td>${escapeHtml(r.jobRole)}</td>
        <td>${escapeHtml(r.overTime)}</td>
        <td class="num">${fmtUsd(r.monthlyIncome)}</td>
        <td class="num">${r.yearsAtCompany}y</td>
        <td class="num"><strong>${fmtPct(r.probability)}</strong></td>
        <td><span class="tier-badge tier-${r.riskTier.toLowerCase()}">${r.riskTier}</span></td>
        <td>${escapeHtml(r.topDriver)}</td>
      </tr>
    `
    )
    .join("");

  tbody.querySelectorAll("tr[data-row-idx]").forEach((tr) => {
    const openInSim = () => {
      const r = rows[Number(tr.dataset.rowIdx)];
      if (!r) return;
      document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
      loadSimulatorProfile(r.features);
      setMode("single");
      document.getElementById("simulator").scrollIntoView({ behavior: "smooth" });
    };
    tr.addEventListener("click", openInSim);
    tr.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openInSim();
      }
    });
  });
}

/* ==========================================================================
   Section 6: Playbook & Transparent Savings Calculator
   ========================================================================== */
function initPlaybookAndRoi() {
  document.querySelectorAll("#playbook-filter .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll("#playbook-filter .seg-btn")
        .forEach((b) => b.classList.toggle("active", b === btn));
      state.playbookTier = btn.dataset.tier;
      renderPlaybook();
    });
  });
  renderPlaybook();

  const repIn = document.getElementById("roi-replace");
  const actIn = document.getElementById("roi-action");
  const sucIn = document.getElementById("roi-success");

  const updateRoi = () => {
    const rep = Number(repIn.value);
    const act = Number(actIn.value);
    const suc = Number(sucIn.value) / 100;
    const m = state.dashboard.model_results.winner_test_optimal;
    const tp = m.tp;
    const flagged = m.flagged_count;

    document.getElementById("roi-replace-val").textContent = fmtUsd(rep);
    document.getElementById("roi-action-val").textContent = fmtUsd(act);
    document.getElementById("roi-success-val").textContent = `${Math.round(suc * 100)}%`;

    const gross = rep * tp * suc;
    const spend = act * flagged;
    const net = gross - spend;
    const roiPct = spend > 0 ? (net / spend) * 100 : 0;

    document.getElementById("roi-gross").textContent = fmtUsd(gross);
    document.getElementById("roi-spend").textContent = fmtUsd(spend);

    const netEl = document.getElementById("roi-net");
    netEl.textContent = fmtUsd(net, true);
    netEl.style.color = net >= 0 ? "var(--teal)" : "var(--accent)";

    const pctEl = document.getElementById("roi-pct");
    pctEl.textContent = `${roiPct >= 0 ? "+" : ""}${roiPct.toFixed(1)}% ROI`;
    pctEl.style.color = net >= 0 ? "var(--teal)" : "var(--accent)";

    const fullEl = document.getElementById("roi-full-org");
    fullEl.textContent = fmtUsd(net * 5, true);
    fullEl.style.color = net >= 0 ? "var(--teal)" : "var(--accent)";
  };

  [repIn, actIn, sucIn].forEach((i) => i.addEventListener("input", updateRoi));

  document.querySelectorAll("#roi-presets .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll("#roi-presets .seg-btn")
        .forEach((b) => b.classList.toggle("active", b === btn));
      const sc = state.dashboard.business_impact[Number(btn.dataset.scenario)];
      if (!sc) return;
      repIn.value = String(sc.replacement_cost_usd);
      actIn.value = String(sc.action_cost_usd);
      sucIn.value = String(Math.round(sc.retention_success_rate * 100));
      updateRoi();
    });
  });

  updateRoi();
}

function renderPlaybook() {
  const items = state.dashboard.playbook.filter((p) => {
    if (state.playbookTier === "all") return true;
    return p.tier.startsWith(state.playbookTier);
  });

  const host = document.getElementById("playbook-list");
  host.innerHTML = items
    .map((p) => {
      const cls = p.tier.startsWith("High")
        ? "tier-high"
        : p.tier.startsWith("Medium")
        ? "tier-medium"
        : "tier-low";
      return `
        <article class="playbook-card surface">
          <div><span class="tier-badge ${cls}">${escapeHtml(p.tier)}</span></div>
          <h4>${escapeHtml(p.driver)}</h4>
          <p>${escapeHtml(p.hr_action)}</p>
          <div class="playbook-kpi"><strong>KPI:</strong> ${escapeHtml(p.kpi)}</div>
        </article>
      `;
    })
    .join("");
}

/* ==========================================================================
   Section 7: Fairness Audit
   ========================================================================== */
function initFairnessSection() {
  document.getElementById("ethics-quote").textContent =
    state.dashboard.ethics_statement;

  document.querySelectorAll("#fairness-dim-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll("#fairness-dim-toggle .seg-btn")
        .forEach((b) => b.classList.toggle("active", b === btn));
      state.fairnessGroup = btn.dataset.group;
      renderFairness();
    });
  });
  renderFairness();
}

function renderFairness() {
  const audit = state.dashboard.fairness[state.fairnessGroup];
  if (!audit) return;

  renderFairnessChart(document.getElementById("chart-fairness"), audit.groups);

  const s = audit.summary;
  document.getElementById("fairness-summary-chips").innerHTML = `
    <span class="summary-chip">Demographic Parity Diff: <strong>${s.demographic_parity_diff.toFixed(3)}</strong></span>
    <span class="summary-chip">Disparate Impact Ratio: <strong>${s.disparate_impact_ratio.toFixed(3)}</strong></span>
    <span class="summary-chip">Equal Opportunity Diff: <strong>${s.equal_opportunity_diff.toFixed(3)}</strong></span>
  `;

  document.getElementById("fairness-table-body").innerHTML = audit.groups
    .map(
      (g) => `
      <tr>
        <td><strong>${escapeHtml(g.group)}</strong>${g.small_sample_warning ? ' <span title="Fewer than 10 actual leavers in test split" style="color:var(--amber);">*</span>' : ""}</td>
        <td class="num">${g.n} (${g.actual_leavers})</td>
        <td class="num">${fmtPct(g.actual_rate)}</td>
        <td class="num">${fmtPct(g.mean_pred_prob)}</td>
        <td class="num">${fmtPct(g.flag_rate)}</td>
        <td class="num">${fmtPct(g.recall)}</td>
      </tr>
    `
    )
    .join("");
}

/* ==========================================================================
   Bootstrap
   ========================================================================== */
async function bootstrap() {
  initTheme();
  initScrollEffects();
  setStatus("Loading ExitRadar 300-tree LightGBM engine and audit data...");

  try {
    const [modelResp, dashResp] = await Promise.all([
      fetch("./data/model_export.json"),
      fetch("./data/dashboard_data.json"),
    ]);
    if (!modelResp.ok || !dashResp.ok) {
      throw new Error("Unable to fetch JSON assets. Serve /web over HTTP rather than file://.");
    }

    state.model = await modelResp.json();
    state.dashboard = await dashResp.json();

    initEdaSection();
    initModelSection();
    initSimulatorSection();
    initPlaybookAndRoi();
    initFairnessSection();
    setStatus("");
  } catch (err) {
    setStatus(`Load error: ${err.message}`);
    console.error(err);
  }
}

bootstrap();