/**
 * ExitRadar Lightweight Interactive SVG Chart Renderer.
 * Uses semantic CSS variables so dark/light themes stay synchronized automatically.
 */

const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = text;
  return node;
}

function getTooltip() {
  return document.getElementById("chart-tooltip");
}

function bindTooltip(target, htmlContent) {
  const tip = getTooltip();
  if (!tip) return;

  const positionTip = (clientX, clientY) => {
    tip.innerHTML = htmlContent;
    tip.hidden = false;
    const rect = tip.getBoundingClientRect();
    const pad = 14;
    let left = clientX + pad;
    let top = clientY - rect.height - 10;
    if (left + rect.width > window.innerWidth - 10) {
      left = clientX - rect.width - pad;
    }
    if (top < 10) {
      top = clientY + 18;
    }
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${Math.max(8, top)}px`;
  };

  target.addEventListener("pointerenter", (e) => positionTip(e.clientX, e.clientY));
  target.addEventListener("pointermove", (e) => positionTip(e.clientX, e.clientY));
  target.addEventListener("pointerleave", () => {
    tip.hidden = true;
  });
  target.addEventListener("focus", () => {
    const r = target.getBoundingClientRect();
    positionTip(r.left + r.width / 2, r.top);
  });
  target.addEventListener("blur", () => {
    tip.hidden = true;
  });
}

function renderEmpty(container, message) {
  container.innerHTML = `<p class="panel-caption" style="padding:32px 0;text-align:center;">${message}</p>`;
}

/**
 * Horizontal bar chart for Job Role attrition rates (with overall baseline marker).
 */
export function renderHorizontalRateChart(container, items, baselineRate) {
  if (!items.length) {
    renderEmpty(container, "No employees match the current filter combination.");
    return;
  }

  const rowH = 31;
  const padL = 178;
  const padR = 54;
  const padT = 12;
  const padB = 34;
  const width = 560;
  const height = padT + items.length * rowH + padB;
  const plotW = width - padL - padR;
  const maxVal = Math.max(0.45, ...items.map((d) => d.rate)) * 1.1;

  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });

  // Vertical gridlines
  const ticks = [0, 0.1, 0.2, 0.3, 0.4, 0.5].filter((t) => t <= maxVal + 0.01);
  for (const t of ticks) {
    const x = padL + (t / maxVal) * plotW;
    svg.appendChild(
      el("line", {
        x1: x,
        y1: padT,
        x2: x,
        y2: height - padB,
        stroke: "var(--border)",
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      el(
        "text",
        {
          x,
          y: height - 10,
          fill: "var(--text-muted)",
          "font-size": 10.5,
          "font-family": "JetBrains Mono, monospace",
          "text-anchor": "middle",
        },
        `${Math.round(t * 100)}%`
      )
    );
  }

  // Baseline dashed line
  const baseX = padL + (baselineRate / maxVal) * plotW;
  svg.appendChild(
    el("line", {
      x1: baseX,
      y1: padT,
      x2: baseX,
      y2: height - padB,
      stroke: "var(--text-muted)",
      "stroke-dasharray": "4 4",
      "stroke-width": 1.2,
    })
  );

  items.forEach((d, i) => {
    const y = padT + i * rowH;
    const barW = Math.max(2, (d.rate / maxVal) * plotW);
    const fill = d.rate > baselineRate ? "var(--accent)" : "var(--teal)";

    svg.appendChild(
      el(
        "text",
        {
          x: padL - 10,
          y: y + 16,
          fill: "var(--text-secondary)",
          "font-size": 11.5,
          "text-anchor": "end",
        },
        d.label
      )
    );

    const rect = el("rect", {
      x: padL,
      y: y + 4,
      width: barW,
      height: 18,
      rx: 4,
      fill,
      class: "svg-bar",
      tabindex: 0,
      "aria-label": `${d.label}: ${(d.rate * 100).toFixed(1)}% attrition (${d.leavers} of ${d.count})`,
    });

    bindTooltip(
      rect,
      `<strong>${d.label}</strong><br/>Attrition: <b>${(d.rate * 100).toFixed(1)}%</b><br/>Leavers: ${d.leavers} of ${d.count}`
    );
    svg.appendChild(rect);

    svg.appendChild(
      el(
        "text",
        {
          x: padL + barW + 7,
          y: y + 17,
          fill: "var(--text-primary)",
          "font-size": 11,
          "font-family": "JetBrains Mono, monospace",
        },
        `${(d.rate * 100).toFixed(1)}%`
      )
    );
  });

  container.innerHTML = "";
  container.appendChild(svg);
}

/**
 * Vertical bar chart for OverTime, JobSatisfaction, or WorkLifeBalance slices.
 */
export function renderVerticalRateChart(container, items, baselineRate) {
  if (!items.length) {
    renderEmpty(container, "No employees match the current filter combination.");
    return;
  }

  const width = 460;
  const height = 278;
  const padL = 44;
  const padR = 16;
  const padT = 22;
  const padB = 46;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const maxVal = Math.max(0.38, ...items.map((d) => d.rate)) * 1.18;

  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });

  // Horizontal gridlines
  const yTicks = [0, 0.1, 0.2, 0.3, 0.4, 0.5].filter((t) => t <= maxVal + 0.01);
  for (const t of yTicks) {
    const y = padT + plotH - (t / maxVal) * plotH;
    svg.appendChild(
      el("line", {
        x1: padL,
        y1: y,
        x2: width - padR,
        y2: y,
        stroke: "var(--border)",
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      el(
        "text",
        {
          x: padL - 8,
          y: y + 4,
          fill: "var(--text-muted)",
          "font-size": 10.5,
          "font-family": "JetBrains Mono, monospace",
          "text-anchor": "end",
        },
        `${Math.round(t * 100)}%`
      )
    );
  }

  // Overall baseline dashed line
  const baseY = padT + plotH - (baselineRate / maxVal) * plotH;
  svg.appendChild(
    el("line", {
      x1: padL,
      y1: baseY,
      x2: width - padR,
      y2: baseY,
      stroke: "var(--text-muted)",
      "stroke-dasharray": "4 4",
      "stroke-width": 1.2,
    })
  );

  const slotW = plotW / items.length;
  const barW = Math.min(68, slotW * 0.54);

  items.forEach((d, i) => {
    const cx = padL + i * slotW + slotW / 2;
    const barH = Math.max(2, (d.rate / maxVal) * plotH);
    const y = padT + plotH - barH;
    const fill = d.rate > baselineRate ? "var(--accent)" : "var(--teal)";

    const rect = el("rect", {
      x: cx - barW / 2,
      y,
      width: barW,
      height: barH,
      rx: 5,
      fill,
      class: "svg-bar",
      tabindex: 0,
      "aria-label": `${d.label}: ${(d.rate * 100).toFixed(1)}% attrition (${d.leavers} of ${d.count})`,
    });

    bindTooltip(
      rect,
      `<strong>${d.label}</strong><br/>Attrition: <b>${(d.rate * 100).toFixed(1)}%</b><br/>Leavers: ${d.leavers} of ${d.count}`
    );
    svg.appendChild(rect);

    svg.appendChild(
      el(
        "text",
        {
          x: cx,
          y: y - 7,
          fill: "var(--text-primary)",
          "font-size": 11,
          "font-weight": 600,
          "font-family": "JetBrains Mono, monospace",
          "text-anchor": "middle",
        },
        `${(d.rate * 100).toFixed(1)}%`
      )
    );

    svg.appendChild(
      el(
        "text",
        {
          x: cx,
          y: height - 24,
          fill: "var(--text-secondary)",
          "font-size": 11,
          "text-anchor": "middle",
        },
        d.label
      )
    );

    svg.appendChild(
      el(
        "text",
        {
          x: cx,
          y: height - 9,
          fill: "var(--text-muted)",
          "font-size": 9.5,
          "font-family": "JetBrains Mono, monospace",
          "text-anchor": "middle",
        },
        `n=${d.count}`
      )
    );
  });

  container.innerHTML = "";
  container.appendChild(svg);
}

/**
 * Horizontal bar chart for Global TreeSHAP top 12 grouped features.
 */
export function renderGlobalShapChart(container, shapItems, featureLabels) {
  const rowH = 30;
  const padL = 205;
  const padR = 64;
  const padT = 10;
  const padB = 30;
  const width = 940;
  const height = padT + shapItems.length * rowH + padB;
  const plotW = width - padL - padR;
  const maxVal = Math.max(...shapItems.map((d) => d.mean_abs_shap)) * 1.12;

  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });

  [0, 0.1, 0.2, 0.3, 0.4].forEach((t) => {
    if (t > maxVal) return;
    const x = padL + (t / maxVal) * plotW;
    svg.appendChild(
      el("line", {
        x1: x,
        y1: padT,
        x2: x,
        y2: height - padB,
        stroke: "var(--border)",
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      el(
        "text",
        {
          x,
          y: height - 8,
          fill: "var(--text-muted)",
          "font-size": 10.5,
          "font-family": "JetBrains Mono, monospace",
          "text-anchor": "middle",
        },
        t.toFixed(1)
      )
    );
  });

  shapItems.forEach((d, i) => {
    const y = padT + i * rowH;
    const barW = Math.max(3, (d.mean_abs_shap / maxVal) * plotW);
    const fill = d.direction.includes("increases")
      ? "var(--accent)"
      : d.direction.includes("lowers")
      ? "var(--teal)"
      : "var(--slate-bar)";
    const label = featureLabels[d.feature] || d.feature;

    svg.appendChild(
      el(
        "text",
        {
          x: padL - 12,
          y: y + 16,
          fill: "var(--text-secondary)",
          "font-size": 12,
          "text-anchor": "end",
        },
        label
      )
    );

    const rect = el("rect", {
      x: padL,
      y: y + 4,
      width: barW,
      height: 17,
      rx: 4,
      fill,
      class: "svg-bar",
      tabindex: 0,
      "aria-label": `${label}: mean absolute SHAP ${d.mean_abs_shap.toFixed(3)}, ${d.direction}`,
    });

    bindTooltip(
      rect,
      `<strong>${label}</strong><br/>Mean |SHAP|: <b>${d.mean_abs_shap.toFixed(4)}</b> log-odds<br/>Effect: ${d.direction}`
    );
    svg.appendChild(rect);

    svg.appendChild(
      el(
        "text",
        {
          x: padL + barW + 8,
          y: y + 16,
          fill: "var(--text-primary)",
          "font-size": 11,
          "font-family": "JetBrains Mono, monospace",
        },
        d.mean_abs_shap.toFixed(3)
      )
    );
  });

  container.innerHTML = "";
  container.appendChild(svg);
}

/**
 * PR / ROC curve chart with animated path draw-in.
 */
export function renderMetricCurveChart(container, curveType, curves, meta, winnerMetrics) {
  const width = 460;
  const height = 278;
  const padL = 48;
  const padR = 20;
  const padT = 18;
  const padB = 42;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const pts = curveType === "pr" ? curves.pr : curves.roc;
  const xLabel = curveType === "pr" ? "Recall (Share of Leavers Caught)" : "False Positive Rate";
  const yLabel = curveType === "pr" ? "Precision" : "True Positive Rate (Recall)";
  const aucLabel =
    curveType === "pr"
      ? `Test PR-AUC = ${winnerMetrics.pr_auc.toFixed(3)}`
      : `Test ROC-AUC = ${winnerMetrics.roc_auc.toFixed(3)}`;

  const toX = (v) => padL + v * plotW;
  const toY = (v) => padT + plotH - v * plotH;

  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });

  [0, 0.25, 0.5, 0.75, 1.0].forEach((t) => {
    const gx = toX(t);
    const gy = toY(t);
    svg.appendChild(el("line", { x1: gx, y1: padT, x2: gx, y2: padT + plotH, stroke: "var(--border)" }));
    svg.appendChild(el("line", { x1: padL, y1: gy, x2: padL + plotW, y2: gy, stroke: "var(--border)" }));
    svg.appendChild(
      el(
        "text",
        { x: gx, y: height - 22, fill: "var(--text-muted)", "font-size": 10, "font-family": "JetBrains Mono, monospace", "text-anchor": "middle" },
        t.toFixed(2)
      )
    );
    svg.appendChild(
      el(
        "text",
        { x: padL - 8, y: gy + 3.5, fill: "var(--text-muted)", "font-size": 10, "font-family": "JetBrains Mono, monospace", "text-anchor": "end" },
        t.toFixed(2)
      )
    );
  });

  // No-skill baseline
  if (curveType === "pr") {
    const baseY = toY(meta.attrition_rate);
    svg.appendChild(
      el("line", {
        x1: padL,
        y1: baseY,
        x2: padL + plotW,
        y2: baseY,
        stroke: "var(--text-muted)",
        "stroke-dasharray": "4 4",
        "stroke-width": 1.2,
      })
    );
  } else {
    svg.appendChild(
      el("line", {
        x1: toX(0),
        y1: toY(0),
        x2: toX(1),
        y2: toY(1),
        stroke: "var(--text-muted)",
        "stroke-dasharray": "4 4",
        "stroke-width": 1.2,
      })
    );
  }

  // Area + curve line
  const lineD = pts
    .map(([x, y], idx) => `${idx === 0 ? "M" : "L"} ${toX(x).toFixed(1)} ${toY(y).toFixed(1)}`)
    .join(" ");
  const areaD = `${lineD} L ${toX(pts[pts.length - 1][0]).toFixed(1)} ${toY(0).toFixed(1)} L ${toX(pts[0][0]).toFixed(1)} ${toY(0).toFixed(1)} Z`;

  svg.appendChild(el("path", { d: areaD, fill: "var(--teal)", "fill-opacity": 0.14 }));

  const curvePath = el("path", {
    d: lineD,
    fill: "none",
    stroke: "var(--teal)",
    "stroke-width": 2.4,
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
  });
  svg.appendChild(curvePath);

  // Operating point at locked t* = 0.33
  const opX =
    curveType === "pr"
      ? winnerMetrics.recall
      : winnerMetrics.fp / (winnerMetrics.fp + winnerMetrics.tn);
  const opY = curveType === "pr" ? winnerMetrics.precision : winnerMetrics.recall;
  const dot = el("circle", {
    cx: toX(opX),
    cy: toY(opY),
    r: 5.5,
    fill: "var(--accent)",
    stroke: "var(--surface)",
    "stroke-width": 2,
    tabindex: 0,
    style: "cursor:pointer",
  });
  bindTooltip(
    dot,
    `<strong>Operating Point (t* = ${winnerMetrics.threshold.toFixed(2)})</strong><br/>Recall: ${(winnerMetrics.recall * 100).toFixed(1)}%<br/>Precision: ${(winnerMetrics.precision * 100).toFixed(1)}%`
  );
  svg.appendChild(dot);

  // Axis & AUC labels
  svg.appendChild(
    el(
      "text",
      { x: padL + plotW / 2, y: height - 5, fill: "var(--text-muted)", "font-size": 10.5, "text-anchor": "middle" },
      xLabel
    )
  );
  svg.appendChild(
    el(
      "text",
      {
        x: 13,
        y: padT + plotH / 2,
        fill: "var(--text-muted)",
        "font-size": 10.5,
        "text-anchor": "middle",
        transform: `rotate(-90 13 ${padT + plotH / 2})`,
      },
      yLabel
    )
  );
  svg.appendChild(
    el(
      "text",
      {
        x: padL + plotW - 6,
        y: padT + 14,
        fill: "var(--text-primary)",
        "font-size": 11,
        "font-weight": 600,
        "font-family": "JetBrains Mono, monospace",
        "text-anchor": "end",
      },
      aucLabel
    )
  );

  container.innerHTML = "";
  container.appendChild(svg);

  // Gentle draw-in animation if motion is allowed
  if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const len = curvePath.getTotalLength();
    curvePath.style.strokeDasharray = `${len}`;
    curvePath.style.strokeDashoffset = `${len}`;
    curvePath.getBoundingClientRect();
    curvePath.style.transition = "stroke-dashoffset 620ms cubic-bezier(0.22, 1, 0.36, 1)";
    curvePath.style.strokeDashoffset = "0";
  }
}

/**
 * Grouped bar chart for Fairness Audit (Actual vs. Mean Predicted vs. Flagged %).
 */
export function renderFairnessChart(container, groups) {
  const width = 540;
  const height = 278;
  const padL = 44;
  const padR = 14;
  const padT = 22;
  const padB = 46;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxVal =
    Math.max(
      0.35,
      ...groups.flatMap((g) => [g.actual_rate, g.mean_pred_prob, g.flag_rate])
    ) * 1.18;

  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });

  [0, 0.1, 0.2, 0.3, 0.4].forEach((t) => {
    if (t > maxVal + 0.01) return;
    const y = padT + plotH - (t / maxVal) * plotH;
    svg.appendChild(el("line", { x1: padL, y1: y, x2: width - padR, y2: y, stroke: "var(--border)" }));
    svg.appendChild(
      el(
        "text",
        { x: padL - 8, y: y + 4, fill: "var(--text-muted)", "font-size": 10.5, "font-family": "JetBrains Mono, monospace", "text-anchor": "end" },
        `${Math.round(t * 100)}%`
      )
    );
  });

  const slotW = plotW / groups.length;
  const barW = Math.min(28, (slotW * 0.68) / 3);
  const gap = 4;
  const series = [
    { key: "actual_rate", name: "Actual Attrition", fill: "var(--slate-bar)" },
    { key: "mean_pred_prob", name: "Mean Predicted Risk", fill: "var(--teal)" },
    { key: "flag_rate", name: "Flagged Rate (t*=0.33)", fill: "var(--accent)" },
  ];

  groups.forEach((g, idx) => {
    const cx = padL + idx * slotW + slotW / 2;
    const totalGroupW = barW * 3 + gap * 2;
    const startX = cx - totalGroupW / 2;

    series.forEach((s, sIdx) => {
      const val = g[s.key];
      const barH = Math.max(2, (val / maxVal) * plotH);
      const x = startX + sIdx * (barW + gap);
      const y = padT + plotH - barH;

      const rect = el("rect", {
        x,
        y,
        width: barW,
        height: barH,
        rx: 3.5,
        fill: s.fill,
        class: "svg-bar",
        tabindex: 0,
      });

      bindTooltip(
        rect,
        `<strong>${g.group} — ${s.name}</strong><br/>Rate: <b>${(val * 100).toFixed(1)}%</b><br/>Sample: n=${g.n} (${g.actual_leavers} actual leavers)${g.small_sample_warning ? "<br/><em>Small positive sample (&lt; 10)</em>" : ""}`
      );
      svg.appendChild(rect);
    });

    svg.appendChild(
      el(
        "text",
        { x: cx, y: height - 24, fill: "var(--text-primary)", "font-size": 11.5, "font-weight": 600, "text-anchor": "middle" },
        g.group
      )
    );
    svg.appendChild(
      el(
        "text",
        { x: cx, y: height - 9, fill: "var(--text-muted)", "font-size": 9.5, "font-family": "JetBrains Mono, monospace", "text-anchor": "middle" },
        `n=${g.n} | pos=${g.actual_leavers}`
      )
    );
  });

  container.innerHTML = "";
  container.appendChild(svg);
}