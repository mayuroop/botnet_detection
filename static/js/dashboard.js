/**
 * dashboard.js – Analytics Dashboard Chart Rendering
 * Fetches data from Flask API and renders all Chart.js visualizations.
 */

document.addEventListener("DOMContentLoaded", async () => {
  try {
    const resp = await fetch("/api/stats");
    if (!resp.ok) {
      console.warn("No metrics available – model not yet trained.");
      return;
    }
    window.SERVER_METRICS = await resp.json();
    if (
      !window.SERVER_METRICS ||
      Object.keys(window.SERVER_METRICS).length === 0
    ) {
      console.warn("No metrics available – model not yet trained.");
      return;
    }
    renderAll();
  } catch (e) {
    console.error("Metrics fetch failed", e);
  }
});

async function renderAll() {
  const m = window.SERVER_METRICS;

  renderClassDist(m);
  renderModelComparison(m);
  await renderFeatureImportance();
  await renderConfusionMatrix();
  renderRadar(m);
}

/* ── Class Distribution Doughnut ──────────────────────────────────── */
function renderClassDist(m) {
  const ctx = document.getElementById("classDistChart");
  if (!ctx) return;

  const dist = m.dataset_stats?.class_distribution || {};
  const labels = Object.keys(dist);
  const values = Object.values(dist);

  const colors = labels.map((l) =>
    l.toUpperCase().includes("BOTNET") || l.toUpperCase().includes("BOT")
      ? CYBER_COLORS.red
      : CYBER_COLORS.cyan,
  );

  new Chart(ctx, {
    type: "doughnut",
    data: {
      labels,
      datasets: [
        {
          data: values,
          backgroundColor: colors.map((c) => c + "99"),
          borderColor: colors,
          borderWidth: 2,
          hoverOffset: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: "bottom",
          labels: { padding: 16, usePointStyle: true },
        },
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const total = ctx.dataset.data.reduce((a, b) => a + b, 0);
              const pct = ((ctx.raw / total) * 100).toFixed(1);
              return ` ${ctx.label}: ${ctx.raw.toLocaleString()} (${pct}%)`;
            },
          },
        },
      },
    },
  });
}

/* ── Model Comparison Bar ─────────────────────────────────────────── */
function renderModelComparison(m) {
  const ctx = document.getElementById("modelCompChart");
  if (!ctx) return;

  const allModels = m.all_models || {};
  const names = Object.keys(allModels).filter((k) => k !== "_best");
  const metrics = ["accuracy", "f1_score", "precision", "recall"];
  const metricLabels = ["Accuracy", "F1 Score", "Precision", "Recall"];
  const metricColors = [
    CYBER_COLORS.cyan,
    CYBER_COLORS.blue,
    CYBER_COLORS.purple,
    CYBER_COLORS.green,
  ];

  const datasets = metrics.map((metric, i) => ({
    label: metricLabels[i],
    data: names.map((n) => allModels[n][metric]),
    backgroundColor: metricColors[i] + "aa",
    borderColor: metricColors[i],
    borderWidth: 1.5,
    borderRadius: 4,
  }));

  new Chart(ctx, {
    type: "bar",
    data: { labels: names, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          min: 50,
          max: 100,
          grid: { color: "rgba(255,255,255,0.04)" },
          ticks: { callback: (v) => v + "%" },
        },
        x: { grid: { display: false } },
      },
      plugins: {
        legend: { position: "bottom", labels: { usePointStyle: true } },
        tooltip: {
          callbacks: {
            label: (c) => ` ${c.dataset.label}: ${c.raw.toFixed(2)}%`,
          },
        },
      },
    },
  });
}

/* ── Feature Importance Horizontal Bar (SHAP) ─────────────────────── */
async function renderFeatureImportance() {
  const ctx = document.getElementById("featureImpChart");
  if (!ctx) return;

  let data = [];
  try {
    const resp = await fetch("/api/feature-importance");
    data = await resp.json();
  } catch (e) {
    console.error("Feature importance fetch failed", e);
    return;
  }

  if (!Array.isArray(data) || data.length === 0) return;

  const top15 = data.slice(0, 15);
  const labels = top15.map((d) => d.feature);
  const values = top15.map((d) => d.importance);

  // Color gradient based on rank
  const colors = values.map((_, i) => {
    const ratio = 1 - i / (values.length - 1);
    return `rgba(0, ${Math.round(180 + 75 * ratio)}, ${Math.round(
      200 + 55 * ratio,
    )}, 0.8)`;
  });

  new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "SHAP Importance",
          data: values,
          backgroundColor: colors,
          borderColor: colors.map((c) => c.replace("0.8", "1")),
          borderWidth: 1,
          borderRadius: 4,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          grid: { color: "rgba(255,255,255,0.04)" },
          ticks: { callback: (v) => v.toFixed(4) },
        },
        y: { grid: { display: false } },
      },
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (c) => ` SHAP: ${c.raw.toFixed(6)}` } },
      },
    },
  });
}

/* ── Confusion Matrix ─────────────────────────────────────────────── */
async function renderConfusionMatrix() {
  const wrap = document.getElementById("confMatrix");
  if (!wrap) return;

  let matData = {};
  try {
    const resp = await fetch("/api/confusion-matrix");
    matData = await resp.json();
  } catch (e) {
    console.error("CM fetch failed", e);
    return;
  }

  const { matrix, labels } = matData;
  if (!matrix || matrix.length === 0) return;

  // Build a visual table
  let html = `<table class="conf-table">
    <thead>
      <tr>
        <th></th>
        ${labels.map((l) => `<th>Pred: ${l}</th>`).join("")}
      </tr>
    </thead>
    <tbody>`;

  matrix.forEach((row, ri) => {
    html += `<tr><th>True: ${labels[ri]}</th>`;
    row.forEach((val, ci) => {
      let cls = "";
      if (ri === ci) {
        cls = ri === 0 ? "conf-tn" : "conf-tp";
      } else {
        cls = ri === 0 ? "conf-fp" : "conf-fn";
      }
      html += `<td class="${cls}">${val.toLocaleString()}</td>`;
    });
    html += "</tr>";
  });

  html += "</tbody></table>";

  // Legend
  html += `<div style="display:flex;gap:12px;margin-top:14px;font-size:0.75rem;flex-wrap:wrap">
    <span><span style="color:var(--green)">■</span> True Positive</span>
    <span><span style="color:var(--cyan)">■</span> True Negative</span>
    <span><span style="color:var(--red)">■</span> False Positive</span>
    <span><span style="color:var(--orange)">■</span> False Negative</span>
  </div>`;

  wrap.innerHTML = html;
}

/* ── Radar Chart ──────────────────────────────────────────────────── */
function renderRadar(m) {
  const ctx = document.getElementById("radarChart");
  if (!ctx) return;

  const metrics = m.metrics || {};
  const data = [
    metrics.accuracy || 0,
    metrics.precision || 0,
    metrics.recall || 0,
    metrics.f1_score || 0,
  ];

  new Chart(ctx, {
    type: "radar",
    data: {
      labels: ["Accuracy", "Precision", "Recall", "F1 Score"],
      datasets: [
        {
          label: m.best_model || "Model",
          data,
          fill: true,
          backgroundColor: "rgba(0,212,255,0.1)",
          borderColor: CYBER_COLORS.cyan,
          pointBackgroundColor: CYBER_COLORS.cyan,
          pointBorderColor: "#fff",
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        r: {
          min: 50,
          max: 100,
          grid: { color: "rgba(255,255,255,0.06)" },
          pointLabels: { color: "#8b9dc3", font: { size: 12 } },
          ticks: { display: false },
        },
      },
      plugins: {
        legend: { display: true, position: "bottom" },
        tooltip: {
          callbacks: { label: (c) => ` ${c.label}: ${c.raw.toFixed(2)}%` },
        },
      },
    },
  });
}
