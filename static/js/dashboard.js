let currentData = null;
let activePrimaryLayer = "prob_map";
let activeSecondaryLayer = "psr_combined";

const craterSelect = document.getElementById("craterSelect");
const modelSelect = document.getElementById("modelSelect");
const solarSlider = document.getElementById("solarSlider");
const solarVal = document.getElementById("solarVal");
const runBtn = document.getElementById("runBtn");
const statusBadge = document.getElementById("statusBadge");

solarSlider.addEventListener("input", () => {
  solarVal.textContent = parseFloat(solarSlider.value).toFixed(2);
});

async function runAnalysis() {
  statusBadge.textContent = "Running AI Pipeline...";
  runBtn.disabled = true;

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        crater_id: craterSelect.value,
        model_name: modelSelect.value,
        solar_elevation_deg: parseFloat(solarSlider.value),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Analysis failed");
    currentData = data;
    renderDashboard(data);
    statusBadge.textContent = "Analysis Complete";
  } catch (err) {
    statusBadge.textContent = "Error: " + err.message;
  } finally {
    runBtn.disabled = false;
  }
}

function renderDashboard(data) {
  const s = data.summary;
  const p = data.profile;
  const m = data.metrics[data.selected_model];

  document.getElementById("bannerTitle").textContent = p.name;
  document.getElementById("bannerDesc").textContent =
    `${p.description} (Diameter: ${p.diameter_km} km, Solar Angle: ${p.solar_elevation_deg}°)`;
  document.getElementById("evalModeBadge").textContent = data.evaluation_mode;

  document.getElementById("kpiPsr").textContent = `${s.psr_area_km2} km²`;
  document.getElementById("kpiPsrSub").textContent =
    `${s.psr_pct}% PSR | ${s.doubly_shadowed_area_km2} km² Doubly Shadowed`;

  document.getElementById("kpiIceArea").textContent = `${s.high_ice_area_km2} km²`;
  document.getElementById("kpiIceSub").textContent =
    `+${s.moderate_ice_area_km2} km² moderate | ${s.ice_in_psr_pct}% inside PSR`;

  document.getElementById("kpiRockyArea").textContent = `${s.rocky_false_positive_area_km2} km²`;

  const volMillions = (s.estimated_ice_volume_m3 / 1e6).toFixed(2);
  const tonsThousands = (s.estimated_ice_mass_tons / 1e3).toFixed(1);
  document.getElementById("kpiVolume").textContent = `${volMillions}M m³`;
  document.getElementById("kpiVolumeSub").textContent =
    `~${tonsThousands}k tons @ ${s.mean_concentration_wt_pct} wt% avg`;

  document.getElementById("kpiAccuracy").textContent = `${m.accuracy}%`;
  document.getElementById("kpiAucSub").textContent =
    `ROC-AUC: ${m.roc_auc}% | F1: ${m.f1}%`;

  document.getElementById("sigIce").textContent =
    `CPR: ${s.mean_cpr_ice} | DOP: ${s.mean_dop_ice}`;
  document.getElementById("sigRock").textContent =
    `CPR: ${s.mean_cpr_rock} | DOP: ${s.mean_dop_rock}`;

  renderPrimaryMap();
  renderSecondaryMap();
  renderModelComparison(data.metrics, data.selected_model);
  renderFeatureImportance(data.feature_importance);
}

function getPlotlyLayout(title) {
  return {
    title: { text: title, font: { color: "#e5edf8", size: 13 } },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#0b1220",
    margin: { t: 38, r: 20, b: 36, l: 42 },
    xaxis: { title: "X (pixels)", color: "#94a3b8", showgrid: false },
    yaxis: { title: "Y (pixels)", color: "#94a3b8", showgrid: false, scaleanchor: "x" },
    font: { color: "#e5edf8" },
  };
}

function renderPrimaryMap() {
  if (!currentData) return;
  const maps = currentData.maps;
  let z = maps[activePrimaryLayer];
  let title = "Subsurface Ice Probability Map (0.0 – 1.0)";
  let colorscale = "YlGnBu";
  let zmin = 0, zmax = 1;

  if (activePrimaryLayer === "class_map") {
    title = "Classified Zones (0: Regolith | 1: Rocky High-CPR | 2: Mod Ice | 3: High Ice)";
    colorscale = [
      [0.0, "#1e293b"],
      [0.33, "#f59e0b"],
      [0.66, "#38bdf8"],
      [1.0, "#34d399"],
    ];
    zmin = 0; zmax = 3;
  } else if (activePrimaryLayer === "concentration_map") {
    title = "Preliminary Subsurface Ice Concentration (wt%)";
    colorscale = "Viridis";
    zmin = 0; zmax = 8.5;
  }

  Plotly.newPlot(
    "primaryMapPlot",
    [{
      z,
      type: "heatmap",
      colorscale,
      zmin,
      zmax,
      colorbar: { tickfont: { color: "#94a3b8" } },
    }],
    getPlotlyLayout(title),
    { responsive: true, displayModeBar: false }
  );
}

function renderSecondaryMap() {
  if (!currentData) return;
  const maps = currentData.maps;
  let z, title, colorscale;

  if (activeSecondaryLayer === "psr_combined") {
    // 0 = Illuminated, 1 = PSR, 2 = Doubly Shadowed
    z = maps.psr_mask.map((row, i) =>
      row.map((val, j) => (maps.doubly_shadowed_mask[i][j] === 1 ? 2 : val))
    );
    title = "Shadow Map (0: Illuminated | 1: PSR | 2: Doubly Shadowed)";
    colorscale = [
      [0.0, "#fde047"],
      [0.5, "#334155"],
      [1.0, "#020617"],
    ];
  } else if (activeSecondaryLayer === "dem") {
    z = maps.dem;
    title = "Lunar Crater DEM Elevation (meters)";
    colorscale = "Earth";
  } else if (activeSecondaryLayer === "cpr_s") {
    z = maps.cpr_s;
    title = "Chandrayaan-2 DFSAR Circular Polarization Ratio (CPR)";
    colorscale = "Hot";
  } else if (activeSecondaryLayer === "dop") {
    z = maps.dop;
    title = "DFSAR Degree of Polarization (DOP)";
    colorscale = "Cividis";
  } else if (activeSecondaryLayer === "ohrc") {
    z = maps.ohrc;
    title = "Chandrayaan-2 OHRC Optical Albedo";
    colorscale = "Greys";
  } else {
    z = maps.slope_deg;
    title = "Terrain Slope (degrees)";
    colorscale = "Magma";
  }

  Plotly.newPlot(
    "secondaryMapPlot",
    [{
      z,
      type: "heatmap",
      colorscale,
      colorbar: { tickfont: { color: "#94a3b8" } },
    }],
    getPlotlyLayout(title),
    { responsive: true, displayModeBar: false }
  );
}

function renderModelComparison(metrics, selectedModel) {
  const keys = Object.keys(metrics);
  const labels = keys.map((k) => metrics[k].label);
  const acc = keys.map((k) => metrics[k].accuracy);
  const f1 = keys.map((k) => metrics[k].f1);
  const auc = keys.map((k) => metrics[k].roc_auc);

  Plotly.newPlot(
    "modelCompPlot",
    [
      { x: labels, y: acc, name: "Accuracy (%)", type: "bar", marker: { color: "#38bdf8" } },
      { x: labels, y: f1, name: "F1-Score (%)", type: "bar", marker: { color: "#34d399" } },
      { x: labels, y: auc, name: "ROC-AUC (%)", type: "bar", marker: { color: "#a78bfa" } },
    ],
    {
      barmode: "group",
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      margin: { t: 20, r: 15, b: 55, l: 42 },
      yaxis: { range: [50, 102], color: "#94a3b8", gridcolor: "#1e293b" },
      xaxis: { color: "#94a3b8" },
      legend: { orientation: "h", y: 1.15, font: { color: "#e5edf8" } },
      font: { color: "#e5edf8", size: 11 },
    },
    { responsive: true, displayModeBar: false }
  );

  const tbody = document.querySelector("#metricsTable tbody");
  tbody.innerHTML = "";
  keys.forEach((k) => {
    const m = metrics[k];
    const tr = document.createElement("tr");
    if (k === selectedModel) tr.classList.add("selected-row");
    tr.innerHTML = `
      <td><strong>${m.label}</strong></td>
      <td>${m.accuracy}%</td>
      <td>${m.precision}%</td>
      <td>${m.recall}%</td>
      <td>${m.f1}%</td>
      <td>${m.roc_auc}%</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderFeatureImportance(featImp) {
  const entries = Object.entries(featImp).slice(0, 10).reverse();
  const names = entries.map((e) => e[0]);
  const vals = entries.map((e) => e[1]);

  Plotly.newPlot(
    "featureImpPlot",
    [{
      x: vals,
      y: names,
      type: "bar",
      orientation: "h",
      marker: { color: "#38bdf8" },
    }],
    {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      margin: { t: 15, r: 20, b: 36, l: 130 },
      xaxis: { title: "Importance (%)", color: "#94a3b8", gridcolor: "#1e293b" },
      yaxis: { color: "#e5edf8" },
      font: { color: "#e5edf8", size: 11 },
    },
    { responsive: true, displayModeBar: false }
  );
}

// Tab switching
document.querySelectorAll("#primaryMapTabs .tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#primaryMapTabs .tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activePrimaryLayer = btn.dataset.layer;
    renderPrimaryMap();
  });
});

document.querySelectorAll("#secondaryMapTabs .tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#secondaryMapTabs .tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeSecondaryLayer = btn.dataset.layer;
    renderSecondaryMap();
  });
});

// Modals
document.getElementById("openUploadBtn").addEventListener("click", () => {
  document.getElementById("uploadModal").classList.add("open");
});
document.getElementById("openDataLinksBtn").addEventListener("click", () => {
  document.getElementById("dataLinksModal").classList.add("open");
});
document.querySelectorAll("[data-close]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById(btn.dataset.close).classList.remove("open");
  });
});

// Custom Upload Form
document.getElementById("uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const formData = new FormData(e.target);
  formData.append("model_name", modelSelect.value);
  statusBadge.textContent = "Uploading & Analyzing...";
  document.getElementById("uploadModal").classList.remove("open");

  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Upload failed");
    currentData = data;
    renderDashboard(data);
    statusBadge.textContent = "Custom Data Analyzed";
  } catch (err) {
    statusBadge.textContent = "Upload Error: " + err.message;
  }
});

runBtn.addEventListener("click", runAnalysis);
window.addEventListener("DOMContentLoaded", runAnalysis);
