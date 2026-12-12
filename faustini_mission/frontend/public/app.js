let missionData = null;
let selectedCandidatePriority = 1;
let selectedLandingRank = 1;
let roverAnimIndex = -1;
let roverAnimTimer = null;

const canvas = document.getElementById("spatialCanvas");
const ctx = canvas.getContext("2d");
const tooltip = document.getElementById("mapTooltip");

const toggles = {
  candidates: document.getElementById("toggleCandidates"),
  landings: document.getElementById("toggleLandings"),
  path: document.getElementById("togglePath"),
  stops: document.getElementById("toggleStops"),
  grid: document.getElementById("toggleGrid"),
};

Object.values(toggles).forEach((el) => el.addEventListener("change", drawMap));

function getBounds() {
  const xs = [];
  const ys = [];
  missionData.candidates.forEach((c) => { xs.push(c.center_x); ys.push(c.center_y); });
  missionData.landing_positions.forEach((l) => { xs.push(l.start_x); ys.push(l.start_y); });
  missionData.traversal_paths.forEach((p) => {
    p.coordinates.forEach(([x, y]) => { xs.push(x); ys.push(y); });
  });
  const minX = Math.min(...xs) - 5500;
  const maxX = Math.max(...xs) + 5500;
  const minY = Math.min(...ys) - 5500;
  const maxY = Math.max(...ys) + 5500;
  return { minX, maxX, minY, maxY };
}

function worldToCanvas(wx, wy, bounds) {
  const pad = 44;
  const w = canvas.width - pad * 2;
  const h = canvas.height - pad * 2;
  const nx = (wx - bounds.minX) / (bounds.maxX - bounds.minX);
  const ny = (wy - bounds.minY) / (bounds.maxY - bounds.minY);
  return {
    x: pad + nx * w,
    y: canvas.height - pad - ny * h,
  };
}

function drawMap() {
  if (!missionData) return;
  const bounds = getBounds();
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Dark lunar surface gradient
  const bg = ctx.createRadialGradient(
    canvas.width * 0.52, canvas.height * 0.5, 30,
    canvas.width * 0.52, canvas.height * 0.5, canvas.width * 0.65
  );
  bg.addColorStop(0, "#111b2e");
  bg.addColorStop(1, "#050811");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Subtle Faustini crater target zone shading around path destination (78520, 10700)
  const targetPt = worldToCanvas(78520, 10700, bounds);
  const craterGrad = ctx.createRadialGradient(targetPt.x, targetPt.y, 8, targetPt.x, targetPt.y, 110);
  craterGrad.addColorStop(0, "rgba(56, 189, 248, 0.22)");
  craterGrad.addColorStop(0.55, "rgba(30, 58, 138, 0.12)");
  craterGrad.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = craterGrad;
  ctx.beginPath();
  ctx.arc(targetPt.x, targetPt.y, 110, 0, Math.PI * 2);
  ctx.fill();

  // Coordinate Grid
  if (toggles.grid.checked) {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.fillStyle = "rgba(148, 163, 184, 0.55)";
    ctx.font = "11px monospace";
    ctx.lineWidth = 1;

    for (let gx = Math.ceil(bounds.minX / 10000) * 10000; gx <= bounds.maxX; gx += 10000) {
      const p = worldToCanvas(gx, bounds.minY, bounds);
      ctx.beginPath();
      ctx.moveTo(p.x, 20);
      ctx.lineTo(p.x, canvas.height - 25);
      ctx.stroke();
      ctx.fillText(`${(gx / 1000).toFixed(0)}k`, p.x - 10, canvas.height - 8);
    }
    for (let gy = Math.ceil(bounds.minY / 10000) * 10000; gy <= bounds.maxY; gy += 10000) {
      const p = worldToCanvas(bounds.minX, gy, bounds);
      ctx.beginPath();
      ctx.moveTo(36, p.y);
      ctx.lineTo(canvas.width - 15, p.y);
      ctx.stroke();
      ctx.fillText(`${(gy / 1000).toFixed(0)}k`, 4, p.y + 4);
    }
  }

  // Rover Traversal Path
  if (toggles.path.checked && missionData.traversal_paths.length > 0) {
    const coords = missionData.traversal_paths[0].coordinates;
    ctx.save();
    ctx.strokeStyle = "#fb923c";
    ctx.lineWidth = 3;
    ctx.setLineDash([7, 4]);
    ctx.beginPath();
    coords.forEach(([wx, wy], i) => {
      const p = worldToCanvas(wx, wy, bounds);
      if (i === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.stroke();
    ctx.restore();

    // Destination Crater Target label
    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 11px sans-serif";
    ctx.fillText("PSR Crater Target (78.5k, 10.7k)", targetPt.x + 10, targetPt.y - 6);
  }

  // Charging Stops
  if (toggles.stops.checked) {
    missionData.charging_stops.forEach((s, idx) => {
      const p = worldToCanvas(s.x, s.y, bounds);
      ctx.fillStyle = "#fbbf24";
      ctx.beginPath();
      ctx.arc(p.x, p.y, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#050811";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = "#fde68a";
      ctx.font = "10px sans-serif";
      ctx.fillText(`⚡${idx + 1}`, p.x + 7, p.y + 3);
    });
  }

  // All 10 Landing Positions
  if (toggles.landings.checked) {
    missionData.landing_positions.forEach((l) => {
      const p = worldToCanvas(l.start_x, l.start_y, bounds);
      const isBest = l.is_best;
      const isSelected = l.landing_rank === selectedLandingRank;

      if (isBest) {
        // Pulsing halo for Best Possible Landing Position
        ctx.fillStyle = "rgba(52, 211, 153, 0.25)";
        ctx.beginPath();
        ctx.arc(p.x, p.y, 16, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = isBest ? "#34d399" : "#a78bfa";
      ctx.beginPath();
      ctx.arc(p.x, p.y, isBest ? 8 : 5, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = isSelected ? "#ffffff" : "#050811";
      ctx.lineWidth = isSelected ? 2.5 : 1.5;
      ctx.stroke();

      if (isBest) {
        ctx.fillStyle = "#34d399";
        ctx.font = "bold 11px sans-serif";
        ctx.fillText("★ BEST LANDING (#1)", p.x + 12, p.y + 4);
      }
    });
  }

  // Priority 1–10 Shadowed Crater / Ice Candidates
  if (toggles.candidates.checked) {
    missionData.candidates.forEach((c) => {
      const p = worldToCanvas(c.center_x, c.center_y, bounds);
      const isP1 = c.priority === 1;
      const isSelected = c.priority === selectedCandidatePriority;

      // Ice probability halo
      ctx.fillStyle = isP1 ? "rgba(34, 211, 238, 0.28)" : "rgba(56, 189, 248, 0.14)";
      ctx.beginPath();
      ctx.arc(p.x, p.y, isP1 ? 20 : 13, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = isP1 ? "#22d3ee" : "#38bdf8";
      ctx.beginPath();
      ctx.arc(p.x, p.y, isP1 ? 10 : 8, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = isSelected ? "#ffffff" : "#050811";
      ctx.lineWidth = isSelected ? 2.5 : 1.5;
      ctx.stroke();

      // Priority number inside circle
      ctx.fillStyle = "#050811";
      ctx.font = "bold 10px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(c.priority), p.x, p.y + 0.5);
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
    });
  }

  // Animated Rover Marker
  if (roverAnimIndex >= 0 && missionData.traversal_paths.length > 0) {
    const coords = missionData.traversal_paths[0].coordinates;
    const pt = coords[Math.min(roverAnimIndex, coords.length - 1)];
    const p = worldToCanvas(pt[0], pt[1], bounds);
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(p.x, p.y, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#fb923c";
    ctx.lineWidth = 3;
    ctx.stroke();
  }
}

function updateInspector(title, rows) {
  const box = document.getElementById("selectedInspector");
  box.innerHTML = `<h3>${title}</h3>` + rows.map(([k, v]) => `<div><strong>${k}:</strong> ${v}</div>`).join("");
}

function populateTables() {
  const candBody = document.querySelector("#candidatesTable tbody");
  candBody.innerHTML = "";
  missionData.candidates.forEach((c) => {
    const tr = document.createElement("tr");
    if (c.priority === selectedCandidatePriority) tr.classList.add("active-row");
    tr.innerHTML = `
      <td><strong>#${c.priority}</strong></td>
      <td>${c.ice_probability_pct}%</td>
      <td>${c.hazard_score}</td>
      <td>${c.mean_slope_deg}°</td>
      <td>${c.avg_illum_percent}%</td>
      <td>${c.num_safe_24m_grids}</td>
      <td>(${c.center_x.toLocaleString()}, ${c.center_y.toLocaleString()})</td>
    `;
    tr.addEventListener("click", () => {
      selectedCandidatePriority = c.priority;
      populateTables();
      drawMap();
      updateInspector(`Priority #${c.priority} Shadowed Crater Candidate`, [
        ["Ice Prospecting Score", `${c.ice_probability_pct}%`],
        ["Hazard Score", c.hazard_score],
        ["Mean Slope", `${c.mean_slope_deg}°`],
        ["Illumination", `${c.avg_illum_percent}%`],
        ["Distance to Crater", `${(c.distance_to_crater_m / 1000).toFixed(2)} km`],
        ["Coordinates", `X=${c.center_x} m, Y=${c.center_y} m`],
      ]);
    });
    candBody.appendChild(tr);
  });

  const landBody = document.querySelector("#landingTable tbody");
  landBody.innerHTML = "";
  missionData.landing_positions.forEach((l) => {
    const tr = document.createElement("tr");
    if (l.landing_rank === selectedLandingRank) tr.classList.add("active-row");
    tr.innerHTML = `
      <td><strong>#${l.landing_rank}</strong></td>
      <td>${l.length_km} km</td>
      <td>${l.accumulated_cost}</td>
      <td>${l.start_x.toLocaleString()}</td>
      <td>${l.start_y.toLocaleString()}</td>
      <td>${l.is_best ? '<span class="badge-best">BEST LANDING</span>' : "Candidate"}</td>
    `;
    tr.addEventListener("click", () => {
      selectedLandingRank = l.landing_rank;
      populateTables();
      drawMap();
      updateInspector(`Landing Site Rank #${l.landing_rank}`, [
        ["Status", l.is_best ? "Best Possible Landing Position" : "Alternative Candidate"],
        ["Path Length", `${l.length_km} km`],
        ["Accumulated Cost", l.accumulated_cost],
        ["Start Coordinates", `X=${l.start_x} m, Y=${l.start_y} m`],
      ]);
    });
    landBody.appendChild(tr);
  });
}

// Canvas Hover Tooltip
canvas.addEventListener("mousemove", (e) => {
  if (!missionData) return;
  const rect = canvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (canvas.width / rect.width);
  const my = (e.clientY - rect.top) * (canvas.height / rect.height);
  const bounds = getBounds();

  let hit = null;
  missionData.candidates.forEach((c) => {
    const p = worldToCanvas(c.center_x, c.center_y, bounds);
    if (Math.hypot(p.x - mx, p.y - my) < 14) {
      hit = `Priority #${c.priority} | Ice Prob: ${c.ice_probability_pct}% | (${c.center_x}, ${c.center_y})`;
    }
  });
  if (!hit) {
    missionData.landing_positions.forEach((l) => {
      const p = worldToCanvas(l.start_x, l.start_y, bounds);
      if (Math.hypot(p.x - mx, p.y - my) < 12) {
        hit = `${l.is_best ? "★ BEST LANDING (#1)" : "Landing #" + l.landing_rank} | Path: ${l.length_km} km | (${l.start_x}, ${l.start_y})`;
      }
    });
  }

  if (hit) {
    tooltip.style.display = "block";
    tooltip.style.left = `${e.clientX - rect.left + 12}px`;
    tooltip.style.top = `${e.clientY - rect.top - 28}px`;
    tooltip.textContent = hit;
  } else {
    tooltip.style.display = "none";
  }
});

document.getElementById("animateRoverBtn").addEventListener("click", () => {
  if (!missionData || !missionData.traversal_paths.length) return;
  if (roverAnimTimer) clearInterval(roverAnimTimer);
  const total = missionData.traversal_paths[0].coordinates.length;
  roverAnimIndex = 0;
  roverAnimTimer = setInterval(() => {
    roverAnimIndex += 14;
    if (roverAnimIndex >= total) {
      roverAnimIndex = total - 1;
      drawMap();
      clearInterval(roverAnimTimer);
      roverAnimTimer = null;
      return;
    }
    drawMap();
  }, 30);
});

document.getElementById("resetViewBtn").addEventListener("click", () => {
  roverAnimIndex = -1;
  if (roverAnimTimer) clearInterval(roverAnimTimer);
  drawMap();
});

async function init() {
  const statusEl = document.getElementById("backendStatus");
  try {
    const res = await fetch("/api/mission-data");
    if (!res.ok) throw new Error("API error " + res.status);
    missionData = await res.json();
    statusEl.textContent = "FastAPI Connected • Live Data";

    const topC = missionData.candidates[0];
    document.getElementById("kpiTopCand").textContent = `Priority #1 (${topC.ice_probability_pct}%)`;
    document.getElementById("kpiTopCandSub").textContent = `(${topC.center_x}, ${topC.center_y}) • Hazard ${topC.hazard_score}`;

    const bestL = missionData.best_landing;
    document.getElementById("kpiBestLanding").textContent = `(${bestL.start_x}, ${bestL.start_y})`;
    document.getElementById("kpiBestLandingSub").textContent = `Lowest Cost: ${bestL.accumulated_cost} • Rank #1`;

    document.getElementById("kpiPathLen").textContent = `${bestL.length_km} km`;
    document.getElementById("kpiPathSub").textContent = `To Crater Target (78,520, 10,700)`;

    const hyb = missionData.hybrid_telemetry || {};
    document.getElementById("kpiStops").textContent = `${missionData.charging_stops.length} Charging Stops`;
    document.getElementById("kpiStopsSub").textContent =
      hyb.total_time_days ? `${hyb.total_time_days} days • ${hyb.total_solar_generated_Wh} Wh solar` : "Optimal power route";

    // Figures selector
    const figSelect = document.getElementById("figureSelect");
    const figImg = document.getElementById("figureImg");
    figSelect.innerHTML = "";
    missionData.figures.forEach((f) => {
      const opt = document.createElement("option");
      opt.value = f.url;
      opt.textContent = f.name;
      if (f.filename.toLowerCase().includes("rover traversal")) opt.selected = true;
      figSelect.appendChild(opt);
    });
    figSelect.addEventListener("change", () => { figImg.src = figSelect.value; });
    if (figSelect.value) figImg.src = figSelect.value;

    populateTables();
    drawMap();
  } catch (err) {
    statusEl.textContent = "Backend Offline";
    statusEl.style.color = "#f87171";
    console.error(err);
  }
}

init();
