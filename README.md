# AI-Assisted Detection and Characterization of Subsurface Ice in Lunar South Polar Craters

> **Minor Project — 4th Year, 7th Semester (Artificial Intelligence & Data Science, Batch A2)**

## Team Members
* **Kishan Kumar Verma** (`24UADS1025`)
* **Rahul Jangid** (`24UADS1040`)

---

## Live Links & Repository
* **GitHub Repository:** [https://github.com/kishanverma0001/Minor-project](https://github.com/kishanverma0001/Minor-project)
* **Live Demo (Hosted):** *(Add deployed Render / Vercel / Railway URL here after deployment)*
* **Local Live URLs:**
  * **Faustini Crater Prospecting & Rover Traversal (FastAPI + Node.js):** `http://127.0.0.1:3000`
  * **Lunar Subsurface Ice AI/ML Dashboard (Flask + Plotly):** `http://127.0.0.1:5050`

---

## Project Overview
Detecting subsurface water-ice in the Moon's South Polar Permanently Shadowed Regions (PSRs) is challenging because radar Circular Polarization Ratio (CPR) anomalies can be caused by either **subsurface ice** or **rough/rocky terrain**.

This project integrates **Chandrayaan-2 DFSAR** (radar polarimetry), **OHRC** (optical imagery), and **Lunar DEM** (elevation & terrain) into two interactive full-stack dashboards:
1. **AI/ML Subsurface Ice Detection & Characterization Dashboard** (Flask + Scikit-Learn + Plotly)
2. **Faustini Crater Shadowed Ice Prospecting & Rover Traversal Dashboard** (FastAPI + Node.js)

---

## Repository Structure

```text
KISHANPROJECT/
├── app.py                              # Flask backend for AI/ML Ice Detection Dashboard (port 5050)
├── requirements.txt                    # Python dependencies
├── src/
│   ├── data_loader.py                  # Multi-modal raster loader (.tif, .img, .jp2, .png, .npy, .csv) & crater simulator
│   ├── features.py                     # PSR & doubly shadowed ray-casting + DFSAR/OHRC/DEM feature fusion
│   └── models.py                       # Random Forest, Gradient Boosting, SVM, Ensemble + ice volume estimation
├── templates/
│   └── index.html                      # AI/ML Dashboard UI
├── static/
│   ├── css/style.css                   # Dark mission-control styling
│   └── js/dashboard.js                 # Interactive Plotly maps, model comparison & upload handlers
└── faustini_mission/                   # FastAPI + Node.js Faustini Crater Mission App
    ├── run.sh                          # One-command launcher (FastAPI + Node.js)
    ├── backend/
    │   └── main.py                     # FastAPI API (port 8001): Top-10 candidates, best landing, traversal path, figures
    ├── frontend/
    │   ├── package.json                # Node.js manifest
    │   ├── server.js                   # Node.js server & /api/* reverse proxy (port 3000)
    │   └── public/
    │       ├── index.html              # Faustini Mission Control UI
    │       ├── styles.css              # Dashboard styling
    │       └── app.js                  # Interactive HTML5 Canvas map, rover animation & tables
    └── data/
        ├── Faustini_top_10_landing_candidates.csv
        ├── Faustini_rover_path_details.csv
        ├── Faustini_hybrid.csv
        ├── rover_path.json             # 1,181-point optimal rover traversal trajectory
        ├── charging_stops.json         # 5 solar charging stops along the route
        └── figures/                    # Official Faustini Crater analysis figures (.png)
```

---

## 1. Faustini Crater Prospecting & Rover Traversal (FastAPI + Node.js)

### Key Features
* **Priority 1–10 Shadowed Crater / Ice Candidates:** Plots all 10 candidates from `Faustini_top_10_landing_candidates.csv` ranked **1 to 10** by lowest hazard score / highest ice-prospecting probability.
* **Best Possible Landing Position:** Highlights **Rank #1 (`X = 64,200 m, Y = -900 m`)** from `Faustini_rover_path_details.csv` (`26.09 km` path, `439.8` accumulated cost) alongside Ranks 2–10.
* **Interactive Rover Traversal Path:** Renders the 1,181-point trajectory to the shadowed crater target `(78,520, 10,700)` with **5 solar charging stops** and an **Animate Rover** simulation.
* **Official Analysis Figures Viewer:** Displays generated Faustini figures (`Rover Traversal.png`, `Landing Site Selection.png`, `PSR Analysis.png`, `Ice Masking.png`, etc.) served via FastAPI.

### How to Run (FastAPI + Node.js)

**Option A — Single Command:**
```bash
cd faustini_mission
bash run.sh
```

**Option B — Two Separate Terminals:**
```bash
# Terminal 1: FastAPI Backend (port 8001)
cd faustini_mission
python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8001

# Terminal 2: Node.js Frontend (port 3000)
cd faustini_mission/frontend
npm start
```
Open **http://127.0.0.1:3000** in your browser.

---

## 2. AI/ML Subsurface Ice Detection Dashboard (Flask + Scikit-Learn)

### Key Features
* **End-to-End Pipeline:** `DFSAR + OHRC + DEM` → `PSR & Doubly Shadowed Detection` → `Feature Fusion` → `AI/ML Classification` → `Ice Probability Map & Volume Estimation`.
* **Built-in Craters:** **Shackleton**, **Shoemaker**, and **Haworth** craters with adjustable solar grazing angle (`0.5°–4.0°`).
* **AI/ML Models:** Compares **Random Forest**, **Gradient Boosting**, **SVM (RBF)**, and a **Multi-Model Ensemble** (Accuracy, Precision, Recall, F1, ROC-AUC, Feature Importance).
* **Custom Data Upload:** Upload real `.tif`, `.tiff`, `.img` (PDS3 LOLA), `.jp2`, `.png`, `.npy`, or `.csv` rasters and export CSV reports.

### How to Run (Flask Dashboard)
```bash
pip3 install -r requirements.txt
python3 app.py
```
Open **http://127.0.0.1:5050** in your browser.

---

## Required Datasets & Official Download Links

1. **Chandrayaan-2 DFSAR (Dual-Frequency SAR)** — L/S-band polarimetric CPR & DOP
   * ISRO PRADAN Portal: https://pradan.issdc.gov.in/ch2/
   * DFSAR Direct Browser: https://pradan.issdc.gov.in/ch2/protected/browse.xhtml?id=sar
   * CH2 MapBrowse: https://chmapbrowse.issdc.gov.in/
2. **Chandrayaan-2 OHRC (Orbiter High Resolution Camera)** — Panchromatic optical imagery
   * CH2 MapBrowse: https://chmapbrowse.issdc.gov.in/
3. **Lunar South Polar DEM (Digital Elevation Model)** — GeoTIFF / PDS3 `.IMG` elevation (`80°S–90°S`)
   * USGS Astrogeology Astropedia: https://astrogeology.usgs.gov/
   * NASA PDS Geosciences Node (LRO LOLA): https://pds-geosciences.wustl.edu/missions/lro/lola.htm
   * NASA PGDA (South Pole COGs): https://pgda.gsfc.nasa.gov/
   * Lunar Orbital Data Explorer (ODE): https://ode.rsl.wustl.edu/
