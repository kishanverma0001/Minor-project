"""
FastAPI Backend for Faustini Crater Lunar Ice Prospecting & Rover Traversal.
Serves priority 1-10 shadowed crater/landing candidates, best landing position,
rover traversal path, charging stops, and official analysis figures.
"""

import json
import os
from typing import Any, Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIGURES_DIR = os.path.join(DATA_DIR, "figures")

app = FastAPI(
    title="Faustini Crater Lunar Ice Prospecting API",
    version="1.0.0",
    description="FastAPI backend serving top-10 shadowed crater ice candidates, best landing site, and rover traversal path.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_json(filename: str) -> Any:
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok", "service": "faustini-fastapi-backend"}


@app.get("/api/mission-data")
def get_mission_data() -> Dict[str, Any]:
    candidates_path = os.path.join(DATA_DIR, "Faustini_top_10_landing_candidates.csv")
    path_details_path = os.path.join(DATA_DIR, "Faustini_rover_path_details.csv")
    hybrid_path = os.path.join(DATA_DIR, "Faustini_hybrid.csv")

    if not os.path.exists(candidates_path) or not os.path.exists(path_details_path):
        raise HTTPException(status_code=404, detail="Required Faustini CSV files not found.")

    cand_df = pd.read_csv(candidates_path)
    # Sort by lowest hazard_score (highest suitability/ice prospecting priority 1..10)
    cand_df = cand_df.sort_values(by="hazard_score", ascending=True).reset_index(drop=True)

    candidates: List[Dict[str, Any]] = []
    for idx, row in cand_df.iterrows():
        priority = idx + 1
        # Ice prospecting probability score derived from hazard_score & egress_cost
        ice_prob = round(max(5.0, min(99.0, (1.0 - float(row["hazard_score"])) * 100.0)), 2)
        candidates.append({
            "priority": priority,
            "ice_probability_pct": ice_prob,
            "num_safe_24m_grids": int(row["num_safe_24m_grids"]),
            "mean_slope_deg": float(row["mean_slope_deg"]),
            "avg_illum_percent": float(row["avg_illum_percent"]),
            "distance_to_crater_m": float(row["distance_to_crater_m"]),
            "egress_cost": float(row["egress_cost"]),
            "hazard_score": round(float(row["hazard_score"]), 4),
            "center_x": float(row["center_x"]),
            "center_y": float(row["center_y"]),
        })

    path_df = pd.read_csv(path_details_path).sort_values(by="landing_rank", ascending=True)
    landing_positions: List[Dict[str, Any]] = []
    for _, row in path_df.iterrows():
        rank = int(row["landing_rank"])
        landing_positions.append({
            "landing_rank": rank,
            "length_km": float(row["length_km"]),
            "accumulated_cost": float(row["accumulated_cost"]),
            "start_x": float(row["start_x"]),
            "start_y": float(row["start_y"]),
            "is_best": rank == 1,
        })

    hybrid_summary = {}
    if os.path.exists(hybrid_path):
        hdf = pd.read_csv(hybrid_path)
        if not hdf.empty:
            hybrid_summary = hdf.iloc[0].to_dict()

    rover_paths = _load_json("rover_path.json")
    charging_stops = _load_json("charging_stops.json")

    figures = []
    if os.path.exists(FIGURES_DIR):
        for fname in sorted(os.listdir(FIGURES_DIR)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                figures.append({
                    "name": os.path.splitext(fname)[0],
                    "filename": fname,
                    "url": f"/api/figures/{fname}",
                })

    best_landing = landing_positions[0] if landing_positions else None

    return {
        "crater": "Faustini Crater (Lunar South Pole)",
        "candidates": candidates,
        "landing_positions": landing_positions,
        "best_landing": best_landing,
        "hybrid_telemetry": hybrid_summary,
        "traversal_paths": rover_paths,
        "charging_stops": charging_stops,
        "figures": figures,
    }


@app.get("/api/figures/{filename}")
def get_figure(filename: str):
    safe_name = os.path.basename(filename)
    file_path = os.path.join(FIGURES_DIR, safe_name)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Figure not found.")
    return FileResponse(file_path)
