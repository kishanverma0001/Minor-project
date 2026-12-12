"""
Unified Single-Service FastAPI Entrypoint for Render / Cloud Deployment.
Serves BOTH:
  1. Faustini Crater Prospecting & Rover Traversal UI at /
  2. AI/ML Subsurface Ice Detection Dashboard at /ai-dashboard
"""

import csv
import io
import os
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from faustini_mission.backend.main import get_figure, get_mission_data
from src.data_loader import CRATER_PROFILES, generate_crater_dataset, load_custom_dataset
from src.features import extract_features
from src.models import characterize_ice_regions, train_and_evaluate

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAUSTINI_PUBLIC = os.path.join(BASE_DIR, "faustini_mission", "frontend", "public")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="Lunar Subsurface Ice & Faustini Mission Platform", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

LATEST_RESULT: Dict[str, Any] = {}


def _run_ml_pipeline(dataset: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    X, feature_names, maps = extract_features(dataset)
    y = dataset.get("ground_truth_ice")
    if y is not None:
        y = y.ravel()

    ml_out = train_and_evaluate(X=X, y=y, feature_names=feature_names, selected_model=model_name)
    pixel_size_m = float(dataset["profile"].get("pixel_size_m", 100.0))
    char_out = characterize_ice_regions(prob_flat=ml_out["probabilities"], maps=maps, pixel_size_m=pixel_size_m)

    def _to_list(arr: np.ndarray, decimals: int = 3) -> list:
        return np.round(arr, decimals).tolist()

    payload = {
        "profile": dataset["profile"],
        "selected_model": ml_out["selected_model"],
        "evaluation_mode": ml_out["evaluation_mode"],
        "metrics": ml_out["metrics"],
        "feature_importance": ml_out["feature_importance"],
        "summary": char_out["summary"],
        "maps": {
            "dem": _to_list(maps["dem"], 1),
            "psr_mask": maps["psr_mask"].astype(int).tolist(),
            "doubly_shadowed_mask": maps["doubly_shadowed_mask"].astype(int).tolist(),
            "illumination_fraction": _to_list(maps["illumination_fraction"], 3),
            "cpr_s": _to_list(maps["cpr_s"], 3),
            "dop": _to_list(maps["dop"], 3),
            "ohrc": _to_list(maps["ohrc"], 4),
            "slope_deg": _to_list(maps["slope_deg"], 2),
            "roughness_m": _to_list(maps["roughness_m"], 2),
            "prob_map": _to_list(char_out["prob_map"], 3),
            "class_map": char_out["class_map"].astype(int).tolist(),
            "concentration_map": _to_list(char_out["concentration_map"], 2),
        },
    }
    LATEST_RESULT.clear()
    LATEST_RESULT.update(payload)
    return payload


# ---------------- Faustini Crater APIs ----------------
@app.get("/api/health")
def api_health():
    return {"status": "ok", "service": "unified-lunar-ice-platform"}


@app.get("/api/mission-data")
def api_mission_data():
    return get_mission_data()


@app.get("/api/figures/{filename}")
def api_figures(filename: str):
    return get_figure(filename)


# ---------------- AI/ML Dashboard Routes ----------------
@app.get("/ai-dashboard", response_class=HTMLResponse)
def ai_dashboard(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"craters": CRATER_PROFILES},
    )


@app.post("/api/analyze")
async def api_analyze(request: Request):
    data = await request.json()
    crater_id = data.get("crater_id", "shackleton")
    model_name = data.get("model_name", "random_forest")
    solar_deg = data.get("solar_elevation_deg")

    dataset = generate_crater_dataset(
        crater_id=crater_id,
        grid_size=130,
        custom_solar_deg=float(solar_deg) if solar_deg is not None else None,
    )
    return JSONResponse(_run_ml_pipeline(dataset, model_name=model_name))


@app.post("/api/upload")
async def api_upload(
    dem_file: UploadFile = File(...),
    cpr_file: UploadFile = File(...),
    ohrc_file: Optional[UploadFile] = File(None),
    dop_file: Optional[UploadFile] = File(None),
    pixel_size_m: float = Form(100.0),
    solar_elevation_deg: float = Form(1.5),
    model_name: str = Form("random_forest"),
):
    dem_path = os.path.join(UPLOAD_DIR, os.path.basename(dem_file.filename or "dem.tif"))
    cpr_path = os.path.join(UPLOAD_DIR, os.path.basename(cpr_file.filename or "cpr.tif"))
    with open(dem_path, "wb") as f:
        f.write(await dem_file.read())
    with open(cpr_path, "wb") as f:
        f.write(await cpr_file.read())

    ohrc_path = None
    if ohrc_file and ohrc_file.filename:
        ohrc_path = os.path.join(UPLOAD_DIR, os.path.basename(ohrc_file.filename))
        with open(ohrc_path, "wb") as f:
            f.write(await ohrc_file.read())

    dop_path = None
    if dop_file and dop_file.filename:
        dop_path = os.path.join(UPLOAD_DIR, os.path.basename(dop_file.filename))
        with open(dop_path, "wb") as f:
            f.write(await dop_file.read())

    dataset = load_custom_dataset(
        dem_path=dem_path,
        cpr_path=cpr_path,
        ohrc_path=ohrc_path,
        dop_path=dop_path,
        pixel_size_m=pixel_size_m,
        solar_elevation_deg=solar_elevation_deg,
        target_shape=(130, 130),
    )
    return JSONResponse(_run_ml_pipeline(dataset, model_name=model_name))


@app.get("/api/export_csv")
def api_export_csv():
    if not LATEST_RESULT:
        raise HTTPException(status_code=400, detail="Run an analysis first before exporting.")

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Metric", "Value"])
    writer.writerow(["Crater", LATEST_RESULT["profile"]["name"]])
    writer.writerow(["Selected Model", LATEST_RESULT["selected_model"]])
    writer.writerow(["Evaluation Mode", LATEST_RESULT["evaluation_mode"]])
    for k, v in LATEST_RESULT["summary"].items():
        writer.writerow([k, v])

    writer.writerow([])
    writer.writerow(["Model", "Accuracy (%)", "Precision (%)", "Recall (%)", "F1 (%)", "ROC-AUC (%)"])
    for m in LATEST_RESULT["metrics"].values():
        writer.writerow([m["label"], m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"]])

    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=lunar_ice_analysis_report.csv"},
    )


# ---------------- Faustini Frontend Static Files (Root /) ----------------
@app.get("/")
def serve_faustini_index():
    return FileResponse(os.path.join(FAUSTINI_PUBLIC, "index.html"))


app.mount("/", StaticFiles(directory=FAUSTINI_PUBLIC), name="faustini_public")
