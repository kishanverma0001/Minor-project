"""
Flask Web Server & API for AI-Assisted Detection and Characterization of
Subsurface Ice in Lunar South Polar Craters.
"""

import os
import csv
import io
from typing import Dict, Any
import numpy as np
from flask import Flask, render_template, request, jsonify, Response
from werkzeug.utils import secure_filename

from src.data_loader import (
    CRATER_PROFILES,
    generate_crater_dataset,
    load_custom_dataset,
)
from src.features import extract_features
from src.models import train_and_evaluate, characterize_ice_regions

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024 * 1024  # 128 MB max upload

LATEST_RESULT: Dict[str, Any] = {}


def _run_pipeline(dataset: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """Execute feature extraction, AI/ML classification, and ice characterization."""
    X, feature_names, maps = extract_features(dataset)
    y = dataset.get("ground_truth_ice")
    if y is not None:
        y = y.ravel()

    ml_out = train_and_evaluate(
        X=X,
        y=y,
        feature_names=feature_names,
        selected_model=model_name,
    )

    pixel_size_m = float(dataset["profile"].get("pixel_size_m", 100.0))
    char_out = characterize_ice_regions(
        prob_flat=ml_out["probabilities"],
        maps=maps,
        pixel_size_m=pixel_size_m,
    )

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


@app.route("/")
def index():
    return render_template("index.html", craters=CRATER_PROFILES)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(silent=True) or {}
    crater_id = data.get("crater_id", "shackleton")
    model_name = data.get("model_name", "random_forest")
    solar_deg = data.get("solar_elevation_deg")

    dataset = generate_crater_dataset(
        crater_id=crater_id,
        grid_size=130,
        custom_solar_deg=float(solar_deg) if solar_deg is not None else None,
    )
    payload = _run_pipeline(dataset, model_name=model_name)
    return jsonify(payload)


@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "dem_file" not in request.files or "cpr_file" not in request.files:
        return jsonify({"error": "Both DEM file and DFSAR CPR file are required."}), 400

    dem_file = request.files["dem_file"]
    cpr_file = request.files["cpr_file"]
    if not dem_file.filename or not cpr_file.filename:
        return jsonify({"error": "Selected files must have valid filenames."}), 400

    dem_path = os.path.join(UPLOAD_DIR, secure_filename(dem_file.filename))
    cpr_path = os.path.join(UPLOAD_DIR, secure_filename(cpr_file.filename))
    dem_file.save(dem_path)
    cpr_file.save(cpr_path)

    ohrc_path = None
    if "ohrc_file" in request.files and request.files["ohrc_file"].filename:
        ohrc_file = request.files["ohrc_file"]
        ohrc_path = os.path.join(UPLOAD_DIR, secure_filename(ohrc_file.filename))
        ohrc_file.save(ohrc_path)

    dop_path = None
    if "dop_file" in request.files and request.files["dop_file"].filename:
        dop_file = request.files["dop_file"]
        dop_path = os.path.join(UPLOAD_DIR, secure_filename(dop_file.filename))
        dop_file.save(dop_path)

    pixel_size_m = float(request.form.get("pixel_size_m", 100.0))
    solar_deg = float(request.form.get("solar_elevation_deg", 1.5))
    model_name = request.form.get("model_name", "random_forest")

    dataset = load_custom_dataset(
        dem_path=dem_path,
        cpr_path=cpr_path,
        ohrc_path=ohrc_path,
        dop_path=dop_path,
        pixel_size_m=pixel_size_m,
        solar_elevation_deg=solar_deg,
        target_shape=(130, 130),
    )
    payload = _run_pipeline(dataset, model_name=model_name)
    return jsonify(payload)


@app.route("/api/export_csv", methods=["GET"])
def api_export_csv():
    if not LATEST_RESULT:
        return jsonify({"error": "Run an analysis first before exporting."}), 400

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
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=lunar_ice_analysis_report.csv"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
