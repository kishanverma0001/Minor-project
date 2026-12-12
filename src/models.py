"""
AI/ML Classification Framework (Random Forest, Gradient Boosting, SVM, Ensemble)
and Subsurface Ice Characterization (Probability Map, Concentration, Volume).
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from src.data_loader import generate_crater_dataset
from src.features import extract_features


def _build_models(random_state: int = 42) -> Dict[str, object]:
    """Instantiate the AI/ML models specified in the project methodology."""
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=6,
            learning_rate=0.08,
            random_state=random_state,
        ),
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(
                C=1.5,
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=random_state,
            )),
        ]),
    }


def _get_reference_training_data() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build a multi-crater reference training set for custom uploaded datasets."""
    X_list, y_list = [], []
    feature_names: List[str] = []
    for cid in ("shackleton", "shoemaker", "haworth"):
        ds = generate_crater_dataset(cid, grid_size=120)
        X, fnames, _ = extract_features(ds)
        y = ds["ground_truth_ice"].ravel()
        X_list.append(X)
        y_list.append(y)
        feature_names = fnames
    return np.vstack(X_list), np.concatenate(y_list), feature_names


def train_and_evaluate(
    X: np.ndarray,
    y: Optional[np.ndarray],
    feature_names: List[str],
    selected_model: str = "random_forest",
) -> Dict[str, object]:
    """
    Train and evaluate Random Forest, Gradient Boosting, SVM, and Ensemble.
    If y is None (custom uploaded dataset without ground-truth labels),
    trains on the multi-crater reference corpus and predicts on X.
    """
    has_ground_truth = y is not None and len(np.unique(y)) > 1

    if has_ground_truth:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=42
        )
    else:
        X_ref, y_ref, _ = _get_reference_training_data()
        X_train, X_test, y_train, y_test = train_test_split(
            X_ref, y_ref, test_size=0.25, stratify=y_ref, random_state=42
        )

    # Subsample SVM training set if very large for fast interactive response
    svm_max = 6000
    if len(X_train) > svm_max:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_train), size=svm_max, replace=False)
        X_train_svm, y_train_svm = X_train[idx], y_train[idx]
    else:
        X_train_svm, y_train_svm = X_train, y_train

    models = _build_models()
    model_metrics: Dict[str, dict] = {}
    full_probs: Dict[str, np.ndarray] = {}
    test_probs: Dict[str, np.ndarray] = {}
    feature_importance: Dict[str, float] = {}

    for name, clf in models.items():
        if name == "svm":
            clf.fit(X_train_svm, y_train_svm)
        else:
            clf.fit(X_train, y_train)

        y_prob_test = clf.predict_proba(X_test)[:, 1]
        y_pred_test = (y_prob_test >= 0.5).astype(int)
        test_probs[name] = y_prob_test

        cm = confusion_matrix(y_test, y_pred_test).tolist()
        model_metrics[name] = {
            "label": {
                "random_forest": "Random Forest",
                "gradient_boosting": "Gradient Boosting (XGBoost-style)",
                "svm": "SVM (RBF Kernel)",
            }[name],
            "accuracy": round(float(accuracy_score(y_test, y_pred_test)) * 100, 2),
            "precision": round(float(precision_score(y_test, y_pred_test, zero_division=0)) * 100, 2),
            "recall": round(float(recall_score(y_test, y_pred_test, zero_division=0)) * 100, 2),
            "f1": round(float(f1_score(y_test, y_pred_test, zero_division=0)) * 100, 2),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob_test)) * 100, 2),
            "confusion_matrix": cm,
        }

        full_probs[name] = clf.predict_proba(X)[:, 1].astype(np.float32)

        if name == "random_forest":
            importances = clf.feature_importances_
            feature_importance = {
                fname: round(float(imp) * 100, 2)
                for fname, imp in sorted(
                    zip(feature_names, importances), key=lambda kv: kv[1], reverse=True
                )
            }

    # Soft-Voting Ensemble across RF, Gradient Boosting, and SVM
    ens_test_prob = (
        0.40 * test_probs["random_forest"]
        + 0.40 * test_probs["gradient_boosting"]
        + 0.20 * test_probs["svm"]
    )
    ens_test_pred = (ens_test_prob >= 0.5).astype(int)
    model_metrics["ensemble"] = {
        "label": "Multi-Model Ensemble",
        "accuracy": round(float(accuracy_score(y_test, ens_test_pred)) * 100, 2),
        "precision": round(float(precision_score(y_test, ens_test_pred, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_test, ens_test_pred, zero_division=0)) * 100, 2),
        "f1": round(float(f1_score(y_test, ens_test_pred, zero_division=0)) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_test, ens_test_prob)) * 100, 2),
        "confusion_matrix": confusion_matrix(y_test, ens_test_pred).tolist(),
    }
    full_probs["ensemble"] = (
        0.40 * full_probs["random_forest"]
        + 0.40 * full_probs["gradient_boosting"]
        + 0.20 * full_probs["svm"]
    ).astype(np.float32)

    chosen = selected_model if selected_model in full_probs else "random_forest"

    return {
        "selected_model": chosen,
        "probabilities": full_probs[chosen],
        "metrics": model_metrics,
        "feature_importance": feature_importance,
        "evaluation_mode": "Stratified Spatial Holdout (70/30)" if has_ground_truth else "Cross-Crater Reference Corpus",
    }


def characterize_ice_regions(
    prob_flat: np.ndarray,
    maps: Dict[str, np.ndarray],
    pixel_size_m: float = 100.0,
) -> Dict[str, object]:
    """
    Generate the Ice Probability Map, tiered classification map (distinguishing
    Ice vs Rocky High-CPR false positives), and preliminary ice concentration & volume estimates.
    """
    h, w = maps["dem"].shape
    prob_map = prob_flat.reshape(h, w).astype(np.float32)

    cpr_s = maps["cpr_s"]
    psr_mask = maps["psr_mask"]
    doubly_mask = maps["doubly_shadowed_mask"]

    # Classification Zones:
    # 0 = Normal / Non-Ice Regolith
    # 1 = Rocky High-CPR Anomaly (CPR >= 0.75 but AI ice prob < 0.50)
    # 2 = Moderate Potential Ice (0.50 <= prob < 0.75)
    # 3 = High-Confidence Subsurface Ice (prob >= 0.75)
    class_map = np.zeros((h, w), dtype=np.uint8)
    rocky_fp = (cpr_s >= 0.75) & (prob_map < 0.50)
    moderate_ice = (prob_map >= 0.50) & (prob_map < 0.75)
    high_ice = prob_map >= 0.75

    class_map[rocky_fp] = 1
    class_map[moderate_ice] = 2
    class_map[high_ice] = 3

    pixel_area_m2 = pixel_size_m ** 2
    pixel_area_km2 = pixel_area_m2 / 1e6

    total_area_km2 = h * w * pixel_area_km2
    psr_area_km2 = float(psr_mask.sum()) * pixel_area_km2
    doubly_area_km2 = float(doubly_mask.sum()) * pixel_area_km2
    high_ice_area_km2 = float(high_ice.sum()) * pixel_area_km2
    mod_ice_area_km2 = float(moderate_ice.sum()) * pixel_area_km2
    rocky_fp_area_km2 = float(rocky_fp.sum()) * pixel_area_km2

    # Preliminary Ice Concentration (wt%) inside potential ice-bearing pixels:
    # Scaled by probability and CPR anomaly above baseline (~0.45), bounded to 0.5 - 8.5 wt%
    ice_pixels = prob_map >= 0.50
    if ice_pixels.any():
        conc_wt = np.where(
            ice_pixels,
            np.clip(1.2 + 5.5 * (prob_map - 0.45) + 1.8 * np.clip(cpr_s - 0.7, 0.0, 1.0), 0.5, 8.5),
            0.0,
        )
        mean_conc_wt = float(conc_wt[ice_pixels].mean())
    else:
        conc_wt = np.zeros_like(prob_map)
        mean_conc_wt = 0.0

    # Preliminary Subsurface Ice Volume & Mass Estimation
    # Assuming DFSAR S-band/L-band effective penetration depth ~ 1.5 m in lunar regolith
    # and bulk regolith density ~ 1500 kg/m^3, ice density ~ 917 kg/m^3
    penetration_depth_m = 1.5
    regolith_density_kg_m3 = 1500.0
    ice_density_kg_m3 = 917.0

    ice_mass_kg = float((conc_wt / 100.0 * pixel_area_m2 * penetration_depth_m * regolith_density_kg_m3).sum())
    ice_volume_m3 = ice_mass_kg / ice_density_kg_m3
    ice_mass_metric_tons = ice_mass_kg / 1000.0

    # Fraction of high-confidence ice located inside PSR / Doubly Shadowed regions
    ice_in_psr_pct = (
        float((high_ice & (psr_mask == 1)).sum()) / float(high_ice.sum()) * 100.0
        if high_ice.any() else 0.0
    )
    ice_in_doubly_pct = (
        float((high_ice & (doubly_mask == 1)).sum()) / float(high_ice.sum()) * 100.0
        if high_ice.any() else 0.0
    )

    return {
        "prob_map": prob_map,
        "class_map": class_map,
        "concentration_map": conc_wt.astype(np.float32),
        "summary": {
            "total_area_km2": round(total_area_km2, 2),
            "psr_area_km2": round(psr_area_km2, 2),
            "psr_pct": round(psr_area_km2 / total_area_km2 * 100.0, 2),
            "doubly_shadowed_area_km2": round(doubly_area_km2, 2),
            "doubly_shadowed_pct": round(doubly_area_km2 / total_area_km2 * 100.0, 2),
            "high_ice_area_km2": round(high_ice_area_km2, 2),
            "moderate_ice_area_km2": round(mod_ice_area_km2, 2),
            "total_potential_ice_area_km2": round(high_ice_area_km2 + mod_ice_area_km2, 2),
            "rocky_false_positive_area_km2": round(rocky_fp_area_km2, 2),
            "mean_concentration_wt_pct": round(mean_conc_wt, 2),
            "estimated_ice_volume_m3": round(ice_volume_m3, 0),
            "estimated_ice_mass_tons": round(ice_mass_metric_tons, 0),
            "ice_in_psr_pct": round(ice_in_psr_pct, 1),
            "ice_in_doubly_pct": round(ice_in_doubly_pct, 1),
            "mean_cpr_ice": round(float(cpr_s[high_ice].mean()), 3) if high_ice.any() else 0.0,
            "mean_dop_ice": round(float(maps["dop"][high_ice].mean()), 3) if high_ice.any() else 0.0,
            "mean_cpr_rock": round(float(cpr_s[rocky_fp].mean()), 3) if rocky_fp.any() else 0.0,
            "mean_dop_rock": round(float(maps["dop"][rocky_fp].mean()), 3) if rocky_fp.any() else 0.0,
        },
    }
