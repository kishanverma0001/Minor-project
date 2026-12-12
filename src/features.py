"""
PSR (Permanently Shadowed Region) & Doubly Shadowed Region Detection,
DFSAR Radar Parameter Extraction, Terrain/Optical Feature Extraction,
and Multi-Modal Feature Fusion.
"""

from typing import Dict, List, Tuple
import numpy as np
import cv2


def detect_psr_and_doubly_shadowed(
    dem: np.ndarray,
    ohrc: np.ndarray,
    pixel_size_m: float = 100.0,
    solar_elevation_deg: float = 1.5,
    num_azimuths: int = 16,
) -> Dict[str, np.ndarray]:
    """
    Identify Permanently Shadowed Regions (PSRs) and Doubly Shadowed Regions
    using multi-azimuth horizon-angle ray casting at Lunar South Polar grazing
    solar elevation (~1.5 deg), combined with optical darkness from OHRC.

    - A pixel is in PSR if it is shadowed across >= 85% of solar azimuths (full lunar day).
    - A pixel is Doubly Shadowed if it is in a PSR AND even surrounding rim/wall
      terrains that cast secondary scattered light are themselves shadowed (high
      sky-view occlusion / deep local depression + ultra-low OHRC radiance).
    """
    h, w = dem.shape
    tan_sun = np.tan(np.radians(solar_elevation_deg))
    max_steps = max(h, w) // 2

    shadow_count = np.zeros((h, w), dtype=np.float32)
    sky_occlusion = np.zeros((h, w), dtype=np.float32)

    angles = np.linspace(0, 2 * np.pi, num_azimuths, endpoint=False)
    y_idx, x_idx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Sample steps along each azimuth ray to find maximum horizon angle
    step_distances = np.arange(1, max_steps, 2, dtype=np.float32)
    for theta in angles:
        dx = np.cos(theta)
        dy = np.sin(theta)
        max_horizon_tan = np.full((h, w), -1e6, dtype=np.float32)

        for d in step_distances:
            sx = np.clip(np.rint(x_idx + d * dx).astype(np.int32), 0, w - 1)
            sy = np.clip(np.rint(y_idx + d * dy).astype(np.int32), 0, h - 1)
            horiz_tan = (dem[sy, sx] - dem) / (d * pixel_size_m + 1e-6)
            max_horizon_tan = np.maximum(max_horizon_tan, horiz_tan)

        is_shadowed = max_horizon_tan > tan_sun
        shadow_count += is_shadowed.astype(np.float32)
        # Sky occlusion tracks how steep the surrounding horizon is
        sky_occlusion += np.clip(np.degrees(np.arctan(np.maximum(max_horizon_tan, 0.0))) / 45.0, 0.0, 1.0)

    illumination_fraction = 1.0 - (shadow_count / float(num_azimuths))
    sky_occlusion /= float(num_azimuths)

    # PSR: shadowed for >= 85% of azimuths (or 100% in strict mode)
    psr_mask = (illumination_fraction <= 0.15).astype(np.uint8)

    # Doubly Shadowed: inside PSR, high surrounding horizon occlusion (no direct or
    # strong single-bounce rim illumination), and ultra-low OHRC albedo
    ohrc_thresh = float(np.percentile(ohrc, 35))
    doubly_shadowed_mask = (
        (psr_mask == 1)
        & (sky_occlusion > float(np.percentile(sky_occlusion[psr_mask == 1], 45)) if psr_mask.any() else False)
        & (ohrc <= max(ohrc_thresh, 0.06))
    ).astype(np.uint8)

    return {
        "illumination_fraction": illumination_fraction.astype(np.float32),
        "sky_occlusion": sky_occlusion.astype(np.float32),
        "psr_mask": psr_mask,
        "doubly_shadowed_mask": doubly_shadowed_mask,
    }


def extract_features(dataset: Dict[str, object]) -> Tuple[np.ndarray, List[str], Dict[str, np.ndarray]]:
    """
    Extract and fuse DFSAR radar, OHRC optical, PSR illumination, and DEM terrain features.

    Returns:
      X: (H * W, N_features) float32 feature matrix
      feature_names: list of feature names
      maps: dictionary of 2D (H, W) spatial feature maps for visualization
    """
    profile = dataset["profile"]
    dem = dataset["dem"]
    cpr_s = dataset["cpr_s"]
    cpr_l = dataset["cpr_l"]
    dop = dataset["dop"]
    sigma0_db = dataset["sigma0_db"]
    ohrc = dataset["ohrc"]
    pixel_size_m = float(profile.get("pixel_size_m", 100.0))
    solar_deg = float(profile.get("solar_elevation_deg", 1.5))

    # 1. PSR & Doubly Shadowed Detection
    psr_out = detect_psr_and_doubly_shadowed(
        dem=dem,
        ohrc=ohrc,
        pixel_size_m=pixel_size_m,
        solar_elevation_deg=solar_deg,
    )

    # 2. Terrain Features from DEM
    gy, gx = np.gradient(dem, pixel_size_m)
    slope_deg = np.degrees(np.arctan(np.sqrt(gx ** 2 + gy ** 2))).astype(np.float32)

    # Surface Roughness (local std dev of elevation in 5x5 window)
    dem_blur = cv2.GaussianBlur(dem, (5, 5), 1.2)
    dem_sq_blur = cv2.GaussianBlur(dem ** 2, (5, 5), 1.2)
    roughness_m = np.sqrt(np.maximum(dem_sq_blur - dem_blur ** 2, 0.0)).astype(np.float32)

    # Terrain Ruggedness Index (TRI): mean absolute difference from 3x3 neighborhood
    kernel_mean = cv2.blur(dem, (3, 3))
    tri = np.abs(dem - kernel_mean).astype(np.float32)

    # Curvature (Laplacian)
    curvature = cv2.Laplacian(dem, cv2.CV_32F, ksize=3)

    # Relative elevation (normalized 0..1)
    elev_norm = ((dem - dem.min()) / (dem.max() - dem.min() + 1e-6)).astype(np.float32)

    # 3. Optical Features from OHRC
    ohrc_blur = cv2.GaussianBlur(ohrc, (5, 5), 1.0)
    ohrc_sq_blur = cv2.GaussianBlur(ohrc ** 2, (5, 5), 1.0)
    ohrc_texture = np.sqrt(np.maximum(ohrc_sq_blur - ohrc_blur ** 2, 0.0)).astype(np.float32)

    # 4. Radar Polarimetric Features from DFSAR
    # Ice-Rock Discrimination Index: Ice has high CPR AND relatively high DOP,
    # whereas rocky terrain has high CPR but LOW DOP and high roughness.
    cpr_dop_product = (cpr_s * dop).astype(np.float32)
    cpr_band_ratio = (cpr_l / (cpr_s + 1e-4)).astype(np.float32)
    cpr_roughness_ratio = (cpr_s / (1.0 + roughness_m / 25.0)).astype(np.float32)

    feature_dict = {
        "cpr_s": cpr_s,
        "cpr_l": cpr_l,
        "dop": dop,
        "sigma0_db": sigma0_db,
        "cpr_dop_product": cpr_dop_product,
        "cpr_band_ratio": cpr_band_ratio,
        "cpr_roughness_ratio": cpr_roughness_ratio,
        "elev_norm": elev_norm,
        "slope_deg": slope_deg,
        "roughness_m": roughness_m,
        "tri": tri,
        "curvature": curvature,
        "ohrc_albedo": ohrc,
        "ohrc_texture": ohrc_texture,
        "illumination_fraction": psr_out["illumination_fraction"],
        "sky_occlusion": psr_out["sky_occlusion"],
        "psr_mask": psr_out["psr_mask"].astype(np.float32),
        "doubly_shadowed_mask": psr_out["doubly_shadowed_mask"].astype(np.float32),
    }

    feature_names = list(feature_dict.keys())
    X = np.stack([feature_dict[name].ravel() for name in feature_names], axis=1).astype(np.float32)

    maps = {
        "dem": dem,
        "cpr_s": cpr_s,
        "cpr_l": cpr_l,
        "dop": dop,
        "sigma0_db": sigma0_db,
        "ohrc": ohrc,
        "slope_deg": slope_deg,
        "roughness_m": roughness_m,
        "tri": tri,
        "cpr_dop_product": cpr_dop_product,
        "illumination_fraction": psr_out["illumination_fraction"],
        "sky_occlusion": psr_out["sky_occlusion"],
        "psr_mask": psr_out["psr_mask"],
        "doubly_shadowed_mask": psr_out["doubly_shadowed_mask"],
    }

    return X, feature_names, maps
