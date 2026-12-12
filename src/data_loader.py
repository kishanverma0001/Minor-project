"""
Data loading, alignment, normalization, and realistic multi-modal lunar crater
dataset generation (Chandrayaan-2 DFSAR, OHRC, and Lunar DEM).
"""

import os
from typing import Dict, Tuple, Optional
import numpy as np
from PIL import Image
import cv2

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


CRATER_PROFILES: Dict[str, dict] = {
    "shackleton": {
        "name": "Shackleton Crater",
        "lat": -89.54,
        "lon": 129.78,
        "diameter_km": 21.0,
        "depth_m": 4200.0,
        "pixel_size_m": 100.0,
        "solar_elevation_deg": 1.50,
        "roughness_bias": 0.25,
        "ice_richness": 0.72,
        "seed": 42,
        "description": "21 km crater at the Lunar South Pole with deep permanently & doubly shadowed floor."
    },
    "shoemaker": {
        "name": "Shoemaker Crater",
        "lat": -88.14,
        "lon": 44.91,
        "diameter_km": 51.8,
        "depth_m": 3800.0,
        "pixel_size_m": 200.0,
        "solar_elevation_deg": 1.85,
        "roughness_bias": 0.35,
        "ice_richness": 0.80,
        "seed": 108,
        "description": "51.8 km crater hosting extensive PSRs and high-CPR subsurface ice signatures."
    },
    "haworth": {
        "name": "Haworth Crater",
        "lat": -87.45,
        "lon": -5.17,
        "diameter_km": 51.4,
        "depth_m": 4000.0,
        "pixel_size_m": 200.0,
        "solar_elevation_deg": 2.10,
        "roughness_bias": 0.60,
        "ice_richness": 0.48,
        "seed": 256,
        "description": "51.4 km rugged crater with rocky high-CPR zones that challenge radar-only ice detection."
    },
}


def load_raster_file(filepath: str, target_shape: Tuple[int, int] = (160, 160)) -> np.ndarray:
    """
    Load a raster file (.tif, .tiff, .png, .jpg, .npy, .csv) and resize to target_shape.
    Uses rasterio if available for GeoTIFFs, otherwise falls back to OpenCV/PIL/NumPy.
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".npy":
        arr = np.load(filepath).astype(np.float32)
    elif ext == ".csv":
        arr = np.loadtxt(filepath, delimiter=",").astype(np.float32)
    elif ext == ".img":
        # PDS3 LOLA GDR .IMG files are raw 16-bit signed integer (int16) square rasters
        raw = np.fromfile(filepath, dtype=np.int16)
        side = int(np.sqrt(raw.size))
        if side * side == raw.size and side > 0:
            arr = (raw.reshape((side, side)).astype(np.float32)) * 0.5  # LOLA 0.5m scaling
        else:
            raise ValueError(f"Unsupported .img dimensions ({raw.size} samples). Use GeoTIFF (.tif) or .jp2.")
    elif ext in (".tif", ".tiff") and HAS_RASTERIO:
        with rasterio.open(filepath) as src:
            arr = src.read(1).astype(np.float32)
            nodata = src.nodata
            if nodata is not None:
                arr = np.where(arr == nodata, np.nan, arr)
    else:
        img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        if img is None:
            pil_img = Image.open(filepath).convert("F")
            arr = np.array(pil_img, dtype=np.float32)
        else:
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            arr = img.astype(np.float32)

    # Handle NaNs before resizing
    if np.isnan(arr).any():
        median_val = float(np.nanmedian(arr)) if not np.isnan(arr).all() else 0.0
        arr = np.nan_to_num(arr, nan=median_val)

    if arr.shape != target_shape:
        arr = cv2.resize(arr, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)

    return arr.astype(np.float32)


def _fbm_noise(shape: Tuple[int, int], rng: np.random.Generator, octaves: int = 4) -> np.ndarray:
    """Generate smooth multi-scale fractal Brownian motion noise for lunar terrain."""
    h, w = shape
    noise = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    for i in range(octaves):
        scale = 2 ** (i + 2)
        gh, gw = max(4, h // scale), max(4, w // scale)
        grid = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        noise += amp * up
        amp *= 0.5
    noise = (noise - noise.mean()) / (noise.std() + 1e-6)
    return noise


def generate_crater_dataset(
    crater_id: str = "shackleton",
    grid_size: int = 160,
    custom_solar_deg: Optional[float] = None,
) -> Dict[str, object]:
    """
    Generate a physically grounded multi-modal dataset for a lunar South Polar crater:
      - DEM (elevation in meters)
      - DFSAR S-band & L-band CPR (Circular Polarization Ratio)
      - DFSAR DOP (Degree of Polarization)
      - DFSAR Backscatter (sigma0_oc in dB)
      - OHRC Optical Reflectance / Albedo (0..1)
      - Ground-truth reference mask for validation (ice vs rocky high-CPR vs normal regolith)
    """
    profile = CRATER_PROFILES.get(crater_id, CRATER_PROFILES["shackleton"]).copy()
    if custom_solar_deg is not None:
        profile["solar_elevation_deg"] = float(custom_solar_deg)

    rng = np.random.default_rng(profile["seed"])
    h = w = grid_size
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2.0, w / 2.0
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / (0.38 * h)

    # 1. Lunar Crater DEM (bowl + raised rim + ejecta + secondary craters + terrain noise)
    noise_large = _fbm_noise((h, w), rng, octaves=4)
    noise_fine = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    noise_fine = cv2.GaussianBlur(noise_fine, (3, 3), 0.7)

    depth = profile["depth_m"]
    # Bowl profile inside r <= 1, raised rim around r ~ 1, outer ejecta decay
    bowl = np.where(r <= 1.0, -depth * (1.0 - r ** 2.3), 0.0)
    rim = 420.0 * np.exp(-((r - 1.03) ** 2) / 0.018)
    dem = bowl + rim + 160.0 * noise_large + 22.0 * noise_fine

    # Add 2-3 secondary sub-craters inside/near the main crater (creates doubly shadowed zones)
    sub_craters = [
        (cy + 0.14 * h, cx - 0.10 * w, 0.11 * h, 460.0),
        (cy - 0.16 * h, cx + 0.13 * w, 0.08 * h, 340.0),
        (cy + 0.05 * h, cx + 0.19 * w, 0.07 * h, 280.0),
    ]
    for sy, sx, sr, sd in sub_craters:
        dr = np.sqrt((x - sx) ** 2 + (y - sy) ** 2) / sr
        sub_bowl = np.where(dr <= 1.0, -sd * (1.0 - dr ** 2), 0.0)
        sub_rim = (0.12 * sd) * np.exp(-((dr - 1.02) ** 2) / 0.025)
        dem += sub_bowl + sub_rim

    # 2. Compute true slope and roughness for realistic radar/optical physics
    pixel_m = profile["pixel_size_m"]
    gy, gx = np.gradient(dem, pixel_m)
    slope_deg = np.degrees(np.arctan(np.sqrt(gx ** 2 + gy ** 2)))
    local_mean = cv2.GaussianBlur(dem, (5, 5), 1.2)
    roughness_m = np.abs(dem - local_mean)

    # 3. Illumination / Shadow proxy for ground-truth ice placement
    # Regions deep in crater & sub-craters with low solar angle stay cold (< 110 K)
    is_deep_floor = (r < 0.72) & (dem < -0.48 * depth)
    sub_floor_1 = (np.sqrt((x - (cx - 0.10 * w)) ** 2 + (y - (cy + 0.14 * h)) ** 2) < 0.09 * h)
    sub_floor_2 = (np.sqrt((x - (cx + 0.13 * w)) ** 2 + (y - (cy - 0.16 * h)) ** 2) < 0.065 * h)
    cold_trap = is_deep_floor | sub_floor_1 | sub_floor_2

    # Rocky patches on steep walls & rim ejecta (causes high CPR WITHOUT ice!)
    rocky_zones = ((slope_deg > 22.0) | ((r > 0.85) & (r < 1.25) & (noise_large > 0.55)))

    # True subsurface ice deposits: clustered patches inside cold traps with moderate slope
    ice_field = _fbm_noise((h, w), rng, octaves=3)
    ice_threshold = 1.0 - profile["ice_richness"] * 1.15
    true_ice_mask = (
        cold_trap
        & (slope_deg < 24.0)
        & ((ice_field > ice_threshold) | sub_floor_1 | sub_floor_2)
    )

    # 4. Simulate Chandrayaan-2 DFSAR Polarimetric Parameters
    # Normal regolith: CPR ~ 0.35 - 0.55, DOP ~ 0.45 - 0.65
    # Rocky terrain: CPR ~ 0.75 - 1.25 (high!), DOP ~ 0.25 - 0.42 (depolarized by rough rocks)
    # Subsurface ice: CPR ~ 0.85 - 1.55 (coherent backscatter opposition effect), DOP ~ 0.55 - 0.80 (higher DOP than rocks!)
    cpr_s = 0.42 + 0.08 * noise_large + 0.04 * rng.normal(0, 1, (h, w)).astype(np.float32)
    dop = 0.54 - 0.05 * np.clip(roughness_m / 30.0, 0, 1) + 0.04 * rng.normal(0, 1, (h, w)).astype(np.float32)

    # Apply rocky terrain signature (high CPR, LOW DOP, high roughness)
    rock_strength = np.clip((slope_deg - 15.0) / 20.0, 0.0, 1.0) * rocky_zones.astype(np.float32)
    cpr_s += (0.45 + 0.25 * profile["roughness_bias"]) * rock_strength
    dop -= 0.22 * rock_strength

    # Apply subsurface ice signature (high CPR in both S & L band, HIGHER DOP, smoother floor)
    ice_strength = np.where(true_ice_mask, np.clip(0.65 + 0.25 * ice_field, 0.45, 1.0), 0.0).astype(np.float32)
    cpr_s += 0.68 * ice_strength
    dop += 0.18 * ice_strength

    cpr_s = np.clip(cpr_s, 0.15, 1.85)
    cpr_l = np.clip(cpr_s * (0.85 + 0.22 * ice_strength - 0.10 * rock_strength) + 0.03 * rng.normal(0, 1, (h, w)), 0.10, 1.75).astype(np.float32)
    dop = np.clip(dop, 0.10, 0.92).astype(np.float32)

    # Backscatter sigma0 (dB)
    sigma0_db = -14.0 + 3.5 * rock_strength + 2.2 * ice_strength - 0.08 * slope_deg + 0.6 * rng.normal(0, 1, (h, w))
    sigma0_db = np.clip(sigma0_db, -25.0, -2.0).astype(np.float32)

    # 5. Simulate Chandrayaan-2 OHRC Optical Albedo
    # PSRs appear very dark in optical imagery (near-zero direct solar illumination),
    # with subtle secondary scattered light on crater walls & bright fresh ejecta outside.
    ohrc_albedo = 0.14 + 0.04 * np.clip(noise_large, -1, 1) + 0.05 * (r > 0.95).astype(np.float32)
    ohrc_albedo = np.where(cold_trap, ohrc_albedo * 0.18 + 0.015 * ice_strength, ohrc_albedo)
    ohrc_albedo += 0.01 * rng.normal(0, 1, (h, w)).astype(np.float32)
    ohrc_albedo = np.clip(ohrc_albedo, 0.005, 0.45).astype(np.float32)

    return {
        "profile": profile,
        "dem": dem.astype(np.float32),
        "cpr_s": cpr_s.astype(np.float32),
        "cpr_l": cpr_l.astype(np.float32),
        "dop": dop.astype(np.float32),
        "sigma0_db": sigma0_db.astype(np.float32),
        "ohrc": ohrc_albedo.astype(np.float32),
        "ground_truth_ice": true_ice_mask.astype(np.uint8),
        "ground_truth_rock": (rocky_zones & ~true_ice_mask).astype(np.uint8),
    }


def load_custom_dataset(
    dem_path: str,
    cpr_path: str,
    ohrc_path: Optional[str] = None,
    dop_path: Optional[str] = None,
    pixel_size_m: float = 100.0,
    solar_elevation_deg: float = 1.5,
    target_shape: Tuple[int, int] = (160, 160),
) -> Dict[str, object]:
    """
    Load user-uploaded real Chandrayaan-2 / LRO datasets (GeoTIFF, PNG, NPY, CSV),
    align them to a common grid, and derive missing auxiliary layers if needed.
    """
    dem = load_raster_file(dem_path, target_shape=target_shape)
    cpr_raw = load_raster_file(cpr_path, target_shape=target_shape)

    # Normalize CPR if it came in as 0..255 uint8 image
    if cpr_raw.max() > 3.0:
        cpr_s = 0.2 + 1.4 * (cpr_raw - cpr_raw.min()) / (cpr_raw.max() - cpr_raw.min() + 1e-6)
    else:
        cpr_s = np.clip(cpr_raw, 0.05, 2.5)

    if ohrc_path:
        ohrc_raw = load_raster_file(ohrc_path, target_shape=target_shape)
        if ohrc_raw.max() > 1.5:
            ohrc = (ohrc_raw - ohrc_raw.min()) / (ohrc_raw.max() - ohrc_raw.min() + 1e-6) * 0.35
        else:
            ohrc = np.clip(ohrc_raw, 0.0, 1.0)
    else:
        # Derive optical proxy from elevation shading if OHRC not provided
        gy, gx = np.gradient(dem, pixel_size_m)
        hillshade = np.clip(0.5 + 0.4 * gx / (np.std(gx) + 1e-6), 0.02, 0.35)
        ohrc = hillshade.astype(np.float32)

    if dop_path:
        dop_raw = load_raster_file(dop_path, target_shape=target_shape)
        if dop_raw.max() > 1.5:
            dop = (dop_raw - dop_raw.min()) / (dop_raw.max() - dop_raw.min() + 1e-6) * 0.85 + 0.05
        else:
            dop = np.clip(dop_raw, 0.05, 0.99)
    else:
        # Estimate DOP proxy from local CPR homogeneity
        cpr_std = cv2.GaussianBlur((cpr_s - cv2.GaussianBlur(cpr_s, (5, 5), 1.0)) ** 2, (5, 5), 1.0)
        dop = np.clip(0.68 - 0.35 * np.sqrt(cpr_std), 0.15, 0.90).astype(np.float32)

    cpr_l = (cpr_s * 0.92).astype(np.float32)
    sigma0_db = (-15.0 + 4.0 * (cpr_s - 0.5)).astype(np.float32)

    return {
        "profile": {
            "name": "Custom Uploaded Crater Dataset",
            "lat": -88.5,
            "lon": 0.0,
            "diameter_km": round((target_shape[0] * pixel_size_m) / 1000.0, 2),
            "depth_m": float(dem.max() - dem.min()),
            "pixel_size_m": float(pixel_size_m),
            "solar_elevation_deg": float(solar_elevation_deg),
            "description": "User-uploaded multi-modal crater dataset aligned & normalized for AI inference."
        },
        "dem": dem.astype(np.float32),
        "cpr_s": cpr_s.astype(np.float32),
        "cpr_l": cpr_l.astype(np.float32),
        "dop": dop.astype(np.float32),
        "sigma0_db": sigma0_db.astype(np.float32),
        "ohrc": ohrc.astype(np.float32),
        "ground_truth_ice": None,
        "ground_truth_rock": None,
    }
