#!/usr/bin/env python3
"""
exoplanet_pipeline.py  (UPDATED)
Full pipeline:
 - Download TPFs from MAST (Kepler / K2 / TESS) by obsID or target name
 - Extract photometric light curve (simple aperture sum)
 - Clean / detrend light curve
 - Run Box Least Squares (BLS)
 - Compute transit-related features
 - Train (or load) a RandomForest ML classifier on synthetic examples
 - Classify the observation as: confirmed-candidate / candidate / false-positive / no-signal
 - Save results, plots and a summary JSON

Usage:
    python exoplanet_pipeline.py --obsid "KPLR000757076-2009131112"
    python exoplanet_pipeline.py --target "Kepler-10" --mission "Kepler"
    python exoplanet_pipeline.py              # runs with default fallback obsid
    python exoplanet_pipeline.py --obsid ... --retrain --n_train_samples 2000
"""

import os
import sys
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from astroquery.mast import Observations
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from joblib import dump, load
import warnings
warnings.filterwarnings("ignore")
np.random.seed(42)

# ----------------------------
# Configuration / thresholds
# ----------------------------
MODEL_PATH = "exoplanet_rf_model.joblib"
SCALER_PATH = "scaler.joblib"

# Decision thresholds (tune as needed)
POWER_THRESHOLD = 6.0        # BLS power threshold for initial significance check (informational)
PROB_CANDIDATE = 0.6
PROB_CONFIRMED = 0.85
PROB_FALSE_POS = 0.6

# Default fallback obsid (will run if user provides no CLI args)
DEFAULT_OBSID = "KPLR000757076-2009131112"  # example; replace with one you prefer

# ----------------------------
# Utility: Download by obsid/target
# ----------------------------
def download_tpf_by_obsid(obsid):
    """Download TPF file(s) for exact obsid from MAST."""
    print(f"[+] Querying MAST for obsID = {obsid}")
    obs_table = Observations.query_criteria(obs_id=obsid)
    if len(obs_table) == 0:
        raise FileNotFoundError(f"No observation with obsID {obsid} found in MAST.")
    products = Observations.get_product_list(obs_table)
    tpf_products = products[products['productSubGroupDescription'] == 'TPF']
    if len(tpf_products) == 0:
        raise FileNotFoundError(f"No TPF products found for obsID {obsid}.")
    print(f"[+] Found {len(tpf_products)} TPF products; downloading the first one...")
    dl_table = Observations.download_products(tpf_products[0:1])
    local_path = dl_table['Local Path'][0]
    print(f"[+] Downloaded to: {local_path}")
    return local_path, tpf_products

def download_tpf_by_target(target_name, radius="0.002 deg", mission_filter=None):
    """Search for a target name and download the first TPF found (optionally filter by mission)."""
    print(f"[+] Searching MAST for target: {target_name} (radius={radius})")
    obs_table = Observations.query_object(target_name, radius=radius)
    if len(obs_table) == 0:
        raise FileNotFoundError(f"No observations found for target {target_name}.")
    products = Observations.get_product_list(obs_table)
    if mission_filter:
        mask = products['obs_collection'].astype(str).str.contains(mission_filter, case=False, na=False)
        tpf_products = products[(products['productSubGroupDescription'] == 'TPF') & mask]
    else:
        tpf_products = products[products['productSubGroupDescription'] == 'TPF']
    if len(tpf_products) == 0:
        raise FileNotFoundError("No TPF products found for the target (with applied filters).")
    print(f"[+] Found {len(tpf_products)} TPF products; downloading the first one...")
    dl_table = Observations.download_products(tpf_products[0:1])
    local_path = dl_table['Local Path'][0]
    print(f"[+] Downloaded to: {local_path}")
    return local_path, tpf_products

# ----------------------------
# Light curve extraction
# ----------------------------
def extract_lightcurve_from_tpf(tpf_path, aperture_radius=3):
    """
    Extract a simple aperture-summed light curve from a TPF FITS file.
    Returns: time (days), flux (raw), quality, header
    """
    print("[+] Reading TPF:", tpf_path)
    with fits.open(tpf_path, memmap=False) as hdul:
        header = hdul[0].header
        data = hdul[1].data
        time = data['TIME']          # time array (days)
        flux_cube = data['FLUX']     # (time, y, x)
        quality = data['QUALITY']    # quality flags if present

    # Build a simple circular aperture mask around the central pixels
    ny, nx = flux_cube.shape[1], flux_cube.shape[2]
    cy, cx = ny//2, nx//2
    y, x = np.ogrid[:ny, :nx]
    aperture_mask = (x - cx)**2 + (y - cy)**2 <= (aperture_radius)**2

    # Sum flux inside aperture for each cadence (handle NaNs)
    flux = np.nansum(flux_cube[:, aperture_mask], axis=1)

    print(f"[+] Extracted LC: {len(time)} cadences (aperture radius={aperture_radius})")
    return time, flux, quality, header

# ----------------------------
# Preprocessing & detrending
# ----------------------------
def simple_detrend(time, flux, window_length=0.5):
    """
    Detrend via median filter / moving median.
    window_length in days (approx).
    Returns time (unchanged) and detrended flux (same length).
    """
    mask = np.isfinite(time) & np.isfinite(flux)
    t = time[mask]
    f = flux[mask]

    if len(t) < 10:
        return time, flux

    dt = np.median(np.diff(t))
    if dt <= 0 or not np.isfinite(dt):
        dt = 1.0
    window_pts = max(3, int(round(window_length / dt)))

    from scipy.ndimage import median_filter
    f_med = median_filter(f, size=window_pts, mode='reflect')

    flux_detrend = np.full_like(flux, np.nan, dtype=float)
    flux_detrend[mask] = f / f_med
    return time, flux_detrend

# ----------------------------
# Transit detection (BLS) and feature extraction
# ----------------------------
def run_bls_search(time, flux, min_period=0.3, max_period=50.0, freq_steps=5000):
    """
    Run Box Least Squares and return (features_dict, bls_result)
    """
    mask = np.isfinite(time) & np.isfinite(flux)
    t = time[mask]
    y = flux[mask]
    if len(t) < 10:
        return None

    # normalize
    y = y / np.nanmedian(y)

    bls = BoxLeastSquares(t, y)
    periods = np.linspace(min_period, max_period, freq_steps)
    # choose duration grid relative to period (BLS will accept array)
    durations = np.linspace(0.01, 0.3, 50) * np.median(periods)
    result = bls.power(periods, durations)
    if np.all(np.isnan(result.power)):
        return None

    idx = int(np.nanargmax(result.power))
    best_period = float(result.period[idx])
    best_duration = float(result.duration[idx])
    best_t0 = float(result.transit_time[idx])
    best_depth = float(result.depth[idx])
    best_power = float(result.power[idx])

    # out-of-transit sigma estimate
    phase = ((t - best_t0 + 0.5*best_period) % best_period) - 0.5*best_period
    oot_mask = np.abs(phase) > 1.5 * best_duration
    oot_std = np.nanstd(y[oot_mask]) if np.any(oot_mask) else np.nanstd(y)
    snr = float(np.abs(best_depth) / oot_std) if (oot_std > 0 and np.isfinite(oot_std)) else np.nan

    features = {
        "period": best_period,
        "duration": best_duration,
        "depth": best_depth,
        "power": best_power,
        "snr": snr,
        "n_cadences": int(len(t)),
        "median_flux": float(np.nanmedian(y)),
        "flux_std": float(np.nanstd(y))
    }
    return features, result

def compute_additional_features(time, flux, bls_features, header):
    """
    Compute extra features helpful for ML classification:
    - odd-even depth diff
    - secondary depth proxy
    - mission metadata
    """
    feats = dict(bls_features)
    try:
        period = feats['period']
        duration = feats['duration']
        mask = np.isfinite(time) & np.isfinite(flux)
        t = time[mask]
        y = flux[mask] / np.nanmedian(flux[mask])

        # Phase
        phase = ((t % period) / period)
        half_frac = (duration / period) / 2.0
        in_transit_mask = (np.abs(phase - 0.5) < half_frac)

        if np.sum(in_transit_mask) >= 3:
            epochs = np.floor((t - t[0]) / period).astype(int)
            epoch_ids = np.unique(epochs[in_transit_mask])
            odd_ids = epoch_ids[epoch_ids % 2 == 1]
            even_ids = epoch_ids[epoch_ids % 2 == 0]
            odd_mask = np.isin(epochs, odd_ids) & in_transit_mask
            even_mask = np.isin(epochs, even_ids) & in_transit_mask
            if np.any(odd_mask) and np.any(even_mask):
                odd_depth = 1 - np.nanmean(y[odd_mask])
                even_depth = 1 - np.nanmean(y[even_mask])
                feats['odd_even_diff'] = float(abs(odd_depth - even_depth))
            else:
                feats['odd_even_diff'] = 0.0

            opposite_phase_mask = (np.abs(((phase + 0.5) % 1.0) - 0.5) < half_frac)
            if np.any(opposite_phase_mask):
                feats['secondary_depth'] = float(max(0.0, 1.0 - np.nanmedian(y[opposite_phase_mask])))
            else:
                feats['secondary_depth'] = 0.0
        else:
            feats['odd_even_diff'] = 0.0
            feats['secondary_depth'] = 0.0
    except Exception:
        feats['odd_even_diff'] = 0.0
        feats['secondary_depth'] = 0.0

    feats['mission'] = header.get('MISSION', header.get('TELESCOP', 'UNKNOWN'))
    return feats

# ----------------------------
# Synthetic data generation for ML training
# ----------------------------
def generate_synthetic_lightcurve(has_transit=True, n_points=2000, period=None, depth=None, duration=None, noise_level=1e-3):
    t = np.linspace(0, 30, n_points)
    f = np.ones_like(t)
    if has_transit:
        if period is None:
            period = np.random.uniform(0.7, 10.0)
        if depth is None:
            depth = np.random.uniform(0.001, 0.03)
        if duration is None:
            duration = np.random.uniform(0.05, 0.5)
        t0 = np.random.uniform(0, period)
        phase = ((t - t0 + 1e6) % period)
        in_transit = (phase < duration)
        f[in_transit] -= depth
    f += np.random.normal(0, noise_level, size=t.shape)
    return t, f

def make_feature_vector_from_synthetic(t, f):
    mask = np.isfinite(t) & np.isfinite(f)
    if np.sum(mask) < 10:
        return None
    try:
        bls = BoxLeastSquares(t[mask], f[mask])
        periods = np.linspace(0.3, 20, 3000)
        res = bls.power(periods, 0.05)
        idx = int(np.nanargmax(res.power))
        feat = {
            "period": float(res.period[idx]),
            "duration": float(res.duration[idx]),
            "depth": float(res.depth[idx]),
            "power": float(res.power[idx]),
            "snr": float(res.depth[idx] / np.nanstd(f[mask])) if np.nanstd(f[mask]) > 0 else 0.0,
            "n_cadences": int(np.sum(mask)),
            "median_flux": float(np.nanmedian(f[mask])),
            "flux_std": float(np.nanstd(f[mask])),
            "odd_even_diff": 0.0,
            "secondary_depth": 0.0
        }
        return feat
    except Exception:
        return None

def build_synthetic_training_set(n_samples=600, positive_fraction=0.5):
    X = []
    y = []
    for i in range(n_samples):
        r = np.random.rand()
        if r < positive_fraction:
            t, f = generate_synthetic_lightcurve(has_transit=True, n_points=2000,
                                                 period=np.random.uniform(0.5, 10.0),
                                                 depth=np.random.uniform(0.001, 0.02),
                                                 duration=np.random.uniform(0.03, 0.3),
                                                 noise_level=np.random.uniform(2e-4, 5e-3))
            feat = make_feature_vector_from_synthetic(t, f)
            if feat:
                X.append(list(feat.values()))
                y.append(1)
        else:
            if np.random.rand() < 0.6:
                t, f = generate_synthetic_lightcurve(has_transit=False, n_points=2000, noise_level=np.random.uniform(1e-3, 5e-3))
                feat = make_feature_vector_from_synthetic(t, f)
                if feat:
                    X.append(list(feat.values()))
                    y.append(0)
            else:
                t, f = generate_synthetic_lightcurve(has_transit=True, n_points=2000,
                                                     period=np.random.uniform(0.5, 10.0),
                                                     depth=np.random.uniform(0.02, 0.2),
                                                     duration=np.random.uniform(0.05, 0.5),
                                                     noise_level=np.random.uniform(2e-4, 5e-3))
                feat = make_feature_vector_from_synthetic(t, f)
                if feat:
                    feat['odd_even_diff'] = np.random.uniform(0.01, 0.2)
                    feat['secondary_depth'] = np.random.uniform(0.005, 0.1)
                    X.append(list(feat.values()))
                    y.append(2)
    X = np.array(X)
    y = np.array(y)
    feature_names = ['period', 'duration', 'depth', 'power', 'snr', 'n_cadences',
                     'median_flux', 'flux_std', 'odd_even_diff', 'secondary_depth']
    return X, y, feature_names

# ----------------------------
# ML: train / load / predict
# ----------------------------
def train_or_load_model(retrain=False, n_samples=1000):
    if (not retrain) and os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        print("[+] Loading existing ML model and scaler...")
        model = load(MODEL_PATH)
        scaler = load(SCALER_PATH)
        feature_names = ['period', 'duration', 'depth', 'power', 'snr', 'n_cadences',
                         'median_flux', 'flux_std', 'odd_even_diff', 'secondary_depth']
        return model, scaler, feature_names

    print("[+] Generating synthetic training set (this may take a short while)...")
    X, y, feature_names = build_synthetic_training_set(n_samples=n_samples, positive_fraction=0.5)
    if len(X) == 0:
        raise RuntimeError("Synthetic training set generation failed (empty).")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    print("[+] Classification report (synthetic test):")
    print(classification_report(y_test, y_pred))
    print("[+] Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    dump(model, MODEL_PATH)
    dump(scaler, SCALER_PATH)
    print(f"[+] Saved model -> {MODEL_PATH}, scaler -> {SCALER_PATH}")
    return model, scaler, feature_names

def make_feature_vector_for_ml(feat_dict, feature_names):
    vec = [feat_dict.get(fn, 0.0) for fn in feature_names]
    return np.array(vec).reshape(1, -1)

# ----------------------------
# Classification & verdict
# ----------------------------
def classify_and_verdict(features, header, model, scaler, feature_names):
    vec = make_feature_vector_for_ml(features, feature_names)
    scaled = scaler.transform(vec)
    probs = model.predict_proba(scaled)[0]
    classes = model.classes_
    prob_map = {str(c): float(p) for c, p in zip(classes, probs)}
    pred_class = int(classes[np.argmax(probs)])
    pred_prob = float(np.max(probs))

    if pred_class == 1:
        if pred_prob >= PROB_CONFIRMED:
            verdict_text = "CONFIRMED-LIKE: strong planet-like signature (requires vetting)"
        elif pred_prob >= PROB_CANDIDATE:
            verdict_text = "CANDIDATE: likely planet-like, needs follow-up and vetting"
        else:
            verdict_text = "WEAK CANDIDATE: possible, low confidence"
    elif pred_class == 2:
        if pred_prob >= PROB_FALSE_POS:
            verdict_text = "FALSE POSITIVE LIKELY: eclipsing binary / FP features"
        else:
            verdict_text = "POSSIBLE FALSE POSITIVE (low confidence)"
    else:
        verdict_text = "NO SIGNAL / NOISE: no convincing transit"

    return {
        "pred_class": pred_class,
        "pred_prob": pred_prob,
        "prob_map": prob_map,
        "verdict_text": verdict_text
    }

# ----------------------------
# Diagnostics plotting & saving
# ----------------------------
def plot_diagnostics(time, flux, bls_result, features, header, save_prefix="diagnostic"):
    mask = np.isfinite(time) & np.isfinite(flux)
    t = np.array(time[mask])
    f = np.array(flux[mask])
    if len(t) == 0:
        print("[!] No finite time/flux for plotting.")
        return

    _, fd = simple_detrend(t, f, window_length=0.5)

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(t, f, '.', ms=2)
    ax0.set_title("Raw Light Curve")
    ax0.set_xlabel("Time (days)")
    ax0.set_ylabel("Flux")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(t, fd, '.', ms=2)
    ax1.set_title("Detrended Light Curve")
    ax1.set_xlabel("Time (days)")
    ax1.set_ylabel("Relative Flux")

    ax2 = fig.add_subplot(gs[1, :])
    if bls_result is not None and features.get('period', 0.0) > 0:
        period = features['period']
        t0 = bls_result.transit_time[np.nanargmax(bls_result.power)]
        phase = ((t - t0 + 0.5*period) % period) / period
        ax2.plot(phase, fd, '.', ms=2)
        ax2.set_xlim(0, 1)
        ax2.set_xlabel("Phase")
        ax2.set_ylabel("Relative Flux")
        ax2.set_title(f"Phase-folded at P={period:.4f} d")
    else:
        ax2.text(0.5, 0.5, "No BLS result", ha='center', va='center')
        ax2.set_axis_off()

    plt.suptitle(f"Diagnostic plots: {header.get('OBJECT','Unknown')} | {header.get('MISSION','Unknown')}", fontsize=12)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fname = f"{save_prefix}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"[+] Saved diagnostic plot: {fname}")

# ----------------------------
# Pipeline orchestration
# ----------------------------
def pipeline(obsid=None, target=None, mission=None, retrain_model=False, n_train_samples=1000):
    # 1) Download
    if obsid:
        tpf_path, tpf_list = download_tpf_by_obsid(obsid)
    elif target:
        tpf_path, tpf_list = download_tpf_by_target(target, mission_filter=mission)
    else:
        raise ValueError("Must supply either obsid or target name.")

    # 2) Extract LC
    time, flux, quality, header = extract_lightcurve_from_tpf(tpf_path, aperture_radius=3)

    # 3) Detrend
    time_d, flux_d = simple_detrend(time, flux, window_length=0.5)

    # 4) BLS
    bls_out = None
    bls_features = None
    try:
        bf = run_bls_search(time, flux_d, min_period=0.3, max_period=30.0, freq_steps=5000)
        if bf is not None:
            bls_features, bls_out = bf
            print("[+] BLS features:", bls_features)
        else:
            print("[!] BLS did not return a result (insufficient or all-NaN data).")
    except Exception as e:
        print("[!] BLS exception:", e)

    # 5) Additional features
    if bls_features is None:
        bls_features = {
            "period": 0.0, "duration": 0.0, "depth": 0.0, "power": 0.0, "snr": 0.0,
            "n_cadences": int(np.sum(np.isfinite(time))),
            "median_flux": float(np.nanmedian(flux_d[np.isfinite(flux_d)])) if np.any(np.isfinite(flux_d)) else 1.0,
            "flux_std": float(np.nanstd(flux_d[np.isfinite(flux_d)])) if np.any(np.isfinite(flux_d)) else 0.0
        }
    features = compute_additional_features(time, flux_d, bls_features, header)
    print("[+] Final features prepared for ML.")

    # 6) Train or load model
    model, scaler, feature_names = train_or_load_model(retrain=retrain_model, n_samples=n_train_samples)

    # 7) Classify
    result = classify_and_verdict(features, header, model, scaler, feature_names)
    print("\n==== PREDICTION SUMMARY ====")
    print(f"Predicted class: {result['pred_class']}")
    print(f"Predicted probability (max): {result['pred_prob']:.3f}")
    print("Probabilities (class->prob):", result['prob_map'])
    print("Human verdict:", result['verdict_text'])

    # 8) Save diagnostics
    safe_name = os.path.basename(tpf_path).replace("/", "_")
    plot_diagnostics(time, flux_d, bls_out, features, header, save_prefix=f"diagnostic_{safe_name}")

    # 9) Save summary
    summary = {
        "tpf_path": tpf_path,
        "object": header.get('OBJECT', 'Unknown'),
        "mission": header.get('MISSION', header.get('TELESCOP', 'Unknown')),
        "features": features,
        "prediction": result
    }
    outjson = f"summary_{safe_name}.json"
    with open(outjson, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[+] Saved summary: {outjson}")

    return summary

# ----------------------------
# CLI entry (with fallback default)
# ----------------------------
def main_cli():
    parser = argparse.ArgumentParser(description="Exoplanet photometry + ML classification pipeline.")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--obsid", type=str, help="Exact MAST obsID to download and analyze")
    group.add_argument("--target", type=str, help="Target object name to search in MAST")
    parser.add_argument("--mission", type=str, default=None, help="Optional mission filter (e.g., Kepler, TESS, K2)")
    parser.add_argument("--retrain", action="store_true", help="Retrain ML model on synthetic set (overwrites existing model)")
    parser.add_argument("--n_train_samples", type=int, default=1000, help="Number of synthetic training samples when retraining")
    parser.add_argument("--no-fallback", action="store_true", help="If set, require obsid/target (do not use default fallback)")
    args = parser.parse_args()

    obsid = args.obsid
    target = args.target
    if (not obsid) and (not target):
        if args.no_fallback:
            parser.error("one of --obsid or --target is required (or omit --no-fallback to use default fallback)")
        print(f"[!] No obsid/target provided. Using fallback default obsid: {DEFAULT_OBSID}")
        obsid = DEFAULT_OBSID

    try:
        summary = pipeline(obsid=obsid, target=target, mission=args.mission, retrain_model=args.retrain, n_train_samples=args.n_train_samples)
        print("[+] Pipeline finished successfully.")
    except Exception as e:
        print("[!] Pipeline failed:", e)
        sys.exit(1)

if __name__ == "__main__":
    main_cli()
