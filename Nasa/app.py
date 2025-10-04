import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.timeseries import BoxLeastSquares
import lightkurve as lk
import requests
from astropy.io import fits
import os

# ========================
# STEP 1: Load FITS file
# ========================
def load_lightcurve(file_path):
    # Try to open as a LightCurveFile
    try:
        lc = lk.read(file_path)
        print("Loaded as LightCurveFile ✅")
        lc = lc.remove_nans().normalize()
        return lc
    except Exception:
        # If not, open as Target Pixel File
        print("Not a LightCurve file, loading as Target Pixel File...")
        tpf = lk.read(file_path)  # Use read() instead of deprecated open()
        print(tpf)  # show metadata

        # Convert pixels to lightcurve using default pipeline mask
        lc = tpf.to_lightcurve(aperture_mask="pipeline")
        lc = lc.remove_nans().normalize()
        return lc


# ========================
# STEP 2: Preprocess LC
# ========================
def preprocess_lightcurve(lc):
    # Flatten (remove long-term trends)
    flat_lc = lc.flatten(window_length=401)
    normalized = flat_lc.normalize()
    return normalized


# ========================
# STEP 3: Transit Detection (BLS)
# ========================
def detect_transits(lc, min_period=0.5, max_period=30.0):
    t, y = lc.time.value, lc.flux.value
    y = y - np.median(y)  # center flux

    bls = BoxLeastSquares(t, y)
    periods = np.linspace(min_period, max_period, 5000)
    
    # Fix the duration issue - make sure duration is less than min_period
    max_duration = min(0.3, min_period * 0.8)  # 80% of minimum period
    durations = np.linspace(0.01, max_duration, 20)
    
    print(f"BLS search: periods {min_period}-{max_period} days, durations {durations.min():.3f}-{durations.max():.3f} days")
    
    results = bls.power(periods, durations)

    best_idx = np.argmax(results.power)
    best_period = results.period[best_idx]
    best_power = np.max(results.power)
    best_duration = results.duration[best_idx]
    best_depth = results.depth[best_idx]

    return {
        "period": best_period,
        "power": best_power,
        "duration": best_duration,
        "depth": best_depth,
        "results": results
    }


# ========================
# STEP 4: Check NASA Archive - MISSION-AWARE
# ========================
def get_planet_status_by_file(file_path):
    """
    Detect mission type from FITS file and query appropriate NASA Archive databases
    """
    try:
        with fits.open(file_path) as hdul:
            header = hdul[0].header
            
            # Extract target ID and mission info
            target_id = None
            mission = "UNKNOWN"
            
            # Detect mission from header keywords
            if "MISSION" in header:
                mission = header["MISSION"].upper()
            elif "TELESCOP" in header:
                mission = header["TELESCOP"].upper()
            elif "INSTRUME" in header:
                mission = header["INSTRUME"].upper()
            
            # Extract appropriate target ID based on mission
            if "K2" in mission or "KEPLER" in mission:
                target_id = header.get("KEPLERID") or header.get("EPIC") or header.get("TARGETID")
                if target_id and "EPIC" not in str(target_id):
                    # For K2, prefix with EPIC if not already
                    if mission == "K2" and not str(target_id).startswith("EPIC"):
                        target_id = f"EPIC {target_id}"
            elif "TESS" in mission:
                target_id = header.get("TICID") or header.get("TIC") or header.get("TARGETID")
                if target_id and "TIC" not in str(target_id):
                    target_id = f"TIC {target_id}"
            else:
                # Try all possible ID fields
                target_id = (header.get("KEPLERID") or header.get("EPIC") or 
                           header.get("TICID") or header.get("TIC") or header.get("TARGETID"))
            
            if target_id is None:
                print("❌ Could not extract target ID from FITS file.")
                return pd.DataFrame()
            
            # Clean target ID (remove prefix for numeric queries)
            target_id_clean = str(target_id).replace("EPIC", "").replace("TIC", "").strip()
            
            print(f"🔍 Detected Mission: {mission}")
            print(f"🎯 Target ID: {target_id} (clean: {target_id_clean})")
            
            return query_nasa_archive_by_mission(mission, target_id, target_id_clean)
            
    except Exception as e:
        print(f"❌ Error processing FITS file: {e}")
        return pd.DataFrame()


def query_nasa_archive_by_mission(mission, target_id, target_id_clean):
    """
    Query NASA Archive with mission-specific queries
    """
    base_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    
    # Define mission-specific queries
    if "K2" in mission:
        print("📡 Querying K2 databases...")
        queries = [
            # K2 confirmed planets
            f"SELECT pl_name,hostname,pl_orbper,pl_rade,pl_masse,discoverymethod,pl_facility FROM ps WHERE hostname LIKE '%{target_id_clean}%' OR hostname LIKE '%EPIC%{target_id_clean}%'",
            # K2 targets catalog
            f"SELECT epic_number,k2_campaign_str,k2_type,ra,dec FROM k2targets WHERE epic_number={target_id_clean}",
            # K2 candidates
            f"SELECT epic_name,epic_number,k2c_period,k2c_prad FROM k2candidates WHERE epic_number={target_id_clean}",
        ]
    
    elif "KEPLER" in mission:
        print("📡 Querying Kepler databases...")
        queries = [
            # Kepler confirmed planets  
            f"SELECT pl_name,hostname,pl_orbper,pl_rade,pl_masse,discoverymethod FROM ps WHERE hostname LIKE '%{target_id_clean}%' OR hostname LIKE '%KIC%{target_id_clean}%'",
            # KOI candidates
            f"SELECT kepoi_name,kepler_name,koi_period,koi_prad,koi_disposition FROM cumulative WHERE kepid={target_id_clean}",
            # Kepler stellar catalog
            f"SELECT kepid,kic_kepmag,kic_teff,ra,dec FROM kic10 WHERE kepid={target_id_clean}",
        ]
    
    elif "TESS" in mission:
        print("📡 Querying TESS databases...")
        queries = [
            # TESS confirmed planets
            f"SELECT pl_name,hostname,pl_orbper,pl_rade,pl_masse,discoverymethod FROM ps WHERE hostname LIKE '%{target_id_clean}%' OR hostname LIKE '%TIC%{target_id_clean}%'",
            # TOI candidates  
            f"SELECT toi,tic_id,period,rp,tfopwg_disp FROM toi WHERE tic_id={target_id_clean}",
            # TIC catalog
            f"SELECT tic_id,tmag,teff,ra,dec FROM tic WHERE tic_id={target_id_clean}",
        ]
    
    else:
        print("🔍 Mission unknown, trying all databases...")
        queries = [
            # All confirmed planets
            f"SELECT pl_name,hostname,pl_orbper,pl_rade,pl_masse,discoverymethod,pl_facility FROM ps WHERE hostname LIKE '%{target_id_clean}%'",
            # K2 targets
            f"SELECT epic_number,k2_campaign_str FROM k2targets WHERE epic_number={target_id_clean}",
            # KOI candidates
            f"SELECT kepoi_name,kepler_name,koi_period,koi_prad FROM cumulative WHERE kepid={target_id_clean}",
            # TOI candidates
            f"SELECT toi,tic_id,period,rp FROM toi WHERE tic_id={target_id_clean}",
        ]
    
    # Execute queries
    all_results = []
    for i, query in enumerate(queries):
        try:
            print(f"   Query {i+1}: {query[:80]}...")
            
            params = {
                'query': query,
                'format': 'csv'
            }
            response = requests.get(base_url, params=params, timeout=15)
            
            if response.status_code == 200:
                if len(response.text.strip()) > 50:  # Has actual data
                    df = pd.read_csv(pd.io.common.StringIO(response.text))
                    if not df.empty:
                        print(f"   ✅ Query {i+1}: Found {len(df)} rows")
                        df['source_query'] = f"query_{i+1}"
                        all_results.append(df)
                    else:
                        print(f"   ❌ Query {i+1}: Empty results")
                else:
                    print(f"   ❌ Query {i+1}: No data returned")
            else:
                print(f"   ❌ Query {i+1}: HTTP {response.status_code}")
                
        except Exception as e:
            print(f"   ❌ Query {i+1} error: {e}")
            continue
    
    # Combine all results
    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True, sort=False)
        print(f"🎉 Total results found: {len(combined_df)} rows across {len(all_results)} queries")
        return combined_df
    else:
        print("❌ No data found in NASA Exoplanet Archive")
        print("   This target may not be in any confirmed or candidate catalogs")
        return pd.DataFrame()


# ========================
# STEP 5: Enhanced Analysis - MISSING FUNCTION
# ========================
def analyze_transit_features(lc, transit_info):
    """Extract additional transit features"""
    period = transit_info['period']
    duration = transit_info['duration']
    depth = transit_info['depth']
    
    # Fold the lightcurve at the detected period
    folded_lc = lc.fold(period)
    
    # Calculate transit features
    features = {
        'period_days': period,
        'duration_hours': duration * 24,
        'depth_ppm': abs(depth) * 1e6,  # Convert to parts per million
        'baseline_days': (lc.time.max() - lc.time.min()).value,
        'n_transits': int((lc.time.max() - lc.time.min()).value / period),
        'bls_power': transit_info['power'],
        'flux_std': np.std(lc.flux.value),
        'n_points': len(lc.time)
    }
    
    return features, folded_lc


# ========================
# STEP 6: Enhanced Plotting - MISSING FUNCTION
# ========================
def create_analysis_plots(lc, lc_clean, transit_info, folded_lc):
    """Create comprehensive analysis plots"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Raw lightcurve
    axes[0,0].scatter(lc.time.value, lc.flux.value, s=1, alpha=0.7, c='black')
    axes[0,0].set_xlabel('Time (days)')
    axes[0,0].set_ylabel('Normalized Flux')
    axes[0,0].set_title('Raw Light Curve')
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. Detrended lightcurve
    axes[0,1].scatter(lc_clean.time.value, lc_clean.flux.value, s=1, alpha=0.7, c='blue')
    axes[0,1].set_xlabel('Time (days)')
    axes[0,1].set_ylabel('Normalized Flux')
    axes[0,1].set_title('Detrended Light Curve')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. BLS periodogram
    axes[1,0].plot(transit_info["results"].period, transit_info["results"].power, 'k-', linewidth=0.8)
    axes[1,0].axvline(transit_info["period"], color="red", ls="--", linewidth=2, label=f'Best Period: {transit_info["period"]:.3f} d')
    axes[1,0].set_xlabel('Period (days)')
    axes[1,0].set_ylabel('BLS Power')
    axes[1,0].set_title('Transit Periodogram')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # 4. Folded lightcurve
    phase = folded_lc.phase.value
    flux = folded_lc.flux.value
    sort_idx = np.argsort(phase)
    axes[1,1].scatter(phase[sort_idx], flux[sort_idx], s=1, alpha=0.7, c='red')
    axes[1,1].set_xlabel('Phase')
    axes[1,1].set_ylabel('Normalized Flux')
    axes[1,1].set_title(f'Folded at {transit_info["period"]:.3f} days')
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/lightcurve_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()


# ========================
# STEP 7: Main Pipeline - ENHANCED WITH MISSION DETECTION
# ========================
def analyze_target(file_path):
    print("="*60)
    print("🚀 EXOPLANET TRANSIT ANALYSIS PIPELINE")
    print("="*60)
    
    # 0. Display file info
    print(f"\n📁 Analyzing file: {file_path}")
    
    # 1. Load
    print("\n📂 Loading lightcurve...")
    lc = load_lightcurve(file_path)
    print(f"✅ Loaded light curve with {len(lc.time)} points")
    print(f"📊 Time range: {lc.time.min().value:.1f} - {lc.time.max().value:.1f} days")
    
    # 2. Preprocess
    print("\n🔧 Preprocessing...")
    lc_clean = preprocess_lightcurve(lc)
    print("✅ Detrending complete")
    
    # 3. Transit search
    print("\n🔍 Searching for transits...")
    transit_info = detect_transits(lc_clean)
    print(f"✅ Best period detected: {transit_info['period']:.4f} days")
    print(f"   Transit depth: {abs(transit_info['depth'])*1e6:.1f} ppm")
    print(f"   Transit duration: {transit_info['duration']*24:.2f} hours")
    print(f"   BLS power: {transit_info['power']:.3f}")
    
    # 4. Analyze transit features
    print("\n📈 Analyzing transit features...")
    features, folded_lc = analyze_transit_features(lc_clean, transit_info)
    
    print("\n🎯 TRANSIT ANALYSIS RESULTS:")
    print("-" * 40)
    for key, value in features.items():
        if isinstance(value, float):
            print(f"{key:20s}: {value:.3f}")
        else:
            print(f"{key:20s}: {value}")
    
    # 5. NASA Archive lookup (MISSION-AWARE)
    print("\n🌌 Checking NASA Exoplanet Archive...")
    archive_data = get_planet_status_by_file(file_path)
    if not archive_data.empty:
        print("✅ Found in NASA Archive:")
        print(archive_data.to_string())
        
        # Check if it's a known planet host
        if any(col in archive_data.columns for col in ['pl_name', 'kepoi_name', 'toi']):
            print("\n🪐 This target has known planets/candidates!")
        else:
            print("\n📋 This target is cataloged but no planets confirmed yet")
    else:
        print("❌ Target not found in any exoplanet catalogs")
        print("   This could be a new candidate! 🎉")
    
    # 6. Create plots
    print("\n📊 Creating analysis plots...")
    os.makedirs('results', exist_ok=True)
    create_analysis_plots(lc, lc_clean, transit_info, folded_lc)
    
    # 7. Save results
    print("\n💾 Saving results...")
    results_df = pd.DataFrame([features])
    if not archive_data.empty:
        # Add archive info to results
        results_df['archive_status'] = 'found'
        results_df['archive_data'] = str(archive_data.to_dict())
    else:
        results_df['archive_status'] = 'not_found'
        results_df['archive_data'] = ''
    
    results_df.to_csv('results/transit_analysis.csv', index=False)
    archive_data.to_csv('results/nasa_archive_data.csv', index=False)
    print("✅ Results saved to results/transit_analysis.csv")
    print("✅ Archive data saved to results/nasa_archive_data.csv")
    
    return features, archive_data


# ========================
# RUN SCRIPT
# ========================
if __name__ == "__main__":
    file_path = r"D:\Nasa\downloads\mastDownload\K2\ktwo201569483-c01_lc\ktwo201569483-c01_lpd-targ.fits.gz"
    features, archive_data = analyze_target(file_path)