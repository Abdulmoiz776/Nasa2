"""
Astronomical Data Download and Photometry Example
Using astropy and photutils for data analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.wcs import WCS
from astropy.stats import sigma_clipped_stats
from astropy.table import Table
from astroquery.mast import Observations
from photutils.detection import DAOStarFinder
from photutils.aperture import CircularAperture, aperture_photometry
from photutils.background import Background2D, MedianBackground
import warnings
warnings.filterwarnings('ignore')

def analyze_quality_flags(quality, mission=''):
    """
    Analyze and display quality flag statistics
    
    Parameters:
    -----------
    quality : array
        Quality flag array
    mission : str
        Mission name for flag interpretation
    """
    print(f"\n=== Quality Flag Analysis ({mission}) ===")
    
    unique_flags, counts = np.unique(quality, return_counts=True)
    total_cadences = len(quality)
    
    print(f"Total cadences: {total_cadences}")
    print(f"Unique quality flag values found: {len(unique_flags)}")
    print()
    
    # Display flag statistics
    for flag, count in zip(unique_flags, counts):
        percentage = (count / total_cadences) * 100
        print(f"Quality flag {flag:4d}: {count:6d} cadences ({percentage:5.1f}%)")
        
        # Decode common flags for known missions
        if flag != 0:
            flag_meanings = decode_quality_flags(flag, mission)
            if flag_meanings:
                print(f"                   Meaning: {', '.join(flag_meanings)}")
    
    good_cadences = np.sum(quality == 0)
    good_percentage = (good_cadences / total_cadences) * 100
    print(f"\nSummary:")
    print(f"Good cadences (quality=0): {good_cadences} ({good_percentage:.1f}%)")
    print(f"Flagged cadences: {total_cadences - good_cadences} ({100-good_percentage:.1f}%)")

def decode_quality_flags(flag_value, mission=''):
    """
    Decode quality flag bit meanings for different missions
    
    Parameters:
    -----------
    flag_value : int
        Quality flag value to decode
    mission : str
        Mission name
        
    Returns:
    --------
    list : Flag meanings
    """
    meanings = []
    
    if 'KEPLER' in mission.upper():
        kepler_flags = {
            0: "Attitude tweak",
            1: "Safe mode", 
            2: "Coarse point",
            3: "Earth point",
            4: "Zero crossing",
            5: "Desaturation event",
            6: "Argabrightening",
            7: "Cosmic ray in optimal aperture",
            8: "Manual exclude",
            9: "Sudden pixel sensitivity dropout",
            10: "Impulsive outlier",
            11: "Sudden pixel sensitivity dropout",
            12: "Impulsive outlier"
        }
        
        for bit, meaning in kepler_flags.items():
            if flag_value & (1 << bit):
                meanings.append(f"Bit {bit}: {meaning}")
                
    elif 'TESS' in mission.upper():
        tess_flags = {
            0: "Attitude tweak",
            1: "Safe mode",
            2: "Coarse point", 
            3: "Earth point",
            4: "Argabrightening",
            5: "Reaction wheel desaturation",
            6: "Cosmic ray mitigation",
            7: "Manual exclude",
            8: "Sudden pixel sensitivity dropout",
            9: "Impulsive outlier",
            10: "Collateral cosmic ray",
            11: "Detector anomaly",
            12: "No fine point",
            13: "No data"
        }
        
        for bit, meaning in tess_flags.items():
            if flag_value & (1 << bit):
                meanings.append(f"Bit {bit}: {meaning}")
    
    return meanings

def download_kepler_data(target_name="Kepler-10", mission="Kepler"):
    """Download Kepler/TESS target pixel file data"""
    print(f"Searching for {target_name} observations from {mission}...")
    
    # Search for observations
    obs_table = Observations.query_object(target_name, radius="0.002 deg")
    
    # Filter for Kepler/TESS target pixel files
    products = Observations.get_product_list(obs_table)
    tpf_products = products[products['productSubGroupDescription'] == 'TPF']
    
    if len(tpf_products) > 0:
        print(f"Found {len(tpf_products)} target pixel files")
        # Download the first TPF
        download_table = Observations.download_products(tpf_products[0:1])
        return download_table['Local Path'][0]
    else:
        print("No target pixel files found for this target")
        return None

def analyze_tpf_data(tpf_path):
    """Analyze target pixel file data"""
    print(f"Opening TPF file: {tpf_path}")
    
    # Open the FITS file
    with fits.open(tpf_path) as hdul:
        # Primary header info
        header = hdul[0].header
        print(f"Target: {header.get('OBJECT', 'Unknown')}")
        print(f"Mission: {header.get('MISSION', 'Unknown')}")
        
        # Get the target pixel file data
        tpf_data = hdul[1].data
        tpf_header = hdul[1].header
        
        # Extract key arrays
        time = tpf_data['TIME']          # Time array
        flux = tpf_data['FLUX']          # Flux array (time, y, x)
        flux_err = tpf_data['FLUX_ERR']  # Flux error array
        quality = tpf_data['QUALITY']    # Quality flags
        
        # Get WCS information
        wcs = WCS(tpf_header)
        
        print(f"Data shape: {flux.shape}")
        print(f"Time range: {np.nanmin(time):.2f} to {np.nanmax(time):.2f}")
        
        # Analyze quality flags before filtering
        mission = header.get('MISSION', header.get('TELESCOP', ''))
        analyze_quality_flags(quality, mission)
        
        # Apply quality filtering
        time_clean, flux_clean, flux_err_clean, quality_clean = filter_quality(
            time, flux, flux_err, quality, header
        )
        
        print(f"After quality filtering: {flux_clean.shape} (removed {len(time) - len(time_clean)} cadences)")
        
        return time_clean, flux_clean, flux_err_clean, quality_clean, wcs, header

def filter_quality(time, flux, flux_err, quality, header):
    """
    Filter out bad cadences based on quality flags
    
    Parameters:
    -----------
    time : array
        Time values
    flux : array
        Flux cube (time, y, x)
    flux_err : array
        Flux error cube
    quality : array
        Quality flag array
    header : dict
        FITS header for mission identification
    
    Returns:
    --------
    Filtered arrays with bad cadences removed
    """
    print("Filtering bad cadences based on quality flags...")
    
    # Determine mission from header
    mission = header.get('MISSION', '').upper()
    telescope = header.get('TELESCOP', '').upper()
    
    # Initialize with basic quality checks
    good_cadences = ~np.isnan(time)
    
    if 'KEPLER' in mission or 'KEPLER' in telescope:
        # Kepler quality flag definitions
        print("Applying Kepler quality flag filtering...")
        
        # Common Kepler quality flags to exclude:
        # Bit 0: Attitude tweak
        # Bit 1: Safe mode
        # Bit 2: Coarse point
        # Bit 3: Earth point
        # Bit 4: Zero crossing
        # Bit 5: Desaturation event
        # Bit 6: Argabrightening
        # Bit 7: Cosmic ray in optimal aperture
        # Bit 8: Manual exclude
        # Bit 11: Sudden pixel sensitivity dropout
        # Bit 12: Impulsive outlier
        
        # Conservative approach: exclude any non-zero quality flags
        kepler_bad_flags = quality != 0
        
        # Alternative: More permissive approach excluding only severe flags
        # kepler_bad_flags = (
        #     (quality & 1) |      # Attitude tweak
        #     (quality & 2) |      # Safe mode  
        #     (quality & 4) |      # Coarse point
        #     (quality & 8) |      # Earth point
        #     (quality & 32) |     # Desaturation event
        #     (quality & 128) |    # Cosmic ray
        #     (quality & 256) |    # Manual exclude
        #     (quality & 2048) |   # Sudden pixel sensitivity dropout
        #     (quality & 4096)     # Impulsive outlier
        # ) != 0
        
        good_cadences &= ~kepler_bad_flags
        
    elif 'TESS' in mission or 'TESS' in telescope:
        # TESS quality flag definitions
        print("Applying TESS quality flag filtering...")
        
        # TESS quality flags to exclude:
        # Bit 0: Attitude tweak
        # Bit 1: Safe mode
        # Bit 2: Coarse point
        # Bit 3: Earth point
        # Bit 4: Argabrightening
        # Bit 5: Reaction wheel desaturation
        # Bit 6: Cosmic ray mitigation
        # Bit 7: Manual exclude
        # Bit 8: Sudden pixel sensitivity dropout
        # Bit 9: Impulsive outlier
        # Bit 10: Collateral cosmic ray
        # Bit 11: Detector anomaly
        # Bit 12: No fine point
        # Bit 13: No data
        
        # Conservative approach: exclude any non-zero quality flags
        tess_bad_flags = quality != 0
        
        # Alternative: More permissive approach
        # tess_bad_flags = (
        #     (quality & 1) |      # Attitude tweak
        #     (quality & 2) |      # Safe mode
        #     (quality & 4) |      # Coarse point
        #     (quality & 8) |      # Earth point
        #     (quality & 32) |     # Reaction wheel desaturation
        #     (quality & 64) |     # Cosmic ray mitigation
        #     (quality & 128) |    # Manual exclude
        #     (quality & 256) |    # Sudden pixel sensitivity dropout
        #     (quality & 512) |    # Impulsive outlier
        #     (quality & 2048) |   # Detector anomaly
        #     (quality & 4096) |   # No fine point
        #     (quality & 8192)     # No data
        # ) != 0
        
        good_cadences &= ~tess_bad_flags
        
    else:
        # Generic filtering for unknown missions
        print("Applying generic quality flag filtering...")
        # Simple approach: exclude any non-zero quality flags
        generic_bad_flags = quality != 0
        good_cadences &= ~generic_bad_flags
    
    # Additional checks for common issues
    good_cadences &= ~np.isnan(flux).all(axis=(1, 2))  # Remove cadences with all NaN flux
    good_cadences &= ~np.isinf(flux).any(axis=(1, 2))  # Remove cadences with infinite values
    
    # Count flagged cadences by type
    n_total = len(time)
    n_nan_time = np.sum(np.isnan(time))
    n_quality_flags = np.sum(quality != 0)
    n_nan_flux = np.sum(np.isnan(flux).all(axis=(1, 2)))
    n_inf_flux = np.sum(np.isinf(flux).any(axis=(1, 2)))
    n_good = np.sum(good_cadences)
    
    print(f"Quality filtering summary:")
    print(f"  Total cadences: {n_total}")
    print(f"  NaN time values: {n_nan_time}")
    print(f"  Non-zero quality flags: {n_quality_flags}")
    print(f"  All-NaN flux cadences: {n_nan_flux}")
    print(f"  Infinite flux cadences: {n_inf_flux}")
    print(f"  Good cadences remaining: {n_good}")
    print(f"  Fraction retained: {n_good/n_total:.3f}")
    
    # Apply the mask to all arrays
    time_clean = time[good_cadences]
    flux_clean = flux[good_cadences]
    flux_err_clean = flux_err[good_cadences]
    quality_clean = quality[good_cadences]
    
    return time_clean, flux_clean, flux_err_clean, quality_clean

def perform_aperture_photometry(flux_cube, wcs):
    """Perform aperture photometry on the median image"""
    print("Performing aperture photometry...")
    
    # Create median image
    median_image = np.nanmedian(flux_cube, axis=0)
    
    # Background estimation
    bkg_estimator = MedianBackground()
    bkg = Background2D(median_image, (5, 5), filter_size=(3, 3),
                      bkg_estimator=bkg_estimator)
    
    # Subtract background
    image_sub = median_image - bkg.background
    
    # Source detection
    mean, median, std = sigma_clipped_stats(image_sub, sigma=3.0)
    daofind = DAOStarFinder(fwhm=2.0, threshold=5.*std)
    sources = daofind(image_sub)
    
    if sources is not None:
        print(f"Found {len(sources)} sources")
        
        # Create apertures
        positions = np.transpose((sources['xcentroid'], sources['ycentroid']))
        apertures = CircularAperture(positions, r=3.0)
        
        # Perform photometry
        phot_table = aperture_photometry(image_sub, apertures)
        
        return median_image, image_sub, sources, phot_table, apertures
    else:
        print("No sources found")
        return median_image, image_sub, None, None, None

def create_light_curve(time, flux_cube, aperture_mask=None):
    """Create a simple aperture photometry light curve"""
    print("Creating light curve...")
    
    if aperture_mask is None:
        # Create a simple circular aperture mask
        ny, nx = flux_cube.shape[1], flux_cube.shape[2]
        y, x = np.ogrid[:ny, :nx]
        center_y, center_x = ny//2, nx//2
        aperture_mask = (x - center_x)**2 + (y - center_y)**2 <= 4**2
    
    # Sum flux within aperture for each time point
    light_curve = []
    for i in range(len(time)):
        if not np.isnan(time[i]):
            flux_sum = np.nansum(flux_cube[i][aperture_mask])
            light_curve.append(flux_sum)
        else:
            light_curve.append(np.nan)
    
    return np.array(light_curve)

def plot_results(time, flux_cube, light_curve, median_image, sources=None, apertures=None):
    """Create visualization plots"""
    print("Creating plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Median image
    im1 = axes[0, 0].imshow(median_image, origin='lower', cmap='viridis')
    axes[0, 0].set_title('Median Image')
    axes[0, 0].set_xlabel('Pixel X')
    axes[0, 0].set_ylabel('Pixel Y')
    plt.colorbar(im1, ax=axes[0, 0], label='Flux')
    
    # Overlay apertures if available
    if apertures is not None:
        apertures.plot(axes=axes[0, 0], color='red', lw=2)
    
    # Plot 2: Background-subtracted image with sources
    if sources is not None:
        im2 = axes[0, 1].imshow(median_image, origin='lower', cmap='viridis')
        axes[0, 1].scatter(sources['xcentroid'], sources['ycentroid'], 
                          s=50, c='red', marker='+', linewidth=2)
        axes[0, 1].set_title(f'Sources Detected ({len(sources)})')
    else:
        axes[0, 1].imshow(median_image, origin='lower', cmap='viridis')
        axes[0, 1].set_title('Median Image (No Sources)')
    axes[0, 1].set_xlabel('Pixel X')
    axes[0, 1].set_ylabel('Pixel Y')
    
    # Plot 3: Light curve
    valid_mask = ~np.isnan(time) & ~np.isnan(light_curve)
    axes[1, 0].plot(time[valid_mask], light_curve[valid_mask], 'b.', markersize=1)
    axes[1, 0].set_xlabel('Time (days)')
    axes[1, 0].set_ylabel('Flux (counts)')
    axes[1, 0].set_title('Light Curve')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Flux histogram
    valid_flux = light_curve[valid_mask]
    axes[1, 1].hist(valid_flux, bins=50, alpha=0.7)
    axes[1, 1].set_xlabel('Flux (counts)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Flux Distribution')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    """Main analysis pipeline"""
    print("=== Astronomical Data Analysis Pipeline ===")
    print("Using astropy and photutils for data download and analysis\n")
    
    # Note: For demonstration, we'll use a local file if available
    # In practice, you would uncomment the download line below
    
    # Step 1: Download data (uncomment to actually download)
    # tpf_path = download_kepler_data("Kepler-10", "Kepler")
    # if tpf_path is None:
    #     print("Could not download data. Exiting.")
    #     return
    
    # For this example, assume we have a local TPF file
    tpf_path = "some_target_tpf.fits"  # Replace with actual file path
    
    try:
        # Step 2: Load and analyze TPF data
        time, flux, flux_err, quality, wcs, header = analyze_tpf_data(tpf_path)
        
        # Step 3: Perform aperture photometry on median image
        median_img, img_sub, sources, phot_table, apertures = perform_aperture_photometry(flux, wcs)
        
        # Step 4: Create light curve
        light_curve = create_light_curve(time, flux)
        
        # Step 5: Display results
        if sources is not None:
            print(f"\nPhotometry results for {len(sources)} sources:")
            print(phot_table['aperture_sum'].info)
        
        # Calculate basic statistics
        valid_lc = light_curve[~np.isnan(light_curve)]
        print(f"\nLight curve statistics:")
        print(f"Mean flux: {np.mean(valid_lc):.1f}")
        print(f"Std flux: {np.std(valid_lc):.1f}")
        print(f"Relative precision: {np.std(valid_lc)/np.mean(valid_lc)*100:.3f}%")
        
        # Step 6: Create plots
        plot_results(time, flux, light_curve, median_img, sources, apertures)
        
    except FileNotFoundError:
        print(f"File {tpf_path} not found.")
        print("\nTo run this example:")
        print("1. Download a Kepler/TESS target pixel file")
        print("2. Update the tpf_path variable with the correct file path")
        print("3. Or uncomment the download_kepler_data() function call")
        
        # Create a synthetic example for demonstration
        print("\nCreating synthetic data for demonstration...")
        create_synthetic_example()

def create_synthetic_example():
    """Create a synthetic example when real data is not available"""
    print("Creating synthetic astronomical data...")
    
    # Create synthetic time series
    time = np.linspace(0, 100, 1000)  # 100 days
    
    # Create synthetic 2D images (10x10 pixels)
    ny, nx = 10, 10
    n_time = len(time)
    
    # Create a synthetic star in the center
    y, x = np.ogrid[:ny, :nx]
    center_y, center_x = ny//2, nx//2
    star_profile = np.exp(-((x - center_x)**2 + (y - center_y)**2) / (2*2**2))
    
    # Add time variability (transit-like signal)
    transit_depth = 0.01
    transit_duration = 2.0  # days
    variability = 1 - transit_depth * np.exp(-(time % 20 - 10)**2 / (2*transit_duration**2))
    
    # Create flux cube
    flux_cube = np.zeros((n_time, ny, nx))
    for i in range(n_time):
        noise = np.random.normal(0, 0.001, (ny, nx))
        flux_cube[i] = 1000 * star_profile * variability[i] + noise
    
    # Create synthetic quality flags with various issues
    quality = np.zeros(n_time, dtype=int)
    
    # Add some bad cadences
    np.random.seed(42)  # For reproducible results
    
    # Simulate attitude tweaks (bit 0) - 2% of data
    attitude_tweak_indices = np.random.choice(n_time, size=int(0.02 * n_time), replace=False)
    quality[attitude_tweak_indices] |= 1  # Set bit 0
    
    # Simulate cosmic rays (bit 7) - 1% of data  
    cosmic_ray_indices = np.random.choice(n_time, size=int(0.01 * n_time), replace=False)
    quality[cosmic_ray_indices] |= 128  # Set bit 7
    
    # Simulate desaturation events (bit 5) - 0.5% of data
    desat_indices = np.random.choice(n_time, size=int(0.005 * n_time), replace=False)
    quality[desat_indices] |= 32  # Set bit 5
    
    # Create fake header for quality analysis
    fake_header = {'MISSION': 'KEPLER', 'OBJECT': 'Synthetic-Star-1'}
    
    print("=== Synthetic Data Quality Analysis ===")
    analyze_quality_flags(quality, 'KEPLER')
    
    # Apply quality filtering
    good_mask = quality == 0
    time_clean = time[good_mask]
    flux_clean = flux_cube[good_mask]
    
    print(f"\nAfter quality filtering:")
    print(f"Original cadences: {len(time)}")
    print(f"Good cadences: {len(time_clean)}")
    print(f"Removed: {len(time) - len(time_clean)} ({(1-len(time_clean)/len(time))*100:.1f}%)")
    
    # Perform photometry on cleaned data
    median_img = np.median(flux_clean, axis=0)
    light_curve_raw = create_light_curve(time, flux_cube)
    light_curve_clean = create_light_curve(time_clean, flux_clean)
    
    # Create plots comparing raw vs cleaned data
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Median image
    im = axes[0, 0].imshow(median_img, origin='lower', cmap='viridis')
    axes[0, 0].set_title('Synthetic Star Image (Quality Filtered)')
    axes[0, 0].set_xlabel('Pixel X')
    axes[0, 0].set_ylabel('Pixel Y')
    plt.colorbar(im, ax=axes[0, 0])
    
    # Quality flags over time
    axes[0, 1].scatter(time, quality, c=quality, cmap='tab10', s=10, alpha=0.7)
    axes[0, 1].set_xlabel('Time (days)')
    axes[0, 1].set_ylabel('Quality Flag Value')
    axes[0, 1].set_title('Quality Flags vs Time')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Raw light curve
    axes[1, 0].plot(time, light_curve_raw, 'b-', linewidth=1, alpha=0.7, label='Raw data')
    bad_mask = quality != 0
    if np.any(bad_mask):
        axes[1, 0].scatter(time[bad_mask], light_curve_raw[bad_mask], 
                          c='red', s=20, alpha=0.8, label='Flagged cadences', zorder=5)
    axes[1, 0].set_xlabel('Time (days)')
    axes[1, 0].set_ylabel('Flux (counts)')
    axes[1, 0].set_title('Light Curve: Raw Data with Quality Flags')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Clean light curve
    axes[1, 1].plot(time_clean, light_curve_clean, 'g-', linewidth=1)
    axes[1, 1].set_xlabel('Time (days)')
    axes[1, 1].set_ylabel('Flux (counts)')
    axes[1, 1].set_title('Light Curve: Quality Filtered Data')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"Synthetic data created: {flux_cube.shape}")
    print(f"Transit depth: {transit_depth*100:.1f}%")
    print(f"Quality filtering demonstration complete")

if __name__ == "__main__":
    main()
