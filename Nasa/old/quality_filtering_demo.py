"""
Quality Flag Filtering Examples for Astronomical Data
Demonstrates different approaches to filtering bad cadences
"""

import numpy as np
import matplotlib.pyplot as plt

def simple_quality_filter(time, flux, quality):
    """
    Simple quality filtering - exclude all non-zero quality flags
    This is the most conservative approach
    """
    print("=== Simple Quality Filter ===")
    good = ~np.isnan(time) & (quality == 0)
    
    print(f"Original cadences: {len(time)}")
    print(f"Good cadences: {np.sum(good)}")
    print(f"Removed: {len(time) - np.sum(good)} ({(1-np.sum(good)/len(time))*100:.1f}%)")
    
    return time[good], flux[good], quality[good]

def permissive_quality_filter(time, flux, quality, mission='KEPLER'):
    """
    More permissive quality filtering - only exclude severe flags
    """
    print(f"=== Permissive Quality Filter ({mission}) ===")
    
    # Start with basic checks
    good = ~np.isnan(time)
    
    if mission.upper() == 'KEPLER':
        # Exclude only the most problematic flags for Kepler
        severe_flags = (
            (quality & 2) |      # Safe mode
            (quality & 4) |      # Coarse point  
            (quality & 8) |      # Earth point
            (quality & 256)      # Manual exclude
        ) != 0
        
    elif mission.upper() == 'TESS':
        # Exclude only the most problematic flags for TESS
        severe_flags = (
            (quality & 2) |      # Safe mode
            (quality & 4) |      # Coarse point
            (quality & 8) |      # Earth point
            (quality & 128) |    # Manual exclude
            (quality & 4096) |   # No fine point
            (quality & 8192)     # No data
        ) != 0
        
    else:
        # For unknown missions, be conservative
        severe_flags = quality != 0
    
    good &= ~severe_flags
    
    print(f"Original cadences: {len(time)}")
    print(f"Good cadences: {np.sum(good)}")
    print(f"Removed: {len(time) - np.sum(good)} ({(1-np.sum(good)/len(time))*100:.1f}%)")
    
    return time[good], flux[good], quality[good]

def custom_quality_filter(time, flux, quality, exclude_bits=None):
    """
    Custom quality filtering - specify which bits to exclude
    
    Parameters:
    -----------
    exclude_bits : list
        List of bit positions to exclude (0-based)
    """
    print("=== Custom Quality Filter ===")
    
    if exclude_bits is None:
        # Default: exclude common problematic bits
        exclude_bits = [1, 2, 3, 8]  # Safe mode, coarse point, earth point, manual exclude
    
    print(f"Excluding bits: {exclude_bits}")
    
    good = ~np.isnan(time)
    
    # Create mask for excluded bits
    exclude_mask = np.zeros_like(quality, dtype=bool)
    for bit in exclude_bits:
        exclude_mask |= (quality & (1 << bit)) != 0
    
    good &= ~exclude_mask
    
    print(f"Original cadences: {len(time)}")
    print(f"Good cadences: {np.sum(good)}")
    print(f"Removed: {len(time) - np.sum(good)} ({(1-np.sum(good)/len(time))*100:.1f}%)")
    
    return time[good], flux[good], quality[good]

def adaptive_quality_filter(time, flux, quality, flux_threshold=3.0):
    """
    Adaptive quality filtering - use flux statistics to identify outliers
    """
    print("=== Adaptive Quality Filter ===")
    
    # Start with basic quality filter
    basic_good = ~np.isnan(time) & (quality == 0)
    
    if np.sum(basic_good) > 100:  # Need enough good data for statistics
        # Calculate flux statistics from good data
        good_flux = np.nanmean(flux[basic_good], axis=(1, 2))
        flux_median = np.nanmedian(good_flux)
        flux_mad = np.nanmedian(np.abs(good_flux - flux_median))
        
        # Allow some flagged data if flux is reasonable
        all_flux = np.nanmean(flux, axis=(1, 2))
        flux_outliers = np.abs(all_flux - flux_median) > flux_threshold * flux_mad
        
        # Combine quality and flux criteria
        good = ~np.isnan(time) & ~flux_outliers
        
        # Still exclude the most severe quality flags
        severe_quality = (quality & 2) | (quality & 4) | (quality & 8) | (quality & 256)
        good &= severe_quality == 0
        
        print(f"Flux outlier threshold: {flux_threshold} MAD = {flux_threshold * flux_mad:.1f}")
        print(f"Flux outliers identified: {np.sum(flux_outliers)}")
        
    else:
        # Fall back to basic filtering if not enough good data
        good = basic_good
        print("Not enough good data for adaptive filtering, using basic filter")
    
    print(f"Original cadences: {len(time)}")
    print(f"Good cadences: {np.sum(good)}")
    print(f"Removed: {len(time) - np.sum(good)} ({(1-np.sum(good)/len(time))*100:.1f}%)")
    
    return time[good], flux[good], quality[good]

def demonstrate_quality_filtering():
    """
    Demonstrate different quality filtering approaches with synthetic data
    """
    print("Quality Flag Filtering Demonstration")
    print("="*50)
    
    # Create synthetic data
    n_cadences = 1000
    time = np.linspace(0, 100, n_cadences)
    
    # Simple 1D flux for demonstration
    flux_base = 1000 + 10 * np.sin(2 * np.pi * time / 20)  # Stellar variability
    flux = flux_base[:, np.newaxis, np.newaxis] + np.random.normal(0, 5, (n_cadences, 1, 1))
    
    # Create synthetic quality flags
    np.random.seed(42)
    quality = np.zeros(n_cadences, dtype=int)
    
    # Add various types of flags
    quality[np.random.choice(n_cadences, 20, replace=False)] |= 1    # Attitude tweak (bit 0)
    quality[np.random.choice(n_cadences, 10, replace=False)] |= 2    # Safe mode (bit 1) 
    quality[np.random.choice(n_cadences, 15, replace=False)] |= 4    # Coarse point (bit 2)
    quality[np.random.choice(n_cadences, 5, replace=False)] |= 8     # Earth point (bit 3)
    quality[np.random.choice(n_cadences, 30, replace=False)] |= 32   # Desaturation (bit 5)
    quality[np.random.choice(n_cadences, 12, replace=False)] |= 128  # Cosmic ray (bit 7)
    quality[np.random.choice(n_cadences, 3, replace=False)] |= 256   # Manual exclude (bit 8)
    
    # Add some flux outliers to flagged data
    flagged_indices = np.where(quality != 0)[0]
    if len(flagged_indices) > 0:
        outlier_indices = np.random.choice(flagged_indices, len(flagged_indices)//3, replace=False)
        flux[outlier_indices] *= (1 + np.random.uniform(-0.5, 0.5, len(outlier_indices))[:, np.newaxis, np.newaxis])
    
    print(f"Created synthetic dataset with {n_cadences} cadences")
    print(f"Quality flags set: {np.sum(quality != 0)} ({np.sum(quality != 0)/n_cadences*100:.1f}%)")
    print()
    
    # Apply different filtering methods
    methods = {
        'Simple (Conservative)': lambda: simple_quality_filter(time, flux, quality),
        'Permissive (Kepler)': lambda: permissive_quality_filter(time, flux, quality, 'KEPLER'),
        'Custom (Bits 1,2,3,8)': lambda: custom_quality_filter(time, flux, quality, [1, 2, 3, 8]),
        'Adaptive': lambda: adaptive_quality_filter(time, flux, quality, 3.0)
    }
    
    results = {}
    for method_name, method_func in methods.items():
        print()
        time_clean, flux_clean, quality_clean = method_func()
        results[method_name] = (time_clean, flux_clean.squeeze(), quality_clean)
    
    # Plot comparison
    fig, axes = plt.subplots(len(methods) + 1, 1, figsize=(12, 3*(len(methods)+1)))
    
    # Original data
    flux_1d = flux.squeeze()
    axes[0].scatter(time, flux_1d, c=quality, cmap='tab10', s=10, alpha=0.7)
    axes[0].set_title('Original Data (colored by quality flags)')
    axes[0].set_ylabel('Flux')
    axes[0].grid(True, alpha=0.3)
    
    # Filtered data
    for i, (method_name, (t_clean, f_clean, q_clean)) in enumerate(results.items()):
        axes[i+1].plot(t_clean, f_clean, 'b.', markersize=2)
        axes[i+1].set_title(f'{method_name} - {len(t_clean)} cadences retained')
        axes[i+1].set_ylabel('Flux')
        axes[i+1].grid(True, alpha=0.3)
        
        if i == len(results) - 1:  # Last subplot
            axes[i+1].set_xlabel('Time (days)')
    
    plt.tight_layout()
    plt.show()
    
    # Summary table
    print()
    print("="*60)
    print("FILTERING SUMMARY")
    print("="*60)
    print(f"{'Method':<20} {'Cadences':<10} {'Retained %':<12} {'Removed':<8}")
    print("-"*60)
    print(f"{'Original':<20} {n_cadences:<10} {100.0:<12.1f} {0:<8}")
    
    for method_name, (t_clean, f_clean, q_clean) in results.items():
        retained_pct = len(t_clean) / n_cadences * 100
        removed = n_cadences - len(t_clean)
        print(f"{method_name:<20} {len(t_clean):<10} {retained_pct:<12.1f} {removed:<8}")

if __name__ == "__main__":
    demonstrate_quality_filtering()