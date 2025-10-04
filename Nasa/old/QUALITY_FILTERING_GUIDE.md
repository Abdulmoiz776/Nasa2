# Quality Flag Filtering for Astronomical Data

This guide explains how to filter bad cadences from Kepler and TESS data using quality flags.

## Overview

Space-based astronomical observations suffer from various systematic effects that can corrupt the data:
- **Attitude tweaks**: Small spacecraft pointing adjustments
- **Cosmic rays**: High-energy particles hitting the detector
- **Thruster firings**: Propulsion system activations
- **Safe mode**: Spacecraft protective shutdowns
- **Desaturation events**: Reaction wheel momentum dumps
- **Earth/Moon crossings**: Bright object contamination

The QUALITY column in target pixel files (TPFs) contains bit-encoded flags that identify these issues.

## Basic Quality Filtering

### Simple Conservative Approach
```python
# Remove all cadences with any quality flags
good = ~np.isnan(time) & (quality == 0)
time_clean = time[good]
flux_clean = flux[good]
```

### Mission-Specific Filtering

#### Kepler Quality Flags
```python
# Kepler quality flag bits:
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

# Conservative: exclude all non-zero flags
kepler_bad = quality != 0

# Permissive: exclude only severe flags
kepler_bad = (
    (quality & 2) |      # Safe mode
    (quality & 4) |      # Coarse point
    (quality & 8) |      # Earth point
    (quality & 256)      # Manual exclude
) != 0
```

#### TESS Quality Flags
```python
# TESS quality flag bits:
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

# Conservative: exclude all non-zero flags
tess_bad = quality != 0

# Permissive: exclude only severe flags
tess_bad = (
    (quality & 2) |      # Safe mode
    (quality & 4) |      # Coarse point
    (quality & 8) |      # Earth point
    (quality & 128) |    # Manual exclude
    (quality & 4096) |   # No fine point
    (quality & 8192)     # No data
) != 0
```

## Advanced Filtering Strategies

### 1. Bit-Specific Filtering
```python
def filter_specific_bits(quality, exclude_bits):
    """Filter out specific quality flag bits"""
    bad_mask = np.zeros_like(quality, dtype=bool)
    for bit in exclude_bits:
        bad_mask |= (quality & (1 << bit)) != 0
    return ~bad_mask

# Example: Exclude only the most problematic bits
good_mask = filter_specific_bits(quality, [1, 2, 3, 8])  # Safe mode, coarse point, earth point, manual exclude
```

### 2. Adaptive Filtering
```python
def adaptive_quality_filter(time, flux, quality, flux_threshold=3.0):
    """Use flux statistics to identify real outliers"""
    # Start with conservative quality filter
    basic_good = quality == 0
    
    if np.sum(basic_good) > 100:
        # Calculate flux statistics from good data
        good_flux = np.nanmean(flux[basic_good], axis=(1,2))
        flux_median = np.nanmedian(good_flux)
        flux_mad = np.nanmedian(np.abs(good_flux - flux_median))
        
        # Identify flux outliers
        all_flux = np.nanmean(flux, axis=(1,2))
        flux_outliers = np.abs(all_flux - flux_median) > flux_threshold * flux_mad
        
        # Combine quality and flux criteria
        good = ~np.isnan(time) & ~flux_outliers
        
        # Still exclude severe quality flags
        severe_quality = (quality & 2) | (quality & 4) | (quality & 8) | (quality & 256)
        good &= severe_quality == 0
        
        return good
    else:
        return basic_good
```

### 3. Statistical Outlier Detection
```python
def statistical_outlier_filter(flux, sigma_threshold=5.0):
    """Remove statistical outliers in flux"""
    # Calculate per-cadence flux statistics
    flux_sum = np.nansum(flux, axis=(1,2))
    
    # Sigma clipping
    median_flux = np.nanmedian(flux_sum)
    mad_flux = np.nanmedian(np.abs(flux_sum - median_flux))
    
    # Identify outliers
    outliers = np.abs(flux_sum - median_flux) > sigma_threshold * mad_flux
    
    return ~outliers
```

## Recommendations

### For Transit Photometry
- Use **permissive filtering** to retain maximum data
- Exclude severe flags: safe mode, coarse point, earth point, manual exclude
- Keep attitude tweaks and cosmic rays (can be corrected in post-processing)

### For Asteroseismology
- Use **conservative filtering** for cleanest frequency analysis
- Exclude all non-zero quality flags
- Gaps in time series are less problematic than systematic noise

### For Variable Star Studies
- Use **adaptive filtering** combining quality flags and flux statistics
- Balance between data retention and quality
- Consider the timescales of intrinsic variability vs. systematic effects

## Example Implementation

```python
def comprehensive_quality_filter(time, flux, flux_err, quality, 
                               mission='KEPLER', mode='permissive'):
    """
    Comprehensive quality filtering with multiple strategies
    
    Parameters:
    -----------
    time : array
        Time values
    flux : array  
        Flux cube (time, y, x)
    flux_err : array
        Flux error cube
    quality : array
        Quality flags
    mission : str
        'KEPLER' or 'TESS'
    mode : str
        'conservative', 'permissive', or 'adaptive'
    """
    
    # Basic checks
    good = ~np.isnan(time)
    good &= ~np.isnan(flux).all(axis=(1,2))
    good &= ~np.isinf(flux).any(axis=(1,2))
    
    if mode == 'conservative':
        # Exclude all quality flags
        good &= quality == 0
        
    elif mode == 'permissive':
        # Mission-specific severe flags only
        if mission.upper() == 'KEPLER':
            severe = (quality & 2) | (quality & 4) | (quality & 8) | (quality & 256)
        elif mission.upper() == 'TESS':
            severe = (quality & 2) | (quality & 4) | (quality & 8) | (quality & 128) | (quality & 4096) | (quality & 8192)
        else:
            severe = quality != 0
        good &= severe == 0
        
    elif mode == 'adaptive':
        # Combine quality and flux statistics
        good = adaptive_quality_filter(time, flux, quality)
    
    return time[good], flux[good], flux_err[good], quality[good]
```

## Quality Flag Statistics

Always analyze quality flag distributions before filtering:

```python
def analyze_quality_flags(quality, mission=''):
    """Print quality flag statistics"""
    unique_flags, counts = np.unique(quality, return_counts=True)
    total = len(quality)
    
    print(f"Quality Flag Analysis ({mission})")
    print(f"Total cadences: {total}")
    
    for flag, count in zip(unique_flags, counts):
        pct = count/total*100
        print(f"Flag {flag:4d}: {count:6d} cadences ({pct:5.1f}%)")
        
        # Decode bit meanings
        if flag != 0:
            bits = [i for i in range(16) if flag & (1 << i)]
            print(f"          Bits set: {bits}")
    
    good = np.sum(quality == 0)
    print(f"Good cadences: {good} ({good/total*100:.1f}%)")
```

## Best Practices

1. **Always analyze quality flags first** - understand what types of systematic effects are present
2. **Choose filtering strategy based on science goals** - conservative for precision, permissive for completeness
3. **Document your filtering choices** - essential for reproducibility
4. **Validate results** - check that filtering doesn't introduce artifacts
5. **Consider mission-specific recommendations** - follow official data analysis guidelines
6. **Monitor data quality metrics** - track filtering efficiency over time

## Common Pitfalls

- **Over-filtering**: Removing too much data can introduce sampling biases
- **Under-filtering**: Keeping bad data can overwhelm intrinsic signals
- **Ignoring gaps**: Large gaps can affect period analysis and trend fitting
- **Mission confusion**: Kepler and TESS have different quality flag definitions
- **Version dependence**: Quality flag definitions can change between data releases