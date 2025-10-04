#!/usr/bin/env python3
"""
🚀 EXOPLANET CLASSIFIER - NASA HACKATHON PROJECT
Live Streamlit app for interactive exoplanet detection and analysis
"""

import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import io
import warnings
warnings.filterwarnings('ignore')

# Import our ML pipeline functions
from complete_exoplanet_pipeline import (
    load_fits_file_robust, 
    extract_comprehensive_features, 
    classify_target_improved,
    detect_file_type_advanced,
    extract_target_id
)
import joblib
import matplotlib.pyplot as plt
from astropy.io import fits
import lightkurve as lk

# Configure Streamlit page
st.set_page_config(
    page_title="🚀 Exoplanet Classifier",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        background: linear-gradient(90deg, #ff6b6b, #4ecdc4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 2rem;
    }
    .feature-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #ffeaa7;
        margin: 1rem 0;
    }
    .stMetric {
        background-color: #f8f9fa;
        padding: 0.5rem;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_ml_models():
    """Load trained ML models with caching."""
    try:
        models_dir = Path('models')
        
        # Check for advanced models first (preferred)
        advanced_classifier_path = models_dir / 'advanced_nasa_classifier.pkl'
        advanced_scaler_path = models_dir / 'advanced_nasa_scaler.pkl'
        advanced_features_path = models_dir / 'advanced_feature_columns.pkl'
        
        if all(p.exists() for p in [advanced_classifier_path, advanced_scaler_path, advanced_features_path]):
            classifier = joblib.load(advanced_classifier_path)
            scaler = joblib.load(advanced_scaler_path)
            feature_cols = joblib.load(advanced_features_path)
            return classifier, scaler, feature_cols, "Advanced NASA Gradient Boosting Classifier"
        
        # Fallback to other models
        other_models = [
            ('improved_nasa_classifier.pkl', 'improved_nasa_scaler.pkl', 'Improved NASA Classifier'),
            ('nasa_exoplanet_classifier.pkl', 'nasa_feature_scaler.pkl', 'NASA Random Forest Classifier'),
            ('exoplanet_classifier.joblib', 'photometric_scaler.joblib', 'Basic Classifier'),
        ]
        
        for clf_file, scaler_file, name in other_models:
            clf_path = models_dir / clf_file
            scaler_path = models_dir / scaler_file
            
            if clf_path.exists() and scaler_path.exists():
                classifier = joblib.load(clf_path)
                scaler = joblib.load(scaler_path)
                # Default feature columns for older models
                basic_features = ['bls_period', 'bls_depth_ppm', 'bls_snr', 'planet_radius_earth']
                return classifier, scaler, basic_features, name
        
        return "TRAIN_REQUIRED", None, None, "No models found - training required"
        
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        return None, None, None, f"Model loading failed: {e}"

def create_lightcurve_plots(lc, features):
    """Create light curve visualization plots."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    time = lc.time.value
    flux = lc.flux.value
    
    # 1. Raw light curve
    ax1.plot(time, flux, 'k.', alpha=0.6, markersize=1)
    ax1.set_xlabel('Time (days)')
    ax1.set_ylabel('Normalized Flux')
    ax1.set_title('Raw Light Curve')
    ax1.grid(True, alpha=0.3)
    
    # 2. Cleaned light curve (remove outliers)
    try:
        lc_clean = lc.remove_outliers(sigma=3)
        ax2.plot(lc_clean.time.value, lc_clean.flux.value, 'b.', alpha=0.6, markersize=1)
        ax2.set_xlabel('Time (days)')
        ax2.set_ylabel('Normalized Flux')
        ax2.set_title('Cleaned Light Curve (outliers removed)')
        ax2.grid(True, alpha=0.3)
    except:
        ax2.text(0.5, 0.5, 'Could not clean light curve', ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('Cleaned Light Curve - Error')
    
    # 3. Phase-folded light curve if period detected
    period = features.get('bls_period', 0)
    if period > 0:
        try:
            phase = ((time % period) / period)
            phase[phase > 0.5] -= 1  # Center on transit
            
            ax3.plot(phase, flux, 'r.', alpha=0.6, markersize=2)
            ax3.set_xlabel('Phase')
            ax3.set_ylabel('Normalized Flux')
            ax3.set_title(f'Phase-folded (P={period:.4f} days)')
            ax3.grid(True, alpha=0.3)
            ax3.axvline(0, color='orange', linestyle='--', alpha=0.7, label='Transit Center')
            ax3.legend()
        except:
            ax3.text(0.5, 0.5, 'Could not phase-fold', ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Phase-folded - Error')
    else:
        ax3.text(0.5, 0.5, 'No period detected', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Phase-folded - No Period')
    
    # 4. Feature importance or summary
    key_features = ['BLS Period', 'Transit Depth (ppm)', 'SNR', 'Planet Radius (Earth)']
    key_values = [
        features.get('bls_period', 0),
        features.get('bls_depth_ppm', 0),
        features.get('bls_snr', 0),
        features.get('planet_radius_earth', 0)
    ]
    
    bars = ax4.bar(range(len(key_features)), key_values, color=['skyblue', 'lightgreen', 'orange', 'lightcoral'])
    ax4.set_xticks(range(len(key_features)))
    ax4.set_xticklabels(key_features, rotation=45, ha='right')
    ax4.set_title('Key Features')
    ax4.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, key_values):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    return fig

def format_physical_properties(features):
    """Format physical properties for display."""
    properties = []
    
    period = features.get('bls_period', 0)
    if period > 0:
        properties.append(f"**Period:** {period:.4f} days")
    
    depth = features.get('bls_depth_ppm', 0)
    if depth > 0:
        properties.append(f"**Transit Depth:** {depth:.0f} ppm")
    
    radius_earth = features.get('planet_radius_earth', 0)
    if radius_earth > 0:
        properties.append(f"**Planet Radius:** {radius_earth:.1f} Earth radii")
        
        radius_jupiter = features.get('planet_radius_jupiter', radius_earth / 11.2)
        properties.append(f"**Planet Radius:** {radius_jupiter:.2f} Jupiter radii")
    
    snr = features.get('bls_snr', 0)
    if snr > 0:
        properties.append(f"**SNR:** {snr:.1f}")
    
    return properties

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🚀 NASA Exoplanet Classifier</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.header("📋 Analysis Options")
    plot_results = st.sidebar.checkbox("📊 Generate Plots", value=True)
    show_features = st.sidebar.checkbox("🔬 Show All Features", value=False)
    
    # File upload
    st.sidebar.header("📁 Upload FITS File")
    uploaded_file = st.sidebar.file_uploader(
        "Choose a FITS file", 
        type=['fits', 'fit', 'fts', 'gz'],
        help="Upload either a Target Pixel File (TPF) or Light Curve FITS file (including .gz compressed files)"
    )
    
    # Load ML models
    with st.spinner("Loading ML models..."):
        classifier, scaler, feature_cols, model_name = load_ml_models()
    
    if classifier == "TRAIN_REQUIRED":
        st.info("🔄 No trained models found. Training new model...")
        with st.spinner("Training ML model (this may take a few minutes)..."):
            try:
                # Import and run training
                from complete_exoplanet_pipeline import create_training_data_from_downloads, train_advanced_classifier
                
                # Create training data
                training_features, training_labels = create_training_data_from_downloads()
                
                if len(training_features) > 0:
                    # Train the model
                    train_advanced_classifier(training_features, training_labels)
                    
                    # Clear cache and reload models
                    st.cache_data.clear()
                    classifier, scaler, feature_cols, model_name = load_ml_models()
                    
                    if classifier is not None and classifier != "TRAIN_REQUIRED":
                        st.success(f"✅ Successfully trained and loaded {model_name}")
                    else:
                        st.error("❌ Model training completed but failed to load")
                        st.stop()
                else:
                    st.error("❌ Failed to create training data")
                    st.stop()
                    
            except Exception as e:
                st.error(f"❌ Model training failed: {e}")
                st.stop()
    elif classifier is None:
        st.error("❌ Could not load ML models. Please check the error messages above.")
        st.stop()
    else:
        st.success(f"✅ Loaded {model_name}")
    
    # Main content area
    if uploaded_file is None:
        # Show welcome message and instructions
        st.markdown("""
        ## Welcome to the Exoplanet Classifier! 🌟
        
        This tool uses machine learning to analyze photometric data and detect potential exoplanets.
        
        ### Instructions:
        1. 📁 Upload a FITS file (either Target Pixel File or Light Curve)
        2. 🔍 The app will automatically detect the file type
        3. 📊 Extract comprehensive photometric features
        4. 🤖 Run ML classification using real NASA training data
        5. 📈 View results and visualizations
        
        ### Supported File Types:
        - **Target Pixel Files (TPF)**: Raw imaging data that will be converted to light curves
        - **Light Curve FITS**: Pre-processed photometric time series data
        
        ### Example Files:
        - `EPIC_201569483_lightcurve.fits` - Light curve data
        - `ktwo201569483-c01_lpd-targ.fits.gz` - Target pixel file
        
        Upload a file to get started! 🚀
        """)
        
        # Show model information
        st.markdown("### 🤖 ML Model Information")
        st.info(f"**Current Model:** {model_name}")
        if isinstance(feature_cols, list):
            st.info(f"**Features:** {len(feature_cols)} advanced photometric parameters")
        
        return
    
    # Process uploaded file
    st.header(f"📁 Analyzing: {uploaded_file.name}")
    
    # Save uploaded file temporarily with proper extension
    file_extension = '.fits.gz' if uploaded_file.name.endswith('.gz') else '.fits'
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_filepath = tmp_file.name
    
    # Get file info
    file_data = uploaded_file.getvalue()
    
    # Detect file type using advanced detection
    file_type = detect_file_type_advanced(tmp_filepath)
    target_id = extract_target_id(tmp_filepath)
    
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"**File:** {uploaded_file.name}")
        st.info(f"**Type:** {file_type}")
        st.info(f"**Size:** {len(file_data) / 1024:.1f} KB")
        if target_id:
            st.info(f"**Target ID:** {target_id}")
    
    # Process the uploaded file
    try:
        # Special handling for TPF files
        if "Target Pixel File" in file_type or "TPF" in file_type:
            st.markdown("### 🎯 TPF Processing")
            st.info("Converting Target Pixel File to Light Curve using optimal aperture...")
            
            # Show TPF details
            st.write(f"**Detected as:** {file_type}")
            if target_id:
                st.write(f"**Target ID:** {target_id}")
            
            # Load TPF and convert to light curve
            try:
                with st.spinner("🔄 Converting TPF to Light Curve..."):
                    # Use lightkurve to handle TPF
                    st.write("🔍 Reading TPF with lightkurve...")
                    tpf = lk.read(tmp_filepath)
                    st.write(f"📊 TPF loaded: {tpf.shape[0]} cadences, {tpf.shape[1]}x{tpf.shape[2]} pixels")
                    
                    # Convert to light curve
                    st.write("🔄 Converting to light curve...")
                    lc = tpf.to_lightcurve(aperture_mask=tpf.pipeline_mask)
                    lc = lc.remove_nans().normalize()
                    
                st.success(f"✅ TPF converted to light curve: {len(lc)} data points, {lc.time.value.max() - lc.time.value.min():.1f} days")
                
            except Exception as e:
                st.error(f"❌ TPF conversion failed: {e}")
                st.info("Trying alternative FITS loading method...")
                try:
                    lc = load_fits_file_robust(tmp_filepath)
                    st.success(f"✅ Loaded using alternative method: {len(lc)} data points")
                except Exception as e2:
                    st.error(f"❌ All loading methods failed: {e2}")
                    st.write("**Debug info:**")
                    st.write(f"- File: {uploaded_file.name}")
                    st.write(f"- Size: {len(file_data)} bytes")
                    st.write(f"- Detected type: {file_type}")
                    st.write(f"- Error 1: {str(e)}")
                    st.write(f"- Error 2: {str(e2)}")
                    st.stop()
        else:
            # Load light curve directly
            st.markdown("### 📈 Light Curve Processing")
            try:
                with st.spinner("🚀 Loading Light Curve..."):
                    lc = load_fits_file_robust(tmp_filepath)
                
                st.success(f"✅ Light curve loaded: {len(lc)} data points, {lc.time.value.max() - lc.time.value.min():.1f} days")
                
            except Exception as e:
                st.error(f"❌ Light curve loading failed: {e}")
                st.stop()
        
        # Extract features
        with st.spinner("🔬 Extracting comprehensive features..."):
            # Use target ID if available, otherwise filename
            source_name = target_id if target_id else uploaded_file.name
            
            # Extract features without plotting initially
            features = extract_comprehensive_features(
                lc, 
                source_name=source_name, 
                plot_results=False,  # We'll handle plotting separately
                stellar_params=None
            )
        
        st.success(f"✅ Extracted {len(features)} photometric features")
        
        # Display feature summary like the example output
        st.markdown("### 📊 BLS Analysis Results")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Period", f"{features['bls_period']:.4f} days")
            st.metric("Transit Depth", f"{features['bls_depth_ppm']:.0f} ppm")
        with col2:
            st.metric("SNR", f"{features['bls_snr']:.1f}")
            st.metric("Planet Radius", f"{features['planet_radius_earth']:.1f} Earth radii")
        with col3:
            st.metric("Jupiter Radii", f"{features['planet_radius_jupiter']:.2f}")
            st.metric("BLS Power", f"{features['bls_power']:.3f}")
        
        # Classify the target
        with st.spinner("🤖 Running ML classification..."):
            if feature_cols is not None:
                prediction, confidence, probabilities, certainty, uncertainty_flags = classify_target_improved(
                    features, classifier, scaler, feature_cols
                )
            else:
                # Fallback if feature columns not available
                st.warning("⚠️ Using fallback classification method")
                # Create a simple feature vector with available features
                feature_vector = np.array([[
                    features.get('bls_period', 1),
                    features.get('bls_depth_ppm', 0),
                    features.get('bls_snr', 0),
                    features.get('planet_radius_earth', 0)
                ]])
                feature_vector_scaled = scaler.transform(feature_vector)
                prediction = classifier.predict(feature_vector_scaled)[0]
                probabilities = dict(zip(classifier.classes_, classifier.predict_proba(feature_vector_scaled)[0]))
                confidence = np.max(list(probabilities.values()))
                certainty = "UNCERTAIN" if confidence < 0.6 else "CONFIDENT"
                uncertainty_flags = []
        
        # Display results in the format requested
        st.header(f"🎯 CLASSIFICATION RESULTS - {source_name}")
        
        # Main classification result
        if certainty == "UNCERTAIN":
            st.markdown(f"""
            <div class="warning-box">
            <h3>🤖 ML Classification: {prediction} ({certainty})</h3>
            <p>⚠️ Multiple reliability issues detected</p>
            <p><strong>🎯 Confidence:</strong> {confidence:.3f}</p>
            <p><strong>📊 Certainty Level:</strong> {certainty}</p>
            </div>
            """, unsafe_allow_html=True)
        elif certainty == "MARGINAL":
            st.markdown(f"""
            <div class="warning-box">
            <h3>🤖 ML Classification: {prediction} ({certainty})</h3>
            <p>⚠️ Some reliability concerns detected</p>
            <p><strong>🎯 Confidence:</strong> {confidence:.3f}</p>
            <p><strong>📊 Certainty Level:</strong> {certainty}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="success-box">
            <h3>🤖 ML Classification: {prediction}</h3>
            <p><strong>🎯 Confidence:</strong> {confidence:.3f}</p>
            <p><strong>📊 Certainty Level:</strong> {certainty}</p>
            <p>✅ High confidence classification</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Class probabilities
        st.subheader("📊 Probabilities")
        for class_name, prob in probabilities.items():
            st.write(f"   {class_name}: {prob:.3f}")
        
        # Uncertainty flags
        if uncertainty_flags:
            st.subheader("⚠️ RELIABILITY WARNINGS")
            for flag in uncertainty_flags:
                st.warning(f"   🔴 {flag}")
            
            if certainty == "UNCERTAIN":
                st.markdown("""
                ### 💡 RECOMMENDATION
                🔍 Results highly uncertain - follow-up observations strongly recommended  
                🔬 Consider deeper photometry or spectroscopic confirmation
                """)
            elif certainty == "MARGINAL":
                st.markdown("""
                ### 💡 RECOMMENDATION
                🔍 Results have some uncertainty - additional validation recommended
                """)
        
        # Physical properties in requested format
        st.subheader("🔬 Physical Properties")
        st.write(f"   Period: {features['bls_period']:.4f} days")
        st.write(f"   Transit Depth: {features['bls_depth_ppm']:.0f} ppm")
        st.write(f"   Planet Radius: {features['planet_radius_earth']:.1f} Earth radii")
        st.write(f"   Planet Radius: {features['planet_radius_jupiter']:.2f} Jupiter radii")
        if features['bls_snr'] > 0:
            st.write(f"   SNR: {features['bls_snr']:.1f}")
        
        # Physical reasonableness check
        if features.get('is_impossible_size', False):
            st.error("⚠️ **PHYSICALLY UNREALISTIC:** Planet size too large (>30 Earth radii)")
        elif features.get('planet_radius_earth', 0) > 0:
            st.success("✅ **PLAUSIBLE SIZE:** Planet radius within expected range")
        
        # Generate plots if requested
        if plot_results:
            st.header("📊 Visualizations")
            
            with st.spinner("📈 Generating plots..."):
                fig = create_lightcurve_plots(lc, features)
                st.pyplot(fig)
        
        # Show extracted features if requested
        if show_features:
            st.header("🔬 Extracted Features")
            st.subheader(f"All {len(features)} Features")
            
            # Convert features to DataFrame for better display
            features_df = pd.DataFrame(list(features.items()), columns=['Feature', 'Value'])
            features_df['Value'] = features_df['Value'].apply(lambda x: f"{x:.6f}" if isinstance(x, (int, float)) else str(x))
            st.dataframe(features_df, width='stretch')
        
    except Exception as e:
        st.error(f"❌ Error analyzing file: {str(e)}")
        st.markdown("""
        <div class="warning-box">
        <h4>Possible Issues:</h4>
        <ul>
        <li>Invalid FITS file format</li>
        <li>Corrupted or incomplete data</li>
        <li>Unsupported file structure</li>
        <li>Missing required columns</li>
        </ul>
        <p>Please try uploading a different FITS file.</p>
        </div>
        """, unsafe_allow_html=True)
    
    finally:
        # Clean up temporary file
        try:
            Path(tmp_filepath).unlink()
        except:
            pass

if __name__ == "__main__":
    main()