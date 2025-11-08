import streamlit as st
import numpy as np
import wfdb
import wfdb.processing
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
import os
import pandas as pd

# --- 1. Load Your Model & Helpers ---
@st.cache_resource
def load_my_model():
    """Loads the .keras model from the local repository folder."""
    
    # --- THIS IS THE MODIFIED LINE ---
    # It now looks for the file in the same directory as app.py
    model_path = 'my_summed_signal_model.keras' 
    
    if not os.path.exists(model_path):
        st.error(f"Error: Model file not found at {model_path}")
        st.error("Make sure 'my_summed_signal_model.keras' is in the same GitHub repository as app.py.")
        return None
    
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_data
def get_label_map():
    """Returns the integer-to-string label map."""
    # This is from your label_encoder.classes_
    # {'F': 0, 'N': 1, 'S': 2, 'V': 3}
    return {0: 'F', 1: 'N', 2: 'S', 3: 'V'}

# --- 2. The Full Preprocessing Pipeline (as a function) ---
def run_full_pipeline(record_name, database_name):
    """
    Runs the entire preprocessing pipeline on a single record
    and returns the processed segments ready for the model.
    """
    
    # --- A. Download Data ---
    st.info(f"Downloading {record_name} from {database_name}...")
    try:
        record = wfdb.rdrecord(record_name, pn_dir=database_name)
        fs = record.fs
    except Exception as e:
        st.error(f"Error downloading record: {e}")
        return None

    # --- B. Create Summed Signal (RAW) ---
    st.info("Finding 'II' (or 'MLII') and 'V5' leads...")
    try:
        # Handle both database naming conventions
        if database_name == 'mitdb':
            mlii_index = record.sig_name.index('MLII')
        elif database_name == 'incartdb':
            mlii_index = record.sig_name.index('II')
        
        v5_index = record.sig_name.index('V5')
        
    except ValueError:
        st.error("Error: This record does not contain 'II'/'MLII' and 'V5' leads.")
        return None

    mlii_raw = record.p_signal[:, mlii_index]
    v5_raw = record.p_signal[:, v5_index]
    summed_signal_raw = mlii_raw + v5_raw
    st.info("Created summed signal.")

    # --- C. Scale the Summed Signal ---
    scaler = StandardScaler()
    scaled_signal = scaler.fit_transform(summed_signal_raw.reshape(-1, 1))
    final_signal = scaled_signal.flatten()
    st.info("Scaled new signal.")

    # --- D. Run XQRS on RAW Signal ---
    st.info("Running XQRS peak detection...")
    xqrs = wfdb.processing.XQRS(sig=summed_signal_raw, fs=fs)
    xqrs.detect(verbose=False)
    detected_peaks = xqrs.qrs_inds
    st.info(f"XQRS found {len(detected_peaks)} peaks.")

    # --- E. Segment the Signal ---
    st.info("Segmenting signal into 180-sample windows...")
    window_size = 180
    win_half_left = window_size // 2
    win_half_right = window_size // 2
    heartbeats = []

    for xqrs_peak in detected_peaks:
        start = xqrs_peak - win_half_left
        end = xqrs_peak + win_half_right
        
        if start >= 0 and end < len(final_signal):
            segment = final_signal[start:end]
            heartbeats.append(segment)

    X_data = np.array(heartbeats)
    st.info(f"Segmented into {X_data.shape[0]} new heartbeats.")
    
    # --- F. Reshape for CNN ---
    if X_data.shape[0] > 0:
        X_cnn = np.expand_dims(X_data, axis=-1)
        return X_cnn
    else:
        st.error("No valid heartbeats were segmented.")
        return None

# --- 3. The Streamlit App UI ---
st.title("🫀 ECG Arrhythmia Classification")
st.write("A web app to classify heartbeats using a 1D-CNN model.")
st.write("---")

# --- Load Model and Helpers ---
model = load_my_model()
label_map = get_label_map()

if model is None:
    st.stop()

# --- User Input ---
st.header("Select a Test Record")
st.write("This app will download a record from PhysioNet, run the *full* preprocessing pipeline, and classify all beats.")

test_record_option = st.selectbox(
    "Choose a record to analyze:",
    ("100 (MIT-BIH Database)", "I01 (INCART Database - Cross-Domain Test)")
)

if test_record_option == "100 (MIT-BIH Database)":
    record_name, db_name = '100', 'mitdb'
else:
    record_name, db_name = 'I01', 'incartdb'

# --- Run Analysis Button ---
if st.button("Run Analysis", type="primary"):
    
    with st.spinner("Running full pipeline... This may take a minute."):
        
        # 1. Run the pipeline
        X_cnn = run_full_pipeline(record_name, db_name)
        
        if X_cnn is not None:
            # 2. Make predictions
            st.info("Making predictions with the model...")
            predictions_prob = model.predict(X_cnn)
            predictions_class = np.argmax(predictions_prob, axis=1)
            
            # 3. Map to labels
            predicted_labels = [label_map.get(p, 'Unknown') for p in predictions_class]
            
            st.success("Analysis Complete!")
            st.write("---")
            
            # 4. Display results
            st.header(f"Prediction Results for Record {record_name}")
            
            # Show a summary
            st.subheader("Prediction Counts")
            counts_df = pd.Series(predicted_labels).value_counts().reset_index()
            counts_df.columns = ['Beat Type', 'Count']
            st.dataframe(counts_df)
            
            # Show a bar chart
            st.bar_chart(counts_df.set_index('Beat Type'))
            
            # Show a few predictions
            st.subheader("First 20 Predictions:")
            st.write(predicted_labels[:20])