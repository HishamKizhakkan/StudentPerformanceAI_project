# app_streamlit.py
import streamlit as st
import pandas as pd
import numpy as np
import io
import os
import joblib
import importlib
import tensorflow as tf
from tensorflow.keras.models import load_model
from student_performance_ai import load_and_preprocess, train_and_evaluate  # must exist in your project

# ------------------- PAGE CONFIG -------------------
st.set_page_config(page_title="🎓 Student Performance AI Coach", layout="wide")

# ------------------- STYLE -------------------
page_style = """
<style>
.stApp {background: linear-gradient(120deg, #1e3c72, #2a5298); color: white; font-family: 'Poppins', sans-serif;}
div[data-testid="stMarkdownContainer"], .stTextInput, .stNumberInput, .stSelectbox, .stTextArea {
  background: rgba(255,255,255,0.15); border-radius: 12px; padding: 12px; backdrop-filter: blur(6px);
}
div.stButton > button {background-color: rgba(255,255,255,0.9); color: #333; border-radius: 10px; font-weight: 700;}
div.stButton > button:hover {background-color: #50e3c2; color: black;}
</style>
"""
st.markdown(page_style, unsafe_allow_html=True)

# ------------------- Globals & session state defaults -------------------
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "student_performance_model.h5")
SCALER_PATH = os.path.join(MODELS_DIR, "student_performance_scaler.joblib")
ENCODERS_PATH = os.path.join(MODELS_DIR, "student_performance_encoders.joblib")
TARGET_ENCODER_PATH = os.path.join(MODELS_DIR, "student_performance_target_encoder.joblib")

os.makedirs(MODELS_DIR, exist_ok=True)

if "model" not in st.session_state:
    st.session_state["model"] = None
if "scaler" not in st.session_state:
    st.session_state["scaler"] = None
if "label_encoders" not in st.session_state:
    st.session_state["label_encoders"] = {}
if "target_encoder" not in st.session_state:
    st.session_state["target_encoder"] = None
if "feature_columns" not in st.session_state:
    st.session_state["feature_columns"] = []
if "predicted_performance" not in st.session_state:
    st.session_state["predicted_performance"] = None

# Try to load saved artifacts if present
try:
    if st.session_state["model"] is None and os.path.exists(MODEL_PATH):
        st.session_state["model"] = load_model(MODEL_PATH)
        st.success("✅ Pre-trained model loaded from disk.")
    if st.session_state["scaler"] is None and os.path.exists(SCALER_PATH):
        st.session_state["scaler"] = joblib.load(SCALER_PATH)
    if (not st.session_state["label_encoders"]) and os.path.exists(ENCODERS_PATH):
        st.session_state["label_encoders"] = joblib.load(ENCODERS_PATH)
    if st.session_state["target_encoder"] is None and os.path.exists(TARGET_ENCODER_PATH):
        st.session_state["target_encoder"] = joblib.load(TARGET_ENCODER_PATH)
except Exception as e:
    st.warning(f"Could not load some saved artifacts: {e}")

# ------------------- Utility helpers -------------------
def read_uploaded_csv(upl_file):
    """
    Returns (df, error_message). If df is None, error_message contains reason.
    """
    try:
        raw = upl_file.read()
        if not raw or len(raw) == 0:
            return None, "Uploaded file appears to be empty."
        try:
            s = raw.decode("utf-8")
        except Exception:
            s = raw.decode("latin1")
        df = pd.read_csv(io.StringIO(s))
        if df.shape[1] == 0:
            return None, "No columns detected in CSV (EmptyDataError-like)."
        return df, None
    except pd.errors.EmptyDataError:
        return None, "Pandas EmptyDataError: no columns to parse from file (file may be empty or malformed)."
    except Exception as e:
        return None, f"Error reading CSV: {e}"

def save_processing_artifacts(scaler, label_encoders, target_encoder):
    """Save scaler and encoders with joblib"""
    try:
        joblib.dump(scaler, SCALER_PATH)
        joblib.dump(label_encoders, ENCODERS_PATH)
        joblib.dump(target_encoder, TARGET_ENCODER_PATH)
    except Exception as e:
        st.warning(f"Could not save processing artifacts: {e}")

# ------------------- UI: Title & uploader -------------------
st.title("🎓 AI Student Performance Predictor & Coach")
st.markdown("Upload a CSV (first row should be header). Example columns: Gender,Age,Study_Hours,Attendance,Previous_GPA,Parental_Support,Extra_Curricular,Internet_Access,Health_Status,Performance")

uploaded_file = st.file_uploader("📂 Upload Student Dataset (CSV)", type=["csv"], accept_multiple_files=False)

df = None
if uploaded_file is not None:
    uploaded_file.seek(0)
    df, err = read_uploaded_csv(uploaded_file)
    if err:
        st.error(err)
        st.stop()
    else:
        st.success(f"✅ File loaded: {df.shape[0]} rows × {df.shape[1]} columns.")
        st.dataframe(df.head())

# Determine feature columns if df available
if df is not None:
    feature_cols = list(df.drop("Performance", axis=1, errors="ignore").columns)
else:
    # fallback to previously saved feature columns
    feature_cols = st.session_state.get("feature_columns", [])

# Show inputs only if we have features (either from uploaded df or saved model metadata)
st.subheader("🧠 Enter values for prediction")

input_widgets = {}
if len(feature_cols) == 0:
    st.info("No feature columns available yet. Upload a dataset to enable training & prediction.")
else:
    # Build inputs using sample values from dataframe if available
    for col in feature_cols:
        sample_values = None
        if df is not None and col in df.columns:
            sample_values = df[col]
        # Categorical-ish heuristics: object dtype or few unique values
        if sample_values is not None and (sample_values.dtype == object or sample_values.nunique() <= 10):
            options = sorted(sample_values.astype(str).unique())
            input_widgets[col] = st.selectbox(col, options, key=f"input_{col}")
        else:
            # numeric
            default_val = 0.0
            if sample_values is not None:
                try:
                    default_val = float(sample_values.mean())
                except Exception:
                    default_val = 0.0
            input_widgets[col] = st.number_input(col, value=default_val, key=f"input_{col}")

# Training & Prediction columns
col1, col2 = st.columns(2)

with col1:
    if st.button("🚀 Train Model (using uploaded CSV)"):
        if df is None:
            st.error("Upload a CSV first to train.")
        else:
            try:
                # Expect load_and_preprocess to return processed results; adapt as your implementation
                X_scaled, y, scaler, label_encoders, target_encoder, feature_columns = load_and_preprocess(df, target_col="Performance")
                model, history = train_and_evaluate(X_scaled, y, feature_columns=feature_columns, epochs=25, batch_size=16, save_prefix="student_performance")
                # Save Keras model (ensure your train function saves same name or save here)
                model.save(MODEL_PATH)
                # Save preprocessing artifacts
                save_processing_artifacts(scaler, label_encoders, target_encoder)

                # update session
                st.session_state["model"] = load_model(MODEL_PATH)
                st.session_state["scaler"] = scaler
                st.session_state["label_encoders"] = label_encoders
                st.session_state["target_encoder"] = target_encoder
                st.session_state["feature_columns"] = feature_columns

                st.success("✅ Training complete. Model and artifacts saved!")
            except Exception as e:
                st.error(f"Training failed: {e}")

with col2:
    if st.button("🔍 Predict Performance"):
        if st.session_state["model"] is None:
            st.error("No trained model available. Train a model first (or ensure models/ contains saved artifacts).")
        elif len(feature_cols) == 0:
            st.error("No feature columns defined for prediction.")
        else:
            try:
                row = []
                for col in feature_cols:
                    v = input_widgets.get(col, 0)
                    # if categorical, encode if encoder exists
                    if col in st.session_state.get("label_encoders", {}):
                        try:
                            enc = st.session_state["label_encoders"][col]
                            v_enc = enc.transform([str(v)])[0]
                            row.append(float(v_enc))
                        except Exception:
                            # fallback if encoding fails
                            row.append(0.0)
                    else:
                        try:
                            row.append(float(v))
                        except Exception:
                            row.append(0.0)

                # scale and predict
                scaler = st.session_state.get("scaler")
                if scaler is None:
                    st.error("Scaler not found. Make sure preprocessing artifacts are saved/loaded.")
                else:
                    scaled = scaler.transform([row])
                    pred_raw = st.session_state["model"].predict(scaled)
                    # model output handling: pick scalar
                    if isinstance(pred_raw, np.ndarray):
                        # if shape (1,1) or (1,) etc.
                        pred = float(pred_raw.ravel()[0])
                    else:
                        pred = float(pred_raw)

                    # ensure python float and clamp
                    pred = float(pred)
                    clamped = max(0.0, min(1.0, pred))

                    # st.progress can accept float but ensure native python float not np.float32
                    st.progress(clamped)
                    if clamped > 0.7:
                        st.success(f"🎯 High performance expected ({clamped:.2%})")
                    elif clamped > 0.5:
                        st.info(f"✅ Moderate performance expected ({clamped:.2%})")
                    else:
                        st.warning(f"⚠️ Low performance expected ({clamped:.2%})")

                    st.session_state["predicted_performance"] = clamped
            except Exception as e:
                st.error(f"Prediction failed: {e}")

# ---------------- Coach (Optional) ----------------
st.markdown("---")
st.header("🤖 Smart Academic Coach (optional)")

# try to import google.generativeai dynamically (do not fail app if not installed)
genai = None
try:
    genai = importlib.import_module("google.generativeai")
except Exception:
    genai = None

api_key = st.text_input("🔑 Google Gemini API Key (optional)", type="password")
message = st.text_area("💬 Ask your coach:")

if st.button("💡 Get AI Advice"):
    if not api_key:
        st.warning("Enter Gemini API key to use this feature.")
    elif genai is None:
        st.error("google.generativeai is not installed in this environment.")
    else:
        try:
            genai.configure(api_key=api_key)
            model_chat = genai.GenerativeModel("gemini-2.0-flash")
            perf = st.session_state.get("predicted_performance", "Unknown")
            prompt = (
                f"Student performance prediction: {perf}. "
                f"Give motivational and practical study improvement guidance.\n"
                f"User question: {message}"
            )
            response = model_chat.generate_content(prompt)
            # response handling depends on library structure; adapt if needed
            text = getattr(response, "text", None) or str(response)
            st.markdown("### ✨ Advice:\n" + text)
        except Exception as e:
            st.error(f"Coach request failed: {e}")

st.markdown("<hr><center>Built for Windows & Streamlit Cloud</center>", unsafe_allow_html=True)
