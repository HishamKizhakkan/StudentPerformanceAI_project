"""
Utilities for Student Performance model:
- load_and_preprocess accepts a filepath, file-like object, or pandas.DataFrame
- builds, trains and saves model + preprocessing artifacts
- returns trained model (and artifacts when needed)
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import joblib
import tensorflow as tf

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


def _read_input(input_data):
    """Accepts path, file-like, or DataFrame and returns a DataFrame."""
    if isinstance(input_data, pd.DataFrame):
        return input_data.copy()
    if isinstance(input_data, str):
        return pd.read_csv(input_data)
    try:
        return pd.read_csv(input_data)
    except Exception as e:
        raise ValueError(f"Could not read input as CSV/DataFrame: {e}")


def load_and_preprocess(input_data, target_col="Performance"):
    df = _read_input(input_data)
    if df.shape[0] == 0:
        raise ValueError("Empty dataframe provided.")

    df = df.copy()
    df.dropna(how="all", inplace=True)
    df.dropna(inplace=True)

    if df.shape[0] == 0:
        raise ValueError("No rows remain after dropping missing values.")

    if target_col not in df.columns:
        target_col = df.columns[-1]

    X_df = df.drop(columns=[target_col])
    y_series = df[target_col]

    label_encoders = {}
    X_encoded = X_df.copy()
    for col in X_df.columns:
        if X_df[col].dtype == object or X_df[col].dtype.name == "category":
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X_df[col].astype(str))
            label_encoders[col] = le
        else:
            X_encoded[col] = pd.to_numeric(X_df[col], errors="coerce")

    target_encoder = None
    if y_series.dtype == object or y_series.dtype.name == "category":
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y_series.astype(str))
    else:
        try:
            y = pd.to_numeric(y_series, errors="raise").to_numpy()
        except Exception:
            target_encoder = LabelEncoder()
            y = target_encoder.fit_transform(y_series.astype(str))

    for col in X_encoded.columns:
        if X_encoded[col].isnull().any():
            X_encoded[col].fillna(X_encoded[col].median(), inplace=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)

    return X_scaled, np.array(y), scaler, label_encoders, target_encoder, list(X_encoded.columns)


def build_model(input_dim, problem_type="binary", num_classes=None):
    model = Sequential()
    model.add(Dense(128, activation="relu", input_dim=input_dim))
    model.add(Dropout(0.3))
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.2))

    if problem_type == "regression":
        model.add(Dense(1, activation="linear"))
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    elif problem_type == "multiclass":
        model.add(Dense(num_classes, activation="softmax"))
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    else:
        model.add(Dense(1, activation="sigmoid"))
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    return model


def train_and_evaluate(X, y, feature_columns=None, epochs=25, batch_size=16, save_prefix='student_performance_model'):
    if X is None or y is None:
        raise ValueError("X and y must be provided for training.")

    unique_y = np.unique(y)
    if unique_y.size == 2:
        problem_type = "binary"
        num_classes = None
    else:
        problem_type = "multiclass"
        num_classes = unique_y.size

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if unique_y.size > 1 else None
    )

    model = build_model(X.shape[1], problem_type=problem_type, num_classes=num_classes)

    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.15, verbose=1)

    # ✅ Save correctly with .h5 extension
    model_path = os.path.join(MODELS_DIR, f"{save_prefix}.h5")
    model.save(model_path)

    artifacts = {"model_path": model_path, "num_classes": int(num_classes) if num_classes is not None else None}
    return model, artifacts


def save_processing_artifacts(scaler, label_encoders, target_encoder=None, save_prefix="student_performance"):
    scaler_path = os.path.join(MODELS_DIR, f"{save_prefix}_scaler.joblib")
    encoders_path = os.path.join(MODELS_DIR, f"{save_prefix}_label_encoders.joblib")
    target_enc_path = os.path.join(MODELS_DIR, f"{save_prefix}_target_encoder.joblib")

    joblib.dump(scaler, scaler_path)
    joblib.dump(label_encoders, encoders_path)
    if target_encoder is not None:
        joblib.dump(target_encoder, target_enc_path)

    return {"scaler_path": scaler_path, "encoders_path": encoders_path,
            "target_enc_path": target_enc_path if target_encoder is not None else None}


def load_artifacts(save_prefix="student_performance"):
    model_path = os.path.join(MODELS_DIR, f"{save_prefix}.h5")
    scaler_path = os.path.join(MODELS_DIR, f"{save_prefix}_scaler.joblib")
    encoders_path = os.path.join(MODELS_DIR, f"{save_prefix}_label_encoders.joblib")
    target_enc_path = os.path.join(MODELS_DIR, f"{save_prefix}_target_encoder.joblib")

    artifacts = {
        "model": tf.keras.models.load_model(model_path) if os.path.exists(model_path) else None,
        "scaler": joblib.load(scaler_path) if os.path.exists(scaler_path) else None,
        "label_encoders": joblib.load(encoders_path) if os.path.exists(encoders_path) else {},
        "target_encoder": joblib.load(target_enc_path) if os.path.exists(target_enc_path) else None
    }

    return artifacts
