"""
train_model.py
Run this script to train the model and save pickle files.
Usage: python train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
import os

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH = "Student_Performance.csv"
MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"
LE_PATH = "label_encoder.pkl"
RANDOM_STATE = 42
TEST_SIZE = 0.2

def train():
    print("=" * 50)
    print("  Student Score Predictor — Model Training")
    print("=" * 50)

    # 1. Load data
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at '{DATA_PATH}'. "
                                "Place Student_Performance.csv in the project folder.")
    df = pd.read_csv(DATA_PATH)
    print(f"\n✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"   Columns: {df.columns.tolist()}")

    # 2. Check missing values
    missing = df.isnull().sum().sum()
    print(f"   Missing values: {missing}")
    if missing:
        df.dropna(inplace=True)
        print(f"   Dropped rows with NaNs. New shape: {df.shape}")

    # 3. Encode categorical
    le = LabelEncoder()
    df["Extracurricular_Encoded"] = le.fit_transform(df["Extracurricular Activities"])
    print(f"   Label encoder classes: {le.classes_}")

    # 4. Features & target
    feature_cols = [
        "Hours Studied",
        "Previous Scores",
        "Extracurricular_Encoded",
        "Sleep Hours",
        "Sample Question Papers Practiced"
    ]
    target_col = "Performance Index"

    X = df[feature_cols]
    y = df[target_col]

    # 5. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"\n✅ Split: Train={X_train.shape[0]}, Test={X_test.shape[0]}")

    # 6. Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # 7. Train model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    print("\n✅ Model trained successfully!")

    # 8. Evaluate
    y_pred = model.predict(X_test_scaled)
    r2   = r2_score(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("\n── Evaluation Metrics ──────────────────────")
    print(f"   R² Score : {r2:.4f}")
    print(f"   MAE      : {mae:.4f}")
    print(f"   RMSE     : {rmse:.4f}")
    print("────────────────────────────────────────────")
    print("\n── Feature Coefficients ────────────────────")
    for name, coef in zip(feature_cols, model.coef_):
        print(f"   {name:<40} {coef:+.4f}")
    print(f"   Intercept: {model.intercept_:.4f}")
    print("────────────────────────────────────────────")

    # 9. Save pickles
    pickle.dump(model,  open(MODEL_PATH,  "wb"))
    pickle.dump(scaler, open(SCALER_PATH, "wb"))
    pickle.dump(le,     open(LE_PATH,     "wb"))

    print(f"\n✅ Saved: {MODEL_PATH}, {SCALER_PATH}, {LE_PATH}")
    print("\n🎉 Training complete! Run: streamlit run app.py")

if __name__ == "__main__":
    train()
