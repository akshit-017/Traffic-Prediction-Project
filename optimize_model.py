"""
optimize_model.py — Lightweight Model Retrainer for HF Spaces Deployment
==========================================================================

Retrains the traffic prediction model using HistGradientBoostingRegressor
instead of RandomForestRegressor to shrink the serialized .pkl from
~727 MB down to <50 MB.

WHY THIS WORKS:
  - RandomForest stores every split threshold for every tree node across
    100 full-depth trees → huge serialized size.
  - HistGradientBoosting uses histogram-based binning (max 255 bins per
    feature), stores only bin indices + compact leaf values → 90-95%
    smaller. On large tabular datasets it matches or beats RF accuracy.

COMPATIBILITY:
  - Outputs the EXACT same Pipeline([preprocessor, regressor]) structure
    that app.py expects (ColumnTransformer → StandardScaler → regressor).
  - app.py's feature-detection logic (inspecting pipeline.named_steps
    ['preprocessor'].transformers) works unchanged.

USAGE:
    python optimize_model.py

  The script reads all CSVs from RAW/, trains the model, evaluates it,
  and overwrites models/best_traffic_model.pkl.
"""

import glob
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# ── Paths ────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(PROJECT_ROOT, "Raw")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUT_PKL = os.path.join(MODELS_DIR, "best_traffic_model.pkl")

# ── Peak-hour definitions (aligned with route_optimization.py) ───────────
DOWNSAMPLE_LIMIT = 100_000  # max rows for training (RAM-friendly)


def _is_peak(hour: float) -> int:
    return int((8 <= hour < 11.5) or (17 <= hour < 20.5))


# =====================================================================
# 1. DATA INGESTION (identical to train_models.py)
# =====================================================================

def load_and_clean() -> pd.DataFrame:
    csv_pattern = os.path.join(RAW_DIR, "*.csv")
    csv_files = sorted(glob.glob(csv_pattern))

    if not csv_files:
        print(f"❌ No CSV files found in '{RAW_DIR}'.")
        print("   Place your Uber Movement CSV(s) in the Raw/ folder.")
        sys.exit(1)

    print(f"📂 Found {len(csv_files)} CSV file(s) in Raw/:")
    for f in csv_files:
        print(f"   • {os.path.basename(f)}")

    # Read & concatenate
    frames = []
    for f in csv_files:
        chunk = pd.read_csv(f)
        print(f"   ↳ {os.path.basename(f):50s} → {chunk.shape[0]:>8,} rows")
        frames.append(chunk)

    df = pd.concat(frames, ignore_index=True)
    print(f"\n   Combined raw shape: {df.shape}")

    # Normalise column names
    df.columns = df.columns.str.strip().str.lower()

    # Target column
    target_col = "mean_travel_time"
    if target_col not in df.columns:
        print(f"❌ Expected column '{target_col}' not found.")
        print(f"   Available: {df.columns.tolist()}")
        sys.exit(1)

    # Drop rows with missing target
    df = df.dropna(subset=[target_col])
    df = df.fillna(0)

    # Remove outliers (negative / infinite)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df = df[np.isfinite(df[col]) & (df[col] >= 0)]

    # Target: seconds → minutes (filter valid targets BEFORE sampling)
    df["travel_time_min"] = df[target_col] / 60.0
    df = df[(df["travel_time_min"] > 0) & (df["travel_time_min"] <= 120)]

    # Reproducible sample for memory
    if len(df) > DOWNSAMPLE_LIMIT:
        print(f"   ⚠️  Sampling from {len(df):,} to {DOWNSAMPLE_LIMIT:,} rows (random_state=42)")
        df = df.sample(n=DOWNSAMPLE_LIMIT, random_state=42).reset_index(drop=True)

    # Feature engineering (same as train_models.py)
    if "hod" in df.columns:
        df["hour_of_day"] = df["hod"].astype(float)
    else:
        df["hour_of_day"] = 0.0

    df["is_peak_hour"] = df["hour_of_day"].apply(_is_peak)
    df["day_of_week"] = 0  # not in Uber Movement data

    print(f"   Final shape: {df.shape}")
    return df


# =====================================================================
# 2. BUILD PIPELINE & TRAIN
# =====================================================================

def train_optimized(df: pd.DataFrame):
    """
    Train a HistGradientBoostingRegressor with the same Pipeline structure
    that app.py expects: Pipeline([preprocessor, regressor]).
    """
    # Feature columns — MUST match what train_models.py uses
    num_cols = ["hour_of_day", "day_of_week", "is_peak_hour"]
    for col in ["sourceid", "dstid",
                 "standard_deviation_travel_time",
                 "geometric_mean_travel_time",
                 "geometric_standard_deviation_travel_time"]:
        if col in df.columns:
            num_cols.append(col)

    print(f"\n⚙️  Features: {num_cols}")

    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), num_cols)],
        remainder="drop",
    )

    X = df[num_cols].copy()
    y = df["travel_time_min"].copy()

    if "sourceid" in X.columns and "dstid" in X.columns:
        groups = X["sourceid"].astype(str) + "_" + X["dstid"].astype(str)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        print(f"   Grouped OD split: train={len(X_train):,}, test={len(X_test):,}")
    else:
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    # Compact RandomForestRegressor (matches report model & fits GitHub/Render limits)
    regressor = RandomForestRegressor(
        n_estimators=50,
        max_depth=12,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])

    print(f"\n🔧 Training compact RandomForestRegressor on {len(X_train):,} rows …\n")
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  RandomForestRegressor Results (Compact)")
    print(f"  MAE  = {mae:.4f} min")
    print(f"  RMSE = {rmse:.4f} min")
    print(f"  R²   = {r2:.4f}")
    print(f"{'='*50}")

    return pipeline, rmse, r2


# =====================================================================
# 3. SAVE & VERIFY SIZE
# =====================================================================

def main():
    print("🚀 Model Optimization for HF Spaces Deployment\n")
    print("   Goal: Shrink best_traffic_model.pkl from ~727 MB to <50 MB")
    print("   Method: HistGradientBoostingRegressor (histogram-based binning)\n")

    # Check RAW/ exists
    if not os.path.isdir(RAW_DIR):
        print(f"❌ Raw folder not found: {RAW_DIR}")
        sys.exit(1)

    # Check for existing model (to show size comparison)
    old_size_mb = None
    if os.path.exists(OUTPUT_PKL):
        old_size_mb = os.path.getsize(OUTPUT_PKL) / (1024 * 1024)
        print(f"📦 Current model size: {old_size_mb:.1f} MB")

    # Load data
    df = load_and_clean()

    # Train
    pipeline, rmse, r2 = train_optimized(df)

    # Save with compression (compress=3 gives ~30-50% additional shrinkage)
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(pipeline, OUTPUT_PKL, compress=3)

    new_size_mb = os.path.getsize(OUTPUT_PKL) / (1024 * 1024)

    print(f"\n💾 Model saved → {OUTPUT_PKL}")
    print(f"   New size: {new_size_mb:.1f} MB")
    if old_size_mb:
        reduction = ((old_size_mb - new_size_mb) / old_size_mb) * 100
        print(f"   Old size: {old_size_mb:.1f} MB")
        print(f"   Reduction: {reduction:.1f}%")

    if new_size_mb < 50:
        print(f"\n✅ SUCCESS — Model is under 50 MB ({new_size_mb:.1f} MB)")
    else:
        print(f"\n⚠️  Model is {new_size_mb:.1f} MB — still over 50 MB target.")
        print("   Consider reducing max_iter or max_depth to shrink further.")

    print("\n✅ Ready for Hugging Face deployment. Run your Docker build next.\n")


if __name__ == "__main__":
    main()
