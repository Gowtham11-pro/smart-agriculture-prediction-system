"""
Smart Agriculture Prediction System
====================================
Fetches 1.1M records from MySQL (Agmarknet - MarketData table),
trains an XGBoost Regressor to predict modalPrice,
and saves the model as 'agri_model.pkl'.

Requirements:
    pip install pandas mysql-connector-python xgboost joblib scikit-learn
"""

import pandas as pd
import mysql.connector
import urllib.parse
import xgboost as xgb
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import time
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. DATABASE CONFIGURATION
# ─────────────────────────────────────────────
DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "Gowtham@2004", # <-- Fast import-la kudutha adhe password
    "database": "agri_db",                  # <-- Idha 'agriproject'-nu irundha 'agri_db'-nu maathunga
}
TABLE_NAME = "MarketData"
MODEL_OUTPUT_PATH = "agri_model.pkl"
CHUNK_SIZE = 100_000  # Read in chunks to avoid memory overload


# ─────────────────────────────────────────────
# 2. FETCH DATA FROM MYSQL
# ─────────────────────────────────────────────
def fetch_data_from_mysql(config: dict, table: str, chunk_size: int) -> pd.DataFrame:
    """
    Fetches all records from the MarketData table in chunks
    to efficiently handle 1.1M rows without memory issues.
    """
    print("\n[1/4] Connecting to MySQL database...")
    try:
        conn = mysql.connector.connect(**config)
        print(f"      ✓ Connected to '{config['database']}' on {config['host']}")
    except mysql.connector.Error as e:
        raise ConnectionError(f"MySQL connection failed: {e}")

    # Use backticks (`) for column names with spaces or special characters
    query = f"""
        SELECT 
            `Sl no.` AS recordID, 
            `Commodity` AS commodity, 
            `Variety` AS variety, 
            `Grade` AS grade, 
            `Modal Price (Rs./Quintal)` AS modalPrice, 
            `Price Date` AS arrivalDate
        FROM {table}
        WHERE `Modal Price (Rs./Quintal)` IS NOT NULL 
          AND `Modal Price (Rs./Quintal)` > 0
    """

    print(f"      Fetching records from '{table}' in chunks of {chunk_size:,}...")
    start_time = time.time()

    chunks = []
    cursor = conn.cursor(dictionary=True)
    cursor.execute(query)

    while True:
        rows = cursor.fetchmany(chunk_size)
        if not rows:
            break
        chunks.append(pd.DataFrame(rows))
        print(f"      → Loaded {sum(len(c) for c in chunks):>10,} rows so far...", end="\r")

    cursor.close()
    conn.close()

    df = pd.concat(chunks, ignore_index=True)
    elapsed = time.time() - start_time
    print(f"\n      ✓ Fetched {len(df):,} records in {elapsed:.1f}s")
    return df


# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING & PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Cleans and engineers features from raw MarketData.

    Returns:
        df_processed  : Feature matrix + target
        encoders      : Dict of fitted LabelEncoders (saved alongside model)
    """
    print("\n[2/4] Preprocessing data...")

    # --- Date features ---
    df["arrivalDate"] = pd.to_datetime(df["arrivalDate"], errors="coerce")
    df["year"]        = df["arrivalDate"].dt.year
    df["month"]       = df["arrivalDate"].dt.month
    df["day"]         = df["arrivalDate"].dt.day
    df["dayofweek"]   = df["arrivalDate"].dt.dayofweek
    df["quarter"]     = df["arrivalDate"].dt.quarter
    df["weekofyear"]  = df["arrivalDate"].dt.isocalendar().week.astype(int)

    # Drop rows with unparseable dates or missing target
    df.dropna(subset=["arrivalDate", "modalPrice"], inplace=True)

    # Clip extreme price outliers (beyond 1st–99th percentile)
    low, high = df["modalPrice"].quantile([0.01, 0.99])
    before = len(df)
    df = df[(df["modalPrice"] >= low) & (df["modalPrice"] <= high)].copy()
    print(f"      ✓ Removed {before - len(df):,} price outliers | range: ₹{low:.0f}–₹{high:.0f}")

    # --- Encode categorical columns ---
    cat_cols = ["commodity", "variety", "grade"]
    encoders = {}

    for col in cat_cols:
        df[col] = df[col].fillna("Unknown").str.strip().str.title()
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"      ✓ Encoded '{col}' → {len(le.classes_):,} unique categories")

    print(f"      ✓ Final dataset: {len(df):,} rows × {len(df.columns)} columns")
    return df, encoders


# ─────────────────────────────────────────────
# 4. TRAIN XGBOOST REGRESSOR
# ─────────────────────────────────────────────
FEATURE_COLS = [
    "commodity_enc", "variety_enc", "grade_enc",
    "year", "month", "day", "dayofweek", "quarter", "weekofyear"
]
TARGET_COL = "modalPrice"

XGBOOST_PARAMS = {
    "n_estimators":       500,
    "learning_rate":      0.05,
    "max_depth":          7,
    "min_child_weight":   5,
    "subsample":          0.8,
    "colsample_bytree":   0.8,
    "gamma":              0.1,
    "reg_alpha":          0.05,
    "reg_lambda":         1.0,
    "objective":          "reg:squarederror",
    "eval_metric":        "rmse",
    "tree_method":        "hist",        # Fast histogram-based training
    "device":             "cpu",         # Change to "cuda" if GPU available
    "n_jobs":             -1,
    "random_state":       42,
    "early_stopping_rounds": 30,
}


def train_model(df: pd.DataFrame) -> tuple:
    """
    Splits data, trains XGBoost with early stopping,
    and returns the fitted model + evaluation metrics.
    """
    print("\n[3/4] Training XGBoost Regressor...")

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, shuffle=True
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42
    )

    print(f"      Train : {len(X_train):,} | Val : {len(X_val):,} | Test : {len(X_test):,}")

    model = xgb.XGBRegressor(**XGBOOST_PARAMS)

    start = time.time()
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )
    elapsed = time.time() - start
    print(f"      ✓ Training complete in {elapsed:.1f}s")
    print(f"      ✓ Best iteration: {model.best_iteration}")

    # --- Evaluate on held-out test set ---
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test.clip(lower=1))) * 100

    metrics = {"MAE": mae, "RMSE": rmse, "R²": r2, "MAPE (%)": mape}

    print("\n      ── Test Set Metrics ──────────────────────")
    print(f"      MAE   : ₹{mae:>10.2f}")
    print(f"      RMSE  : ₹{rmse:>10.2f}")
    print(f"      R²    :  {r2:>10.4f}")
    print(f"      MAPE  :  {mape:>9.2f}%")
    print("      ──────────────────────────────────────────")

    # --- Feature importance ---
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLS)
    print("\n      Top Feature Importances:")
    for feat, score in importance.sort_values(ascending=False).items():
        bar = "█" * int(score * 40)
        print(f"      {feat:<20} {bar} {score:.4f}")

    return model, metrics


# ─────────────────────────────────────────────
# 5. SAVE MODEL + ENCODERS
# ─────────────────────────────────────────────
def save_artifacts(model, encoders: dict, metrics: dict, path: str):
    """
    Saves the trained model, label encoders, feature columns,
    and metrics together in a single .pkl bundle.
    """
    print(f"\n[4/4] Saving model to '{path}'...")

    bundle = {
        "model":        model,
        "encoders":     encoders,       # LabelEncoders per categorical column
        "feature_cols": FEATURE_COLS,
        "target_col":   TARGET_COL,
        "metrics":      metrics,
    }

    joblib.dump(bundle, path, compress=3)
    size_mb = __import__("os").path.getsize(path) / (1024 ** 2)
    print(f"      ✓ Saved '{path}'  ({size_mb:.1f} MB)")


# ─────────────────────────────────────────────
# 6. INFERENCE HELPER  (reusable after training)
# ─────────────────────────────────────────────
def predict_price(
    commodity: str,
    variety: str,
    grade: str,
    arrival_date: str,
    model_path: str = MODEL_OUTPUT_PATH,
) -> float:
    """
    Load the saved bundle and predict modal price for a single record.

    Example:
        price = predict_price("Tomato", "Local", "FAQ", "2025-06-15")
        print(f"Predicted modal price: ₹{price:.2f}")
    """
    bundle = joblib.load(model_path)
    model_loaded   = bundle["model"]
    encoders       = bundle["encoders"]

    date = pd.to_datetime(arrival_date)
    row = {
        "commodity_enc": encoders["commodity"].transform([commodity.strip().title()])[0],
        "variety_enc":   encoders["variety"].transform([variety.strip().title()])[0],
        "grade_enc":     encoders["grade"].transform([grade.strip().title()])[0],
        "year":          date.year,
        "month":         date.month,
        "day":           date.day,
        "dayofweek":     date.dayofweek,
        "quarter":       date.quarter,
        "weekofyear":    date.isocalendar().week,
    }
    X = pd.DataFrame([row])[bundle["feature_cols"]]
    return float(model_loaded.predict(X)[0])


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 54)
    print("  Smart Agriculture Price Prediction System")
    print("  Agmarknet · XGBoost · 1.1M Records")
    print("=" * 54)

    # Step 1 — Fetch
    raw_df = fetch_data_from_mysql(DB_CONFIG, TABLE_NAME, CHUNK_SIZE)

    # Step 2 — Preprocess
    processed_df, label_encoders = preprocess(raw_df)

    # Step 3 — Train
    trained_model, eval_metrics = train_model(processed_df)

    # Step 4 — Save
    save_artifacts(trained_model, label_encoders, eval_metrics, MODEL_OUTPUT_PATH)

    print("\n✅ Pipeline complete. Model ready at:", MODEL_OUTPUT_PATH)
    print("\n── Quick Inference Test ─────────────────────────")
    print("   (Uncomment the lines below after training)\n")
    print("   # price = predict_price('Tomato', 'Local', 'FAQ', '2025-06-15')")
    print("   # print(f'Predicted Price: ₹{price:.2f}')")
    print("─" * 50)
