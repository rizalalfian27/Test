"""
ANALYTIC PIPELINE – NOTARIS / PPAT

1) Monitoring & Smoothing Volume Order (SMA, SES)
2) Estimasi SLA berbasis data historis (CatBoost & Quantile GBR)

Catatan:
- Forecasting difokuskan pada monitoring tren, bukan prediksi angka absolut
- Dirancang untuk dataset kecil (±121 order AJB Cash)
"""

# ======================================================
# IMPORT
# ======================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import SimpleExpSmoothing

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor

from catboost import CatBoostRegressor
import joblib

# ======================================================
# CONFIG
# ======================================================
DATA_DIR = "./data"
ORDERS_CSV = os.path.join(DATA_DIR, "orders.csv")
STAGES_CSV = os.path.join(DATA_DIR, "stages.csv")
HOLIDAYS_CSV = os.path.join(DATA_DIR, "holidays.csv")

MODELS_DIR = "./models"
os.makedirs(MODELS_DIR, exist_ok=True)

# ======================================================
# METRICS
# ======================================================
def mape_safe(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# ======================================================
# LOAD & CLEAN DATA
# ======================================================
def load_data():
    orders = pd.read_csv(
        ORDERS_CSV,
        parse_dates=["submitted_at", "completed_at"]
    )
    stages = pd.read_csv(
        STAGES_CSV,
        parse_dates=["start_time", "end_time"]
    )
    holidays = pd.read_csv(
        HOLIDAYS_CSV,
        parse_dates=["date"]
    )["date"]
    return orders, stages, holidays


def clean_orders(df):
    df = df.drop_duplicates(subset=["order_id"])
    df["service_type"] = df["service_type"].str.upper().str.strip()

    df["duration_days"] = (
        df["completed_at"] - df["submitted_at"]
    ).dt.days

    df.loc[df["duration_days"] < 0, "duration_days"] = np.nan
    return df


def clean_stages(df):
    df["stage_duration_hours"] = (
        df["end_time"] - df["start_time"]
    ).dt.total_seconds() / 3600
    df.loc[df["stage_duration_hours"] < 0, "stage_duration_hours"] = np.nan
    return df

# ======================================================
# FORECASTING – MONITORING TREND
# ======================================================
def prepare_monthly_series(orders):
    df = orders.copy()
    df["month"] = df["submitted_at"].dt.to_period("M").dt.to_timestamp()

    monthly = df.groupby("month").agg(
        order_count=("order_id", "count")
    ).reset_index()

    idx = pd.date_range(
        monthly["month"].min(),
        monthly["month"].max(),
        freq="MS"
    )

    monthly = (
        monthly.set_index("month")
        .reindex(idx)
        .fillna(0)
        .rename_axis("month")
        .reset_index()
    )

    return monthly


def sma_forecast(train, horizon, window=3):
    history = list(train)
    preds = []
    for _ in range(horizon):
        preds.append(np.mean(history[-window:]))
        history.append(preds[-1])
    return np.array(preds)


def ses_forecast(train, horizon):
    model = SimpleExpSmoothing(
        train,
        initialization_method="estimated"
    )
    fit = model.fit()
    return fit.forecast(horizon)


def evaluate_forecast(test_df, y_test, preds_dict):
    rows = []

    plt.figure(figsize=(12, 5))
    plt.plot(test_df["month"], y_test, label="Actual", linewidth=2)

    for name, preds in preds_dict.items():
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mape = mape_safe(y_test, preds)

        rows.append([name, mae, rmse, mape])
        plt.plot(test_df["month"], preds, label=name)

    plt.title("Monitoring Tren Volume Order AJB Cash")
    plt.xlabel("Month")
    plt.ylabel("Order Count")
    plt.legend()
    plt.grid(True)
    plt.show()

    result = pd.DataFrame(
        rows, columns=["Metode", "MAE", "RMSE", "MAPE (%)"]
    )

    print("\n=== Evaluasi Forecasting (Monitoring) ===")
    print(result)
    return result


def run_forecasting(monthly):
    split = int(len(monthly) * 0.8)
    train = monthly.iloc[:split]
    test = monthly.iloc[split:]

    y_train = train["order_count"].values
    y_test = test["order_count"].values

    preds_sma = sma_forecast(y_train, len(test), window=3)
    preds_ses = ses_forecast(y_train, len(test))

    evaluate_forecast(
        test,
        y_test,
        {
            "SMA (3)": preds_sma,
            "SES": preds_ses
        }
    )

# ======================================================
# SLA FEATURE ENGINEERING
# ======================================================
def prepare_sla_features(orders, stages, holidays):
    stage_agg = stages.groupby("order_id").agg(
        total_stages=("stage_name", "nunique")
    ).reset_index()

    df = orders.merge(stage_agg, on="order_id", how="left")

    df["submit_hour"] = df["submitted_at"].dt.hour
    df["submit_weekday"] = df["submitted_at"].dt.weekday
    df["submit_date"] = df["submitted_at"].dt.date
    df["is_holiday"] = df["submit_date"].isin(holidays.dt.date)

    daily_load = df.groupby("submit_date").agg(
        orders_same_day=("order_id", "count")
    ).reset_index()

    df = df.merge(daily_load, on="submit_date", how="left")

    df.fillna(0, inplace=True)

    features = [
        "service_type",
        "total_stages",
        "submit_hour",
        "submit_weekday",
        "is_holiday",
        "orders_same_day"
    ]

    return df, features

# ======================================================
# SLA MODELING & EVALUATION
# ======================================================
def evaluate_sla(y_test, preds, low=None, high=None):
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    print("\n=== SLA METRICS ===")
    print("MAE :", mae)
    print("RMSE:", rmse)

    # ============================
    # Actual vs Predicted Plot
    # ============================
    plt.figure(figsize=(7,6))
    plt.scatter(y_test, preds, alpha=0.7)
    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        linestyle="--"
    )
    plt.xlabel("Actual SLA (Hari)")
    plt.ylabel("Predicted SLA (Hari)")
    plt.title("Actual vs Predicted SLA")
    plt.grid(True)
    plt.show()

    # ============================
    # Residual Distribution
    # ============================
    residuals = y_test - preds

    plt.figure(figsize=(7,6))
    plt.hist(residuals, bins=15, edgecolor="black")
    plt.axvline(0, linestyle="--")
    plt.xlabel("Residual (Hari)")
    plt.ylabel("Frekuensi")
    plt.title("Distribusi Residual Prediksi SLA")
    plt.grid(True)
    plt.show()

    # ============================
    # Interval Coverage
    # ============================
    if low is not None and high is not None:
        coverage = np.mean((y_test >= low) & (y_test <= high))
        print("Interval Coverage:", coverage)

def train_sla_models(df, features):
    df = df.dropna(subset=["duration_days"])

    X = df[features]
    y = df["duration_days"]

    preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             ["service_type"])
        ],
        remainder="passthrough"
    )

    X_trans = preprocessor.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_trans, y, test_size=0.2, random_state=42
    )

    cb = CatBoostRegressor(
        iterations=400,
        learning_rate=0.05,
        depth=6,
        verbose=False,
        random_state=42
    )
    cb.fit(X_train, y_train)
    preds = cb.predict(X_test)

    gbr_l = GradientBoostingRegressor(loss="quantile", alpha=0.1)
    gbr_u = GradientBoostingRegressor(loss="quantile", alpha=0.9)

    gbr_l.fit(X_train, y_train)
    gbr_u.fit(X_train, y_train)

    evaluate_sla(
        y_test,
        preds,
        gbr_l.predict(X_test),
        gbr_u.predict(X_test)
    )

    joblib.dump(
        {
            "model": cb,
            "preprocessor": preprocessor,
            "features": features
        },
        os.path.join(MODELS_DIR, "sla_catboost.pkl")
    )

# ======================================================
# MAIN
# ======================================================
def main():
    print("Load data...")
    orders, stages, holidays = load_data()

    orders = clean_orders(orders)
    stages = clean_stages(stages)

    print("Forecasting volume order (monitoring)...")
    monthly = prepare_monthly_series(orders)
    run_forecasting(monthly)

    print("SLA modeling...")
    sla_df, sla_features = prepare_sla_features(
        orders, stages, holidays
    )
    train_sla_models(sla_df, sla_features)

    print("\nDONE. Pipeline selesai & konsisten dengan skripsi.")


if __name__ == "__main__":
    main()
