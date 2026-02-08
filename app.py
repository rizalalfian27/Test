from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib
from datetime import datetime
import os

# =====================================================
# APP CONFIG
# =====================================================


app = FastAPI(title="PPAT Notaris ML API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # ⚠️ DEVELOPMENT ONLY
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



MODEL_DIR = "models/"
DATA_DIR = "data/"

# =====================================================
# LOAD MODELS
# =====================================================

forecast_bundle = joblib.load(
    os.path.join(MODEL_DIR, "gbr_forecast_monthly.pkl")
)
forecast_model = forecast_bundle["model"]
forecast_features = forecast_bundle["features"]

sla_bundle = joblib.load(
    os.path.join(MODEL_DIR, "catboost_sla.pkl")
)
sla_model = sla_bundle["model"]
sla_preprocessor = sla_bundle["preprocessor"]
sla_features = sla_bundle["features"]

# =====================================================
# LOAD DATA (FOR LAG FEATURES)
# =====================================================

orders = pd.read_csv(
    os.path.join(DATA_DIR, "orders.csv"),
    parse_dates=["submitted_at"]
)

# =====================================================
# UTILITY FUNCTIONS
# =====================================================

def prepare_next_month_features():
    """
    Generate feature dataframe for next-month forecasting
    """
    df = orders.copy()
    df["month"] = df["submitted_at"].dt.to_period("M").dt.to_timestamp()

    monthly = (
        df.groupby("month")
        .agg(order_count=("order_id", "count"))
        .reset_index()
        .sort_values("month")
    )

    last = monthly.iloc[-1]
    next_month = last["month"] + pd.offsets.MonthBegin(1)

    features = {
        "year": next_month.year,
        "month_num": next_month.month,
        "lag_1": last["order_count"],
        "lag_3": monthly["order_count"].tail(3).mean(),
        "lag_6": monthly["order_count"].tail(6).mean(),
        "lag_12": monthly["order_count"].tail(12).mean(),
        "ma_3": monthly["order_count"].tail(3).mean(),
        "ma_6": monthly["order_count"].tail(6).mean(),
    }

    return pd.DataFrame([features]), next_month.strftime("%Y-%m")

# =====================================================
# REQUEST SCHEMAS
# =====================================================

class SLA_AJB_Request(BaseModel):
    total_sertifikat: int

# =====================================================
# ROUTES
# =====================================================

@app.get("/")
def home():
    return {
        "status": "ok",
        "service": "PPAT Notaris ML API",
        "endpoints": [
            "/forecast/next-month",
            "/sla/ajb"
        ]
    }

# =====================================================
# 1️⃣ FORECAST ORDER BULAN DEPAN
# =====================================================

@app.get("/forecast/next-month")
def forecast_next_month():
    try:
        X, month_label = prepare_next_month_features()
        pred = float(forecast_model.predict(X)[0])

        return {
            "status": "success",
            "month": month_label,
            "predicted_order": int(round(pred))
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}

# =====================================================
# 2️⃣ SLA AJB (SIMPLE INPUT)
# =====================================================

@app.post("/sla/ajb")
def predict_sla_ajb(req: SLA_AJB_Request):
    try:
        now = datetime.now()

        # === DEFAULT AJB HISTORICAL VALUES ===
        df = pd.DataFrame([{
            "service_type": "AJB",
            "documents_count": req.total_sertifikat,
            "revisions_count": 1,
            "total_stages": 6,
            "avg_stage_hours": 10,
            "max_stage_hours": 18,
            "missing_stage_count": 0,
            "submit_hour": 9,
            "submit_weekday": now.weekday(),
            "is_holiday": 0,
            "orders_same_day": 8,
            "staff_mean_duration": 4
        }])

        X = sla_preprocessor.transform(df)
        sla_days = float(sla_model.predict(X)[0])

        return {
            "status": "success",
            "service_type": "AJB",
            "total_sertifikat": req.total_sertifikat,
            "estimated_sla_days": round(sla_days, 2)
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}

# for running
# pip install fastapi uvicorn pandas scikit-learn joblib catboost xgboost
# uvicorn app:app --reload

# open http://127.0.0.1:8000/docs
