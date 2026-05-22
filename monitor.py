import os
import joblib
import pandas as pd
from dotenv import load_dotenv
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset
from evidently.pipeline.column_mapping import ColumnMapping
import psycopg2

load_dotenv()

DB_HOST     = os.getenv("DB_HOST")
DB_PORT     = os.getenv("DB_PORT")
DB_NAME     = os.getenv("DB_NAME")
DB_USER     = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")

# Load the trained model to generate predictions
model = joblib.load("xgboost_model.joblib")
expected_features = model.feature_names_in_


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Replicate the exact same feature engineering from train.py."""
    df = df.drop(columns=["id"], errors="ignore")

    pay_cols     = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
    bill_cols    = ["bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6"]
    pay_amt_cols = ["pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6"]

    df["max_delay"]          = df[pay_cols].max(axis=1)
    df["total_delay_months"] = df[pay_cols].clip(lower=0).sum(axis=1)
    df["times_late"]         = (df[pay_cols] > 0).sum(axis=1)
    df["avg_bill_amt"]       = df[bill_cols].mean(axis=1)
    df["util_ratio"]         = df["avg_bill_amt"] / (df["limit_bal"] + 1)
    df["avg_pay_amt"]        = df[pay_amt_cols].mean(axis=1)
    df["pay_to_bill_ratio"]  = df["avg_pay_amt"] / (df["avg_bill_amt"].abs() + 1)
    df["bill_trend"]         = df["bill_amt1"] - df["bill_amt6"]
    df["repay_gap"]          = df["bill_amt1"] - df["pay_amt1"]

    return df


print("[1] Extracting baseline training data from PostgreSQL...")
conn = psycopg2.connect(
    dbname=DB_NAME,
    user=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT
)
training_df = pd.read_sql("SELECT * FROM credit.card_defaults LIMIT 5000", conn)

print("[2] Simulating incoming production traffic payload...")
production_df = training_df.copy()

# We shift pay_0 to simulate customers paying 2 months later than usual
# This guarantees a clear statistical drift signature for Evidently AI to detect!
if "pay_0" in production_df.columns:
    production_df["pay_0"] = production_df["pay_0"] + 2
elif "PAY_0" in production_df.columns:
    production_df["PAY_0"] = production_df["PAY_0"] + 2
else:
    first_col = production_df.select_dtypes(include=['number']).columns[0]
    production_df[first_col] = production_df[first_col] + 2

# Apply the same feature engineering used during training
training_df   = build_features(training_df)
production_df = build_features(production_df)

# 1. Prepare your reference data (add predictions to your training data)
training_df.rename(columns={"default_payment": "target"}, inplace=True)
training_df['prediction'] = model.predict(training_df[expected_features])

# 2. Prepare your production batch data (add predictions to production traffic)
production_df.rename(columns={"default_payment": "target"}, inplace=True)
production_df['prediction'] = model.predict(production_df[expected_features])

print("[3] Running Evidently AI Data Drift & Model Performance Analysis...")
# Run a combined report tracking inputs AND model output degradation
column_mapping = ColumnMapping(target="target", prediction="prediction")

drift_analysis_report = Report(metrics=[
    DataDriftPreset(),
    ClassificationPreset()  # Tracks Model Drift, F1-Score, Precision/Recall degradation
])

drift_analysis_report.run(
    reference_data=training_df,
    current_data=production_df,
    column_mapping=column_mapping
)

# Save the report as a beautiful interactive HTML dashboard
drift_analysis_report.save_html("data_drift_report.html")
print("Success! Generated production telemetry profile: data_drift_report.html")
conn.close()