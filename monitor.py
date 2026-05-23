import os
import sys
import subprocess
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

# Load environment variables from .env file
load_dotenv()

print("[1] Extracting baseline training data from PostgreSQL...")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "postgres")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "password")

conn = psycopg2.connect(
    dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD, host=DB_HOST, port=DB_PORT
)
training_df = pd.read_sql("SELECT * FROM credit.card_defaults LIMIT 5000", conn)
conn.close()

print("[2] Simulating incoming production traffic payload...")
production_df = training_df.copy()

# Simulating data drift on key repayment features (customers lagging by 2 months)
pay_cols = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
for col in pay_cols:
    if col in production_df.columns:
        production_df[col] = production_df[col] + 2

print("[3] Running Evidently AI Statistical Drift Analysis...")
drift_analysis_report = Report(metrics=[DataDriftPreset()])
drift_analysis_report.run(reference_data=training_df, current_data=production_df)
drift_analysis_report.save_html("data_drift_report.html")

# 4. Extract programmatic metrics to make a decision
report_dict = drift_analysis_report.as_dict()
# Extract the ratio of features that have drifted
drift_share = report_dict["metrics"][0]["result"]["share_of_drifted_columns"]

print(f"\nMonitoring Telemetry Results:")
print(f"   -> Share of drifted features: {drift_share:.2%}")

DRIFT_THRESHOLD = 0.20  # 30% tolerance limit

# 5. Conditional Retraining Trigger (The Core MLOps Feedback Loop)
if drift_share > DRIFT_THRESHOLD:
    print(f"ALERT: Drift share ({drift_share:.2%}) exceeds threshold ({DRIFT_THRESHOLD:.2%})!")
    print("Automatically launching Step 1 Hyperparameter Optimization Loop (train.py)...")
    
    # Run train.py programmatically using the current Python executable
    result = subprocess.run([sys.executable, "train.py"], capture_output=True, text=True)
    
    if result.returncode == 0:
        print("\nSuccess! Champion model retrained and updated seamlessly via monitoring loop.")
    else:
        print("\nRetraining loop failed. Error log:")
        print(result.stderr)
else:
    print("System Healthy: Statistical deviations fall within normal operating bounds.")