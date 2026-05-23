import os
import joblib
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import xgboost as xgb
import psycopg2
import wandb
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

# Load environment variables from .env file
load_dotenv()

DB_HOST     = os.getenv("DB_HOST", "localhost")
DB_PORT     = os.getenv("DB_PORT", "5432")
DB_NAME     = os.getenv("DB_NAME", "postgres")
DB_USER     = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "password")

# 1. Fetch data from PostgreSQL
print("[1] Fetching data from PostgreSQL...")
conn = psycopg2.connect(
    dbname=DB_NAME,
    user=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT
)
df = pd.read_sql("SELECT * FROM credit.card_defaults", conn)
conn.close()

# 2. Feature Engineering
print("[2] Engineering features...")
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

y = df["default_payment"]
X = df.drop(columns=["default_payment"])

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# 4. Define the Hyperparameter Grid Search space
hyperparameter_grid = {
    'max_depth': [3, 5, 7],
    'n_estimators': [50, 100, 150],
    'learning_rate': [0.01, 0.1, 0.2]
}

best_roc_auc = 0.0
best_model = None

print("[3] Starting Automated Hyperparameter Optimization Sweep...")

# 5. Execution Sweep Loop
for depth in hyperparameter_grid['max_depth']:
    for estimators in hyperparameter_grid['n_estimators']:
        for lr in hyperparameter_grid['learning_rate']:
            
            # Initialize a nested W&B run for this specific combination
            run_name = f"xgb-depth{depth}-est{estimators}-lr{lr}"
            run = wandb.init(
                project="Atlas-MLOps", 
                name=run_name, 
                config={"max_depth": depth, "n_estimators": estimators, "learning_rate": lr},
                reinit=True
            )
            
            # Initialize the candidate classifier
            classifier = xgb.XGBClassifier(
                max_depth=depth,
                n_estimators=estimators,
                learning_rate=lr,
                random_state=42,
                eval_metric="logloss"
            )
            
            # Wrap standard scaling and XGBoost model in a Pipeline
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("model",  classifier),
            ])
            
            # Train the candidate pipeline
            model.fit(X_train, y_train)
            
            # Evaluate performance metrics
            preds = model.predict(X_test)
            probs = model.predict_proba(X_test)[:, 1]
            
            acc = accuracy_score(y_test, preds)
            roc_auc = roc_auc_score(y_test, probs)
            
            # Log metrics to the active Weights & Biases tracker panel
            wandb.log({"accuracy": acc, "roc_auc": roc_auc})
            print(f"  Run Complete: {run_name} | ROC-AUC: {roc_auc:.4f}")
            
            # Track the overall absolute champion model
            if roc_auc > best_roc_auc:
                best_roc_auc = roc_auc
                best_model = model
                
            run.finish()

# 6. Save the absolute champion artifact
if best_model is not None:
    joblib.dump(best_model, "xgboost_model.joblib")
    print(f"\nOptimization Complete! Saved best champion model pipeline (ROC-AUC: {best_roc_auc:.4f})")