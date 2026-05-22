"""
train.py
Pulls credit default data from PostgreSQL, engineers features,
trains an XGBoost classifier, and prints a full evaluation report.
Credentials are read from a .env file in the same directory.

Install: pip install psycopg2-binary pandas sqlalchemy scikit-learn xgboost python-dotenv wandb
"""

import os
import joblib
import warnings
warnings.filterwarnings("ignore")

import wandb
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier

load_dotenv()

DB_HOST     = os.getenv("DB_HOST")
DB_PORT     = os.getenv("DB_PORT")
DB_NAME     = os.getenv("DB_NAME")
DB_USER     = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")

SCHEMA   = "credit"
TABLE    = "card_defaults"
CV_FOLDS = 5

config = {
    "n_estimators":     500,
    "max_depth":        5,
    "learning_rate":    0.04,
    "subsample":        0.8,
    "colsample_bytree": 0.75,
    "min_child_weight": 10,
    "gamma":            1.5,
    "reg_alpha":        0.1,
    "reg_lambda":       1.5,
    "scale_pos_weight": 3.5,
    "test_size":        0.20,
    "random_state":     42,
    "cv_folds":         CV_FOLDS,
}

wandb.init(
    project="Atlas-MLOps",
    name="xgboost-baseline",
    config=config,
)


def fetch_data() -> pd.DataFrame:
    url    = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    engine = create_engine(url)
    with engine.connect() as conn:
        df = pd.read_sql(text(f"SELECT * FROM {SCHEMA}.{TABLE}"), conn)
    print(f"Fetched {df.shape[0]} rows, {df.shape[1]} columns.")
    return df


def build_features(df: pd.DataFrame):
    df = df.drop(columns=["id"])

    pay_cols     = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
    bill_cols    = ["bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6"]
    pay_amt_cols = ["pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6"]

    df["max_delay"]         = df[pay_cols].max(axis=1)
    df["total_delay_months"]= df[pay_cols].clip(lower=0).sum(axis=1)
    df["times_late"]        = (df[pay_cols] > 0).sum(axis=1)
    df["avg_bill_amt"]      = df[bill_cols].mean(axis=1)
    df["util_ratio"]        = df["avg_bill_amt"] / (df["limit_bal"] + 1)
    df["avg_pay_amt"]       = df[pay_amt_cols].mean(axis=1)
    df["pay_to_bill_ratio"] = df["avg_pay_amt"] / (df["avg_bill_amt"].abs() + 1)
    df["bill_trend"]        = df["bill_amt1"] - df["bill_amt6"]
    df["repay_gap"]         = df["bill_amt1"] - df["pay_amt1"]

    target   = df["default_payment"]
    features = df.drop(columns=["default_payment"])
    return features, target


def build_pipeline() -> Pipeline:
    model = XGBClassifier(
        n_estimators      = wandb.config.n_estimators,
        max_depth         = wandb.config.max_depth,
        learning_rate     = wandb.config.learning_rate,
        subsample         = wandb.config.subsample,
        colsample_bytree  = wandb.config.colsample_bytree,
        min_child_weight  = wandb.config.min_child_weight,
        gamma             = wandb.config.gamma,
        reg_alpha         = wandb.config.reg_alpha,
        reg_lambda        = wandb.config.reg_lambda,
        scale_pos_weight  = wandb.config.scale_pos_weight,
        use_label_encoder = False,
        eval_metric       = "logloss",
        random_state      = wandb.config.random_state,
        n_jobs            = -1,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  model),
    ])


def print_evaluation(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    cm     = confusion_matrix(y_test, y_pred)

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print("\n" + "=" * 55)
    print("  HOLD-OUT TEST RESULTS  (80/20 split)")
    print("=" * 55)
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"\n  Confusion Matrix")
    print(f"                   Pred: No Def   Pred: Default")
    print(f"  Actual: No Def   {cm[0][0]:>10}   {cm[0][1]:>12}")
    print(f"  Actual: Default  {cm[1][0]:>10}   {cm[1][1]:>12}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No Default', 'Default'])}")
    print("=" * 55)
    return acc, auc


def print_cv(pipeline, X, y) -> None:
    cv  = StratifiedKFold(n_splits=wandb.config.cv_folds, shuffle=True, random_state=wandb.config.random_state)
    acc = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    auc = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc",  n_jobs=-1)

    print(f"\n  {wandb.config.cv_folds}-FOLD CROSS-VALIDATION")
    print("=" * 55)
    print(f"  Accuracy : {acc.mean():.4f}  ± {acc.std():.4f}")
    print(f"  ROC-AUC  : {auc.mean():.4f}  ± {auc.std():.4f}")
    print("=" * 55)
    return acc.mean(), auc.mean()


def print_feature_importance(pipeline, feature_names: list, top_n: int = 10) -> None:
    importances = pipeline.named_steps["model"].feature_importances_
    ranked = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)

    print(f"\n  TOP {top_n} FEATURES BY IMPORTANCE")
    print("=" * 55)
    for name, score in ranked[:top_n]:
        bar = "#" * int(score * 300)
        print(f"  {name:<25} {score:.4f}  {bar}")
    print("=" * 55)


def main():
    print("\n[1] Fetching data from PostgreSQL...")
    df = fetch_data()

    print("\n[2] Engineering features...")
    X, y = build_features(df)
    print(f"  Features : {X.shape[1]}")
    print(f"  Target   : {y.value_counts().to_dict()}")

    print("\n[3] Train / test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=wandb.config.test_size,
        stratify=y,
        random_state=wandb.config.random_state,
    )
    print(f"  Train: {len(X_train)}  |  Test: {len(X_test)}")

    print("\n[4] Training XGBoost pipeline...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("  Training complete.")

    # Save the trained pipeline model to a file
    joblib.dump(pipeline, "xgboost_model.joblib")
    print("  Saved model artifact to xgboost_model.joblib")

    print("\n[5] Hold-out evaluation...")
    holdout_acc, holdout_auc = print_evaluation(pipeline, X_test, y_test)

    print("\n[6] Cross-validation...")
    cv_acc, cv_auc = print_cv(build_pipeline(), X, y)

    print("\n[7] Feature importance...")
    print_feature_importance(pipeline, list(X.columns))

    wandb.log({
        "holdout_accuracy":  holdout_acc,
        "holdout_roc_auc":   holdout_auc,
        "cv_accuracy_mean":  cv_acc,
        "cv_roc_auc_mean":   cv_auc,
    })

    wandb.finish()
    print("\nDone.")


if __name__ == "__main__":
    main()