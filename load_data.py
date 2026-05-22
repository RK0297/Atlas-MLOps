"""
load_data.py
Downloads UCI Credit Card Default dataset and loads it into PostgreSQL.
Credentials and URL are read from a .env file in the same directory.

Install: pip install psycopg2-binary pandas sqlalchemy openpyxl python-dotenv
"""

import io
import os
import urllib.request

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

DB_HOST     = os.getenv("DB_HOST")
DB_PORT     = os.getenv("DB_PORT")
DB_NAME     = os.getenv("DB_NAME")
DB_USER     = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DATA_URL    = os.getenv("DATASET_URL")

SCHEMA = "credit"
TABLE  = "card_defaults"


def download() -> pd.DataFrame:
    print(f"Downloading from:\n  {DATA_URL}")
    with urllib.request.urlopen(DATA_URL) as r:
        raw = r.read()
    df = pd.read_excel(io.BytesIO(raw), header=1)
    print(f"Downloaded: {df.shape[0]} rows, {df.shape[1]} columns.")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace(r"[^a-z0-9_]", "", regex=True)
    )
    df.rename(columns={"default_payment_next_month": "default_payment"}, inplace=True)
    df.dropna(inplace=True)

    amt_cols = [c for c in df.columns if "amt" in c or "bal" in c]
    int_cols = [c for c in df.select_dtypes("float").columns if c not in amt_cols]
    df = df.astype({col: "int64" for col in int_cols})

    print(f"After cleaning: {df.shape[0]} rows.")
    print(f"Target distribution:\n{df['default_payment'].value_counts()}")
    return df


def load(df: pd.DataFrame) -> None:
    url    = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    engine = create_engine(url)

    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE TABLE {SCHEMA}.{TABLE}"))

    df.to_sql(
        name=TABLE, con=engine, schema=SCHEMA,
        if_exists="append", index=False,
        method="multi", chunksize=500,
    )

    with engine.connect() as conn:
        n = conn.execute(text(f"SELECT COUNT(*) FROM {SCHEMA}.{TABLE}")).scalar()
    print(f"Loaded {n} rows into {SCHEMA}.{TABLE}.")


if __name__ == "__main__":
    df = download()
    df = clean(df)
    load(df)
    print("Done.")