"""Feature engineering: SQL window functions (DuckDB) + light Python transforms."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import config


def load_sql(label_delay_days: int = config.LABEL_DELAY_DAYS) -> str:
    sql = (config.SQL_DIR / "feature_engineering.sql").read_text()
    return sql.replace("{label_delay_days}", str(int(label_delay_days)))


def sql_features(source: str | Path | pd.DataFrame,
                 label_delay_days: int = config.LABEL_DELAY_DAYS) -> pd.DataFrame:
    """Run sql/feature_engineering.sql against a CSV path or a DataFrame."""
    con = duckdb.connect()
    if isinstance(source, pd.DataFrame):
        con.register("transactions", source)
    else:
        rel = con.read_csv(str(source), header=True)
        con.register("transactions", rel)
    df = con.execute(load_sql(label_delay_days)).df()
    con.close()
    return df


def add_python_features(df: pd.DataFrame) -> pd.DataFrame:
    """Log transforms, flags and one-hot categories on top of the SQL output."""
    out = df.copy()
    out["amt_log"] = np.log1p(out["amt"])
    out["is_night"] = ((out["hour"] >= 22) | (out["hour"] <= 3)).astype(int)
    out["city_pop_log"] = np.log1p(out["city_pop"])
    out["gender_m"] = (out["gender"] == "M").astype(int)
    out["secs_since_last_tx_log"] = np.log1p(out["secs_since_last_tx"].clip(lower=0))
    out["card_amt_24h_log"] = np.log1p(out["card_amt_24h"])
    out["card_n_prior_log"] = np.log1p(out["card_n_prior"])
    out["merchant_tx_prior_log"] = np.log1p(out["merchant_tx_prior"])
    for c in config.CATEGORIES:
        out[f"cat_{c}"] = (out["category"] == c).astype(int)
    return out


def build_features(source: str | Path | pd.DataFrame = config.DEFAULT_DATA,
                   cache: bool = True) -> pd.DataFrame:
    """Full feature table, cached to data/processed/features.parquet."""
    cache_path = config.DATA_PROCESSED / "features.parquet"
    if cache and not isinstance(source, pd.DataFrame) and cache_path.exists() \
            and cache_path.stat().st_mtime > Path(source).stat().st_mtime:
        return pd.read_parquet(cache_path)
    df = add_python_features(sql_features(source))
    if cache and not isinstance(source, pd.DataFrame):
        config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    return df


def time_split(df: pd.DataFrame, holdout_fraction: float = config.HOLDOUT_FRACTION):
    """Chronological split: earliest rows -> development (CV), latest -> hold-out."""
    df = df.sort_values("ts").reset_index(drop=True)
    cut = df["ts"].quantile(1 - holdout_fraction)
    return df[df["ts"] < cut].reset_index(drop=True), df[df["ts"] >= cut].reset_index(drop=True)


def xy(df: pd.DataFrame):
    return df[config.FEATURES].astype(float).values, df[config.TARGET].astype(int).values
