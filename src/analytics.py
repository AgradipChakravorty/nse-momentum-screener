from __future__ import annotations

import numpy as np
import pandas as pd


def calc_scaled_volatility(prices: pd.Series, window: int) -> float:
    """
    Calculate sample std (ddof=1) of daily returns over `window` observations
    and multiply by sqrt(N), where N is the number of return observations.
    """
    clean = pd.to_numeric(prices, errors="coerce").dropna()
    if len(clean) < window:
        return np.nan
    sub_prices = clean.iloc[-window:]
    daily_rets = sub_prices.pct_change().dropna()
    n_obs = len(daily_rets)
    if n_obs < 2:
        return np.nan
    sd = float(daily_rets.std(ddof=1))
    if pd.isna(sd) or sd <= 0:
        return np.nan
    return sd * float(np.sqrt(n_obs))


def calc_period_return(prices: pd.Series, days: int) -> float:
    """Return cumulative return over `days` trading bars (e.g. 22 for 1M, 64 for 3M)."""
    clean = pd.to_numeric(prices, errors="coerce").dropna()
    if len(clean) < days:
        return np.nan
    start_price = float(clean.iloc[-days])
    end_price = float(clean.iloc[-1])
    if start_price <= 0:
        return np.nan
    return (end_price - start_price) / start_price


def calc_cross_sectional_zscore(series: pd.Series) -> pd.Series:
    """
    Compute cross-sectional Z-score across stocks:
      z_i = (x_i - mean) / std  (ddof=1)
    Safely sets Z = 0.0 when std is NaN or 0.0, or when x_i is NaN.
    """
    vals = pd.to_numeric(series, errors="coerce")
    valid = vals.dropna()
    if len(valid) < 2:
        return pd.Series(0.0, index=series.index, dtype="float64")

    mu = float(valid.mean())
    sd = float(valid.std(ddof=1))
    if pd.isna(sd) or sd == 0.0:
        return pd.Series(0.0, index=series.index, dtype="float64")

    z = (vals - mu) / sd
    return z.fillna(0.0).astype("float64")


def piecewise_positivity(z: float | pd.Series) -> float | pd.Series:
    """
    Piecewise positivity score:
      - If z >= 0: 1 + z
      - If z < 0:  1 / (1 - z)
    """
    if isinstance(z, pd.Series):
        z_num = pd.to_numeric(z, errors="coerce").fillna(0.0)
        return np.where(z_num >= 0.0, 1.0 + z_num, 1.0 / (1.0 - z_num))
    if pd.isna(z):
        return 1.0
    return (1.0 + float(z)) if float(z) >= 0.0 else (1.0 / (1.0 - float(z)))


def compute_screener_metrics(df: pd.DataFrame, risk_free_annual: float = 0.065) -> pd.DataFrame:
    """
    Compute risk-adjusted returns, cross-sectional Z-scores, average Z,
    and piecewise positivity scores across all filtered stocks.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    rf_1m = risk_free_annual * (22.0 / 252.0)
    rf_3m = risk_free_annual * (64.0 / 252.0)

    out["risk_adj_1m"] = np.where(
        out["vol_1m"].notna() & (out["vol_1m"] > 0),
        (out["ret_1m"] - rf_1m) / out["vol_1m"],
        np.nan,
    )
    out["risk_adj_3m"] = np.where(
        out["vol_3m"].notna() & (out["vol_3m"] > 0),
        (out["ret_3m"] - rf_3m) / out["vol_3m"],
        np.nan,
    )

    out["z_1m"] = calc_cross_sectional_zscore(out["risk_adj_1m"])
    out["z_3m"] = calc_cross_sectional_zscore(out["risk_adj_3m"])
    out["z_avg"] = (out["z_1m"] + out["z_3m"]) / 2.0

    out["pos_1m"] = piecewise_positivity(out["z_1m"])
    out["pos_3m"] = piecewise_positivity(out["z_3m"])
    out["pos_avg"] = (out["pos_1m"] + out["pos_3m"]) / 2.0

    out = out.sort_values(by=["z_avg", "pos_avg", "ret_3m"], ascending=[False, False, False]).reset_index(drop=True)
    out["raw_rank"] = np.arange(1, len(out) + 1)
    return out
