from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Dict, Optional
import pandas as pd

from src.analytics import compute_screener_metrics
from src.data_fetcher import fetch_filtered_stocks_data, fetch_nse_filtered_universe
from src.database import get_connection, get_meta, init_db, set_meta


def _load_existing_state() -> Dict[str, Dict]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT symbol, peak_price, in_top_30, final_rank FROM stock_metrics"
        ).fetchall()
    return {r["symbol"]: dict(r) for r in rows}


def _apply_top30_drawdown_replacement(df: pd.DataFrame, prev_state: Dict[str, Dict]) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    out = df.copy()
    peaks = []
    dropped_flags = []
    notes = []

    for _, row in out.iterrows():
        sym = row["symbol"]
        price = float(row["last_price"])
        prev_peak = prev_state.get(sym, {}).get("peak_price")
        if prev_peak is not None and pd.notna(prev_peak):
            peak = max(float(prev_peak), price)
        else:
            peak = price

        is_dropped_50 = (peak > 0) and (price <= 0.50 * peak)
        peaks.append(peak)
        dropped_flags.append(1 if is_dropped_50 else 0)
        notes.append("Drawdown >=50% from peak" if is_dropped_50 else "Active")

    out["peak_price"] = peaks
    out["dropped_50pct"] = dropped_flags
    out["status_note"] = notes

    top_30_df = out.head(30).copy()
    reserve_df = out.iloc[30:].copy()

    surviving_top_30 = []
    replaced_rows = []
    for _, r in top_30_df.iterrows():
        if int(r["dropped_50pct"]) == 1:
            r = r.copy()
            r["status_note"] = "Replaced (fell >=50% from peak)"
            replaced_rows.append(r)
        else:
            surviving_top_30.append(r)

    needed = 30 - len(surviving_top_30)
    replacements = []
    if needed > 0 and not reserve_df.empty:
        for _, r in reserve_df.head(needed).iterrows():
            r = r.copy()
            r["status_note"] = "Promoted into Top 30 (50% drop replacement)"
            replacements.append(r)

    remaining_reserve = reserve_df.iloc[needed:] if needed > 0 else reserve_df

    final_ordered = (
        surviving_top_30
        + replacements
        + [r for _, r in remaining_reserve.iterrows()]
        + replaced_rows
    )

    final_df = pd.DataFrame(final_ordered).reset_index(drop=True)
    final_df["final_rank"] = range(1, len(final_df) + 1)
    final_df["in_top_30"] = [1 if idx < 30 else 0 for idx in range(len(final_df))]
    return final_df


def run_market_pipeline(
    risk_free_annual: float = 0.065,
    universe_limit: Optional[int] = None,
    force: bool = False,
    max_workers: int = 8,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    init_db()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    current_month = datetime.now(timezone.utc).strftime("%Y-%m")

    prev_state = _load_existing_state()
    universe_df = fetch_nse_filtered_universe(limit=universe_limit)
    raw_stocks = fetch_filtered_stocks_data(
        universe_df,
        max_workers=max_workers,
        progress_callback=progress_callback,
    )

    if not raw_stocks:
        return {
            "status": "no_data",
            "fetched_count": 0,
            "updated_at": now_utc,
            "month_key": current_month,
        }

    metrics_df = compute_screener_metrics(pd.DataFrame(raw_stocks), risk_free_annual=risk_free_annual)
    ranked_df = _apply_top30_drawdown_replacement(metrics_df, prev_state)
    ranked_df["updated_at"] = now_utc

    cols = [
        "symbol",
        "company_name",
        "series",
        "market_cap_inr",
        "market_cap_cr",
        "last_price",
        "peak_price",
        "trading_days",
        "ret_1m",
        "ret_3m",
        "vol_1m",
        "vol_3m",
        "risk_adj_1m",
        "risk_adj_3m",
        "z_1m",
        "z_3m",
        "z_avg",
        "pos_1m",
        "pos_3m",
        "pos_avg",
        "raw_rank",
        "final_rank",
        "in_top_30",
        "dropped_50pct",
        "status_note",
        "updated_at",
    ]

    with get_connection() as conn:
        conn.execute("DELETE FROM stock_metrics")
        placeholders = ",".join(["?"] * len(cols))
        sql = f"INSERT INTO stock_metrics ({','.join(cols)}) VALUES ({placeholders})"
        rows_to_insert = [tuple(rec[c] for c in cols) for rec in ranked_df.to_dict(orient="records")]
        conn.executemany(sql, rows_to_insert)

    set_meta("last_monthly_run", current_month)
    set_meta("last_refresh_utc", now_utc)
    if force:
        set_meta("last_force_refresh_utc", now_utc)

    return {
        "status": "ok",
        "fetched_count": len(ranked_df),
        "top30_count": int(ranked_df["in_top_30"].sum()),
        "replaced_count": int(ranked_df["status_note"].str.contains("Promoted into Top 30").sum()),
        "updated_at": now_utc,
        "month_key": current_month,
    }


def ensure_monthly_or_initial_sync(
    risk_free_annual: float = 0.065,
    max_workers: int = 8,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    init_db()
    current_month = datetime.now(timezone.utc).strftime("%Y-%m")
    last_month = get_meta("last_monthly_run")

    with get_connection() as conn:
        count = conn.execute("SELECT COUNT(*) AS cnt FROM stock_metrics").fetchone()["cnt"]

    if count == 0 or last_month != current_month:
        return run_market_pipeline(
            risk_free_annual=risk_free_annual,
            force=False,
            max_workers=max_workers,
            progress_callback=progress_callback,
        )

    return {
        "status": "cached_current_month",
        "fetched_count": count,
        "month_key": current_month,
        "updated_at": get_meta("last_refresh_utc") or "N/A",
    }
