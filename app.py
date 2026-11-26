from __future__ import annotations

from datetime import datetime, timezone
import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import compute_screener_metrics
from src.database import get_connection, get_meta, init_db
from src.fetch_full_market import ensure_monthly_or_initial_sync, run_market_pipeline

st.set_page_config(
    page_title="NSE Momentum Screener (₹20k–₹35k Cr)",
    page_icon="📈",
    layout="wide",
)


def load_stored_metrics() -> pd.DataFrame:
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM stock_metrics ORDER BY final_rank ASC").fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def main() -> None:
    st.title("NSE Momentum Screener — ₹20,000 Cr to ₹35,000 Cr")
    st.caption(
        "Filtered for EQ & BE series (excluding REIT, INVIT, NIFTY), >=250 trading days, "
        "risk-adjusted 1M/3M returns, cross-sectional Z-scores, and Top-30 >=50% drawdown replacement."
    )

    with st.sidebar:
        st.header("Controls & Parameters")
        rf_pct = st.number_input(
            "Annual Risk-Free Rate (%)",
            min_value=0.0,
            max_value=20.0,
            value=6.5,
            step=0.25,
        )
        risk_free_annual = rf_pct / 100.0

        universe_cap = st.selectbox(
            "NSE Candidate Cap (for quick testing / full run)",
            options=[100, 250, 500, None],
            format_func=lambda x: "Full NSE Universe" if x is None else f"First {x} NSE equities",
            index=0,
        )

        max_workers = st.slider(
            "Worker Threads",
            min_value=4,
            max_value=16,
            value=8,
            step=2,
        )

        view_mode = st.radio(
            "Ranking View",
            options=["Top 30 Active", "All Filtered Stocks"],
            index=0,
        )

        search_query = (
            st.text_input("Search Symbol or Company", placeholder="e.g. TATACOMM or BANK")
            .strip()
            .upper()
        )

        refresh_clicked = st.button("Refresh Latest Market Data", type="primary", use_container_width=True)

    if refresh_clicked:
        progress_bar = st.progress(0, text="Scanning NSE candidates...")

        def on_progress(done: int, total: int) -> None:
            pct = min(1.0, done / max(total, 1))
            progress_bar.progress(pct, text=f"Processed {done}/{total} NSE candidates...")

        summary = run_market_pipeline(
            risk_free_annual=risk_free_annual,
            universe_limit=universe_cap,
            force=True,
            max_workers=max_workers,
            progress_callback=on_progress,
        )
        progress_bar.empty()
        st.success(
            f"Updated {summary.get('fetched_count', 0)} stocks at {summary.get('updated_at', '')} "
            f"(Top-30 replacements: {summary.get('replaced_count', 0)})."
        )
    else:
        with st.spinner("Checking monthly schedule and loading database..."):
            ensure_monthly_or_initial_sync(
                risk_free_annual=risk_free_annual,
                max_workers=max_workers,
            )

    df = load_stored_metrics()
    if df.empty:
        st.warning(
            "No stocks currently match the ₹20,000 Cr–₹35,000 Cr filter with >=250 trading days, "
            "or network/rate limits returned empty data. Click **Refresh Latest Market Data** to retry."
        )
        return

    recalc_df = compute_screener_metrics(df, risk_free_annual=risk_free_annual)
    for col in ["final_rank", "in_top_30", "peak_price", "dropped_50pct", "status_note"]:
        if col in df.columns:
            recalc_df[col] = df[col].values
    recalc_df = recalc_df.sort_values("final_rank").reset_index(drop=True)

    # Expose 1M and 3M SD columns cleanly for display while keeping internal calculations intact
    recalc_df["sd_1m"] = recalc_df["vol_1m"]
    recalc_df["sd_3m"] = recalc_df["vol_3m"]

    current_month = datetime.now(timezone.utc).strftime("%Y-%m")
    last_month = get_meta("last_monthly_run") or current_month
    last_refresh = get_meta("last_refresh_utc") or "N/A"
    top30_df = recalc_df[recalc_df["in_top_30"] == 1]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filtered Universe", len(recalc_df))
    c2.metric("Active Top 30", len(top30_df))
    c3.metric("Monthly Cycle", f"{last_month}")
    c4.metric("Last DB Sync (UTC)", last_refresh)

    display_df = top30_df if view_mode == "Top 30 Active" else recalc_df
    if search_query:
        mask = (
            display_df["symbol"].str.upper().str.contains(search_query, na=False)
            | display_df["company_name"].str.upper().str.contains(search_query, na=False)
        )
        display_df = display_df[mask]

    chart_df = display_df.head(20)
    if not chart_df.empty:
        fig = px.bar(
            chart_df,
            x="symbol",
            y="z_avg",
            color="z_avg",
            hover_data=["company_name", "market_cap_cr", "ret_1m", "ret_3m", "sd_1m", "sd_3m", "status_note"],
            labels={"symbol": "NSE Symbol", "z_avg": "Average Z-Score"},
            title="Momentum Leaders — Average Cross-Sectional Z-Score",
        )
        fig.update_layout(xaxis_tickangle=-45, height=380)
        st.plotly_chart(fig, use_container_width=True)

    # Excludes peak_price, vol_1m, vol_3m, and positivity score columns (pos_avg/pos_1m/pos_3m)
    table_cols = [
        "final_rank",
        "symbol",
        "company_name",
        "series",
        "market_cap_cr",
        "last_price",
        "ret_1m",
        "ret_3m",
        "sd_1m",
        "sd_3m",
        "risk_adj_1m",
        "risk_adj_3m",
        "z_1m",
        "z_3m",
        "z_avg",
        "status_note",
    ]
    available_cols = [c for c in table_cols if c in display_df.columns]
    formatted = display_df[available_cols].copy()

    for pct_col in ["ret_1m", "ret_3m", "sd_1m", "sd_3m"]:
        if pct_col in formatted.columns:
            formatted[pct_col] = (pd.to_numeric(formatted[pct_col], errors="coerce") * 100.0).round(2)

    for num_col in ["market_cap_cr", "last_price", "risk_adj_1m", "risk_adj_3m", "z_1m", "z_3m", "z_avg"]:
        if num_col in formatted.columns:
            formatted[num_col] = pd.to_numeric(formatted[num_col], errors="coerce").round(3)

    st.dataframe(formatted, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
