# AI-Stock3.py
# Strategic Stock Health Index — pandas 3.0 safe (no chained assignment, no GroupBy.apply deprecation)
# Run: streamlit run AI-Stock3.py

import math
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Strategic Stock Health Index (v3)", layout="wide")
st.title("Strategic Stock Health Index (v3)")
st.caption(
    "Upload your CSV or use demo data. "
    "Required: product_id, date, price, quantity. Optional: unit_cost, lead_time_days"
)

# -------------------------------
# Helpers
# -------------------------------

REQUIRED = {"product_id", "date", "price", "quantity"}

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    df2.columns = [c.strip().lower() for c in df2.columns]
    alias_map = {
        "qty": "quantity",
        "sales_units": "quantity",
        "units": "quantity",
        "unit price": "price",
        "unit_cost_price": "unit_cost",
        "cost": "unit_cost",
    }
    df2 = df2.rename(columns={k: v for k, v in alias_map.items() if k in df2.columns})
    return df2

def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    if "date" in df2.columns:
        df2["date"] = pd.to_datetime(df2["date"], errors="coerce")
    for col in ("price", "quantity", "unit_cost", "lead_time_days"):
        if col in df2.columns:
            df2[col] = pd.to_numeric(df2[col], errors="coerce")
    return df2

@st.cache_data
def load_demo() -> pd.DataFrame:
    rng = pd.date_range(end=pd.Timestamp.today().normalize(), periods=90, freq="D")
    prods = ["A100", "A200", "B100", "B200", "C100"]
    rows = []
    rs = np.random.default_rng(7)
    for p in prods:
        base_price = rs.integers(50, 200)
        base_cost = round(base_price * rs.uniform(0.55, 0.75), 2)
        lt = int(rs.choice([7, 10, 14]))
        for d in rng:
            price = round(base_price * rs.uniform(0.9, 1.1), 2)
            qty = max(0, int(rs.normal(8, 3)))
            rows.append(
                {
                    "product_id": p,
                    "date": d,
                    "price": price,
                    "quantity": qty,
                    "unit_cost": base_cost,
                    "lead_time_days": lt,
                }
            )
    return pd.DataFrame(rows)

# -------------------------------
# Ingest
# -------------------------------
uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded:
    df_raw = pd.read_csv(uploaded)
else:
    df_raw = load_demo()

df = coerce_types(normalize_columns(df_raw))

missing = REQUIRED - set(df.columns)
if missing:
    st.error(f"Missing required columns: {sorted(list(missing))}")
    st.stop()

# Optional column defaults
if "unit_cost" not in df.columns:
    st.info("unit_cost not found. Assuming unit_cost = 70% of price (for demo).")
    df["unit_cost"] = df["price"] * 0.70
if "lead_time_days" not in df.columns:
    df["lead_time_days"] = 7

# Guard rails (no chained assignment)
df["quantity"] = df["quantity"].fillna(0).clip(lower=0)
df["price"] = df["price"].fillna(0).clip(lower=0)
df["unit_cost"] = df["unit_cost"].fillna(df["price"] * 0.70).clip(lower=0)
df["lead_time_days"] = df["lead_time_days"].fillna(7).clip(lower=0)

# -------------------------------
# Controls
# -------------------------------
st.sidebar.header("Settings")
period_days = st.sidebar.slider("Analysis window (days)", 14, 180, 90, 7)
holding_cost_rate = st.sidebar.slider("Annual holding cost rate (%)", 0, 60, 20, 1) / 100
target_currency = st.sidebar.selectbox("Currency symbol", ["R", "$", "€", "£"], index=0)

end_date = df["date"].max()
if pd.isna(end_date):
    end_date = pd.Timestamp.today().normalize()
start_date = end_date - pd.Timedelta(days=period_days - 1)

df_period = df.loc[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
if df_period.empty:
    st.warning("No rows in the selected period.")
    st.stop()

# -------------------------------
# Pad product days (version-safe, no deprecation)
# -------------------------------

all_days = pd.DataFrame({"date": pd.date_range(start=start_date, end=end_date, freq="D")})

def pad_product(group: pd.DataFrame, pid) -> pd.DataFrame:
    """
    Ensure every product has one row per day in the window.
    Works whether pandas passes grouping cols into .apply() or not.
    """
    # Drop grouping col if present, we re-insert from pid
    base = group.drop(columns=[c for c in ["product_id"] if c in group.columns]).copy()
    merged = all_days.merge(base, on="date", how="left")
    merged.insert(0, "product_id", pid)

    # Fill values consistently
    if "quantity" in merged.columns:
        merged["quantity"] = merged["quantity"].fillna(0)
    for c in ["price", "unit_cost", "lead_time_days"]:
        if c in merged.columns:
            # numeric median fallback; if all NaN, fill with 0
            med = merged[c].median(skipna=True)
            if pd.isna(med):
                med = 0
            merged[c] = merged[c].fillna(med)

    return merged[["product_id", "date", "price", "unit_cost", "lead_time_days", "quantity"]]

gb = (
    df_period.sort_values(["product_id", "date"])
    .groupby("product_id", group_keys=False)
)

# Try new API (pandas ≥ 2.2) first, then fallback
try:
    padded = gb.apply(lambda g: pad_product(g, pid=g.name), include_groups=False)
except TypeError:
    padded = gb.apply(lambda g: pad_product(g, pid=g.name))

padded = padded.reset_index(drop=True)

# -------------------------------
# Rolling averages and aggregates
# -------------------------------
padded = padded.sort_values(["product_id", "date"]).copy()
padded["avg_7d_units"] = (
    padded.groupby("product_id")["quantity"]
    .transform(lambda s: s.rolling(7, min_periods=1).mean())
).fillna(0)

calc = padded.assign(
    revenue=lambda x: x["price"] * x["quantity"],
    gross_profit=lambda x: (x["price"] - x["unit_cost"]) * x["quantity"],
)

agg = (
    calc.groupby("product_id", as_index=False)
    .agg(
        units_sold=("quantity", "sum"),
        revenue=("revenue", "sum"),
        gross_profit=("gross_profit", "sum"),
        avg_price=("price", "mean"),
        avg_unit_cost=("unit_cost", "mean"),
        lead_time_days=("lead_time_days", "median"),
        avg_daily_units=("avg_7d_units", "mean"),
    )
)

# Inventory estimates
agg["inventory_units_est"] = (agg["avg_daily_units"] * agg["lead_time_days"]).fillna(0)
agg["inventory_value_est"] = (agg["inventory_units_est"] * agg["avg_unit_cost"]).fillna(0)

# Turnover & GMROI (handle divide-by-zero cleanly)
agg["turnover_u"] = (agg["units_sold"] / agg["inventory_units_est"].replace(0, np.nan)).fillna(0)
agg["gmroi"] = (agg["gross_profit"] / agg["inventory_value_est"].replace(0, np.nan)).fillna(0)

# Holding cost estimate (annualized → prorated to window)
period_fraction = period_days / 365
agg["holding_cost_est"] = agg["inventory_value_est"] * holding_cost_rate * period_fraction

# Health Index (composite)
def safe_norm(s: pd.Series) -> pd.Series:
    s = s.replace([np.inf, -np.inf], np.nan).fillna(0)
    vmax = s.max()
    return s / vmax if vmax and not math.isclose(vmax, 0.0) else s * 0

agg["norm_turnover"] = safe_norm(agg["turnover_u"])
agg["norm_gmroi"] = safe_norm(agg["gmroi"])
agg["norm_holding"] = 1 - safe_norm(agg["holding_cost_est"])

w_turn, w_gmroi, w_hold = 0.45, 0.45, 0.10
agg["health_index"] = (
    w_turn * agg["norm_turnover"] + w_gmroi * agg["norm_gmroi"] + w_hold * agg["norm_holding"]
)

# -------------------------------
# UI
# -------------------------------
st.subheader("Summary")
c1, c2, c3, c4 = st.columns(4)
c1.metric("SKUs", f"{agg['product_id'].nunique():,}")
c2.metric("Revenue", f"{target_currency}{agg['revenue'].sum():,.0f}")
c3.metric("Gross Profit", f"{target_currency}{agg['gross_profit'].sum():,.0f}")
c4.metric("Avg Health Index", f"{agg['health_index'].mean():0.2f}")

st.subheader("Stock Health Table")
display_cols = [
    "product_id", "units_sold", "revenue", "gross_profit",
    "avg_unit_cost", "inventory_units_est", "inventory_value_est",
    "turnover_u", "gmroi", "holding_cost_est", "health_index"
]
st.dataframe(agg.loc[:, display_cols].sort_values("health_index", ascending=False), use_container_width=True)

st.subheader("Notes")
st.markdown(
    """
- **Turnover** = units sold ÷ estimated inventory units (7-day avg demand × lead time).
- **GMROI** = gross profit ÷ estimated inventory value.
- **Holding cost** = inventory value × annual rate × (period_days / 365).
- All transformations avoid chained assignment and silence GroupBy.apply deprecations (pandas ≥ 2.2 and older).
"""
)

st.caption("© Real Analytics 101")
