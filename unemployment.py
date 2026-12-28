import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set visual style
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

# ---------------------------------------------------------------------------
# 1. Load Data
# ---------------------------------------------------------------------------
path1 = r"C:\Users\sugha\OneDrive\Desktop\New folder\Unemployment Analysis with Python\Unemployment in India.csv"
path2 = r"C:\Users\sugha\OneDrive\Desktop\New folder\Unemployment Analysis with Python\Unemployment_Rate_upto_11_2020.csv"

df = pd.read_csv(path1)
df2 = pd.read_csv(path2)


# ---------------------------------------------------------------------------
# 2. Data Cleaning & Standardization
# ---------------------------------------------------------------------------
def clean_unemployment_df(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    # Strip whitespace from column names
    out.columns = [c.strip() for c in out.columns]

    # Standardize common column names across both Kaggle India datasets
    rename_map = {
        "Region": "region",
        "Date": "date",
        "Frequency": "frequency",
        "Estimated Unemployment Rate (%)": "unemployment_rate",
        "Estimated Employed": "employed",
        "Estimated Labour Participation Rate (%)": "lpr",
        "Area": "area",
        "Longitude": "longitude",
        "Latitude": "latitude",
    }
    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})

    # Drop completely empty rows and duplicates
    out = out.dropna(how="all").drop_duplicates().reset_index(drop=True)

    # Clean string columns
    for col in ["region", "frequency", "area"]:
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()

    # Parse dates (day-first format is common in these CSVs)
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], dayfirst=True, errors="coerce")
        out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        out["year"] = out["date"].dt.year
        out["month"] = out["date"].dt.month
        out["month_name"] = out["date"].dt.strftime("%b")

    # Ensure numeric columns
    for col in ["unemployment_rate", "employed", "lpr"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


df_clean = clean_unemployment_df(df)
df2_clean = clean_unemployment_df(df2)

print("=== Dataset 1 (df_clean) Info ===")
print(df_clean.info())
print(df_clean.describe(include="all"))

print("\n=== Dataset 2 (df2_clean) Info ===")
print(df2_clean.info())

# Tag Covid-19 periods (India's nationwide lockdown began late March 2020)
covid_start = pd.Timestamp("2020-03-01")
covid_peak_end = pd.Timestamp("2020-06-30")


def add_covid_regime(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    conditions = [
        out["date"] < covid_start,
        (out["date"] >= covid_start) & (out["date"] <= covid_peak_end),
        out["date"] > covid_peak_end,
    ]
    choices = ["Pre-Covid", "Lockdown / Acute Shock", "Post-Lockdown Recovery"]
    out["covid_regime"] = np.select(conditions, choices, default="Unknown")
    return out


df_clean = add_covid_regime(df_clean)
df2_clean = add_covid_regime(df2_clean)

# ---------------------------------------------------------------------------
# 3. Exploratory Analysis: Covid-19 Impact
# ---------------------------------------------------------------------------
regime_summary = (
    df_clean.groupby("covid_regime", observed=False)
    .agg(
        mean_unemployment=("unemployment_rate", "mean"),
        median_unemployment=("unemployment_rate", "median"),
        max_unemployment=("unemployment_rate", "max"),
        mean_lpr=(
            ("lpr", "mean")
            if "lpr" in df_clean.columns
            else ("unemployment_rate", "count")
        ),
        observations=("unemployment_rate", "count"),
    )
    .round(2)
)
print("\n=== Unemployment by Covid-19 Regime (df_clean) ===")
print(regime_summary)

# National / state-level trend over time
monthly_national = (
    df_clean.groupby(["date", "covid_regime"], observed=False)["unemployment_rate"]
    .mean()
    .reset_index()
)

# Top 10 states/regions by average unemployment
top_regions = (
    df_clean.groupby("region")["unemployment_rate"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)
print("\n=== Top 10 Regions by Mean Unemployment Rate (%) ===")
print(top_regions.round(2))

# Rural vs Urban comparison (present in df_clean)
if "area" in df_clean.columns:
    area_covid = (
        df_clean.groupby(["area", "covid_regime"], observed=False)["unemployment_rate"]
        .mean()
        .unstack()
        .round(2)
    )
    print("\n=== Rural vs Urban Mean Unemployment (%) by Regime ===")
    print(area_covid)

# ---------------------------------------------------------------------------
# 4. Seasonality & Cyclical Patterns
# ---------------------------------------------------------------------------
month_order = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]
monthly_seasonality = (
    df_clean.groupby("month_name")["unemployment_rate"]
    .agg(["mean", "median", "std"])
    .reindex(month_order)
    .dropna(how="all")
)
print("\n=== Monthly Seasonality Summary ===")
print(monthly_seasonality.round(2))

# Pre-Covid seasonality (avoids single-year lockdown distortion)
pre_covid_seasonality = (
    df_clean[df_clean["date"] < covid_start]
    .groupby("month_name")["unemployment_rate"]
    .mean()
    .reindex(month_order)
    .dropna()
)
print("\n=== Pre-Covid Monthly Mean Unemployment (%) ===")
print(pre_covid_seasonality.round(2))

# ---------------------------------------------------------------------------
# 5. Visualizations
# ---------------------------------------------------------------------------
# Plot A: Time series with Covid-19 shock shaded
fig, ax = plt.subplots()
sns.lineplot(data=monthly_national, x="date", y="unemployment_rate", marker="o", ax=ax)
ax.axvspan(
    covid_start,
    covid_peak_end,
    color="crimson",
    alpha=0.15,
    label="Lockdown / Peak Shock (Mar–Jun 2020)",
)
ax.set_title("India Average Unemployment Rate Over Time (Covid-19 Impact)")
ax.set_xlabel("Date")
ax.set_ylabel("Unemployment Rate (%)")
ax.legend()
plt.tight_layout()
plt.show()

# Plot B: Rural vs Urban across regimes
if "area" in df_clean.columns:
    fig, ax = plt.subplots()
    sns.barplot(
        data=df_clean,
        x="covid_regime",
        y="unemployment_rate",
        hue="area",
        order=["Pre-Covid", "Lockdown / Acute Shock", "Post-Lockdown Recovery"],
        errorbar="ci",
        ax=ax,
    )
    ax.set_title("Unemployment Rate by Area and Covid-19 Regime")
    ax.set_xlabel("")
    ax.set_ylabel("Unemployment Rate (%)")
    plt.tight_layout()
    plt.show()

# Plot C: Seasonal heatmap (State x Month, using df2_clean if available for cleaner state coverage)
heatmap_src = (
    df2_clean if "region" in df2_clean.columns and not df2_clean.empty else df_clean
)
pivot_season = heatmap_src.pivot_table(
    index="region",
    columns="month",
    values="unemployment_rate",
    aggfunc="mean",
)
fig, ax = plt.subplots(figsize=(14, 9))
sns.heatmap(pivot_season, cmap="YlOrRd", annot=False, linewidths=0.3, ax=ax)
ax.set_title("State-by-Month Average Unemployment Rate (%)")
ax.set_xlabel("Month")
ax.set_ylabel("Region / State")
plt.tight_layout()
plt.show()

# Plot D: Top 10 regions horizontal bar chart
fig, ax = plt.subplots()
top_regions.sort_values().plot(kind="barh", color="teal", ax=ax)
ax.set_title("Top 10 Regions by Average Unemployment Rate (%)")
ax.set_xlabel("Unemployment Rate (%)")
plt.tight_layout()
plt.show()
