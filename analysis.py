
import pandas as pd
import numpy as np
import json
import os

# ============================================================
# ZIPTTO NIGHT OWL - COMPLETE DATA ANALYSIS
# ============================================================

os.makedirs("output", exist_ok=True)

print("=" * 65)
print("ZIPTTO NIGHT OWL DATA ANALYSIS")
print("=" * 65)

# ------------------------------------------------------------
# 1. LOAD DATASETS
# ------------------------------------------------------------

orders = pd.read_csv("data/orders.csv")
customers = pd.read_csv("data/customers.csv")
riders = pd.read_csv("data/riders.csv")
stores = pd.read_csv("data/stores.csv")
rider_costs = pd.read_csv("data/cost_rider_by_hour.csv")
experiment = pd.read_csv("data/experiment_assignment.csv")

with open("data/cost_sheet.json", "r") as f:
    cost_sheet = json.load(f)

print("\nAll datasets loaded successfully.")

# ------------------------------------------------------------
# 2. STANDARDIZE CITY NAMES
# ------------------------------------------------------------

city_mapping = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad"
}

def standardize_city(series):
    normalized = series.astype("string").str.strip().str.lower()
    return normalized.map(city_mapping)

for df in [orders, customers, riders, stores]:
    df["city"] = standardize_city(df["city"])

if orders["city"].isna().any():
    raise ValueError("Unrecognized or missing city names in orders.csv")

# ------------------------------------------------------------
# 3. CORRECT TIMESTAMP CONVERSION
# ------------------------------------------------------------

def convert_timestamps_to_ist(series):
    """
    Z timestamps are UTC.
    Timestamps without timezone markers are already IST.
    Return timezone-aware IST timestamps.
    """

    raw = series.astype("string").str.strip()
    utc_mask = raw.str.endswith("Z", na=False)

    result = pd.Series(
        pd.NaT,
        index=series.index,
        dtype="datetime64[ns, Asia/Kolkata]"
    )

    # UTC timestamps
    utc_values = pd.to_datetime(
        raw[utc_mask],
        format="%Y-%m-%dT%H:%M:%SZ",
        errors="coerce",
        utc=True
    ).dt.tz_convert("Asia/Kolkata")

    result.loc[utc_mask] = utc_values

    # Timestamps without Z are already IST
    local_values = pd.to_datetime(
        raw[~utc_mask],
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce"
    )

    result.loc[~utc_mask] = local_values.dt.tz_localize(
        "Asia/Kolkata"
    )

    return result, utc_mask


orders["created_at_ist"], utc_mask = convert_timestamps_to_ist(
    orders["created_at"]
)

utc_raw_count = int(utc_mask.sum())
invalid_timestamp_count = int(orders["created_at_ist"].isna().sum())

print("\nTIMESTAMP VALIDATION")
print("Raw UTC-stamped rows:", utc_raw_count)
print("Raw non-UTC-stamped rows:", int((~utc_mask).sum()))
print("Invalid timestamps:", invalid_timestamp_count)

if invalid_timestamp_count > 0:
    raise ValueError(
        "Invalid timestamps found. Stop and investigate before analysis."
    )

# ------------------------------------------------------------
# 4. REMOVE DUPLICATE ORDER ROWS
# ------------------------------------------------------------

duplicate_rows_removed = int(
    orders.duplicated(subset="order_id").sum()
)

# The duplicate investigation showed that business fields agree.
# Normalize timestamps and cities before retaining one row.
orders = orders.drop_duplicates(
    subset="order_id",
    keep="first"
).copy()

print("\nDUPLICATE CLEANING")
print("Duplicate order rows removed:", duplicate_rows_removed)
print("Rows remaining:", len(orders))

# ------------------------------------------------------------
# 5. SEPARATE DELIVERED ORDERS AND REFUNDS
# ------------------------------------------------------------

orders["is_test"] = orders["is_test"].fillna(False).astype(bool)

refunds = orders[
    orders["status"].str.upper() == "REFUNDED"
].copy()

delivered = orders[
    (orders["status"].str.upper() == "DELIVERED") &
    (~orders["is_test"])
].copy()

# Remove rows without valid order timestamps
delivered = delivered.dropna(subset=["created_at_ist"]).copy()
refunds = refunds.dropna(subset=["created_at_ist"]).copy()

# Refund IDs have the format original_order_id-R
refunds["base_order_id"] = refunds["order_id"].str.replace(
    r"-R$", "", regex=True
)

# Match refunds to original delivered orders.
valid_order_ids = set(delivered["order_id"])

unmatched_refunds = refunds[
    ~refunds["base_order_id"].isin(valid_order_ids)
].copy()

matched_refunds = refunds[
    refunds["base_order_id"].isin(valid_order_ids)
].copy()

refund_summary = (
    matched_refunds.groupby("base_order_id")["gmv"]
    .sum()
    .rename("refund_gmv")
)

delivered = delivered.merge(
    refund_summary,
    left_on="order_id",
    right_index=True,
    how="left"
)

delivered["refund_gmv"] = delivered["refund_gmv"].fillna(0)

print("\nORDER CLEANING")
print("Delivered orders:", len(delivered))
print("Refund records:", len(refunds))
print("Matched refund records:", len(matched_refunds))
print("Unmatched refund records:", len(unmatched_refunds))

# ------------------------------------------------------------
# 6. NIGHT AND DAY CLASSIFICATION
# ------------------------------------------------------------

delivered["hour"] = delivered["created_at_ist"].dt.hour

delivered["period"] = np.where(
    delivered["hour"].between(0, 3),
    "night",
    "day"
)

# ------------------------------------------------------------
# 7. SINCE-LAUNCH FILTER
# ------------------------------------------------------------

launch_date = pd.Timestamp(
    "2026-09-28 00:00:00",
    tz="Asia/Kolkata"
)

since_launch = delivered[
    delivered["created_at_ist"] >= launch_date
].copy()

print("\nLAUNCH PERIOD")
print("Delivered orders since launch:", len(since_launch))
print("Night orders:", (since_launch["period"] == "night").sum())
print("Day orders:", (since_launch["period"] == "day").sum())

# ------------------------------------------------------------
# 8. MERGE RIDER HOURLY COSTS
# ------------------------------------------------------------

rider_costs["hour"] = pd.to_numeric(
    rider_costs["hour"], errors="raise"
)

delivered = delivered.merge(
    rider_costs[["hour", "rider_cost_per_order"]],
    on="hour",
    how="left",
    validate="many_to_one"
)

since_launch = delivered[
    delivered["created_at_ist"] >= launch_date
].copy()

if since_launch["rider_cost_per_order"].isna().any():
    raise ValueError("Missing rider cost for one or more order hours.")

# ------------------------------------------------------------
# 9. REFUND AND REVENUE CALCULATIONS
# ------------------------------------------------------------

gross_margin = float(cost_sheet["gross_margin_on_goods"])
packaging_cost = float(cost_sheet["packaging_cost_per_order"])
night_store_cost = float(
    cost_sheet["night_store_cost_per_store_per_night_inr"]
)

# Refunds reduce the original order's GMV.
since_launch["net_gmv"] = (
    since_launch["gmv"] + since_launch["refund_gmv"]
)

# Revenue formula from the assignment.
since_launch["net_revenue"] = (
    gross_margin *
    (since_launch["gmv"] - since_launch["discount"]
     + since_launch["refund_gmv"])
    + since_launch["delivery_fee"]
)

since_launch["packaging_cost"] = packaging_cost

# ------------------------------------------------------------
# 10. STORE-NIGHT COSTS
# Include every night-enabled store-night, even with zero orders.
# ------------------------------------------------------------

max_data_date = orders["created_at_ist"].max().date()

launch_day = pd.Timestamp("2026-09-28").date()

night_dates = pd.date_range(
    start=launch_day,
    end=max_data_date,
    freq="D"
).date

night_stores = stores[
    stores["night_enabled"].astype(bool)
].copy()

store_nights = pd.MultiIndex.from_product(
    [night_stores["store_id"].tolist(), night_dates],
    names=["store_id", "night_date"]
).to_frame(index=False)

store_nights = store_nights.merge(
    night_stores[["store_id", "city"]],
    on="store_id",
    how="left",
    validate="many_to_one"
)

night_orders = since_launch[
    since_launch["period"] == "night"
].copy()

night_orders["night_date"] = (
    night_orders["created_at_ist"].dt.date
)

store_night_counts = (
    night_orders.groupby(["store_id", "night_date"])
    .size()
    .rename("night_order_count")
    .reset_index()
)

store_nights = store_nights.merge(
    store_night_counts,
    on=["store_id", "night_date"],
    how="left"
)

store_nights["night_order_count"] = (
    store_nights["night_order_count"].fillna(0).astype(int)
)

store_nights["store_cost"] = night_store_cost

# Allocate store cost to orders where orders exist.
# Zero-order nights remain as costs in total contribution margin.
store_nights["allocated_cost_per_order"] = np.where(
    store_nights["night_order_count"] > 0,
    store_nights["store_cost"] /
    store_nights["night_order_count"],
    0
)

night_orders = night_orders.merge(
    store_nights[
        ["store_id", "night_date", "allocated_cost_per_order"]
    ],
    on=["store_id", "night_date"],
    how="left",
    validate="many_to_one"
)

night_orders["allocated_cost_per_order"] = (
    night_orders["allocated_cost_per_order"].fillna(0)
)

# Day orders have no night store cost.
day_orders = since_launch[
    since_launch["period"] == "day"
].copy()

day_orders["allocated_cost_per_order"] = 0.0

# Combine night and day orders.
analysis_orders = pd.concat(
    [night_orders, day_orders],
    ignore_index=True
)

# ------------------------------------------------------------
# 11. CONTRIBUTION MARGIN
# ------------------------------------------------------------

analysis_orders["contribution_before_store_cost"] = (
    analysis_orders["net_revenue"]
    - analysis_orders["rider_cost_per_order"]
    - analysis_orders["packaging_cost"]
)

analysis_orders["contribution_after_allocated_cost"] = (
    analysis_orders["contribution_before_store_cost"]
    - analysis_orders["allocated_cost_per_order"]
)

# Zero-order store nights have no individual order to receive
# their cost, but their entire cost must reduce total night margin.
zero_order_store_cost = store_nights.loc[
    store_nights["night_order_count"] == 0,
    "store_cost"
].sum()

# ------------------------------------------------------------
# 12. ANSWER TABLE
# ------------------------------------------------------------

answers = []

def add_answer(number, question, answer, query):
    answers.append({
        "Question": number,
        "Business Question": question,
        "Answer": answer,
        "Calculation / Query": query
    })

# Q1: Delivered orders after cleaning
add_answer(
    1,
    "Delivered orders after cleaning (all 16 weeks)",
    len(delivered),
    "COUNT(*) FROM cleaned delivered orders"
)

# Q2: Net GMV by city since launch
city_gmv = (
    since_launch.groupby("city")
    .agg(
        gross_gmv=("gmv", "sum"),
        refund_gmv=("refund_gmv", "sum")
    )
)

city_gmv["net_gmv"] = (
    city_gmv["gross_gmv"] + city_gmv["refund_gmv"]
)

city_gmv = city_gmv.sort_values(
    "net_gmv", ascending=False
)

for rank, (city, row) in enumerate(city_gmv.iterrows(), 1):
    add_answer(
        2,
        f"Net GMV by city since launch - Rank {rank}: {city}",
        round(row["net_gmv"], 2),
        "SUM(delivered GMV + linked refund GMV) GROUP BY city"
    )

# Q3: Night share
night_count = int(
    (since_launch["period"] == "night").sum()
)

total_launch_orders = len(since_launch)

night_share = (
    night_count / total_launch_orders * 100
    if total_launch_orders else 0
)

add_answer(
    3,
    "Share of night orders since launch",
    round(night_share, 2),
    "Night delivered orders / all delivered orders since launch * 100"
)

# Q4: Average order value
for period in ["night", "day"]:
    subset = since_launch[
        since_launch["period"] == period
    ]

    aov = subset["gmv"].mean()

    add_answer(
        4,
        f"Average GMV per {period} order since launch",
        round(aov, 2) if pd.notna(aov) else None,
        f"AVG(gmv) WHERE period = '{period}'"
    )

# Q5: On-time percentage
for period in ["night", "day"]:
    subset = since_launch[
        since_launch["period"] == period
    ]

    valid = subset.dropna(subset=["delivered_minutes"])

    on_time = (
        valid["delivered_minutes"] <= valid["promised_minutes"]
    ).mean() * 100 if len(valid) else 0

    add_answer(
        5,
        f"On-time delivery percentage for {period}",
        round(on_time, 2),
        f"COUNT(delivered_minutes <= promised_minutes) / "
        f"COUNT(non-null delivered_minutes) * 100 WHERE period='{period}'"
    )
# Q6: Contribution margin per order
for period in ["night", "day"]:
    subset = analysis_orders[
        analysis_orders["period"] == period
    ]

    total_margin = subset[
        "contribution_before_store_cost"
    ].sum()

    # Subtract all night store costs, including zero-order nights
    if period == "night":
        total_margin -= store_nights["store_cost"].sum()

    margin_per_order = (
        total_margin / len(subset) if len(subset) else 0
    )

    add_answer(
        6,
        f"Contribution margin per {period} order",
        round(margin_per_order, 2),
        "SUM(net revenue - rider cost - packaging cost) "
        "minus all night-enabled store-night costs for night orders, "
        "divided by delivered orders in the period"
    )

# Ensure night_orders has contribution margin columns
night_orders["contribution_before_store_cost"] = (
    night_orders["net_revenue"]
    - night_orders["rider_cost_per_order"]
    - night_orders["packaging_cost"]
)


# Q7: City with most negative contribution margin per night order
city_night_margin = []

for city in sorted(stores["city"].dropna().unique()):
    city_subset = night_orders[
        night_orders["city"] == city
    ]

    city_store_cost = store_nights.loc[
        store_nights["city"] == city,
        "store_cost"
    ].sum()

    city_zero_order_cost = store_nights.loc[
        (store_nights["city"] == city) &
        (store_nights["night_order_count"] == 0),
        "store_cost"
    ].sum()

    total_city_margin = (
        city_subset["contribution_before_store_cost"].sum()
        - city_store_cost
    )

    city_order_count = len(city_subset)

    city_margin_per_order = (
        total_city_margin / city_order_count
        if city_order_count else np.nan
    )

    city_night_margin.append({
        "city": city,
        "night_orders": city_order_count,
        "night_store_cost": city_store_cost,
        "zero_order_store_cost": city_zero_order_cost,
        "contribution_margin_per_order": city_margin_per_order
    })

city_margin_df = pd.DataFrame(city_night_margin)

city_margin_df = city_margin_df.sort_values(
    "contribution_margin_per_order",
    ascending=True,
    na_position="last"
)

worst_city = city_margin_df.iloc[0]

add_answer(
    7,
    "City with most negative contribution margin per night order",
    f"{worst_city['city']} "
    f"(Rs. {worst_city['contribution_margin_per_order']:.2f})",
    "City-wise (night revenue - rider cost - packaging - "
    "all night-enabled store-night costs) / night orders"
)

# Q8: Night repeat rate
night_customer_counts = (
    night_orders.groupby("customer_id")
    .size()
)

customers_with_night_orders = len(night_customer_counts)

repeat_customers = int(
    (night_customer_counts >= 2).sum()
)

repeat_rate = (
    repeat_customers / customers_with_night_orders * 100
    if customers_with_night_orders else 0
)

add_answer(
    8,
    "Night repeat rate",
    round(repeat_rate, 2),
    "Customers with 2+ night orders / customers with 1+ night order * 100"
)

# Q9: Refund rate by period
for period in ["night", "day"]:
    subset = since_launch[
        since_launch["period"] == period
    ]

    total_gmv = subset["gmv"].sum()
    refunded_gmv = -subset["refund_gmv"].sum()

    refund_rate = (
        refunded_gmv / total_gmv * 100
        if total_gmv else 0
    )

    add_answer(
        9,
        f"Refund rate for {period} orders",
        round(refund_rate, 2),
        "ABS(SUM(linked refund GMV)) / SUM(original GMV) * 100"
    )

# Q10: Duplicate rows removed
add_answer(
    10,
    "Duplicate order rows removed",
    duplicate_rows_removed,
    "COUNT of rows where order_id was duplicated, keeping first record"
)

# Q11: Raw UTC-stamped rows
add_answer(
    11,
    "Raw rows with UTC timestamps",
    utc_raw_count,
    "COUNT(*) FROM raw orders WHERE created_at ends with 'Z'"
)

# Q12: Experiment results per assigned user
experiment["assigned_at"] = pd.to_datetime(
    experiment["assigned_at"],
    errors="coerce"
)

experiment_launch = experiment[
    experiment["assigned_at"] >= pd.Timestamp("2026-09-28")
].copy()

group_users = (
    experiment_launch.groupby("experiment_group")["customer_id"]
    .nunique()
)

night_orders_per_customer = (
    night_orders.groupby("customer_id")
    .size()
    .rename("night_orders")
)

experiment_results = experiment_launch[
    ["customer_id", "experiment_group"]
].drop_duplicates("customer_id").merge(
    night_orders_per_customer,
    left_on="customer_id",
    right_index=True,
    how="left"
)

experiment_results["night_orders"] = (
    experiment_results["night_orders"].fillna(0)
)

experiment_summary = (
    experiment_results.groupby("experiment_group")
    .agg(
        assigned_users=("customer_id", "nunique"),
        night_orders=("night_orders", "sum")
    )
)

experiment_summary["orders_per_assigned_user"] = (
    experiment_summary["night_orders"] /
    experiment_summary["assigned_users"]
)

free_rate = (
    experiment_summary.loc["free_delivery", "orders_per_assigned_user"]
    if "free_delivery" in experiment_summary.index else np.nan
)

control_rate = (
    experiment_summary.loc["control", "orders_per_assigned_user"]
    if "control" in experiment_summary.index else np.nan
)

experiment_lift = (
    (free_rate - control_rate) / control_rate * 100
    if pd.notna(control_rate) and control_rate != 0
    else np.nan
)

for group in ["free_delivery", "control"]:
    if group in experiment_summary.index:
        row = experiment_summary.loc[group]

        add_answer(
            12,
            f"Night orders per assigned user - {group}",
            round(row["orders_per_assigned_user"], 5),
            f"Night orders in {group} / distinct assigned users in {group}"
        )

add_answer(
    12,
    "Free-delivery group percentage lift versus control",
    round(experiment_lift, 2) if pd.notna(experiment_lift) else None,
    "(Free-delivery orders per assigned user - control orders per "
    "assigned user) / control orders per assigned user * 100"
)

# ------------------------------------------------------------
# 13. EXPORT OUTPUT FILES
# ------------------------------------------------------------

answers_df = pd.DataFrame(answers)

delivered.to_csv(
    "output/cleaned_orders.csv",
    index=False
)

refunds.to_csv(
    "output/refunds.csv",
    index=False
)

since_launch.to_csv(
    "output/orders_since_launch.csv",
    index=False
)

store_nights.to_csv(
    "output/store_night_costs.csv",
    index=False
)

city_gmv.to_csv(
    "output/city_net_gmv.csv"
)

city_margin_df.to_csv(
    "output/city_night_contribution_margin.csv",
    index=False
)

experiment_summary.to_csv(
    "output/experiment_results.csv"
)

answers_df.to_csv(
    "output/answers.csv",
    index=False
)

# ------------------------------------------------------------
# 14. DISPLAY FINAL RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("FINAL BUSINESS ANSWERS")
print("=" * 65)

for _, row in answers_df.iterrows():
    print(f"\nQ{row['Question']}: {row['Business Question']}")
    print("Answer:", row["Answer"])

print("\n" + "=" * 65)
print("DATA QUALITY SUMMARY")
print("=" * 65)

print("Raw order rows:", len(pd.read_csv("data/orders.csv")))
print("Duplicate rows removed:", duplicate_rows_removed)
print("Delivered orders:", len(delivered))
print("Refund records:", len(refunds))
print("Unmatched refunds:", len(unmatched_refunds))
print("UTC-stamped raw rows:", utc_raw_count)
print("Invalid timestamps:", invalid_timestamp_count)
print("Zero-order store-night costs:", round(zero_order_store_cost, 2))

print("\n" + "=" * 65)
print("OUTPUT FILES CREATED IN output/")
print("=" * 65)

for filename in sorted(os.listdir("output")):
    print(filename)

print("\nANALYSIS COMPLETED SUCCESSFULLY.")
