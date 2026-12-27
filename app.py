
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Zippto Night Owl | Business Dashboard",
    page_icon="🌙",
    layout="wide"
)

BASE = Path(__file__).parent
OUT = BASE / "output"

@st.cache_data
def load_data():
    answers = pd.read_csv(OUT / "answers.csv")
    city_gmv = pd.read_csv(OUT / "city_net_gmv.csv")
    city_margin = pd.read_csv(
        OUT / "city_night_contribution_margin.csv"
    )
    experiment = pd.read_csv(OUT / "experiment_results.csv")
    store_costs = pd.read_csv(OUT / "store_night_costs.csv")
    store_costs["night_date"] = pd.to_datetime(
        store_costs["night_date"]
    )
    return answers, city_gmv, city_margin, experiment, store_costs

answers, city_gmv, city_margin, experiment, store_costs = load_data()

def get_answer(text):
    row = answers[
        answers["Business Question"].str.contains(
            text, case=False, regex=False
        )
    ]
    return row.iloc[0]["Answer"] if not row.empty else "N/A"

def number_answer(text):
    value = get_answer(text)
    try:
        return float(str(value).replace(",", "").replace("%", ""))
    except (ValueError, TypeError):
        return 0.0

# Header
st.title("🌙 ZIPPTО | NIGHT OWL BUSINESS DASHBOARD")
st.caption(
    "Night delivery performance | Customer behaviour | "
    "Unit economics | Free-delivery experiment"
)
st.divider()

# Sidebar filters
st.sidebar.header("Dashboard Filters")

cities = ["All Cities"] + sorted(city_gmv["city"].unique().tolist())
selected_city = st.sidebar.selectbox("Select City", cities)

min_date = store_costs["night_date"].min().date()
max_date = store_costs["night_date"].max().date()

date_range = st.sidebar.date_input(
    "Store-night cost date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# City filtering
if selected_city == "All Cities":
    filtered_gmv = city_gmv.copy()
    filtered_margin = city_margin.copy()
    filtered_costs = store_costs.copy()
else:
    filtered_gmv = city_gmv[
        city_gmv["city"] == selected_city
    ]
    filtered_margin = city_margin[
        city_margin["city"] == selected_city
    ]
    filtered_costs = store_costs[
        store_costs["city"] == selected_city
    ]

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
    filtered_costs = filtered_costs[
        filtered_costs["night_date"].dt.date.between(
            start_date, end_date
        )
    ]

# KPI cards
st.subheader("Business Overview")

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Delivered Orders",
    f"{int(number_answer('Delivered orders after cleaning')):,}"
)
k2.metric(
    "Night Order Share",
    f"{number_answer('Share of night orders'):.2f}%"
)
k3.metric(
    "Night Contribution / Order",
    f"₹{number_answer('Contribution margin per night order'):.2f}"
)
k4.metric(
    "Free Delivery Lift",
    f"{number_answer('percentage lift'):.2f}%"
)

k5, k6, k7, k8 = st.columns(4)
k5.metric(
    "Night AOV",
    f"₹{number_answer('Average GMV per night order'):.2f}"
)
k6.metric(
    "Day AOV",
    f"₹{number_answer('Average GMV per day order'):.2f}"
)
k7.metric(
    "Night On-Time Delivery",
    f"{number_answer('On-time delivery percentage for night'):.2f}%"
)
k8.metric(
    "Night Repeat Rate",
    f"{number_answer('Night repeat rate'):.2f}%"
)

st.divider()

# City GMV
st.subheader("1. Net GMV by City")

fig_gmv = px.bar(
    filtered_gmv.sort_values("net_gmv", ascending=True),
    x="net_gmv",
    y="city",
    orientation="h",
    text_auto=",.0f",
    title="Net GMV (₹) by City",
    labels={"net_gmv": "Net GMV (₹)", "city": "City"}
)
st.plotly_chart(fig_gmv, use_container_width=True)

# Night contribution
st.subheader("2. Night Contribution Margin by City")

fig_margin = px.bar(
    filtered_margin.sort_values(
        "contribution_margin_per_order"
    ),
    x="contribution_margin_per_order",
    y="city",
    orientation="h",
    text_auto=".2f",
    color="contribution_margin_per_order",
    color_continuous_scale="RdYlGn",
    title="Night Contribution Margin per Order (₹)",
    labels={
        "contribution_margin_per_order": "Margin per Order (₹)",
        "city": "City"
    }
)
st.plotly_chart(fig_margin, use_container_width=True)

st.caption(
    "Negative contribution margin indicates that night operating "
    "costs exceed the contribution generated per order."
)

# Night vs day comparison
st.subheader("3. Night vs Day Performance")

comparison = pd.DataFrame({
    "Metric": [
        "Average Order Value (₹)",
        "On-Time Delivery (%)",
        "Refund Rate (%)",
        "Contribution Margin (₹)"
    ],
    "Night": [
        number_answer("Average GMV per night order"),
        number_answer("On-time delivery percentage for night"),
        number_answer("Refund rate for night orders"),
        number_answer("Contribution margin per night order")
    ],
    "Day": [
        number_answer("Average GMV per day order"),
        number_answer("On-time delivery percentage for day"),
        number_answer("Refund rate for day orders"),
        number_answer("Contribution margin per day order")
    ]
})

st.dataframe(comparison, use_container_width=True, hide_index=True)

# Store night costs
st.subheader("4. Store-Night Operating Costs")

if not filtered_costs.empty:
    daily_cost = (
        filtered_costs.groupby("night_date", as_index=False)
        .agg(
            total_store_cost=("store_cost", "sum"),
            night_orders=("night_order_count", "sum")
        )
    )

    fig_cost = px.line(
        daily_cost,
        x="night_date",
        y="total_store_cost",
        markers=True,
        title="Daily Night Store Cost (₹)",
        labels={
            "night_date": "Night Date",
            "total_store_cost": "Store Cost (₹)"
        }
    )
    st.plotly_chart(fig_cost, use_container_width=True)

    st.metric(
        "Store Cost in Selected Period",
        f"₹{filtered_costs['store_cost'].sum():,.0f}"
    )
else:
    st.info("No store-night cost records for this filter.")

# Experiment results
st.subheader("5. Free-Delivery Experiment")

fig_exp = px.bar(
    experiment,
    x="experiment_group",
    y="orders_per_assigned_user",
    text_auto=".3f",
    color="experiment_group",
    title="Night Orders per Assigned User",
    labels={
        "experiment_group": "Experiment Group",
        "orders_per_assigned_user": "Orders per Assigned User"
    }
)
st.plotly_chart(fig_exp, use_container_width=True)

st.dataframe(experiment, use_container_width=True, hide_index=True)

# Business insights
st.subheader("6. Key Business Insights")

st.markdown("""
- **Bengaluru** recorded the highest net GMV.
- Night contribution margin is negative, at **₹-25.62 per order**.
- Day contribution margin is positive, at **₹94.88 per order**.
- **Hyderabad** has the weakest night contribution margin.
- The free-delivery group recorded a **14.85% lift** in night orders
  per assigned user compared with control.
""")

st.info(
    "Business recommendation: Review night store operating costs, "
    "improve night-time unit economics, and continue monitoring "
    "the free-delivery experiment before scaling it."
)

st.divider()
st.caption(
    "Zippto Night Owl Analysis | Data period: 16 weeks | "
    "Built with Python, Pandas, Streamlit and Plotly"
)
