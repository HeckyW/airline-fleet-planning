"""Run with streamlit run app.py."""

import altair as alt
import pandas as pd
import streamlit as st

from study import study

st.set_page_config(page_title="Atlanta | Fleet planning", layout="wide")
st.caption("ATLANTA   /   12 JUNE 2024   /   DELTA MAINLINE")
st.title("How much delay is an extra aircraft worth?")
st.write(
    "Compare three ways to cover 76 flight legs on five routes. Each plan faces the same 5,000 simulated days."
)
with st.sidebar:
    st.header("Planning assumptions")
    price = st.slider("Delay cost · USD per minute", 0, 250, 60, 5)
    buffer = st.slider("Extra turn time · minutes", 0, 40, 20, 5)
    method = st.radio(
        "Load forecast",
        ["boosted", "baseline"],
        format_func=lambda x: {
            "boosted": "Gradient boosting",
            "baseline": "Trailing three months",
        }[x],
    )
    st.caption(
        "Every policy needs 35 minutes at ATL. The extra time applies only to the fixed buffer. The delay price affects the delay-aware plan and all evaluations."
    )
    st.caption(
        "Illustrative fleet of ten 150-seat and ten 200-seat aircraft. Costs and fares are assumptions. No actual Delta financial or crew data."
    )


@st.cache_data(show_spinner="Optimising aircraft and crew assignments…")
def calculate(price, buffer, method):
    return study(price, buffer, method)


result, plans, fc = calculate(price, buffer, method)
best = result.net.idxmax()
selected = st.selectbox("Inspect a plan", list(plans), index=2)
r = result.loc[selected]
a, b, c, d = st.columns(4)
a.metric("Net contribution", f"${r.net:,.0f}", f"${r.gain:+,.0f} vs economic")
b.metric("Knock-on delay", f"{r.minutes:.1f} min")
c.metric("Aircraft", int(r.aircraft))
d.metric("Crew duties", int(r.duties))
st.caption(
    f"{best} has the highest simulated mean contribution after delay charges, before crew costs. Results cover the selected round trips only."
)
st.subheader("Policy comparison")
labels = {
    "minutes": "Delay (min)",
    "p95_minutes": "P95 (min)",
    "before_delay": "Pre-delay ($)",
    "net": "Net ($)",
    "gain": "Δ vs economic ($)",
    "paired_se": "Δ MC SE ($)",
    "spill": "Unserved",
    "aircraft": "Aircraft",
    "duties": "Duties",
}
st.dataframe(result.rename(columns=labels).round(1))
st.caption(
    "Delay is the sum of propagated departure minutes per day. P95 is the 95th percentile of that total. MC SE measures simulation noise in the paired difference."
)
st.subheader(f"{selected}  /  aircraft schedule")
df = plans[selected].copy()
for col in ["start", "finish"]:
    df[col] = pd.to_datetime(df.date) + pd.to_timedelta(df[col], unit="min")
chart = (
    alt.Chart(df)
    .mark_bar(cornerRadius=3)
    .encode(
        x=alt.X("start:T", title="Atlanta local time", axis=alt.Axis(format="%H:%M")),
        x2="finish:T",
        y=alt.Y("aircraft:N", title=None),
        color=alt.Color(
            "city:N",
            title="Spoke",
            scale=alt.Scale(
                range=["#14639c", "#078476", "#ad5922", "#735497", "#3f6271"]
            ),
        ),
        tooltip=[
            "city",
            "outbound",
            "inbound",
            "tail",
            "seats",
            "duty",
            alt.Tooltip("start:T", format="%H:%M"),
            alt.Tooltip("finish:T", format="%H:%M"),
        ],
    )
)
st.altair_chart(chart.properties(height=400), width="stretch")
st.caption(
    "Each bar is an ATL round trip. Tail is the historical aircraft registration. The vertical axis shows reassigned aircraft."
)
st.download_button(
    "Download plan CSV", df.to_csv(index=False), file_name="atl-plan.csv"
)
with st.expander("Passenger forecasts and data limits"):
    st.write(
        "June passengers carried per departure, by direction. Flight-level passenger counts are simulated around these monthly means. Loads can understate unconstrained demand."
    )
    st.dataframe(fc.round(1))
    st.write(
        "May trip overruns inform planning. Separate June records inform evaluation. Neither actual cancellation risk nor crew disruptions are simulated."
    )
