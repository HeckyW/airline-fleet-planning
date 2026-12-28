"""Optional second page. No CLI calls on load or in the default offline mode."""

import os

import pandas as pd
import streamlit as st

from history import encode
from loop import OPTIONS, run
from validation import Goal

st.set_page_config(page_title="Atlanta | Planning loop", layout="wide")
st.caption("ATLANTA   /   38 ROUND TRIPS   /   SIMULATED SCENARIOS")
st.title("How much delay can we avoid within budget?")
st.write(
    "Compare a proposed schedule with the economic plan. The solver enforces the "
    "fleet limit. Python checks the delay and contribution targets on a separate month."
)
live = os.getenv("FLEET_ENABLE_CODEX") == "1"
modes = ["offline", "codex"] if live else ["offline"]
mode = st.radio(
    "Policy selector",
    modes,
    horizontal=True,
    format_func=lambda m: "Offline rules" if m == "offline" else "Codex CLI",
)
if mode == "codex":
    st.warning(
        "Each round calls your signed-in Codex CLI. Goals, strategy descriptions "
        "and aggregate May results are sent to the model. Usage limits apply."
    )
else:
    st.caption(
        "Deterministic demonstration. No model calls. See README for local Codex mode."
    )

a, b, c = st.columns(3)
delay = a.slider("Minimum delay reduction (%)", 0, 100, 20)
extra = b.slider("Maximum extra aircraft", 0, 2, 1)
loss = c.number_input("Maximum contribution loss (%)", 0.0, 100.0, 1.0, 0.05)
a, b = st.columns(2)
price = a.slider("Delay cost ($ per minute)", 5, 250, 60, 5)
budget = b.slider("Maximum proposals", 1, len(OPTIONS), 5)
settings = (mode, delay, extra, loss, price, budget)
st.caption(
    "Daily contribution includes modeled delay charges and excludes crew costs. "
    "Try 90% delay reduction with zero extra aircraft to see a failed search."
)
if st.button("Run planning loop", type="primary"):
    st.session_state.pop("last_run", None)
    with st.spinner("Solving and checking candidate schedules…"):
        report, table = run(
            Goal(delay, extra, loss), mode=mode, budget=budget, price=price
        )
        st.session_state.last_run = (settings, report, table)

if "last_run" not in st.session_state:
    st.stop()
previous, report, table = st.session_state.last_run
if previous != settings:
    st.info("Settings changed. Run again to evaluate the new limits.")
    st.stop()

if report["stop"] == "agent_error":
    st.error(report["error"])
else:
    name = report["selected"]
    check = report["june_check"]
    if report["recommended"]:
        st.success(
            f"{name.capitalize()} met all three limits in validation and the June check."
        )
    elif report["validation_passed"]:
        st.warning(
            "The selected schedule missed a June limit. No recommendation or retry."
        )
    else:
        st.warning(
            "No tested plan met the validation limits. The closest comparison is "
            "shown for review only. Other schedules may still be feasible."
        )
    st.subheader(f"June check  /  {name.capitalize()} vs. economic")
    a, b, c = st.columns(3)
    a.metric(
        "Delay reduction",
        f"{check['delay_reduction_pct']:.2f}%",
        f"Minimum {delay}%",
        delta_color="off",
    )
    b.metric(
        "Extra aircraft",
        f"{check['extra_aircraft']:+d}",
        f"Maximum {extra}",
        delta_color="off",
    )
    c.metric(
        "Contribution loss",
        f"{check['loss_pct']:.3f}%",
        f"Maximum {loss:.2f}%",
        delta_color="off",
    )
    st.caption(
        "Negative loss indicates a gain. Only the economic and frozen selected plans "
        "see these 5,000 simulated days. June results never go back to the selector."
    )
    st.dataframe(pd.DataFrame(report["june"]).T.round(2))
    st.download_button(
        "Download selected schedule",
        table.to_csv(index=False),
        file_name=f"atl-{name}.csv",
        mime="text/csv",
    )

st.subheader("Decision history  /  May validation")
st.caption(
    f"Stop: {report['stop'].replace('_', ' ')}. Aircraft cap: {report['aircraft_cap']}. "
    f"Targeted turns protect arrivals from {report['protected_spoke']}."
)
for i, row in enumerate(report["attempts"]):
    strategy = row["strategy"]
    status = (
        "Infeasible"
        if row.get("infeasible")
        else "Pass"
        if row["passed"]
        else "Below target"
    )
    with st.expander(f"{i} · {strategy.capitalize()} · {status}", expanded=True):
        if i:
            st.caption(OPTIONS[strategy])
        st.text(row["reason"])
        if row.get("infeasible"):
            st.write(row["error"])
        else:
            st.write(
                f"Delay reduction {row['delay_reduction_pct']:.2f}%  /  "
                f"Extra aircraft {row['extra_aircraft']:+d}  /  "
                f"Contribution loss {row['loss_pct']:.3f}%"
            )
st.download_button(
    "Download run history",
    encode(report),
    file_name="planning-loop.json",
    mime="application/json",
)
