# Predict page - pick a bond and a month, see the chance its yield goes up next month, try what-if values
import pandas as pd
import streamlit as st

from api_client import ApiError, predict

st.set_page_config(page_title="Predict", layout="wide")
st.title("Predict")
st.caption("Chance that a Treasury yield goes up next month, from the saved default model. Not financial advice.")

BONDS = {"10-year (GS10)": "gs10", "5-year (GS5)": "gs5", "2-year (GS2)": "gs2"}
MONTHS = ["Latest"] + list(pd.date_range("1977-01-01", pd.Timestamp.today(), freq="MS").strftime("%Y-%m"))[::-1]
FEATURE_LABELS = {
    "own_change_1m": "Last month's change in this yield (pts)",
    "payrolls_chg": "Jobs added last month (thousands)",
    "unemp_chg_3m": "3-month change in unemployment (pts)",
    "fed_funds_chg_3m": "3-month change in Fed funds rate (pts)",
    "inflation_chg_3m": "3-month change in inflation (pts)",
    "curve_slope": "Yield curve slope, 10-yr minus 2-yr (pts)",
}


def run_prediction(bond, month, what_if=None):
    """Ask the API for one prediction. Shows the error and returns None if it fails."""
    body = {"bond": bond, "what_if": what_if or {}}
    if month != "Latest":
        body["month"] = month
    try:
        return predict(body)
    except ApiError as exc:
        st.error(str(exc))
        return None


def show_result(result, title):
    """One result card: the chance, the leaning, what really happened, and the inputs."""
    st.subheader(title)
    st.metric("Chance the yield goes up", f"{result['probability_up'] * 100:.1f}%")
    st.write(f"Leaning **{result['leaning']}** for the month after {result['month']}")
    if result["actual_up"] is None:
        st.caption("Outcome not known yet.")
    elif result["actual_up"] == 1:
        st.caption("What happened: the yield went up.")
    else:
        st.caption("What happened: the yield did not go up.")
    factors = pd.DataFrame(
        {"value": [round(v, 3) for v in result["features"].values()]},
        index=[FEATURE_LABELS.get(name, name) for name in result["features"]],
    )
    st.dataframe(factors)


# 1. pick a bond and a month
with st.form("predict_form"):
    bond_col, month_col = st.columns(2)
    bond_label = bond_col.selectbox("Bond", list(BONDS))
    month = month_col.selectbox("Month", MONTHS)
    if st.form_submit_button("Predict"):
        st.session_state["predict_result"] = run_prediction(BONDS[bond_label], month)

result = st.session_state.get("predict_result")
if result is None:
    st.info("Pick a bond and a month, then press Predict.")
    st.stop()

show_result(result, f"{result['bond'].upper()}, {result['month']}")

# 2. what if: move the factors and predict again
with st.expander("What if? Change the factors"):
    with st.form("what_if_form"):
        what_if = {}
        for name, value in result["features"].items():
            span = max(abs(value), 1.0) * 2  # room to move either way
            what_if[name] = st.slider(
                FEATURE_LABELS.get(name, name), value - span, value + span, value
            )
        if st.form_submit_button("Predict with these values"):
            changed = run_prediction(result["bond"], result["month"], what_if)
            if changed is not None:
                before = result["probability_up"] * 100
                after = changed["probability_up"] * 100
                st.metric("Chance with your values", f"{after:.1f}%", f"{after - before:+.1f} pts vs real values")

# 3. compare: a second bond or month side by side
with st.expander("Compare with another bond or month"):
    with st.form("compare_form"):
        bond_col, month_col = st.columns(2)
        other_bond = bond_col.selectbox("Bond", list(BONDS), key="other_bond")
        other_month = month_col.selectbox("Month", MONTHS, key="other_month")
        compare = st.form_submit_button("Compare")
    if compare:
        other = run_prediction(BONDS[other_bond], other_month)
        if other is not None:
            left, right = st.columns(2, border=True)
            with left:
                show_result(result, f"{result['bond'].upper()}, {result['month']}")
            with right:
                show_result(other, f"{other['bond'].upper()}, {other['month']}")