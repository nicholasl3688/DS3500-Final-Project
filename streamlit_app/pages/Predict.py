# Predict page - pick a saved model and a month, see the chance its yield goes up next month, try what-if values
import pandas as pd
import streamlit as st

from api_client import ApiError, get_models, predict

st.set_page_config(page_title="Predict", layout="wide")
st.title("Predict")
st.caption("Chance that a Treasury yield goes up next month, from the saved model you pick. Not financial advice.")

MONTHS = ["Latest"] + list(pd.date_range("1977-01-01", pd.Timestamp.today(), freq="MS").strftime("%Y-%m"))[::-1]
FEATURE_LABELS = {
    "own_change_1m": "Last month's change in this yield (pts)",
    "payrolls_chg": "Jobs added last month (thousands)",
    "unemp_chg_3m": "3-month change in unemployment (pts)",
    "fed_funds_chg_3m": "3-month change in Fed funds rate (pts)",
    "inflation_chg_3m": "3-month change in inflation (pts)",
    "curve_slope": "Yield curve slope, 10-yr minus 2-yr (pts)",
}

# the models to pick from: the 3 defaults (ids 1-3) first, then everything saved in the Model Lab
try:
    models = get_models(sort_by="id")
except ApiError as exc:
    st.error(str(exc))
    st.stop()
MODEL_CHOICES = {f"#{m['id']} {m['name']} ({m['bond'].upper()}, {m['model_type']})": m["id"] for m in models}
if not MODEL_CHOICES:
    st.warning("No saved models yet. Run python -m scripts.train first.")
    st.stop()


def run_prediction(model_id, month, what_if=None):
    """Ask the API for one prediction. Shows the error and returns None if it fails."""
    body = {"model_id": model_id, "what_if": what_if or {}}
    if month != "Latest":
        body["month"] = month
    try:
        with st.spinner("Predicting..."):  # Model Lab models are retrained first, which takes a moment
            return predict(body)
    except ApiError as exc:
        st.error(str(exc))
        return None


def show_result(result):
    """One result card: the chance, the leaning, what really happened, and the inputs."""
    st.subheader(f"#{result['model_id']} {result['model_name']} ({result['bond'].upper()}), {result['month']}")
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


# 1. pick a model and a month
with st.form("predict_form"):
    model_col, month_col = st.columns(2)
    model_label = model_col.selectbox("Model", list(MODEL_CHOICES))
    month = month_col.selectbox("Month", MONTHS)
    if st.form_submit_button("Predict"):
        st.session_state["predict_result"] = run_prediction(MODEL_CHOICES[model_label], month)

result = st.session_state.get("predict_result")
if result is None:
    st.info("Pick a model and a month, then press Predict.")
    st.stop()

show_result(result)

# 2. what if: move this model's factors and predict again
with st.expander("What if? Change the factors"):
    with st.form("what_if_form"):
        what_if = {}
        for name, value in result["features"].items():  # one slider per feature this model uses
            span = max(abs(value), 1.0) * 2  # room to move either way
            what_if[name] = st.slider(
                FEATURE_LABELS.get(name, name), value - span, value + span, value
            )
        if st.form_submit_button("Predict with these values"):
            changed = run_prediction(result["model_id"], result["month"], what_if)
            if changed is not None:
                before = result["probability_up"] * 100
                after = changed["probability_up"] * 100
                st.metric("Chance with your values", f"{after:.1f}%", f"{after - before:+.1f} pts vs real values")

# 3. compare: a second model or month side by side
with st.expander("Compare with another model or month"):
    with st.form("compare_form"):
        model_col, month_col = st.columns(2)
        other_model = model_col.selectbox("Model", list(MODEL_CHOICES), key="other_model")
        other_month = month_col.selectbox("Month", MONTHS, key="other_month")
        compare = st.form_submit_button("Compare")
    if compare:
        other = run_prediction(MODEL_CHOICES[other_model], other_month)
        if other is not None:
            left, right = st.columns(2, border=True)
            with left:
                show_result(result)
            with right:
                show_result(other)
                