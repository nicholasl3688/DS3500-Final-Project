# Compare models page - saved models side by side on the same test months
import pandas as pd
import streamlit as st

from api_client import ApiError, compare_models, get_models

st.set_page_config(page_title="Compare Models", layout="wide")
st.title("Compare Models")
st.write("Pick 2 to 4 saved models for the same bond and see who did better on the same months.")

bond = st.radio("Bond", ["gs10", "gs5", "gs2"], horizontal=True)

try:
    models = [m for m in get_models(sort_by="brier") if m["bond"] == bond]
except ApiError as error:
    st.error(str(error))
    st.stop()

if len(models) < 2:
    st.info(f"Need at least 2 saved {bond} models. Train another on the Model Lab page.")
    st.stop()

labels = {m["id"]: f"#{m['id']} {m['name']} ({m['model_type']}, {m['retrain']} retrain)" for m in models}
chosen = st.multiselect("Models", list(labels), default=list(labels)[:2], format_func=labels.get, max_selections=4)

if len(chosen) < 2:
    st.info("Pick at least 2 models.")
    st.stop()

try:
    data = compare_models(chosen)
except ApiError as error:
    st.error(str(error))
    st.stop()

if data["months_compared"] == 0:
    st.warning("These models have no test months in common.")
    st.stop()

names = {s["model_id"]: f"#{s['model_id']} {s['name']}" for s in data["scores"]}
best = names[data["best_brier_id"]]
st.success(f"Lowest Brier score over {data['months_compared']} shared months: {best}")

scores = pd.DataFrame(data["scores"])
scores["Model"] = scores["model_id"].map(names)
scores = scores.set_index("Model")[["accuracy", "brier", "avg_prob_up"]]
scores.columns = ["Accuracy", "Brier (lower is better)", "Avg predicted chance of rise"]
st.dataframe(scores.style.format("{:.3f}"))

col1, col2 = st.columns(2)
col1.subheader("Accuracy")
col1.bar_chart(scores[["Accuracy"]])
col2.subheader("Brier score")
col2.bar_chart(scores[["Brier (lower is better)"]])

st.subheader("Predicted chance of rise, month by month")
rows = []
for point in data["series"]:
    row = {"month": pd.to_datetime(point["month"]), "Actual (1 = rose)": point["actual_up"]}
    for model_id, prob in point["probs"].items():
        row[names[int(model_id)]] = prob
    rows.append(row)
st.line_chart(pd.DataFrame(rows).set_index("month"))

st.subheader("Where they disagree")
frame = pd.DataFrame(rows).set_index("month")
model_cols = [c for c in frame.columns if c != "Actual (1 = rose)"]
spread = frame[model_cols].max(axis=1) - frame[model_cols].min(axis=1)
top = frame.loc[spread.sort_values(ascending=False).index[:5]].round(2)
st.caption("The 5 months where the models' probabilities were furthest apart.")
st.dataframe(top)
