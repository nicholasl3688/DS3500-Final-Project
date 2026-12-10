# Compare models page - saved models side by side on the same test months
import altair as alt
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
st.caption("One line per model. Above the dashed line a model calls 'up', below it calls 'down'. A red dot (with the model's color around it) marks a month that model got wrong.")
long_rows = []
for point in data["series"]:
    for model_id, prob in point["probs"].items():
        called_up = prob >= 0.5
        long_rows.append(
            {
                "month": pd.to_datetime(point["month"]),
                "Model": names[int(model_id)],
                "prob_up": prob,
                "Actually": "Rose" if point["actual_up"] == 1 else "Fell",
                "Wrong": called_up != (point["actual_up"] == 1),
            }
        )
long_df = pd.DataFrame(long_rows)
palette = ["#4c78a8", "#54a24b", "#b279a2", "#9d755d"]
color = alt.Color("Model:N", scale=alt.Scale(domain=list(names.values()), range=palette[: len(names)]), legend=alt.Legend(title=None, orient="top"))
base = alt.Chart(long_df).encode(x=alt.X("month:T", title=None))
lines = base.mark_line().encode(y=alt.Y("prob_up:Q", title="Chance of rise", scale=alt.Scale(domain=[0, 1])), color=color)
half = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
misses = base.transform_filter(alt.datum.Wrong == True).mark_circle(fill="#e45756", size=55, strokeWidth=2).encode(
    y="prob_up:Q", stroke=color, tooltip=["month:T", "Model:N", "prob_up:Q", "Actually:N"]
)
st.altair_chart(lines + half + misses, width="stretch")

st.subheader("What actually happened")
st.caption("One block per month. Blue = yields rose, orange = yields fell.")
actual_df = pd.DataFrame(
    {"month": [pd.to_datetime(p["month"]) for p in data["series"]], "Actually": ["Rose" if p["actual_up"] == 1 else "Fell" for p in data["series"]]}
)
strip = alt.Chart(actual_df).mark_rect().encode(
    x=alt.X("month:T", title=None),
    color=alt.Color("Actually:N", scale=alt.Scale(domain=["Rose", "Fell"], range=["#4c78a8", "#f58518"]), legend=alt.Legend(title=None, orient="top")),
).properties(height=50)
st.altair_chart(strip, width="stretch")

st.subheader("Where they disagree")
frame = long_df.pivot(index="month", columns="Model", values="prob_up")
frame["Actual (1 = rose)"] = [p["actual_up"] for p in data["series"]]
model_cols = [c for c in frame.columns if c != "Actual (1 = rose)"]
spread = frame[model_cols].max(axis=1) - frame[model_cols].min(axis=1)
top = frame.loc[spread.sort_values(ascending=False).index[:5]].round(2)
st.caption("The 5 months where the models' probabilities were furthest apart.")
st.dataframe(top)
