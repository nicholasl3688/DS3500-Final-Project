# Track record page - how a saved model did on past months (cards + charts)
import altair as alt
import pandas as pd
import streamlit as st

from api_client import ApiError, get_models, get_track_record

st.set_page_config(page_title="Track Record", layout="wide")
st.title("Track Record")
st.write("Pick a saved model and see how it did, month by month, on months it never trained on.")

try:
    models = get_models(sort_by="brier")
except ApiError as error:
    st.error(str(error))
    st.stop()

if not models:
    st.info("No saved models yet. Train one on the Model Lab page.")
    st.stop()

labels = {m["id"]: f"#{m['id']} {m['name']} ({m['bond']}, {m['model_type']})" for m in models}
model_id = st.selectbox("Model", list(labels), format_func=labels.get)

try:
    data = get_track_record(model_id)
except ApiError as error:
    st.error(str(error))
    st.stop()

summary = data["summary"]
if summary is None:
    st.warning("This model has no saved predictions.")
    st.stop()

# cards
a, b, c, d = st.columns(4)
a.metric("Months tested", summary["months"])
b.metric("Accuracy", f"{summary['accuracy']:.1%}", f"{summary['accuracy_lift']:+.1%} vs best constant guess")
c.metric("Brier score", f"{summary['brier']:.3f}", f"baseline {summary['baseline_brier']:.3f} (lower is better)", delta_color="off")
d.metric("Hits / misses", f"{summary['hits']} / {summary['misses']}")

miss = summary["worst_miss"]
if miss:
    went = "up" if miss["actual_up"] == 1 else "down"
    st.caption(f"Worst miss: {miss['month']}. The model gave {miss['prob_up']:.1%} chance of a rise, but yields went {went}.")

series = pd.DataFrame(data["series"])
series["month"] = pd.to_datetime(series["month"])
series = series.set_index("month")

st.subheader("What the model predicted")
st.caption("Blue line = the model's chance that yields rise. Above the dashed line it calls 'up', below it calls 'down'. Red dots are months it got wrong.")
plot = series.reset_index()
plot["Result"] = plot["correct"].map({True: "Hit", False: "Miss"})
plot["Actually"] = plot["actual_up"].map({1: "Rose", 0: "Fell"})
base = alt.Chart(plot).encode(x=alt.X("month:T", title=None))
line = base.mark_line(color="#4c78a8").encode(y=alt.Y("prob_up:Q", title="Chance of rise", scale=alt.Scale(domain=[0, 1])))
half = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
misses = base.transform_filter(alt.datum.Result == "Miss").mark_circle(color="#e45756", size=45).encode(
    y="prob_up:Q", tooltip=["month:T", "prob_up:Q", "Actually:N"]
)
st.altair_chart(line + half + misses, width="stretch")

st.subheader("What actually happened")
st.caption("One block per month. Blue = yields rose, orange = yields fell.")
strip = alt.Chart(plot).mark_rect().encode(
    x=alt.X("month:T", title=None),
    color=alt.Color("Actually:N", scale=alt.Scale(domain=["Rose", "Fell"], range=["#4c78a8", "#f58518"]), legend=alt.Legend(title=None, orient="top")),
    tooltip=["month:T", "Actually:N", "prob_up:Q"],
).properties(height=50)
st.altair_chart(strip, width="stretch")

st.subheader("How wrong was it each month?")
st.caption("Each bar is how far the model's chance was from what happened (0 = spot on, 1 = completely wrong). Red bars are months it called the wrong direction. Black line = average of the last 12 months.")
err = alt.Chart(plot).encode(x=alt.X("month:T", title=None))
bars = err.mark_bar().encode(
    y=alt.Y("error:Q", title="Error", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("Result:N", scale=alt.Scale(domain=["Hit", "Miss"], range=["#9ecae9", "#e45756"]), legend=alt.Legend(title=None, orient="top")),
    tooltip=["month:T", "prob_up:Q", "Actually:N", "error:Q"],
)
avg = err.mark_line(color="white").encode(y="rolling_error:Q")
st.altair_chart(bars + avg, width="stretch")

st.subheader("Rolling 12-month accuracy")
st.line_chart(series[["rolling_accuracy"]].rename(columns={"rolling_accuracy": "Accuracy"}))

st.subheader("Does 70% mean 70%?")
st.caption("If the model is well calibrated, the two columns in each row are close.")
cal = pd.DataFrame(data["calibration"]).set_index("band")
st.bar_chart(cal[["avg_prob_up", "actual_up_rate"]].rename(columns={"avg_prob_up": "Model said", "actual_up_rate": "Actually rose"}))
st.dataframe(cal.rename(columns={"months": "Months", "avg_prob_up": "Avg predicted", "actual_up_rate": "Actual up rate"}))
