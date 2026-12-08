import pandas as pd
import streamlit as st

from api_client import ApiError, get_indicator_catalog, get_indicator_history

st.title("Indicator history")

try:
    catalog = get_indicator_catalog()
except ApiError as exc:
    st.error(str(exc))
    st.stop()

available = [item for item in catalog if item["first_month"]]
if not available:
    st.info("No data loaded yet. Run: python -m scripts.download_fred, then python -m scripts.load_db")
    st.stop()

by_label = {item["label"]: item for item in available}
choice = st.selectbox("Indicator", list(by_label))
info = by_label[choice]

first = pd.Timestamp(info["first_month"] + "-01").date()
last = pd.Timestamp(info["last_month"] + "-01").date()
default_start = max(first, (pd.Timestamp(last) - pd.DateOffset(years=10)).date())

picked = st.date_input("Date range", value=(default_start, last), min_value=first, max_value=last)
if len(picked) != 2:
    st.info("Pick an end date to draw the chart.")
    st.stop()
start, end = picked

try:
    data = get_indicator_history(info["name"], start.strftime("%Y-%m"), end.strftime("%Y-%m"))
except ApiError as exc:
    st.error(str(exc))
    st.stop()

if data["count"] == 0:
    st.warning("No data for this date range.")
    st.stop()

df = pd.DataFrame(data["points"])
df["month"] = pd.to_datetime(df["month"])
df = df.set_index("month")

st.caption(f"{data['label']} ({data['unit']}), {data['count']} months")
st.line_chart(df["value"], y_label=data["unit"])

with st.expander("Show the numbers"):
    st.dataframe(df.rename(columns={"value": data["unit"]}))
