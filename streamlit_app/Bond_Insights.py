# Home page - what the app does and what each page is for
import streamlit as st

st.set_page_config(page_title="Bond Insights", layout="wide")
st.title("Bond Insights")
st.caption("Will a Treasury yield go up next month? Not financial advice.")

st.write(
    "This app predicts the chance that the 2-year, 5-year or 10-year Treasury yield "
    "is higher next month, using monthly economic data from FRED."
)

st.subheader("Pages")
st.markdown(
    "- **Model Lab**: train and save your own model\n"
    "- **Predict**: pick a model and a month, get the chance the yield rises\n"
    "- **Compare Models**: compare two saved models month by month\n"
    "- **Track Record**: see how a model did on past months\n"
    "- **Saved Models**: see or delete saved models"
)