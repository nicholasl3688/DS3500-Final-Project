# Saved Models page - every saved model with its main scores, and a delete button per row
import streamlit as st

from api_client import ApiError, delete_model, get_lab_options, get_models

st.set_page_config(page_title="Saved Models", layout="wide")
st.title("Saved Models")

try:
    models = get_models()
    default_ids = get_lab_options()["default_model_ids"].values()
except ApiError as exc:
    st.error(str(exc))
    st.stop()


@st.dialog("Delete model?")
def confirm_delete(model):
    st.write(f'Delete "{model["name"]}" (#{model["id"]})? This can\'t be undone.')
    if st.button("Delete", type="primary"):
        try:
            delete_model(model["id"])
        except ApiError as exc:
            st.error(str(exc))
        else:
            st.rerun()


widths = [1, 3, 1, 1, 2, 2, 1, 4, 1]
headers = ["ID", "Name", "Bond", "Type", "Accuracy", "Brier", "Months", "Weights", ""]
for col, header in zip(st.columns(widths), headers):
    col.write(f"**{header}**")

for m in models:
    weights = ", ".join(f"{k} {v:+.2f}" for k, v in (m["weights"] or {}).items())
    cells = [
        m["id"], m["name"], m["bond"], m["model_type"],
        f"{m['accuracy'] * 100:.1f}%", f"{m['brier']:.3f}", m["n_test"],
    ]
    cols = st.columns(widths)
    for col, cell in zip(cols, cells):
        col.write(cell)
    cols[7].caption(weights or "—")
    if m["id"] in default_ids:
        cols[8].caption("default")
    elif cols[8].button("🗑", key=f"delete_{m['id']}"):
        confirm_delete(m)
