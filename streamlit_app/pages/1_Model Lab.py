# Model Lab page - pick settings, train and save a model, see how it scores
import pandas as pd
import streamlit as st

from api_client import ApiError, delete_model, get_lab_options, get_model, train_model

st.set_page_config(page_title="Model Lab", layout="wide")
st.title("Model Lab")

# the choices for the controls come from the API
try:
    options = get_lab_options()
except ApiError as exc:
    st.error(str(exc))
    st.stop()
defaults = options["default_settings"]

# readable names for the feature picker (only changes what's shown, not what's sent)
FEATURE_LABELS = {
    "own_change_1m": "Last month's yield change",
    "payrolls_chg": "Jobs added (monthly)",
    "unemp_chg_3m": "Unemployment change (3 mo)",
    "fed_funds_chg_3m": "Fed rate change (3 mo)",
    "inflation_chg_3m": "Inflation change (3 mo)",
    "curve_slope": "Yield curve slope (10y - 2y)",
    "credit_spread": "Credit spread (Baa - Aaa)",
    "fed_funds": "Fed funds rate",
    "yield_mom_3m": "Yield change (3 mo)",
    "yield_mom_6m": "Yield change (6 mo)",
    "inflation_yoy": "Inflation (yearly %)",
    "real_rate": "Real rate (yield - inflation)",
    "unemp_change": "Unemployment change (1 mo)",
    "indpro_growth": "Industrial production growth",
}


def pct(value):
    return "—%" if value is None else f"{value * 100:.1f}%"


def gap(value, default_value, scale=100, digits=1):
    """Text like '+2.1 vs default' for st.metric's little arrow."""
    if value is None or default_value is None:
        return None
    return f"{(value - default_value) * scale:+.{digits}f} vs default"


settings_col, results_col = st.columns(2, gap="large", border=True)

# left side: settings
with settings_col:
    st.subheader("Settings")
    # a form waits for the button, so moving a slider doesn't rerun the page
    with st.form("train_form", border=False):
        name = st.text_input("Model name", placeholder="My model")
        bond = st.selectbox("Bond", options["bonds"], index=options["bonds"].index(defaults["bond"]))
        model_type = st.selectbox(
            "Model type",
            options["model_types"],
            index=options["model_types"].index(defaults["model_type"]),
        )
        features = st.multiselect(
            "Features",
            options["features"],
            default=defaults["features"],
            format_func=lambda f: FEATURE_LABELS.get(f, f),  # display only; values stay column names
        )
        train_start, train_end = st.slider(
            "Training years", 1976, 2014, (defaults["train_start"], defaults["train_end"])
        )
        move_cutoff = st.slider(
            "Tiny-move cutoff", 0.0, 0.5, float(defaults["move_cutoff"]), step=0.05
        )
        retrain = st.selectbox(
            "Retraining",
            options["retrain_modes"],
            index=options["retrain_modes"].index(defaults["retrain"]),
        )
        submitted = st.form_submit_button("Train and save")

    if submitted and not features:
        st.error("Pick at least one feature.")
    elif submitted:
        settings = {
            "name": name.strip() or "unnamed",
            "bond": bond,
            "model_type": model_type,
            "features": features,
            "train_start": train_start,
            "train_end": train_end,
            "move_cutoff": move_cutoff,
            "retrain": retrain,
        }
        with st.spinner("Training..."):
            try:
                st.session_state["lab_model"] = train_model(settings)
            except ApiError as exc:
                st.error(str(exc))

# right side: results (empty until a model is trained)
model = st.session_state.get("lab_model")

with results_col:
    st.subheader("Results")

    notice = st.session_state.pop("lab_notice", None)
    if notice:
        st.info(notice)

    if model is None:
        default = None
    else:
        st.success(f'Saved "{model["name"]}" as model #{model["id"]}')
        try:
            default = get_model(options["default_model_ids"][model["bond"]])
        except ApiError:
            default = None  # no default to compare against; just show the numbers
    d = default or {}

    # the 3 numbers side by side
    acc_col, real_col, brier_col = st.columns(3)
    if model is None:
        acc_col.metric("Accuracy", "—%")
        real_col.metric("Accuracy on real moves", "—%")
        brier_col.metric("Brier score", "—/1")
    else:
        acc_col.metric("Accuracy", pct(model["accuracy"]), gap(model["accuracy"], d.get("accuracy")))
        real_col.metric(
            "Accuracy on real moves",
            pct(model["accuracy_real_moves"]),
            gap(model["accuracy_real_moves"], d.get("accuracy_real_moves")),
        )
        brier_col.metric(
            "Brier score",
            f"{model['brier']:.3f}/1",
            gap(model["brier"], d.get("brier"), scale=1, digits=3),
            delta_color="inverse",  # lower Brier is better, so down = green
        )
        st.caption(f"Tested on {model['n_test']} months. Coin flip: 50% accuracy, 0.250 Brier.")

    # weights chart
    st.write("**Feature weights**")
    with st.container(height=300, border=True):
        if model is None:
            st.caption("Train a model to see its results.")
        elif model["weights"]:
            weights = pd.DataFrame(
                {"weight": model["weights"]}
            ).sort_values("weight")
            st.bar_chart(weights, horizontal=True, height=260)
        else:
            st.caption("Gradient boosting doesn't have feature weights.")

    # discard button, bottom right (only after a model is saved)
    if model is not None:
        with st.container(horizontal=True):
            st.space("stretch")
            if st.button("Discard this model"):
                try:
                    delete_model(model["id"])
                except ApiError as exc:
                    st.error(str(exc))
                else:
                    del st.session_state["lab_model"]
                    st.session_state["lab_notice"] = f'Discarded "{model["name"]}".'
                    st.rerun()
