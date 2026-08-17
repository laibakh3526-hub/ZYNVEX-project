"""
================================================================================
 STREAMLIT GUI for heart_disease_prediction_system.py
================================================================================
IMPORTANT: heart_disease_prediction_system.py is NOT modified. This file only
IMPORTS it as a module and reuses its functions/data as-is.

Why a wrapper was needed (this is the "change"):
  The original file is a CONSOLE app. It uses two things that don't work in a
  web GUI:
    1. input()        -> blocks waiting for keyboard text in a terminal.
                          Streamlit has no terminal, so any function that
                          calls input() (ask_choice, ask_number,
                          collect_patient_data, predict_new_patient,
                          main_menu) cannot be reused directly. This file
                          rebuilds ONLY those bits using st.selectbox /
                          st.number_input instead, but still uses the
                          original SEX_MAP / CP_MAP / RESTECG_MAP /
                          SLOPE_MAP / THAL_MAP / YES_NO_MAP / FEATURE_COLUMNS
                          dictionaries unchanged, so the actual mapping of
                          words -> numbers is 100% the original code.
    2. plt.show()      -> opens a popup window and blocks until you close it.
                          There's no popup window in a browser. Fix: this
                          file sets matplotlib's backend to "Agg" (a
                          non-interactive backend) BEFORE importing the
                          original module. With "Agg", plt.show() silently
                          does nothing instead of popping up a window, and
                          the figure stays in memory so this file can grab
                          it with plt.gcf() and hand it to st.pyplot(). This
                          means plot_target_balance(), plot_model_comparison(),
                          plot_confusion_matrix_for_best_model() and
                          plot_prediction_probability() are called completely
                          UNCHANGED from the original file - only how the
                          resulting chart gets displayed is different.

Everything else (load_data, clean_data, split_and_scale, get_models,
train_and_evaluate, pick_best_model, save_artifacts, run_training_pipeline,
load_artifacts) is used exactly as defined in the original file.

HOW TO RUN:
  1. pip install streamlit pandas numpy scikit-learn matplotlib
  2. Put heart.csv, heart_disease_prediction_system.py and app.py in the
     same folder (or upload heart.csv from the sidebar once the app is running)
  3. streamlit run app.py
================================================================================
"""

import io
import os
import contextlib

import matplotlib
matplotlib.use("Agg")  # <-- must happen BEFORE importing the original module
import matplotlib.pyplot as plt

import streamlit as st
import pandas as pd

import heart_disease_prediction_system as hd  # the ORIGINAL, unchanged file


# --------------------------------------------------------------------------
# Small helpers (new code, only used to bridge original functions to the GUI)
# --------------------------------------------------------------------------
def show_last_figure():
    """Grab whatever matplotlib figure the original plotting function just
    drew (via plt.show(), which is a no-op under the Agg backend) and render
    it inline in the Streamlit page."""
    fig = plt.gcf()
    st.pyplot(fig)
    plt.close(fig)


def run_captured(func, *args, **kwargs):
    """Run an original function that uses print(), capturing its console
    output so it can be shown inside the app instead of a terminal."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = func(*args, **kwargs)
    return result, buf.getvalue()


# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(page_title="Heart Disease Prediction System", page_icon="\u2764\ufe0f", layout="wide")
st.title("\u2764\ufe0f Heart Disease Prediction System")
st.caption(
    "Streamlit GUI on top of the original console script "
    "`heart_disease_prediction_system.py` (imported unchanged)."
)

st.sidebar.header("Dataset")
uploaded = st.sidebar.file_uploader("Upload heart.csv", type=["csv"])
if uploaded is not None:
    with open(hd.DATA_PATH, "wb") as f:
        f.write(uploaded.getbuffer())
    st.sidebar.success("heart.csv saved.")

data_ready = os.path.exists(hd.DATA_PATH)
model_ready = os.path.exists(hd.MODEL_PATH)

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Menu (same 4 options as the original console menu)",
    [
        "1. Dataset / Project Info",
        "2. Model Accuracy Report",
        "3. Predict a Patient",
        "4. Confusion Matrix",
        "Train / Retrain Model",
    ],
)

if not data_ready:
    st.warning("Upload `heart.csv` from the sidebar to get started.")
    st.stop()

if not model_ready and page != "Train / Retrain Model":
    st.info("No trained model found yet.")
    if st.button("Train model now"):
        with st.spinner("Training all 6 models..."):
            _, log = run_captured(hd.run_training_pipeline)
        st.subheader("Target Class Balance")
        show_last_figure()
        with st.expander("Full console log"):
            st.code(log, language="text")
        st.success("Model trained and saved. Pick another menu item from the sidebar.")
    st.stop()


# --------------------------------------------------------------------------
# Train / Retrain Model
# --------------------------------------------------------------------------
if page == "Train / Retrain Model":
    st.header("Train / Retrain Model")
    st.write(
        "Runs the original `run_training_pipeline()` unchanged: "
        "load \u2192 explore \u2192 clean \u2192 train 6 models \u2192 pick best \u2192 save."
    )
    if st.button("Run training pipeline"):
        with st.spinner("Training all 6 models..."):
            _, log = run_captured(hd.run_training_pipeline)
        st.subheader("Target Class Balance")
        show_last_figure()
        with st.expander("Full console log"):
            st.code(log, language="text")
        st.success("Model trained and saved.")

# --------------------------------------------------------------------------
# The other 3 menu pages need a trained model
# --------------------------------------------------------------------------
else:
    model, scaler, report = hd.load_artifacts()
    if model is None:
        st.error("Could not load a trained model. Please train first.")
        st.stop()

    # ---- 1. Dataset / Project Info -----------------------------------
    if page.startswith("1"):
        st.header("Dataset / Project Info")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Disease predicted", "Heart Disease")
            st.metric("Best model", report["best_model_name"])
        with col2:
            st.write("**Features used:**")
            st.write(", ".join(report["feature_columns"]))

        df, _ = run_captured(hd.load_data)
        st.write("**Sample of the dataset:**")
        st.dataframe(df.head(10))

        st.write("**Target class balance:**")
        hd.plot_target_balance(df)  # original function, unchanged
        show_last_figure()

    # ---- 2. Model Accuracy Report --------------------------------------
    elif page.startswith("2"):
        st.header("Model Accuracy Report")
        rows = [
            {
                "Model": name,
                "Accuracy": scores["accuracy"],
                "Precision": scores["precision"],
                "Recall": scores["recall"],
                "F1-score": scores["f1_score"],
            }
            for name, scores in report["all_results"].items()
        ]
        results_df = pd.DataFrame(rows).set_index("Model")
        st.dataframe(results_df.style.highlight_max(axis=0, color="#c6f6d5"))
        st.success(f"Model currently used for prediction: **{report['best_model_name']}**")

        st.subheader("Comparison chart")
        hd.plot_model_comparison(report["all_results"])  # original function, unchanged
        show_last_figure()

    # ---- 3. Predict a Patient -------------------------------------------
    elif page.startswith("3"):
        st.header("Predict Disease for a New Patient")
        st.caption("Same categorical wording and same word\u2192number maps as the console version.")

        with st.form("patient_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Patient's age (years)", min_value=1, max_value=120, value=50)
                sex_label = st.selectbox("Sex", list(hd.SEX_MAP.keys()))
                cp_label = st.selectbox("What kind of chest pain does the patient have?", list(hd.CP_MAP.keys()))
                trestbps = st.number_input("Resting blood pressure (normal ~120)", min_value=50, max_value=250, value=120)
            with c2:
                chol = st.number_input("Cholesterol level (normal ~200)", min_value=100, max_value=600, value=200)
                fbs_label = st.selectbox("Is fasting blood sugar high (over 120)?", list(hd.YES_NO_MAP.keys()))
                restecg_label = st.selectbox("Resting heart test (ECG) result", list(hd.RESTECG_MAP.keys()))
                thalach = st.number_input("Highest heart rate reached during exercise", min_value=50, max_value=250, value=150)
            with c3:
                exang_label = st.selectbox("Does exercise cause chest pain?", list(hd.YES_NO_MAP.keys()))
                oldpeak = st.number_input("Heart stress test score (oldpeak, usually 0-4)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
                slope_label = st.selectbox("How did heart rate change at peak exercise?", list(hd.SLOPE_MAP.keys()))
                ca = st.number_input("Number of major blood vessels blocked (0-4)", min_value=0, max_value=4, value=0)
                thal_label = st.selectbox("Blood flow test (thalassemia) result", list(hd.THAL_MAP.keys()))

            submitted = st.form_submit_button("Predict")

        if submitted:
            # Build the row exactly like the original collect_patient_data(),
            # using the original unchanged maps and FEATURE_COLUMNS order.
            patient = pd.DataFrame(
                [[
                    age,
                    hd.SEX_MAP[sex_label],
                    hd.CP_MAP[cp_label],
                    trestbps,
                    chol,
                    hd.YES_NO_MAP[fbs_label],
                    hd.RESTECG_MAP[restecg_label],
                    thalach,
                    hd.YES_NO_MAP[exang_label],
                    oldpeak,
                    hd.SLOPE_MAP[slope_label],
                    ca,
                    hd.THAL_MAP[thal_label],
                ]],
                columns=hd.FEATURE_COLUMNS,
            )

            patient_scaled = scaler.transform(patient)
            prediction = model.predict(patient_scaled)[0]
            probability = (
                model.predict_proba(patient_scaled)[0][1] * 100
                if hasattr(model, "predict_proba")
                else None
            )

            if prediction == 1:
                st.error("Result: The model predicts the patient **LIKELY HAS** heart disease.")
            else:
                st.success("Result: The model predicts the patient is **UNLIKELY** to have heart disease.")

            if probability is not None:
                st.metric("Estimated probability of heart disease", f"{probability:.2f}%")
                hd.plot_prediction_probability(probability)  # original function, unchanged
                show_last_figure()

            st.caption(f"Prediction made using: {report['best_model_name']}")

    # ---- 4. Confusion Matrix --------------------------------------------
    elif page.startswith("4"):
        st.header("Confusion Matrix (Best Model)")
        hd.plot_confusion_matrix_for_best_model(report)  # original function, unchanged
        show_last_figure()
