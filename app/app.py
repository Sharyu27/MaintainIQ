"""MaintainIQ – Predictive Maintenance System (Streamlit Application)."""

import json
import sys
from pathlib import Path

# Ensure both project root and app/ are importable whether run from root or app/
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for path_str in (str(PROJECT_ROOT), str(APP_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

import streamlit as st

from components import (
    PRESETS,
    SENSOR_BOUNDS,
    VALID_TYPES,
    build_input_dataframe,
    compute_engineered_preview,
    make_confusion_matrix_chart,
    make_cv_comparison_chart,
    make_risk_gauge,
    make_shap_bar_chart,
    validate_sensor_inputs,
)
from src.explainability import (
    build_tree_explainer,
    explain_single_prediction,
    load_model_pipeline,
)

MODEL_PATH = PROJECT_ROOT / "models/best_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models/metrics.json"
FIGURES_DIR = PROJECT_ROOT / "reports/figures"
LOCKED_THRESHOLD = 0.39


@st.cache_resource
def get_model_and_explainer():
    """Load the locked Random Forest pipeline and TreeExplainer once."""
    pipeline = load_model_pipeline(MODEL_PATH)
    explainer = build_tree_explainer(pipeline)
    return pipeline, explainer


@st.cache_data
def get_metrics() -> dict:
    """Load saved Phase 4 evaluation metrics."""
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        [data-testid="stSidebar"] {
            background-color: #0B1220;
            border-right: 1px solid #263445;
        }
        [data-testid="stMetric"] {
            background-color: #1F2937;
            border: 1px solid #263445;
            border-radius: 10px;
            padding: 0.75rem 1rem;
        }
        [data-testid="stMetricLabel"] { color: #9CA3AF; }
        [data-testid="stMetricValue"] { color: #F9FAFB; }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #1F2937;
            border-color: #263445 !important;
            border-radius: 10px;
        }
        .stButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] > button {
            background-color: #2DD4BF;
            color: #0B1220;
            border: none;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            background-color: #14B8A6;
            color: #0B1220;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_overview(metrics: dict) -> None:
    st.title("MaintainIQ – Predictive Maintenance")
    st.caption("Supervised ML system predicting industrial machine failures from sensor telemetry.")

    test_tuned = metrics["test_evaluation_selected_threshold"]
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Test F1-Score", f"{test_tuned['f1'] * 100:.2f}%")
    col2.metric("Recall", f"{test_tuned['recall'] * 100:.2f}%")
    col3.metric("Precision", f"{test_tuned['precision'] * 100:.2f}%")
    col4.metric("PR-AUC", f"{test_tuned['pr_auc']:.4f}")
    col5.metric("ROC-AUC", f"{test_tuned['roc_auc']:.4f}")

    st.markdown("")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Dataset Summary")
            st.markdown(
                "**AI4I 2020** · 10,000 rows (`8,000` train / `2,000` test)  \n"
                "Failure rate: **3.39%** (`339` failures) · 6 raw sensors + 2 engineered features"
            )
    with right:
        with st.container(border=True):
            st.subheader("Production Model")
            st.markdown(
                f"**Random Forest** (`200` trees) · Threshold: **`{LOCKED_THRESHOLD:.2f}`**  \n"
                "Test set (`2,000` rows): `57 TP` · `11 FN` · `4 FP` · `1,928 TN`"
            )


def _apply_preset(preset_name: str) -> None:
    preset = PRESETS[preset_name]
    st.session_state["input_type"] = preset["Type"]
    st.session_state["input_air_temp"] = preset["Air temperature [K]"]
    st.session_state["input_proc_temp"] = preset["Process temperature [K]"]
    st.session_state["input_speed"] = preset["Rotational speed [rpm]"]
    st.session_state["input_torque"] = preset["Torque [Nm]"]
    st.session_state["input_wear"] = preset["Tool wear [min]"]
    st.session_state.pop("last_result", None)


def render_prediction(pipeline, explainer) -> None:
    st.title("Failure Prediction")
    st.caption(f"Classifies a machine as Failure Predicted when probability ≥ {LOCKED_THRESHOLD:.2f}.")

    if "input_type" not in st.session_state:
        _apply_preset("Normal Machine")

    st.subheader("Machine Inputs")
    pcol1, pcol2, _ = st.columns([1, 1, 3])
    if pcol1.button("Load Normal Preset", width="stretch"):
        _apply_preset("Normal Machine")
    if pcol2.button("Load High-Risk Preset", width="stretch"):
        _apply_preset("High-Risk Machine")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        machine_type = c1.selectbox(
            "Machine Quality Type",
            options=list(VALID_TYPES),
            key="input_type",
            help="Product quality variant: L (Low), M (Medium), H (High).",
        )
        air_temp = c2.number_input(
            "Air temperature [K]",
            min_value=250.0,
            max_value=350.0,
            step=0.1,
            format="%.1f",
            key="input_air_temp",
            help=f"Observed range: {SENSOR_BOUNDS['Air temperature [K]']['min']}–{SENSOR_BOUNDS['Air temperature [K]']['max']} K",
        )
        proc_temp = c3.number_input(
            "Process temperature [K]",
            min_value=250.0,
            max_value=360.0,
            step=0.1,
            format="%.1f",
            key="input_proc_temp",
            help=f"Observed range: {SENSOR_BOUNDS['Process temperature [K]']['min']}–{SENSOR_BOUNDS['Process temperature [K]']['max']} K",
        )

        c4, c5, c6 = st.columns(3)
        rot_speed = c4.number_input(
            "Rotational speed [rpm]",
            min_value=1.0,
            max_value=5000.0,
            step=10.0,
            format="%.0f",
            key="input_speed",
            help=f"Observed range: {SENSOR_BOUNDS['Rotational speed [rpm]']['min']:.0f}–{SENSOR_BOUNDS['Rotational speed [rpm]']['max']:.0f} rpm",
        )
        torque = c5.number_input(
            "Torque [Nm]",
            min_value=0.0,
            max_value=150.0,
            step=0.5,
            format="%.1f",
            key="input_torque",
            help=f"Observed range: {SENSOR_BOUNDS['Torque [Nm]']['min']}–{SENSOR_BOUNDS['Torque [Nm]']['max']} Nm",
        )
        tool_wear = c6.number_input(
            "Tool wear [min]",
            min_value=0.0,
            max_value=400.0,
            step=1.0,
            format="%.0f",
            key="input_wear",
            help=f"Observed range: {SENSOR_BOUNDS['Tool wear [min]']['min']:.0f}–{SENSOR_BOUNDS['Tool wear [min]']['max']:.0f} min",
        )

        submitted = st.form_submit_button("Run Prediction & SHAP Analysis", type="primary")

    user_inputs = {
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": proc_temp,
        "Rotational speed [rpm]": rot_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
    }

    errors, warnings = validate_sensor_inputs(user_inputs)
    for err in errors:
        st.error(err)
    for warn in warnings:
        st.warning(warn)

    if errors:
        return

    st.subheader("Engineered Features")
    temp_diff, power_w = compute_engineered_preview(user_inputs)
    p1, p2 = st.columns(2)
    p1.metric("Temperature Difference [K]", f"{temp_diff:.2f} K")
    p2.metric("Mechanical Power [W]", f"{power_w:,.1f} W")

    if submitted or "last_result" not in st.session_state:
        input_df = build_input_dataframe(user_inputs)
        explanation_result = explain_single_prediction(
            pipeline, input_df, threshold=LOCKED_THRESHOLD, explainer=explainer
        )
        st.session_state["last_result"] = explanation_result

    result = st.session_state["last_result"]
    prob = result["probability"]
    pred = result["prediction"]

    st.divider()
    res_left, res_right = st.columns([1, 1.35])
    with res_left:
        st.subheader("Prediction Results")
        if pred == 1:
            st.error(f"**FAILURE PREDICTED** — Risk: **{prob * 100:.2f}%** (≥ {LOCKED_THRESHOLD * 100:.0f}%)")
        else:
            st.success(f"**NORMAL OPERATION** — Risk: **{prob * 100:.2f}%** (< {LOCKED_THRESHOLD * 100:.0f}%)")
        st.plotly_chart(make_risk_gauge(prob, LOCKED_THRESHOLD), width="stretch")
        additivity_diff = abs(result["shap_sum_check"] - prob)
        st.caption(
            f"Model risk estimate (not a guaranteed outcome) · Baseline `{result['base_value']:.4f}` · "
            f"Additivity check `{result['shap_sum_check']:.4f}` (diff `{additivity_diff:.2e}`)."
        )

    with res_right:
        st.subheader("Feature Explanation")
        st.plotly_chart(make_shap_bar_chart(result["contributions"]), width="stretch")
        st.caption("SHAP shows model probability contributions, not proven physical causation.")

    with st.expander("Detailed SHAP Contributions Table"):
        display_df = result["contributions"].copy()
        display_df["Feature Value"] = display_df["Feature Value"].round(3)
        display_df["SHAP Value"] = display_df["SHAP Value"].map(lambda x: f"{x:+.4f}")
        display_df["Abs SHAP"] = display_df["Abs SHAP"].round(4)
        st.dataframe(display_df, width="stretch", hide_index=True)


def render_analytics(metrics: dict) -> None:
    st.title("Model & SHAP Analytics")
    st.caption("Training cross-validation benchmarks, held-out test results, and global SHAP drivers.")

    st.plotly_chart(make_cv_comparison_chart(metrics["cv_comparison"]), width="stretch")
    st.caption(
        "★ RandomForest (unweighted) led 5-fold CV (PR-AUC 0.8774, F1 0.8280). "
        "Adding Temperature Difference and Power raised Random Forest F1 from 0.6244 to 0.8280."
    )

    c1, c2 = st.columns([1, 1.3])
    with c1:
        cm = metrics["test_evaluation_selected_threshold"]["confusion_matrix"]
        st.plotly_chart(make_confusion_matrix_chart(cm, LOCKED_THRESHOLD), width="stretch")
        st.caption("Threshold 0.39 caught 4 extra test failures (53 → 57) with 1 extra false alarm (3 → 4) vs. 0.50.")
    with c2:
        bar_path = FIGURES_DIR / "shap_global_bar.png"
        if bar_path.exists():
            st.image(str(bar_path), width="stretch")
            st.caption("Global mean |SHAP| impact on Class 1 (1,000-row stratified training sample).")

    bee_path = FIGURES_DIR / "shap_beeswarm.png"
    if bee_path.exists():
        st.image(str(bee_path), width="stretch")
        st.caption("SHAP Beeswarm: high Torque, Power, Tool wear, and low Temperature Difference push risk up.")


def render_about() -> None:
    st.title("About MaintainIQ")
    st.caption("Technical summary, methodology, and model limitations.")

    with st.expander("Dataset & Target", expanded=True):
        st.markdown(
            "- **Source:** AI4I 2020 Predictive Maintenance Dataset (`10,000` rows, `3.39%` failure rate).\n"
            "- **Target:** Binary `Machine failure` (`0` = Normal, `1` = Failure).\n"
            "- **Inputs (6):** `Type` (`L`, `M`, `H`), `Air temperature [K]`, `Process temperature [K]`, "
            "`Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`."
        )

    with st.expander("Feature Engineering & Preprocessing"):
        st.markdown(
            "- **Engineered Features (`DomainFeatureEngineer`):** `Temperature Difference [K] = Process - Air` "
            "and `Power [W] = Torque × (2π × RPM / 60)`.\n"
            "- **Encoding:** `OneHotEncoder(handle_unknown='ignore')` for `Type`; numeric features passed through unscaled for tree models."
        )

    with st.expander("Model Architecture, Threshold & Evaluation"):
        st.markdown(
            "- **Model:** `RandomForestClassifier(n_estimators=200, random_state=42)` wrapped in a Scikit-learn `Pipeline`.\n"
            f"- **Threshold (`{LOCKED_THRESHOLD:.2f}`):** Selected from training out-of-fold probabilities to maximize F1 (`0.8468`).\n"
            "- **Evaluation:** 5-fold `StratifiedKFold` CV (`PR-AUC`, `F1`, `Recall`, `Precision`, `ROC-AUC`), evaluated once on the `2,000`-row test set."
        )

    with st.expander("Leakage Prevention & SHAP Explainability"):
        st.markdown(
            "- **Leakage Prevention:** Identifiers (`UDI`, `Product ID`) and failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) excluded; "
            "80:20 stratified split performed before any fitting.\n"
            "- **SHAP:** Exact `TreeExplainer` class-1 probability contributions via `src/explainability.py`."
        )

    with st.expander("Limitations & Stack"):
        st.markdown(
            "- Trained on synthetic AI4I 2020 milling data; out-of-distribution generalization is unvalidated.\n"
            "- Random failures (`RNF`) without sensor precursors remain difficult to detect (`11` FN on test set).\n"
            "- **Stack:** Python 3.12 · Pandas · NumPy · Scikit-learn · SHAP · Plotly · Streamlit."
        )


def main() -> None:
    st.set_page_config(
        page_title="MaintainIQ – Predictive Maintenance",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    pipeline, explainer = get_model_and_explainer()
    metrics = get_metrics()

    st.sidebar.title("MaintainIQ")
    st.sidebar.caption("Predictive Maintenance System")
    page = st.sidebar.radio(
        "Navigation",
        options=["Overview", "Failure Prediction", "Analytics", "About"],
        index=0,
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        f"**Model:** Random Forest\n\n"
        f"**Locked Threshold:** `{LOCKED_THRESHOLD:.2f}`\n\n"
        f"**Test F1:** `{metrics['test_evaluation_selected_threshold']['f1']:.4f}`"
    )

    if page == "Overview":
        render_overview(metrics)
    elif page == "Failure Prediction":
        render_prediction(pipeline, explainer)
    elif page == "Analytics":
        render_analytics(metrics)
    else:
        render_about()


if __name__ == "__main__":
    main()
