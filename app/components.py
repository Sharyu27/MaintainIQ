"""Reusable UI components, validation, and Plotly visualizations for MaintainIQ."""

import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.preprocessing import FEATURE_COLS

# Observed AI4I 2020 dataset bounds (read-only reference from Phase 1/2)
SENSOR_BOUNDS: dict[str, dict[str, float]] = {
    "Air temperature [K]": {"min": 295.3, "median": 300.1, "max": 304.5},
    "Process temperature [K]": {"min": 305.7, "median": 310.1, "max": 313.8},
    "Rotational speed [rpm]": {"min": 1168.0, "median": 1503.0, "max": 2886.0},
    "Torque [Nm]": {"min": 3.8, "median": 40.1, "max": 76.6},
    "Tool wear [min]": {"min": 0.0, "median": 108.0, "max": 253.0},
}

VALID_TYPES = ("L", "M", "H")

PRESETS: dict[str, dict[str, Any]] = {
    "Normal Machine": {
        "Type": "M",
        "Air temperature [K]": 300.1,
        "Process temperature [K]": 310.1,
        "Rotational speed [rpm]": 1503.0,
        "Torque [Nm]": 40.1,
        "Tool wear [min]": 108.0,
    },
    "High-Risk Machine": {
        "Type": "L",
        "Air temperature [K]": 303.7,
        "Process temperature [K]": 312.1,
        "Rotational speed [rpm]": 1363.0,
        "Torque [Nm]": 51.8,
        "Tool wear [min]": 90.0,
    },
}


def validate_sensor_inputs(inputs: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Validate user sensor inputs and return (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    machine_type = inputs.get("Type")
    if machine_type not in VALID_TYPES:
        errors.append(f"Machine Type must be one of {VALID_TYPES}, got {machine_type!r}.")

    numeric_vals: dict[str, float] = {}
    for col in SENSOR_BOUNDS:
        val = inputs.get(col)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            errors.append(f"Missing value for '{col}'.")
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"Invalid numeric value for '{col}': {val!r}.")
            continue
        if not math.isfinite(num):
            errors.append(f"Non-finite value for '{col}'.")
            continue
        numeric_vals[col] = num

    # Hard physical domain checks
    if "Air temperature [K]" in numeric_vals and numeric_vals["Air temperature [K]"] <= 0:
        errors.append("Air temperature [K] must be greater than 0 K.")
    if "Process temperature [K]" in numeric_vals and numeric_vals["Process temperature [K]"] <= 0:
        errors.append("Process temperature [K] must be greater than 0 K.")
    if "Rotational speed [rpm]" in numeric_vals and numeric_vals["Rotational speed [rpm]"] <= 0:
        errors.append("Rotational speed [rpm] must be greater than 0.")
    if "Torque [Nm]" in numeric_vals and numeric_vals["Torque [Nm]"] < 0:
        errors.append("Torque [Nm] cannot be negative.")
    if "Tool wear [min]" in numeric_vals and numeric_vals["Tool wear [min]"] < 0:
        errors.append("Tool wear [min] cannot be negative.")

    # Non-blocking warnings for out-of-distribution inputs
    for col, bounds in SENSOR_BOUNDS.items():
        if col in numeric_vals:
            v = numeric_vals[col]
            if v < bounds["min"] or v > bounds["max"]:
                warnings.append(
                    f"'{col}' ({v:.1f}) is outside the observed dataset range "
                    f"[{bounds['min']}, {bounds['max']}]; model extrapolation may be less reliable."
                )

    if (
        "Air temperature [K]" in numeric_vals
        and "Process temperature [K]" in numeric_vals
        and numeric_vals["Process temperature [K]"] < numeric_vals["Air temperature [K]"]
    ):
        warnings.append(
            "Process temperature [K] is lower than Air temperature [K], which was never observed in the dataset."
        )

    return errors, warnings


def build_input_dataframe(inputs: dict[str, Any]) -> pd.DataFrame:
    """Create a 1-row raw DataFrame preserving exact training feature names and order."""
    row = {col: inputs[col] for col in FEATURE_COLS}
    return pd.DataFrame([row], columns=FEATURE_COLS)


def compute_engineered_preview(inputs: dict[str, Any]) -> tuple[float, float]:
    """Compute display-only preview values for Temperature Difference [K] and Power [W]."""
    temp_diff = float(inputs["Process temperature [K]"]) - float(inputs["Air temperature [K]"])
    power_w = float(inputs["Torque [Nm]"]) * (
        2.0 * math.pi * float(inputs["Rotational speed [rpm]"]) / 60.0
    )
    return temp_diff, power_w


def make_risk_gauge(prob: float, threshold: float = 0.39) -> go.Figure:
    """Create a compact dark-themed Plotly probability gauge with locked threshold marker."""
    pct = prob * 100.0
    thr_pct = threshold * 100.0
    bar_color = "#F87171" if prob >= threshold else "#34D399"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".2f", "font": {"size": 30, "color": "#F9FAFB"}},
            title={
                "text": f"Failure Risk Score (Threshold: {thr_pct:.0f}%)",
                "font": {"size": 14, "color": "#F9FAFB"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "ticksuffix": "%",
                    "tickfont": {"size": 11, "color": "#9CA3AF"},
                    "tickcolor": "#4B5563",
                },
                "bar": {"color": bar_color, "thickness": 0.7},
                "bgcolor": "#1F2937",
                "borderwidth": 1,
                "bordercolor": "#263445",
                "steps": [
                    {"range": [0, thr_pct], "color": "rgba(52, 211, 153, 0.16)"},
                    {"range": [thr_pct, 100], "color": "rgba(248, 113, 113, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#F9FAFB", "width": 3},
                    "thickness": 0.85,
                    "value": thr_pct,
                },
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=230,
        margin=dict(l=20, r=20, t=42, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F9FAFB"),
    )
    return fig


def make_shap_bar_chart(contrib_df: pd.DataFrame) -> go.Figure:
    """Create a dark-themed horizontal Plotly bar chart of local SHAP contributions."""
    ordered = contrib_df.sort_values("Abs SHAP", ascending=True)
    vals = ordered["SHAP Value"].tolist()
    colors = ["#F87171" if v >= 0 else "#2DD4BF" for v in vals]

    min_v = min(0.0, min(vals))
    max_v = max(0.0, max(vals))
    span = max(max_v - min_v, 0.05)
    pad = span * 0.28

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=ordered["Feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in vals],
            textposition="outside",
            textfont=dict(color="#F9FAFB"),
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Value: %{customdata:.3f}<br>"
                "SHAP impact: %{x:+.4f}<extra></extra>"
            ),
            customdata=ordered["Feature Value"],
        )
    )
    fig.add_vline(x=0, line_width=1.5, line_color="#9CA3AF")
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text="Local SHAP Contributions (Red = Increases Risk, Teal = Lowers Risk)",
            font=dict(size=14, color="#F9FAFB"),
        ),
        xaxis=dict(
            title="SHAP Value (Probability Shift)",
            range=[min_v - pad, max_v + pad],
            zeroline=False,
            gridcolor="#263445",
            tickfont=dict(color="#9CA3AF"),
        ),
        yaxis=dict(title="", automargin=True, tickfont=dict(color="#F9FAFB")),
        height=370,
        margin=dict(l=10, r=24, t=44, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#1F2937",
        font=dict(color="#F9FAFB"),
    )
    return fig


def make_cv_comparison_chart(cv_rows: list[dict[str, Any]]) -> go.Figure:
    """Create a dark-themed interactive grouped bar chart comparing 5-fold CV metrics."""
    df = pd.DataFrame(cv_rows).copy()
    df["display_model"] = df["model"].replace(
        {"RandomForest (unweighted)": "★ RandomForest (unweighted) [Selected]"}
    )

    fig = go.Figure()
    metrics = [
        ("pr_auc_mean", "PR-AUC", "#2DD4BF"),
        ("f1_mean", "F1-score", "#34D399"),
        ("recall_mean", "Recall", "#F87171"),
        ("precision_mean", "Precision", "#60A5FA"),
    ]
    for col, label, color in metrics:
        fig.add_trace(
            go.Bar(
                name=label,
                y=df["display_model"],
                x=df[col],
                orientation="h",
                marker_color=color,
                hovertemplate="<b>%{y}</b><br>" + label + ": %{x:.4f}<extra></extra>",
            )
        )

    fig.update_layout(
        template="plotly_dark",
        barmode="group",
        title=dict(
            text="5-Fold Stratified Cross-Validation Comparison (Training Set)",
            font=dict(size=15, color="#F9FAFB"),
        ),
        xaxis=dict(
            title="Mean Score across 5 Folds",
            range=[0, 1.05],
            gridcolor="#263445",
            tickfont=dict(color="#9CA3AF"),
        ),
        yaxis=dict(autorange="reversed", automargin=True, tickfont=dict(color="#F9FAFB")),
        height=420,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#F9FAFB"),
        ),
        margin=dict(l=10, r=20, t=68, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#1F2937",
        font=dict(color="#F9FAFB"),
    )
    return fig


def make_confusion_matrix_chart(cm: dict[str, int], threshold: float = 0.39) -> go.Figure:
    """Create a dark-themed annotated Plotly heatmap for the test confusion matrix."""
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    labels = [
        [f"TN: {cm['tn']}", f"FP: {cm['fp']}"],
        [f"FN: {cm['fn']}", f"TP: {cm['tp']}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Normal (0)", "Predicted Failure (1)"],
            y=["Actual Normal (0)", "Actual Failure (1)"],
            text=labels,
            texttemplate="%{text}",
            textfont={"size": 14, "color": "#F9FAFB"},
            colorscale=[[0.0, "#1F2937"], [0.5, "#1E3A5F"], [1.0, "#0F766E"]],
            showscale=False,
        )
    )
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"Test Confusion Matrix (n = {sum(cm.values()):,}, Threshold = {threshold:.2f})",
            font=dict(size=14, color="#F9FAFB"),
        ),
        xaxis=dict(automargin=True, tickfont=dict(color="#F9FAFB")),
        yaxis=dict(autorange="reversed", automargin=True, tickfont=dict(color="#F9FAFB")),
        height=320,
        margin=dict(l=10, r=10, t=44, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#1F2937",
        font=dict(color="#F9FAFB"),
    )
    return fig
