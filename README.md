# MaintainIQ – Predictive Maintenance System

An end-to-end supervised Machine Learning application that predicts industrial machine failures from sensor telemetry and explains every prediction using SHAP.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.10.0-F7931E?logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-0.54.1-2DD4BF)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)

---

## Project Overview

Unplanned industrial equipment failures cause costly downtime and maintenance overhead. **MaintainIQ** analyzes six real-time machine telemetry inputs (`Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`) to predict whether a machine is at risk of failure (`0` = Normal Operation, `1` = Machine Failure) and highlights which sensor readings drove the model's decision.

---

## Dashboard Preview

MaintainIQ features a dark-themed interactive **Streamlit** dashboard with four sections:
- **Overview**: Headline test metrics, dataset summary, and locked model configuration.
- **Failure Prediction**: Six-sensor input form, Normal / High-Risk presets, input validation, engineered feature preview, probability risk gauge, and live local SHAP explanation.
- **Analytics**: 5-fold cross-validation model comparison, held-out test confusion matrix, and global SHAP summary plots.
- **About**: Model card, leakage-prevention methodology, limitations, and stack.

> Launch locally with `streamlit run app/app.py` (deployment entry point: `app/app.py` on Python 3.12).

---

## Key Features

- **Failure Risk Prediction**: Binary classification using a locked `RandomForestClassifier` pipeline at an out-of-fold-tuned decision threshold (**`0.39`**).
- **Interactive Sensor Inputs**: Presets for normal and high-risk machines, physical domain validation, and non-blocking warnings for out-of-distribution inputs.
- **Domain Feature Engineering**: Deterministic calculation of `Temperature Difference [K]` (`Process - Air`) and `Power [W]` (`Torque × 2π × RPM / 60`) inside the Scikit-learn pipeline.
- **Model Evaluation & Analytics**: Stratified 5-fold cross-validation comparison (`DummyClassifier`, `LogisticRegression`, `DecisionTree`, `RandomForest`) using imbalance-aware metrics (`PR-AUC`, `F1`, `Recall`, `Precision`).
- **SHAP Explainability**: Exact `TreeExplainer` class-1 probability contributions (`src/explainability.py`) with verified additivity.

---

## Model Performance (AI4I 2020 Held-Out Test Set)

Evaluated once on the untouched **2,000-row** stratified test set (`68` failures, `3.39%` positive class) using **`RandomForestClassifier(n_estimators=200, random_state=42)`** at locked threshold **`0.39`**:

| Metric | Score | Notes |
| :--- | :--- | :--- |
| **F1-Score** | **0.8837** (`88.37%`) | Balanced Precision–Recall performance |
| **Recall** | **83.82%** (`57 / 68`) | Catches 57 of 68 test failures (`11 FN`) |
| **Precision** | **93.44%** (`57 / 61`) | Low false-alarm rate (`4 FP`, `1,928 TN`) |
| **PR-AUC** | **0.8769** | Primary ranking metric for imbalanced data |
| **ROC-AUC** | **0.9649** | Overall class separation across thresholds |

---

## Tech Stack

- **Language & Data**: Python 3.12, Pandas, NumPy
- **Modeling & Explainability**: Scikit-learn, SciPy, Joblib, SHAP (`TreeExplainer`)
- **Dashboard & Visualization**: Streamlit, Plotly, Matplotlib, Seaborn

---

## How to Run Locally

1. **Clone the repository and create a Python 3.12 virtual environment**:
   ```powershell
   git clone https://github.com/Sharyu27/MaintainIQ.git
   cd MaintainIQ
   & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   - **Runtime / Streamlit app**:
     ```powershell
     pip install -r requirements.txt
     ```
   - **Full development (includes Jupyter & ipykernel for notebooks)**:
     ```powershell
     pip install -r requirements-dev.txt
     ```

3. **Launch the Streamlit dashboard**:
   ```powershell
   streamlit run app/app.py
   ```

*(For Streamlit Community Cloud deployment, set main file path to `app/app.py` and select **Python 3.12** in Advanced Settings.)*

---

## Project Structure

```text
MaintainIQ/
├── .streamlit/config.toml        # Dark industrial Streamlit theme
├── app/
│   ├── app.py                    # Streamlit dashboard entry point
│   └── components.py             # Input validation, presets & Plotly charts
├── data/
│   ├── raw/ai4i2020.csv          # Original AI4I 2020 dataset (read-only)
│   └── processed/                # Stratified 80:20 raw train/test splits
├── models/
│   ├── best_model.joblib         # Locked fitted Scikit-learn Pipeline (5.20 MB)
│   └── metrics.json              # Saved 5-fold CV, ablation & test metrics
├── notebooks/                    # Phase 1–5 analysis, modeling & SHAP notebooks
├── reports/figures/              # Exported SHAP global & local explanation plots
├── src/
│   ├── preprocessing.py          # Feature engineering & preprocessing pipeline
│   ├── modeling.py               # Cross-validation, OOF threshold & evaluation helpers
│   └── explainability.py         # Reusable TreeExplainer SHAP utilities
├── requirements.txt              # Pinned runtime & deployment dependencies
└── requirements-dev.txt          # Development & notebook dependencies
```

---

## Dataset & Limitations

- **Dataset Source**: [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI Machine Learning Repository, `10,000` records).
- **Leakage Prevention**: Identifier columns (`UDI`, `Product ID`) and failure-mode outcome indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded from model inputs.
- **Limitations**:
  - The dataset is **synthetic** and **imbalanced** (`3.39%` failure rate); generalization to real-world machinery outside these sensor ranges is unvalidated.
  - Random failures (`RNF`) without preceding sensor anomalies remain difficult to detect.
  - Model outputs are statistical risk estimates, not guarantees of physical machine performance.
