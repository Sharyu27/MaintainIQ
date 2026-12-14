# MaintainIQ – Predictive Maintenance System

An end-to-end Machine Learning project to predict industrial machine failure (`0` = No failure, `1` = Machine failure) using sensor readings from the **AI4I 2020 Predictive Maintenance Dataset**.

## Project Structure

```text
MaintainIQ/
├── .streamlit/
│   └── config.toml       # Streamlit UI theme configuration
├── app/
│   ├── __init__.py
│   ├── app.py            # Streamlit dashboard entry point
│   └── components.py     # Reusable validation, presets, and Plotly charts
├── data/
│   ├── processed/        # Stratified raw train/test splits (X_train_raw, X_test_raw, y_train, y_test)
│   └── raw/              # Original downloaded AI4I 2020 CSV (read-only)
├── notebooks/
│   ├── 01_eda_phase1.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_modeling_evaluation.ipynb
│   └── 05_shap_explainability.ipynb
├── reports/
│   └── figures/          # Saved SHAP global and local explanation plots
├── src/
│   ├── __init__.py
│   ├── preprocessing.py  # Reusable feature engineering & Scikit-learn preprocessing pipeline
│   ├── modeling.py       # Cross-validation, OOF threshold tuning, evaluation & artifact helpers
│   └── explainability.py # Reusable TreeExplainer SHAP helpers for global & local explanations
├── models/
│   ├── best_model.joblib # Complete fitted Pipeline (5.20 MB, tracked for deployment)
│   └── metrics.json      # Saved 5-fold CV, ablation, and test evaluation metrics
├── .gitignore
├── requirements.txt      # Runtime & Streamlit deployment dependencies
├── requirements-dev.txt  # Includes runtime deps + Jupyter/ipykernel for local notebooks
└── README.md
```

## Setup Instructions

1. **Create and activate the Python 3.12 virtual environment**:
   ```powershell
   & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   - For **running the Streamlit app / deployment** (runtime dependencies only):
     ```powershell
     pip install -r requirements.txt
     ```
   - For **local development & running notebooks** (includes `jupyter` and `ipykernel`):
     ```powershell
     pip install -r requirements-dev.txt
     ```
3. **Run the Streamlit application locally**:
   ```powershell
   streamlit run app/app.py
   ```
4. **Launch Jupyter notebooks** (if using `requirements-dev.txt`):
   ```powershell
   jupyter notebook
   ```

### Streamlit Community Cloud Deployment
- **Repository**: `Sharyu27/MaintainIQ` (`master` branch)
- **Main file path**: `app/app.py`
- **Python version**: Select **Python 3.12** in Streamlit Cloud Advanced Settings to match `scikit-learn==1.10.0` and `models/best_model.joblib`.

## Dataset Source

- **Dataset**: AI4I 2020 Predictive Maintenance Dataset
- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Local Path**: `data/raw/ai4i2020.csv`

## Phase 1 Findings

- **Dimensions**: 10,000 rows × 14 columns.
- **Columns**: `UDI`, `Product ID`, `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`.
- **Data Quality**:
  - **Missing values**: 0
  - **Duplicate rows**: 0
- **Target Distribution (`Machine failure`)**:
  - `0` (No failure): **9,661** (96.61%)
  - `1` (Failure): **339** (3.39%)
- **Key Modeling Notes**:
  - The dataset is **imbalanced** (3.39% positive failure class), so accuracy alone will not be a sufficient metric in later phases.
  - `UDI`, `Product ID`, `Machine failure`, and the failure-type columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) must **not** be used as input predictors.

## Phase 2 Findings (`notebooks/02_eda.ipynb`)

- **Machine Quality (`Type`) Failure Rates**:
  - `L` (Low): 6,000 records (60.00%), **235 failures (3.92%)**
  - `M` (Medium): 2,997 records (29.97%), **83 failures (2.77%)**
  - `H` (High): 1,003 records (10.03%), **21 failures (2.09%)**
- **Sensor Shifts During Failure (`0` vs. `1` means)**:
  - `Torque [Nm]`: **39.63 Nm** vs. **50.17 Nm**
  - `Tool wear [min]`: **106.69 min** vs. **143.78 min**
  - `Temperature Difference [K]` (`Process - Air`, analytical only): **10.02 K** vs. **9.40 K**
- **Physical Relationships**:
  - `Air temperature [K]` and `Process temperature [K]` are strongly positively correlated (`0.876`).
  - `Rotational speed [rpm]` and `Torque [Nm]` are strongly negatively correlated (`-0.875`), with failures clustering at high torque / low speed and very high speed extremes.
- **Outliers as Signals**:
  - **62 of 69** (`89.86%`) `Torque [Nm]` IQR outliers and **35 of 418** (`8.37%`) `Rotational speed [rpm]` IQR outliers are actual machine failures—confirming extreme values are failure signals and must **not** be removed.

## Phase 3 Summary (`notebooks/03_preprocessing.ipynb` & `src/preprocessing.py`)

- **Approved Predictors (6)**: `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`. (`UDI`, `Product ID`, and `TWF/HDF/PWF/OSF/RNF` excluded.)
- **Stratified 80:20 Split (`random_state=42`)**:
  - **Train (`X_train_raw.csv`, `y_train.csv`)**: 8,000 rows — `7,729` normal (96.61%), `271` failures (3.39%).
  - **Test (`X_test_raw.csv`, `y_test.csv`)**: 2,000 rows — `1,932` normal (96.60%), `68` failures (3.40%).
- **Deterministic Feature Engineering (`DomainFeatureEngineer`)**:
  - `Temperature Difference [K]` = `Process temperature [K] - Air temperature [K]` (train mean: `10.00 K`, range: `7.60–12.10 K`).
  - `Power [W]` = `Torque [Nm] × (2π × Rotational speed [rpm] / 60)` (train mean: `6,282.62 W`, range: `1,148.44–10,469.92 W`).
  - Both will be evaluated in Phase 4 to verify whether they improve predictive performance.
- **Pipeline (`build_preprocessor`)**:
  - `OneHotEncoder(handle_unknown="ignore")` for `Type` (`Type_H`, `Type_L`, `Type_M`) and optional `StandardScaler()` for numerical features (`scale_numeric=True` for linear/distance models, `False` for tree-based models), producing 10 transformed features with zero missing values.
  - Fitted strictly on `X_train` only; no resampling applied in Phase 3.

## Phase 4 Summary (`notebooks/04_modeling_evaluation.ipynb` & `src/modeling.py`)

- **5-Fold Stratified CV Comparison (Training Set Only)**:
  - `DummyClassifier (most_frequent)`: Accuracy `0.9661`, Precision `0.0000`, Recall `0.0000`, F1 `0.0000`, PR-AUC `0.0339`, ROC-AUC `0.5000`
  - `LogisticRegression (unweighted)`: F1 `0.3694 ± 0.0404`, PR-AUC `0.5027`, ROC-AUC `0.9152`
  - `LogisticRegression (balanced)`: Recall `0.8231`, Precision `0.1647`, F1 `0.2744`, PR-AUC `0.4835`, ROC-AUC `0.9196`
  - `DecisionTree (unweighted)`: F1 `0.7501`, PR-AUC `0.5748`, ROC-AUC `0.8686`
  - `DecisionTree (balanced)`: F1 `0.7385`, PR-AUC `0.5596`, ROC-AUC `0.8523`
  - **`RandomForest (unweighted)` (Selected)**: Precision **`0.9673`**, Recall **`0.7272`**, F1 **`0.8280`**, PR-AUC **`0.8774`**, ROC-AUC **`0.9762`**
  - `RandomForest (balanced)`: Precision `0.8875`, Recall `0.7603`, F1 `0.8185`, PR-AUC `0.8671`, ROC-AUC `0.9750`
- **Feature Engineering Ablation (Training CV Only)**:
  - Retaining `Temperature Difference [K]` and `Power [W]` improved `RandomForest (unweighted)` CV F1 from `0.6244` → **`0.8280`** and PR-AUC from `0.7720` → **`0.8774`**.
- **OOF Threshold Selection (Training Set Only, `0.01–0.99`)**:
  - Selected threshold **`0.39`** (maximizing OOF F1 at `0.8468`, Precision `0.9333`, Recall `0.7749`, reducing missed training failures from `74` to `61` at `0.50` vs. `0.39`).
- **Final Untouched Test Set Evaluation (`2,000` rows, `68` failures)**:
  - At default `0.50`: Precision **`0.9464`**, Recall **`0.7794`**, F1 **`0.8548`** (`TN=1929, FP=3, FN=15, TP=53`)
  - At locked `0.39`: Precision **`0.9344`**, Recall **`0.8382`**, F1 **`0.8837`**, PR-AUC **`0.8769`**, ROC-AUC **`0.9649`** (`TN=1928, FP=4, FN=11, TP=57`)
- **Top Failure Drivers (CV Permutation Importance, PR-AUC Drop)**: `Torque [Nm]` (`0.7613`), `Rotational speed [rpm]` (`0.5569`), `Air temperature [K]` (`0.4570`), `Process temperature [K]` (`0.3080`), `Tool wear [min]` (`0.2149`), `Type` (`0.0109`).

## Phase 5 Summary (`notebooks/05_shap_explainability.ipynb` & `src/explainability.py`)

- **Setup**: Uses `shap==0.54.1` (`TreeExplainer` on `RandomForestClassifier`, slicing positive class `1` = Machine failure) with the locked Phase 4 pipeline (`models/best_model.joblib`, threshold `0.39`)—no retraining or tuning.
- **Additivity Check**: Verified across a 1,000-row stratified sample from `X_train_raw` (`34` failures, `3.40%`): `base_value + sum(SHAP)` matches `predict_proba` with max absolute difference **`4.22e-15`** (`base_value = 0.0337`).
- **Global Feature Importance (`mean(|SHAP|)` for class `1`)**:
  1. `Rotational speed [rpm]` (`0.0184`)
  2. `Tool wear [min]` (`0.0170`)
  3. `Power [W]` (`0.0154`)
  4. `Temperature Difference [K]` (`0.0147`)
  5. `Torque [Nm]` (`0.0147`)
  - Followed by `Air temperature [K]` (`0.0058`), `Process temperature [K]` (`0.0028`), and `Type_L/M/H` (`0.0014` / `0.0007` / `0.0004`).
- **Local Test Explanations (`reports/figures/`)**:
  - **Caught Failure (Test Row 17, `p = 0.7400`)**: Driven upward by tight `Temperature Difference [K] = 8.4 K` (`+0.3459`) and `Rotational speed [rpm] = 1363` (`+0.3064`).
  - **Normal Machine (Test Row 0, `p = 0.0150`)**: Kept low by `Tool wear [min] = 153` (`-0.0614`), `Temperature Difference [K] = 9.3 K` (`-0.0316`), and `Air temperature [K] = 300.5 K` (`-0.0236`).
  - **Missed Failure (Test Row 121, `p = 0.0000`)**: Sensor values (`Torque = 25.6 Nm`, `Speed = 1871 rpm`, `Temp Diff = 11.1 K`) resemble normal operation.

## Phase 6 Summary (`app/app.py` & `app/components.py`)

- **Interactive Dashboard**: Built with **Streamlit (`1.68.0`)** and **Plotly (`7.2.0`)**, featuring four sidebar sections:
  1. **Overview**: Dataset summary and final held-out test KPIs from `models/metrics.json`.
  2. **Failure Prediction & SHAP Explanation**: Six-sensor input form with Normal/High-Risk presets, input validation, out-of-range warnings, engineered feature preview (`Temperature Difference [K]`, `Power [W]`), probability gauge (`>= 0.39` threshold), and live class-1 SHAP explanations via `src/explainability.py`.
  3. **Analytics**: Interactive 5-fold CV comparison chart, test confusion matrix (`TN=1928, FP=4, FN=11, TP=57`), and global SHAP summary plots (`reports/figures/`).
  4. **About**: Model card, leakage-prevention summary, limitations, and stack.
