# MaintainIQ – Predictive Maintenance System

An end-to-end Machine Learning project to predict industrial machine failure (`0` = No failure, `1` = Machine failure) using sensor readings from the **AI4I 2020 Predictive Maintenance Dataset**.

## Project Structure

```text
MaintainIQ/
├── app/                  # Streamlit application (to be added in application phase)
├── data/
│   ├── processed/        # Stratified raw train/test splits (X_train_raw, X_test_raw, y_train, y_test)
│   └── raw/              # Original downloaded AI4I 2020 CSV (read-only)
├── notebooks/
│   ├── 01_eda_phase1.ipynb
│   ├── 02_eda.ipynb
│   └── 03_preprocessing.ipynb
├── src/
│   ├── __init__.py
│   └── preprocessing.py  # Reusable feature engineering & Scikit-learn preprocessing pipeline
├── models/               # Saved model artifacts (future phases)
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup Instructions (Phase 1)

1. **Create and activate the Python 3.12 virtual environment**:
   ```powershell
   & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install Phase 1 dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Run the Phase 1 notebook**:
   ```powershell
   jupyter notebook notebooks/01_eda_phase1.ipynb
   ```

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
