# MaintainIQ – Predictive Maintenance System

An end-to-end Machine Learning project to predict industrial machine failure (`0` = No failure, `1` = Machine failure) using sensor readings from the **AI4I 2020 Predictive Maintenance Dataset**.

## Project Structure

```text
MaintainIQ/
├── app/                  # Streamlit application (to be added in application phase)
├── data/
│   └── raw/              # Original downloaded AI4I 2020 CSV (read-only)
├── notebooks/
│   ├── 01_eda_phase1.ipynb
│   └── 02_eda.ipynb
├── src/                  # Reusable Python modules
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
