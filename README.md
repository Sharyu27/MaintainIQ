# MaintainIQ – Predictive Maintenance System

An end-to-end Machine Learning project to predict industrial machine failure (`0` = No failure, `1` = Machine failure) using sensor readings from the **AI4I 2020 Predictive Maintenance Dataset**.

## Project Structure

```text
MaintainIQ/
├── app/                  # Streamlit application (to be added in application phase)
├── data/
│   └── raw/              # Original downloaded AI4I 2020 CSV (read-only)
├── notebooks/
│   └── 01_eda_phase1.ipynb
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
