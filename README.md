# Customer Churn Prediction — Orange Telecom Churn

An end-to-end machine learning pipeline and interactive **Streamlit** application that predicts telecom subscriber churn risk for individual customers. The application displays churn probability, prediction confidence, risk tiers, and the main risk and protective factors using the **Orange Telecom Churn** dataset.

Developed in compliance with the **Route AI/ML Final Projects** specification (**Section 3.3 — Customer Churn Prediction**, *Difficulty: Medium*).

**Live Application:** [Orange Telecom Customer Churn Predictor](https://telecom-churn-predictor2026.streamlit.app/)

---

## Problem Statement

Acquiring a new telecommunications subscriber costs significantly more than retaining an existing one. Because only **~14.5%** of subscribers churn within a typical billing cycle, naive accuracy-driven classifiers fail to detect at-risk accounts ("the accuracy paradox"), while deterministic billing columns (`* charge` vs. `* minutes`) introduce exact linear multicollinearity ($r = 1.0000$).

This project addresses both challenges through a leak-free machine learning pipeline and an operational Streamlit decision-support interface.

---

## Used Dataset

- **Dataset Name:** Orange Telecom Churn Dataset
- **Source:** [Kaggle — Telecom Churn Datasets (`mnassrib/telecom-churn-datasets`)](https://www.kaggle.com/datasets/mnassrib/telecom-churn-datasets)
- **Official Splits:**
  - `data/churn-bigml-80.csv` — **2,666 rows × 20 columns** (Training & 5-Fold Stratified Cross-Validation dataset; **14.55% Churn** / **85.45% Non-Churn**).
  - `data/churn-bigml-20.csv` — **667 rows × 20 columns** (Unseen final hold-out test dataset; **14.24% Churn** / **85.76% Non-Churn**).
- **Target Variable:** `Churn` (`True` / `False` mapped cleanly to binary `1` / `0`).
- **Feature Hygiene & Engineering:**
  - **Dropped Redundant Columns ($r = 1.0000$):** `Total day charge`, `Total eve charge`, `Total night charge`, `Total intl charge` (exact linear multiples of call minutes at `$0.17`, `$0.085`, `$0.045`, and `$0.27` per minute).
  - **Excluded Sparse High-Variance Column (verified via 5-fold CV ablation):** `State` (51 categories).
  - **Core Model Inputs (14 raw features):** 11 numerical usage/support features (`Account length`, `Number vmail messages`, `Total day/eve/night/intl minutes & calls`, `Customer service calls`) + 3 categorical features (`Area code` cast as nominal string, `International plan`, `Voice mail plan`).
  - **Engineered Features (stateless row-level transformer):** `Total minutes`, `Total calls`, `Day minutes ratio`, and `High service calls` (`Customer service calls >= 4`).

---

## Main Project Workflow

1. **Data Isolation & Loading:** Load `data/churn-bigml-80.csv` for all exploration and model development while quarantining `data/churn-bigml-20.csv` strictly for final hold-out evaluation (with an automatic stratified 80/20 split fallback if a single CSV is supplied).
2. **Exploratory Data Analysis:** Audit missing values, duplicates, class imbalance (~5.87:1), exact minute-to-charge multicollinearity, and domain churn triggers (`4+` customer service calls, `International plan`, heavy daytime usage without `Voice mail plan`).
3. **Leak-Free Preprocessing (`model/preprocess.py`):** Encapsulate type normalization, stateless feature engineering (`OrangeChurnFeatureEngineer`), median/mode imputation, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` inside a unified pipeline fitted strictly on training folds.
4. **Model Benchmarking, Tuning & Threshold Calibration:** Compare 9 pipelines across Logistic Regression, Random Forest, HistGradientBoosting, and XGBoost with class weighting and in-fold `SMOTE`; tune `XGBoost + SMOTE` via 5-fold stratified `RandomizedSearchCV`; calibrate the operating probability threshold (`0.51`) using out-of-fold predictions (`cross_val_predict`).
5. **Hold-Out Evaluation & Artifact Export:** Evaluate once on `data/churn-bigml-20.csv` and export `model/artifacts/churn_pipeline.joblib` and `model/artifacts/model_metadata.json`.
6. **Interactive Inference (`model/predict.py` & `app.py`):** Provide a simple Streamlit interface for single-customer churn prediction. Users enter customer information through a form and receive a churn prediction, churn probability, prediction confidence, risk tier, and risk/protective factors.

---

## Technologies & Libraries

- **Language:** Python 3.11+
- **Machine Learning & Imbalance Handling:** `scikit-learn`, `imbalanced-learn` (`SMOTE`, `ImbPipeline`), `xgboost`
- **Data Manipulation & Serialization:** `pandas`, `numpy`, `joblib`
- **Web Application:** `streamlit`
- **Notebook Experimentation & Visualization:** `jupyter`, `matplotlib`, `seaborn`

---

## Hold-Out Evaluation Results (`data/churn-bigml-20.csv`, $n = 667$)

| Model Pipeline | Threshold | F1-Score | Recall | Precision | PR-AUC | ROC-AUC | Balanced Acc | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline: Logistic Regression (`SMOTE`) | `0.50` | `0.6231` | `0.8526` | `0.4909` | `0.4908` | `0.8597` | `0.8529` | `0.8531` |
| **Final: Tuned XGBoost + Leak-Free `SMOTE`** | **`0.51`** | **`0.8539`** | **`0.8000`** | **`0.9157`** | **`0.8811`** | **`0.9244`** | **`0.8939`** | **`0.9610`** |

- **Hold-Out Confusion Matrix (Threshold = `0.51`):** `TN = 565`, `FP = 7`, `FN = 19`, `TP = 76` (detects **80.0%** of churners at **91.6%** precision).

---

## Application Features (`app.py`)

The Streamlit application provides a focused single-customer prediction experience.

1. **Single Customer Prediction:** An interactive form that allows users to enter the 14 required customer features, including account information, service plans, usage statistics, and customer service calls.
2. **Churn Prediction:** Predict whether an individual customer is likely to churn or remain with the telecom service.
3. **Prediction Insights:** Display the predicted class, churn probability, prediction confidence, risk tier, and the main risk and protective factors associated with the customer.

The application focuses on essential single-customer inference without additional dashboards, batch upload functionality, or interactive model-performance visualizations.

---

## Repository Structure

```plaintext
project_root/
├── app.py                                    # Streamlit single-customer prediction application
├── model/
│   ├── __init__.py                           # Package exports
│   ├── predict.py                            # Artifact loader & inference(data) API
│   ├── preprocess.py                         # Shared leak-free feature engineering & preprocessing
│   └── artifacts/
│       ├── churn_pipeline.joblib             # End-to-end fitted ML pipeline
│       └── model_metadata.json               # Calibrated threshold, feature ranges & evaluation metrics
├── notebook/
│   └── customer_churn_prediction.ipynb       # Executed experimental notebook (Section 2.1)
├── data/
│   ├── churn-bigml-80.csv                    # Training & cross-validation dataset (2,666 rows)
│   └── churn-bigml-20.csv                    # Final hold-out test dataset (667 rows)
├── requirements.txt                          # Python dependencies
├── README.md                                 # Project documentation & setup guide
├── CONTRIBUTIONS.md                          # Individual contributor documentation (Section 2.5)
└── .gitignore                                # Git exclusion rules
```

---

## How to Run Locally

### 1. Clone the repository

```bash
git clone <your-public-github-repo-url>
cd <repo-folder>
```

### 2. Create and activate a virtual environment (`.venv`)

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install dependencies & launch Streamlit

```bash
pip install -r requirements.txt
streamlit run app.py
```

The application opens locally at:

`http://localhost:8501`

### 4. (Optional) Re-run the Jupyter Notebook

To re-execute the experimental notebook from scratch and regenerate `model/artifacts/`:

```bash
pip install jupyter matplotlib seaborn
jupyter notebook notebook/customer_churn_prediction.ipynb
```

### 5. Programmatic Python Inference (`model/predict.py`)

The prediction module can also be used independently of the Streamlit interface.

```python
from model.predict import inference

sample_subscriber = {
    "Account length": 112,
    "Area code": "408",
    "International plan": "Yes",
    "Voice mail plan": "No",
    "Number vmail messages": 0,
    "Total day minutes": 236.0,
    "Total day calls": 98,
    "Total eve minutes": 210.0,
    "Total eve calls": 102,
    "Total night minutes": 196.0,
    "Total night calls": 100,
    "Total intl minutes": 14.2,
    "Total intl calls": 2,
    "Customer service calls": 2,
}

result = inference(sample_subscriber)

print(result["label"], result["churn_probability"], result["risk_tier"])
```

---

## Deployment on Streamlit Community Cloud

The application has been deployed using **Streamlit Community Cloud** and is publicly accessible.

- **Live Application:** [https://telecom-churn-predictor2026.streamlit.app/](https://telecom-churn-predictor2026.streamlit.app/)
- **Application Entry Point:** `app.py`
- **Deployment Platform:** [Streamlit Community Cloud](https://streamlit.io/cloud)

---

## Individual Contributions

This project was independently developed end-to-end by **one sole contributor**. See [`CONTRIBUTIONS.md`](./CONTRIBUTIONS.md) for the complete breakdown of individual responsibilities across data analysis, preprocessing, model development, evaluation, inference engineering, Streamlit UI development, and testing.