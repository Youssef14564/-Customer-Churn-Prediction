# Individual Contributions — Customer Churn Prediction (Orange Telecom)

According to **Section 1.1**, **Section 2.5**, and **Section 3.3** of the *Route AI/ML Final Projects* specification, **Customer Churn Prediction** is classified as a **Medium-difficulty** project, with a recommended team size of 2–3 members.

This project was independently developed and completed by **one contributor**, who was responsible for the entire machine learning development lifecycle, including data preparation, feature engineering, model development, evaluation, application engineering, testing, and documentation.

---

## Contributor & Role Summary

| Contributor | Role | Core Responsibilities |
| :--- | :--- | :--- |
| **Sole Contributor** | **Full-Stack Machine Learning Engineer** | Dataset curation, exploratory data analysis, feature engineering, preprocessing architecture, model development, imbalance handling, cross-validation, hyperparameter and threshold optimization, model evaluation, artifact export, Streamlit application development, testing, and repository documentation. |

---

## Detailed Individual Contributions

### 1. Data Analysis & Feature Engineering

- **Strict Train / Hold-Out Isolation:** Configured data ingestion in `notebook/customer_churn_prediction.ipynb` (Sections 1–2) to use `data/churn-bigml-80.csv` (2,666 records) for EDA, preprocessing, and cross-validation while reserving `data/churn-bigml-20.csv` (667 records) exclusively for final hold-out testing. Also implemented an automatic stratified 80/20 fallback when a single CSV is provided.

- **Exploratory Data Analysis & Domain Discovery:** Conducted the exploratory analysis in Section 3, identifying the **14.55% vs. 85.45%** class imbalance, discovering the increased churn rate among customers making **4 or more customer service calls**, and identifying a **43.7%** churn rate among `International plan` subscribers.

- **Multicollinearity Analysis:** Identified and demonstrated exact linear relationships (Pearson correlation of **r = 1.0000**) between `Total day charge`, `Total eve charge`, `Total night charge`, and `Total intl charge` and their corresponding minutes features. Removed these redundant features from model inputs to avoid unnecessary multicollinearity.

- **Preprocessing Architecture (`model/preprocess.py`):** Developed the shared preprocessing module, implementing `encode_target`, `clean_input_dataframe`, categorical `Area code` normalization, and the stateless `OrangeChurnFeatureEngineer` scikit-learn transformer. Engineered additional features, including `Total minutes`, `Total calls`, `Day minutes ratio`, and `High service calls`. Also implemented a `ColumnTransformer` combining `StandardScaler` and `OneHotEncoder(handle_unknown="ignore")`.

### 2. Machine Learning Development & Evaluation

- **Feature Selection & Cross-Validation Ablation:** Conducted 5-fold stratified cross-validation experiments comparing model performance with and without the 51-category `State` feature across Logistic Regression, Random Forest, and XGBoost, identifying better F1 generalization when excluding sparse state dummy variables.

- **Class Imbalance Handling & Model Benchmarking:** Developed leak-free `imblearn.pipeline.Pipeline` workflows comparing unweighted baselines, class-weighted approaches (`class_weight="balanced"` / `scale_pos_weight`), and in-fold SMOTE across Logistic Regression, Random Forest, HistGradientBoosting, and XGBoost.

- **Hyperparameter Optimization:** Applied 5-fold stratified `RandomizedSearchCV` to optimize model hyperparameters using F1-Score as the primary optimization metric.

- **Decision-Threshold Optimization:** Used out-of-fold predictions through `cross_val_predict` to identify an appropriate classification threshold based exclusively on the training dataset, avoiding the use of hold-out test data during threshold selection.

- **Final Model Evaluation:** Implemented the final evaluation in Sections 6–7 of the notebook using the independent hold-out dataset (`churn-bigml-20.csv`). Evaluated model performance using Accuracy, Precision, Recall, F1-Score, PR-AUC, ROC-AUC, and Balanced Accuracy. Generated confusion matrix, ROC curve, Precision-Recall curve, and permutation feature importance visualizations.

- **Model Export & Serialization:** Exported the trained machine learning pipeline and evaluation metadata into reusable production artifacts: `churn_pipeline.joblib` and `model_metadata.json`.

### 3. Application Engineering & Deployment Preparation

- **Production Inference Module (`model/predict.py`):** Developed the model inference module, implementing cached artifact loading through `load_artifacts` and the `inference(data)` entry point. Supported both single-customer inputs (dictionaries and pandas Series) and batch predictions using pandas DataFrames. Added risk classification, customer-specific risk and protective explanations, and retention recommendations.

- **Interactive Streamlit Application (`app.py`):** Independently designed and implemented a three-view Streamlit application:
  - **Single Customer Prediction:** Interactive customer information input, predefined customer examples, and individual churn predictions.
  - **Batch CSV Prediction:** CSV file upload, batch inference, and downloadable prediction results.
  - **Model Performance & Insights:** Interactive model performance visualizations and evaluation insights.

- **Application Features:** Implemented customer input controls, live decision-threshold sensitivity adjustment, batch prediction functionality, and interactive Altair visualizations.

- **Quality Assurance & Testing:** Verified numerical consistency between the exported notebook artifacts and `model.predict.inference`. Also performed end-to-end application testing using `streamlit.testing.v1.AppTest`.

- **Repository Packaging & Documentation:** Created and maintained `requirements.txt`, `.gitignore`, `README.md`, and `CONTRIBUTIONS.md`, ensuring that the project includes its required source code, dependencies, usage instructions, and documentation.

---

## Project Ownership Statement

The entire project was independently developed and implemented by **one contributor**, without dividing responsibilities among multiple team members. All stages, from initial dataset exploration and machine learning experimentation to application development, testing, and final documentation, were completed as individual work.