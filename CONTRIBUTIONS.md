# Individual Contributions — Customer Churn Prediction (Orange Telecom)

According to **Section 1.1**, **Section 2.5**, and **Section 3.3** of the *Route AI/ML Final Projects* specification, **Customer Churn Prediction** is classified as a **Medium-difficulty** project, with a recommended team size of 2–3 members.

This project was independently developed and completed by **one contributor**, who was responsible for the entire machine learning development lifecycle, including data preparation, feature engineering, model development, evaluation, application engineering, testing, deployment, and documentation.

---

## Contributor & Role Summary

| Contributor | Role | Core Responsibilities |
| :--- | :--- | :--- |
| **Sole Contributor** | **Machine Learning Engineer** | Dataset curation, exploratory data analysis, feature engineering, preprocessing architecture, model development, imbalance handling, cross-validation, hyperparameter and threshold optimization, model evaluation, artifact export, Streamlit application development, deployment, testing, and repository documentation. |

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

- **Model Export & Serialization:** Exported the trained machine learning pipeline and evaluation metadata into reusable artifacts: `churn_pipeline.joblib` and `model_metadata.json`.

### 3. Application Engineering & Deployment

- **Production Inference Module (`model/predict.py`):** Developed the model inference module, implementing artifact loading through `load_artifacts` and the `inference(data)` entry point. Supported single-customer inputs using dictionaries, pandas Series, and batch predictions using pandas DataFrames. Implemented risk classification and customer-specific risk and protective explanations.

- **Streamlit Application Development (`app.py`):** Independently designed and implemented a focused Streamlit application for single-customer churn prediction. The application provides:
  - **Customer Input Form:** Collects the 14 required customer features, including account information, service plans, usage statistics, and customer service calls.
  - **Churn Prediction:** Uses the exported machine learning pipeline to predict whether an individual customer is likely to churn.
  - **Prediction Insights:** Displays the predicted class, churn probability, prediction confidence, and risk tier.
  - **Risk & Protective Factors:** Presents the main customer characteristics contributing to churn risk or indicating lower risk.

- **Application Simplification:** Focused the final application on essential single-customer inference, removing unnecessary dashboards, batch-upload functionality, interactive charts, and additional interface controls to keep the application simple and aligned with the project requirements.

- **Quality Assurance & Testing:** Verified the inference workflow and application integration with the exported model artifacts. Performed application testing to check customer input handling, model prediction, and displayed prediction results.

- **Streamlit Cloud Deployment:** Deployed the application using **Streamlit Community Cloud**, making the customer churn prediction interface publicly accessible.

  **Live Application:** [Orange Telecom Customer Churn Predictor](https://telecom-churn-predictor2026.streamlit.app/)

### 4. Repository Packaging & Documentation

- **Project Documentation:** Created and maintained `README.md` and `CONTRIBUTIONS.md`, documenting the project workflow, dataset, model evaluation, application functionality, setup instructions, and individual responsibilities.

- **Dependency Management:** Maintained `requirements.txt` to specify the Python libraries required for the project.

- **Version Control & Repository Organization:** Organized the project source code, notebook, datasets, model artifacts, and supporting documentation in the GitHub repository.

---

## Project Ownership Statement

The entire project was independently developed and implemented by **one contributor**, without dividing responsibilities among multiple team members. All stages, from initial dataset exploration and machine learning experimentation to model development, application engineering, deployment, testing, and final documentation, were completed as individual work.

**Live Application:** [https://telecom-churn-predictor2026.streamlit.app/](https://telecom-churn-predictor2026.streamlit.app/)