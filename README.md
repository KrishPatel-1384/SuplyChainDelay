SupplyChainWatch | Supply Chain Delay Prediction

An end-to-end machine learning pipeline and interactive Streamlit dashboard for predicting shipment delay risk across three classes (0: On-Time, 1: Moderate Delay, 2: Severe Delay) using XGBoost, Random Forest, and LightGBM.

Key Features

Dataset Overview: Inspect cleaned historical shipment records, 80/20 train-test split statistics, and average sales metrics with live $ USD / ₹ INR currency conversion.

Exploratory Data Analysis (Charts): Interactive visualizations covering delay severity by shipping mode, market region breakdown, profitability distributions, and shipping duration.

Model Details & Benchmarks: Leak-free evaluation on the 20% unseen test split with Accuracy, Weighted Precision, Weighted Recall, Weighted & Macro F1-Score, ROC-AUC (OVR), and side-by-side confusion matrices.

Single Shipment Prediction: Real-time delay risk assessment with configurable order parameters, market-synced and preset destination coordinates (Latitude & Longitude), a live interactive map pin, and class probability breakdowns.

Project Structure

SuplyChainDelay/
├── Dashboard/
│   └── app.py
├── data/
│   └── syndelay_v1.csv
├── models/
│   ├── preprocessor.joblib
│   ├── test_split.joblib
│   ├── xgboost_delay_model.joblib
│   ├── random_forest_delay_model.joblib
│   └── lightgbm_delay_model.joblib
├── notebook/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_model_evaluation.ipynb
├── .gitignore
├── README.md
└── requirements.txt


Pipeline Overview

Data Cleaning & Preprocessing: Removes ID and redundant columns, imputes invalid zipcodes (<= 0) with the valid median, standardizes country labels (EE. UU. to United States), audits IQR outliers, and performs a stratified 80% train / 20% test split.

Feature Engineering: Generates 14 domain features covering shipping duration, expected transit days, estimated delay days, express shipping indicator, order calendar components (month, day of week, quarter), profitability ratios, loss indicator, discount amount, item-level revenue/profit, and geographic distance.

Encoding & Scaling: Uses a ColumnTransformer fitted strictly on the 80% training split with SimpleImputer, RobustScaler for numeric features, OneHotEncoder for low-cardinality categoricals, and TargetEncoder for high-cardinality categoricals.

Modeling: Trains and compares XGBoost, Random Forest, and LightGBM classifiers, saving all artifacts to models/.

Setup & Execution

Clone the repository and install dependencies:

pip install -r requirements.txt


Dataset:
Place syndelay_v1.csv inside the data/ directory. If the local file is not present, the dashboard automatically fetches it from Hugging Face Hub (KrishPatel13/syndelay_v1.csv).

Train and evaluate the models:
Run the notebooks in notebook/ sequentially (01_data_understanding.ipynb through 06_model_evaluation.ipynb). Running 05_model_training.ipynb generates preprocessor.joblib, test_split.joblib, and the three model .joblib files in models/.

Launch the Streamlit dashboard:

streamlit run Dashboard/app.py
