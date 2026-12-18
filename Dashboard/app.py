import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from huggingface_hub import hf_hub_download

# --- Page Configuration ---
st.set_page_config(
    page_title="SupplyChainWatch | Delay Prediction Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Theme & Styling (Clean, Minimal) ---
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #0c231e;
        color: #ffffff;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] span {
        color: #ffffff !important;
    }
    .main-header {
        font-size: 1.8rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Paths & Constants ---
REPO_ID = "KrishPatel13/syndelay_v1.csv"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOCAL_DATA_PATH = os.path.join(BASE_DIR, "data", "syndelay_v1.csv")

MARKET_COORDS = {
    "USCA": (37.0902, -95.7129),
    "Europe": (50.1109, 8.6821),
    "LATAM": (-14.2350, -51.9253),
    "Pacific Asia": (35.6762, 139.6503),
    "Africa": (-1.2921, 36.8219),
}

LOCATION_PRESETS = {
    "Select from Market": None,
    "San Juan, Puerto Rico": (18.2500, -66.3700),
    "Los Angeles, USA": (34.0522, -118.2437),
    "New York, USA": (40.7128, -74.0060),
    "London, UK": (51.5074, -0.1278),
    "Frankfurt, Germany": (50.1109, 8.6821),
    "Sao Paulo, Brazil": (-23.5505, -46.6333),
    "Mexico City, Mexico": (19.4326, -99.1332),
    "Mumbai, India": (19.0760, 72.8777),
    "Singapore": (1.3521, 103.8198),
    "Tokyo, Japan": (35.6762, 139.6503),
    "Nairobi, Kenya": (-1.2921, 36.8219),
}


def clean_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    d = raw_df.copy()
    if "customer_zipcode" in d.columns:
        valid_zip_med = d.loc[d["customer_zipcode"] > 0, "customer_zipcode"].median()
        d.loc[d["customer_zipcode"] <= 0, "customer_zipcode"] = valid_zip_med
    if "customer_country" in d.columns:
        d["customer_country"] = d["customer_country"].replace({"EE. UU.": "United States"})
    return d


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    expected_map = {"Same Day": 0, "First Class": 1, "Second Class": 2, "Standard Class": 4}

    if "shipping_duration_days" not in d.columns and {"shipping_date", "order_date"}.issubset(d.columns):
        d["shipping_duration_days"] = d["shipping_date"] - d["order_date"]

    d["expected_shipping_days"] = d["shipping_mode"].map(expected_map).fillna(4)
    d["delay_days_est"] = d["shipping_duration_days"] - d["expected_shipping_days"]
    d["is_express_shipping"] = d["shipping_mode"].isin(["Same Day", "First Class"]).astype(int)

    if "order_month" not in d.columns and "order_date" in d.columns:
        order_dt = pd.to_datetime(d["order_date"], unit="D", origin="1899-12-30")
        d["order_month"] = order_dt.dt.month
        d["order_dayofweek"] = order_dt.dt.dayofweek
        d["order_quarter"] = order_dt.dt.quarter
    elif "order_quarter" not in d.columns and "order_month" in d.columns:
        d["order_quarter"] = ((d["order_month"] - 1) // 3) + 1

    d["profit_margin"] = d["profit_per_order"] / (d["sales"] + 1e-5)
    d["is_loss_order"] = (d["profit_per_order"] < 0).astype(int)
    d["discount_amount"] = d["sales"] * d["order_item_discount_rate"]
    d["price_to_sales_ratio"] = d["product_price"] / (d["sales_per_customer"] + 1e-5)
    d["revenue_per_item"] = d["sales_per_customer"] / (d["order_item_quantity"] + 1e-5)
    d["profit_per_item"] = d["profit_per_order"] / (d["order_item_quantity"] + 1e-5)
    d["geo_distance_from_origin"] = np.sqrt(d["latitude"] ** 2 + d["longitude"] ** 2)
    d["lat_lon_interaction"] = d["latitude"] * d["longitude"]
    return d


@st.cache_data
def load_dataset():
    if os.path.exists(LOCAL_DATA_PATH):
        raw_df = pd.read_csv(LOCAL_DATA_PATH)
    else:
        csv_path = hf_hub_download(
            repo_id=REPO_ID,
            filename="syndelay_v1.csv",
            repo_type="dataset",
        )
        raw_df = pd.read_csv(csv_path)
    return clean_dataset(raw_df)


@st.cache_resource
def load_project_artifacts():
    df = load_dataset()
    preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))
    test_data = joblib.load(os.path.join(MODEL_DIR, "test_split.joblib"))
    xgb_model = joblib.load(os.path.join(MODEL_DIR, "xgboost_delay_model.joblib"))
    rf_model = joblib.load(os.path.join(MODEL_DIR, "random_forest_delay_model.joblib"))
    lgb_model = joblib.load(os.path.join(MODEL_DIR, "lightgbm_delay_model.joblib"))
    return df, preprocessor, test_data, xgb_model, rf_model, lgb_model


try:
    df, preprocessor, test_data, xgb_model, rf_model, lgb_model = load_project_artifacts()
except Exception as e:
    st.error(f"Error loading dataset or model artifacts: {e}")
    st.info("Ensure notebook/05_model_training.ipynb has been executed to generate files in models/.")
    st.stop()

# --- Sidebar Navigation ---
st.sidebar.markdown("### SupplyChainWatch")
st.sidebar.markdown(
    "<p style='font-size: 0.85rem; color: #a3b8b3;'>DELAY PREDICTION ENGINE</p>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")

unit_mode = st.sidebar.radio("Currency / Metric View", ["$ USD", "₹ INR"])
conversion_rate = 83.0 if unit_mode == "₹ INR" else 1.0
currency_symbol = "₹" if unit_mode == "₹ INR" else "$"

st.sidebar.markdown("---")
st.sidebar.markdown("### NAVIGATE")

navigation = st.sidebar.radio(
    "Go to",
    [
        "Dataset Overview",
        "Charts",
        "Model Details",
        "Single Shipment Prediction",
        "About",
    ],
    label_visibility="collapsed",
)

# ==========================================
# 1. DATASET OVERVIEW
# ==========================================
if navigation == "Dataset Overview":
    st.markdown("## Dataset Overview")
    st.markdown("Data-driven supply chain delay risk analysis from cleaned historical shipment records.")

    total_records = len(df)
    train_records = int(total_records * 0.8)
    test_records = total_records - train_records
    avg_sales = df["sales"].mean() * conversion_rate

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("TOTAL SHIPMENTS", f"{total_records:,}")
    col2.metric("TRAINING SPLIT (80%)", f"{train_records:,}")
    col3.metric("TESTING SPLIT (20%)", f"{test_records:,}")
    col4.metric(f"AVG SALES ({currency_symbol})", f"{currency_symbol}{avg_sales:,.2f}")

    st.markdown("---")
    st.subheader("Cleaned Dataset Preview")
    st.dataframe(df.head(15), use_container_width=True)

# ==========================================
# 2. CHARTS (EDA VISUALIZATIONS)
# ==========================================
elif navigation == "Charts":
    st.markdown("## Exploratory Data Analysis")
    st.markdown("Visualizing shipping patterns, profitability, and operational bottlenecks.")

    sns.set_theme(style="whitegrid")
    df_plot = df.copy()
    df_plot["shipping_duration_days"] = df_plot["shipping_date"] - df_plot["order_date"]
    df_plot["profit_converted"] = df_plot["profit_per_order"] * conversion_rate

    col_c1, col_c2 = st.columns(2, gap="medium")

    with col_c1:
        st.markdown("#### Delay Risk (%) by Shipping Mode")
        fig, ax = plt.subplots(figsize=(6, 4))
        ct_mode = pd.crosstab(df_plot["shipping_mode"], df_plot["label"], normalize="index") * 100
        ct_mode.plot(kind="bar", stacked=True, colormap="viridis", ax=ax)
        ax.set_title("Delay Severity Percentage by Shipping Mode")
        ax.set_xlabel("Shipping Mode")
        ax.set_ylabel("Percentage (%)")
        plt.xticks(rotation=0)
        ax.legend(title="Delay Risk", labels=["On-Time (0)", "Moderate (1)", "Severe (2)"])
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown(f"#### Profit per Order ({currency_symbol}) vs Delay Label")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_plot, x="label", y="profit_converted", palette="Set2", ax=ax)
        ax.set_ylim(-200 * conversion_rate, 300 * conversion_rate)
        ax.set_title("Profitability Distribution")
        ax.set_xlabel("Delay Risk Label")
        ax.set_ylabel(f"Profit ({currency_symbol})")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_c2:
        st.markdown("#### Market Region Delay Breakdown")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df_plot, x="market", hue="label", palette="magma", ax=ax)
        ax.set_title("Market Region Breakdown")
        ax.set_xlabel("Market")
        ax.set_ylabel("Count")
        plt.xticks(rotation=25)
        ax.legend(title="Delay Risk", labels=["On-Time (0)", "Moderate (1)", "Severe (2)"])
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("#### Shipping Duration (Days) by Delay Label")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_plot, x="label", y="shipping_duration_days", palette="crest", ax=ax)
        ax.set_title("Shipping Duration by Delay Label")
        ax.set_xlabel("Delay Risk Label")
        ax.set_ylabel("Days")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ==========================================
# 3. MODEL DETAILS
# ==========================================
elif navigation == "Model Details":
    st.markdown("## Model Details & Benchmarks")
    st.markdown("Leak-free performance comparison across XGBoost, Random Forest, and LightGBM on the 20% unseen test set.")

    X_test = test_data["X_test"]
    y_test = test_data["y_test"]
    X_test_proc = preprocessor.transform(X_test)

    models_dict = {
        "XGBoost": xgb_model,
        "Random Forest": rf_model,
        "LightGBM": lgb_model,
    }

    metrics_list = []
    acc_map = {}
    preds_map = {}

    for name, model in models_dict.items():
        y_pred = model.predict(X_test_proc)
        y_prob = model.predict_proba(X_test_proc)
        preds_map[name] = y_pred

        acc = accuracy_score(y_test, y_pred)
        acc_map[name] = acc

        metrics_list.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision (Weighted)": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
                "Recall (Weighted)": round(recall_score(y_test, y_pred, average="weighted"), 4),
                "F1-Score (Weighted)": round(f1_score(y_test, y_pred, average="weighted"), 4),
                "F1-Score (Macro)": round(f1_score(y_test, y_pred, average="macro"), 4),
                "ROC-AUC (OVR)": round(roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted"), 4),
            }
        )

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("XGBoost Accuracy", f"{acc_map['XGBoost'] * 100:.2f}%")
    col_m2.metric("Random Forest Accuracy", f"{acc_map['Random Forest'] * 100:.2f}%")
    col_m3.metric("LightGBM Accuracy", f"{acc_map['LightGBM'] * 100:.2f}%")

    st.markdown("---")
    st.subheader("Detailed Evaluation Metrics (20% Unseen Test Set)")
    metrics_df = pd.DataFrame(metrics_list).sort_values(by="Accuracy", ascending=False)
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Confusion Matrices (Unseen Test Set)")
    target_names = ["On-Time (0)", "Moderate (1)", "Severe (2)"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, y_pred) in zip(axes, preds_map.items()):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=target_names,
            yticklabels=target_names,
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ==========================================
# 4. SINGLE SHIPMENT PREDICTION
# ==========================================
elif navigation == "Single Shipment Prediction":
    st.markdown("## Predict Delay Risk for One Shipment")
    st.markdown("Configure order parameters and destination coordinates to evaluate delay risk in real time.")

    # Initialize persistent coordinate state
    if "pred_latitude" not in st.session_state:
        st.session_state["pred_latitude"] = MARKET_COORDS["Europe"][0]
    if "pred_longitude" not in st.session_state:
        st.session_state["pred_longitude"] = MARKET_COORDS["Europe"][1]

    def sync_coords_from_market():
        selected_mkt = st.session_state["pred_market"]
        lat, lon = MARKET_COORDS.get(selected_mkt, (37.0902, -95.7129))
        st.session_state["pred_latitude"] = float(lat)
        st.session_state["pred_longitude"] = float(lon)
        st.session_state["pred_location_preset"] = "Select from Market"

    def sync_coords_from_preset():
        preset = st.session_state["pred_location_preset"]
        coords = LOCATION_PRESETS.get(preset)
        if coords is not None:
            st.session_state["pred_latitude"] = float(coords[0])
            st.session_state["pred_longitude"] = float(coords[1])

    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        model_choice = st.selectbox("Select Prediction Model", ["XGBoost", "Random Forest", "LightGBM"])
    with col_sel2:
        shipping_mode = st.selectbox(
            "Shipping Mode",
            ["Standard Class", "Second Class", "First Class", "Same Day"],
        )

    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        market = st.selectbox(
            "Market Region",
            ["Europe", "LATAM", "Pacific Asia", "USCA", "Africa"],
            key="pred_market",
            on_change=sync_coords_from_market,
        )
        customer_segment = st.selectbox("Customer Segment", ["Consumer", "Corporate", "Home Office"])
        departments = sorted(df["department_name"].dropna().unique().tolist())
        department_name = st.selectbox("Department", departments)
        payment_type = st.selectbox("Payment Type", sorted(df["payment_type"].dropna().unique().tolist()))
        order_status = st.selectbox("Order Status", sorted(df["order_status"].dropna().unique().tolist()))

    with col_p2:
        sales_input = st.number_input(
            f"Sales Amount ({currency_symbol})",
            min_value=float(1.0 * conversion_rate),
            max_value=float(5000.0 * conversion_rate),
            value=float(250.0 * conversion_rate),
            step=float(10.0 * conversion_rate),
        )
        sales = sales_input / conversion_rate

        profit_input = st.number_input(
            f"Profit Per Order ({currency_symbol})",
            min_value=float(-1000.0 * conversion_rate),
            max_value=float(2000.0 * conversion_rate),
            value=float(35.0 * conversion_rate),
            step=float(5.0 * conversion_rate),
        )
        profit_per_order = profit_input / conversion_rate

        order_item_quantity = st.slider("Order Item Quantity", 1, 10, 2)
        order_item_discount_rate = st.slider("Discount Rate", 0.0, 0.25, 0.10, step=0.01)

        product_price_input = st.number_input(
            f"Product Price ({currency_symbol})",
            min_value=float(1.0 * conversion_rate),
            max_value=float(5000.0 * conversion_rate),
            value=float(120.0 * conversion_rate),
            step=float(5.0 * conversion_rate),
        )
        product_price = product_price_input / conversion_rate
        sales_per_customer = sales * (1.0 - order_item_discount_rate)

    with col_p3:
        shipping_duration_days = st.slider("Shipping Duration (Days)", 0.5, 6.0, 3.0, step=0.5)
        order_month = st.slider("Order Month", 1, 12, 6)
        order_dayofweek = st.slider("Order Day of Week (0=Mon, 6=Sun)", 0, 6, 2)
        customer_country = st.selectbox(
            "Customer Country",
            sorted(df["customer_country"].dropna().unique().tolist()),
        )
        order_region = st.selectbox(
            "Order Region",
            sorted(df["order_region"].dropna().unique().tolist()),
        )

    # --- Fixed Latitude & Longitude Segment with Live Map ---
    st.markdown("---")
    st.subheader("Destination Location (Latitude & Longitude)")
    col_geo1, col_geo2 = st.columns([1, 1.4], gap="medium")

    with col_geo1:
        st.selectbox(
            "Quick Location Preset (auto-updates coordinates)",
            list(LOCATION_PRESETS.keys()),
            key="pred_location_preset",
            on_change=sync_coords_from_preset,
        )
        latitude = st.number_input(
            "Destination Latitude (-90 to 90)",
            min_value=-90.0,
            max_value=90.0,
            step=0.1,
            format="%.4f",
            key="pred_latitude",
        )
        longitude = st.number_input(
            "Destination Longitude (-180 to 180)",
            min_value=-180.0,
            max_value=180.0,
            step=0.1,
            format="%.4f",
            key="pred_longitude",
        )
        st.caption(f"Active Coordinates: Lat {latitude:.4f}, Lon {longitude:.4f}")

    with col_geo2:
        map_df = pd.DataFrame({"lat": [latitude], "lon": [longitude]})
        st.map(map_df, zoom=4)

    # Defaults for remaining high-cardinality categorical columns
    default_order_country = df["order_country"].mode()[0]
    default_category = df["category_name"].mode()[0]
    default_state = df["customer_state"].mode()[0]

    input_df = pd.DataFrame(
        [
            {
                "sales": sales,
                "profit_per_order": profit_per_order,
                "order_item_quantity": order_item_quantity,
                "order_item_discount_rate": order_item_discount_rate,
                "product_price": product_price,
                "sales_per_customer": sales_per_customer,
                "latitude": latitude,
                "longitude": longitude,
                "shipping_duration_days": shipping_duration_days,
                "order_month": order_month,
                "order_dayofweek": order_dayofweek,
                "shipping_mode": shipping_mode,
                "market": market,
                "customer_segment": customer_segment,
                "department_name": department_name,
                "payment_type": payment_type,
                "order_status": order_status,
                "customer_country": customer_country,
                "order_region": order_region,
                "order_country": default_order_country,
                "category_name": default_category,
                "customer_state": default_state,
            }
        ]
    )

    st.markdown("---")
    if st.button("Evaluate Shipment Risk", type="primary", use_container_width=True):
        active_model = (
            xgb_model
            if model_choice == "XGBoost"
            else (rf_model if model_choice == "Random Forest" else lgb_model)
        )

        input_df_feat = add_engineered_features(input_df)
        if hasattr(preprocessor, "feature_names_in_"):
            required_cols = list(preprocessor.feature_names_in_)
            input_df_feat = input_df_feat[required_cols]

        proc_input = preprocessor.transform(input_df_feat)
        prediction = int(active_model.predict(proc_input)[0])
        probs = active_model.predict_proba(proc_input)[0]

        risk_map = {
            0: ("Low Risk: On-Time / Early Delivery Expected", "success"),
            1: ("Moderate Risk: Potential Logistics Delay", "warning"),
            2: ("High Risk: Severe Delay Expected", "error"),
        }
        text, status = risk_map[prediction]

        if status == "success":
            st.success(f"Status: {text}")
        elif status == "warning":
            st.warning(f"Status: {text}")
        else:
            st.error(f"Status: {text}")

        st.markdown("#### Probability Breakdown")
        prob_df = pd.DataFrame(
            {
                "Risk Category": ["On-Time (0)", "Moderate Delay (1)", "Severe Delay (2)"],
                "Probability": [f"{p * 100:.2f}%" for p in probs],
            }
        )
        st.table(prob_df)

        if prediction == 2:
            st.error("Action Required: High likelihood of delay. Prioritize immediate carrier rerouting.")
        elif prediction == 1:
            st.warning("Action Required: Moderate delay risk. Monitor tracking updates closely.")
        else:
            st.success("Action Required: Standard operational flow. No intervention needed.")

# ==========================================
# 5. ABOUT
# ==========================================
elif navigation == "About":
    st.markdown("## About SupplyChainWatch")
    st.markdown(
        """
        **SupplyChainWatch** is an end-to-end analytics and machine learning system engineered to predict potential operational delays in logistics.

        * **Data Source:** Historical shipment records (`syndelay_v1.csv`) cleaned for invalid zipcodes and inconsistent country labels.
        * **Feature Engineering:** Incorporates 14 domain features covering shipping duration, expected transit time, estimated delay, calendar seasonality, profitability margins, and geographic distance.
        * **Models Implemented:** XGBoost, Random Forest, and LightGBM classifiers trained on an 80/20 leak-free stratified split.
        """
    )
