
import streamlit as st
import requests
import pandas as pd

from datetime import datetime, date, time

from config.constant import csv_path

from src.pipeline.inference_pipeline import load_historical_data


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# LOAD HISTORICAL DATA
# ==========================================

historical_data = load_historical_data(csv_path)


# ==========================================
# CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

    .stApp {
        background-color: #F5F7FA;
    }

    [data-testid="stSidebar"] {
        background-color: #102A43;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .main-title {
        font-size: 30px;
        font-weight: 700;
        color: #102A43;
    }

    .sub-title {
        color: #627D98;
        font-size: 14px;
    }

    .fraud-result {
        background-color: #FDECEC;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #DC3545;
    }

    .legitimate-result {
        background-color: #E8F5E9;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #28A745;
    }

</style>
""", unsafe_allow_html=True)


# ==========================================
# API CONFIGURATION
# ==========================================

st.sidebar.title("🛡️ Fraud Detection")

st.sidebar.caption(
    "Machine Learning Fraud Monitoring System"
)

API_URL = st.sidebar.text_input(
    "FastAPI Base URL",
    value="http://127.0.0.1:8000"
).strip().rstrip("/")


# ==========================================
# API REQUEST FUNCTION
# ==========================================

def api_request(method, endpoint, **kwargs):

    try:

        response = requests.request(
            method=method,
            url=f"{API_URL}{endpoint}",
            timeout=120,
            **kwargs
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.ConnectionError:

        st.error(
            "Unable to connect to FastAPI. "
            "Ensure that your API is running."
        )

    except requests.exceptions.Timeout:

        st.error("The API request timed out.")

    except requests.exceptions.HTTPError:

        try:
            detail = response.json().get(
                "detail",
                response.text
            )

        except Exception:
            detail = response.text

        st.error(f"API Error: {detail}")

    except requests.exceptions.RequestException as error:

        st.error(f"Request failed: {error}")

    return None


# ==========================================
# HISTORICAL DROPDOWN FUNCTION
# ==========================================

def historical_options(column):

    return sorted(
        historical_data[column]
        .dropna()
        .unique()
        .tolist()
    )


# ==========================================
# SESSION STATE
# ==========================================

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if "training_metrics" not in st.session_state:
    st.session_state.training_metrics = None


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

page = st.sidebar.radio(
    "Navigation",
    [
        "System Overview",
        "Fraud Prediction",
        "Model Management"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Fraud Detection API | Machine Learning"
)


# ==========================================
# SYSTEM OVERVIEW
# ==========================================

if page == "System Overview":

    st.markdown(
        '<p class="main-title">System Overview</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sub-title">Monitor the health and availability of your fraud detection infrastructure.</p>',
        unsafe_allow_html=True
    )

    st.divider()

    if st.button("Refresh System Status"):
        st.rerun()

    health = api_request(
        "GET",
        "/health"
    )

    if health:

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "API Status",
                health["status"].upper()
            )

        with col2:

            st.metric(
                "Model Status",
                "Loaded" if health["model_loaded"] else "Unavailable"
            )

        with col3:

            st.metric(
                "Historical Data",
                "Loaded" if health["historical_data_loaded"] else "Unavailable"
            )

        with col4:

            st.metric(
                "Training Status",
                "Running" if health["training_in_progress"] else "Idle"
            )

        st.divider()

        st.subheader("Infrastructure Health")

        health_checks = pd.DataFrame({

            "Component": [
                "FastAPI Service",
                "Registered ML Model",
                "Historical Dataset",
                "Model Training"
            ],

            "Status": [
                health["status"].upper(),
                "Operational" if health["model_loaded"] else "Unavailable",
                "Operational" if health["historical_data_loaded"] else "Unavailable",
                "In Progress" if health["training_in_progress"] else "Idle"
            ]

        })

        st.dataframe(
            health_checks,
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# FRAUD PREDICTION
# ==========================================

elif page == "Fraud Prediction":

    st.markdown(
        '<p class="main-title">Transaction Fraud Prediction</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sub-title">Evaluate a transaction using the registered fraud detection model.</p>',
        unsafe_allow_html=True
    )

    st.divider()

    with st.form("transaction_form"):

        # ----------------------------------
        # CUSTOMER INFORMATION
        # ----------------------------------

        st.subheader("Customer Information")

        customer_id = st.selectbox(
            "Customer ID",
            options=historical_options("customer_id")
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            home_country = st.selectbox(
                "Home Country",
                historical_options("home_country")
            )

        with col2:

            kyc_tier = st.selectbox(
                "KYC Tier",
                historical_options("kyc_tier")
            )

        with col3:

            account_age_days = st.number_input(
                "Account Age (Days)",
                min_value=0,
                value=365,
                step=1
            )

        st.divider()

        # ----------------------------------
        # TRANSACTION INFORMATION
        # ----------------------------------

        st.subheader("Transaction Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            source_currency = st.selectbox(
                "Source Currency",
                historical_options("source_currency")
            )

            amount_src = st.number_input(
                "Transaction Amount",
                min_value=0.01,
                value=10000.0,
                step=1000.0
            )

        with col2:

            dest_currency = st.selectbox(
                "Destination Currency",
                historical_options("dest_currency")
            )

            fee = st.number_input(
                "Transaction Fee",
                min_value=0.0,
                value=50.0,
                step=10.0
            )

        with col3:

            channel = st.selectbox(
                "Transaction Channel",
                historical_options("channel")
            )

        col1, col2 = st.columns(2)

        with col1:

            transaction_date = st.date_input(
                "Transaction Date",
                value=date.today()
            )

        with col2:

            transaction_time = st.time_input(
                "Transaction Time",
                value=time(12, 0)
            )

        st.divider()

        # ----------------------------------
        # DEVICE AND LOCATION INFORMATION
        # ----------------------------------

        st.subheader("Device and Location Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            new_device = st.selectbox(
                "New Device",
                historical_options("new_device")
            )

        with col2:

            ip_country = st.selectbox(
                "IP Country",
                historical_options("ip_country")
            )

        with col3:

            location_mismatch = st.selectbox(
                "Location Mismatch",
                historical_options("location_mismatch")
            )

        device_trust_score = st.number_input(
            "Device Trust Score",
            min_value=0.0,
            max_value=100.0,
            value=80.0
        )

        st.divider()

        # ----------------------------------
        # RISK INFORMATION
        # ----------------------------------

        st.subheader("Risk Assessment Information")

        col1, col2 = st.columns(2)

        with col1:

            ip_risk_score = st.number_input(
                "IP Risk Score",
                min_value=0.0,
                max_value=100.0,
                value=20.0
            )

        with col2:

            risk_score_internal = st.number_input(
                "Internal Risk Score",
                min_value=0.0,
                max_value=100.0,
                value=25.0
            )

        corridor_risk = st.number_input(
            "Corridor Risk",
            min_value=0.0,
            max_value=100.0,
            value=15.0
        )

        st.divider()

        predict_button = st.form_submit_button(
            "Analyze Transaction",
            type="primary",
            use_container_width=True
        )

    # ----------------------------------
    # PREDICTION REQUEST
    # ----------------------------------

    if predict_button:

        transaction_data = {

            "timestamp": datetime.combine(
                transaction_date,
                transaction_time
            ).isoformat(),

            "customer_id": str(customer_id),

            "home_country": str(home_country),

            "source_currency": str(source_currency),

            "dest_currency": str(dest_currency),

            "channel": str(channel),

            "amount_src": float(amount_src),

            "fee": float(fee),

            "new_device": str(new_device),

            "ip_country": str(ip_country),

            "location_mismatch": str(location_mismatch),

            "ip_risk_score": float(ip_risk_score),

            "kyc_tier": str(kyc_tier),

            "account_age_days": int(account_age_days),

            "device_trust_score": float(device_trust_score),

            "risk_score_internal": float(risk_score_internal),

            "corridor_risk": float(corridor_risk)

        }

        with st.spinner(
            "Analyzing transaction..."
        ):

            result = api_request(
                "POST",
                "/predict",
                json=transaction_data
            )

        if result:

            st.session_state.last_prediction = result

            st.success(
                "Transaction analysis completed successfully."
            )

    # ----------------------------------
    # DISPLAY PREDICTION RESULTS
    # ----------------------------------

    result = st.session_state.last_prediction

    if result:

        st.divider()

        st.subheader("Prediction Results")

        is_fraud = result["is_fraud"]

        probability = result["fraud_probability"]

        if is_fraud == 1:

            st.markdown(
                """
                <div class="fraud-result">
                    <h3 style="color:#DC3545;">Fraudulent Transaction Detected</h3>
                    <p style="color:#842029;">
                        The model classified this transaction as fraudulent.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div class="legitimate-result">
                    <h3 style="color:#198754;">Legitimate Transaction</h3>
                    <p style="color:#155724;">
                        The model classified this transaction as legitimate.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.write("")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Fraud Probability",
                f"{probability:.2%}"
            )

        with col2:

            st.metric(
                "Classification",
                "Fraud" if is_fraud == 1 else "Legitimate"
            )

        with col3:

            amount_usd = result.get("amount_usd")

            st.metric(
                "Transaction Amount (USD)",
                f"${amount_usd:,.2f}"
                if amount_usd is not None
                else "N/A"
            )

        st.divider()

        st.subheader("Transaction Behavioural Indicators")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Transaction Velocity (1 Hour)",
                result.get("txn_velocity_1h", "N/A")
            )

        with col2:

            st.metric(
                "Transaction Velocity (24 Hours)",
                result.get("txn_velocity_24h", "N/A")
            )

        with col3:

            st.metric(
                "Velocity Spike",
                result.get("velocity_spike", "N/A")
            )

        st.subheader("Fraud Probability")

        st.progress(
            min(max(float(probability), 0.0), 1.0)
        )

        with st.expander("View Raw API Response"):

            st.json(result)


# ==========================================
# MODEL MANAGEMENT
# ==========================================

elif page == "Model Management":

    st.markdown(
        '<p class="main-title">Model Management</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sub-title">Manage model retraining and monitor evaluation performance.</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Model Retraining")

    st.write(
        """
        Trigger the model training pipeline through the FastAPI
        training endpoint. The API will automatically reload the
        newly registered model after successful training.
        """
    )

    st.warning(
        "Model retraining may take some time. Avoid starting another "
        "training process while one is already running."
    )

    if st.button(
        "Start Model Retraining",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Model training is in progress..."
        ):

            training_result = api_request(
                "POST",
                "/training"
            )

        if training_result:

            st.session_state.training_metrics = training_result

            st.success(
                training_result.get(
                    "message",
                    "Model training completed."
                )
            )

    # ----------------------------------
    # TRAINING METRICS
    # ----------------------------------

    training_result = st.session_state.training_metrics

    if training_result:

        metrics = training_result.get(
            "metrics",
            {}
        )

        st.divider()

        st.subheader("Latest Training Performance")

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Accuracy",
                f"{metrics.get('accuracy', 0):.2%}"
            )

        with col2:

            st.metric(
                "F1 Score",
                f"{metrics.get('f1_score', 0):.2%}"
            )

        with col3:

            st.metric(
                "Recall",
                f"{metrics.get('recall', 0):.2%}"
            )

        with col4:

            st.metric(
                "Precision",
                f"{metrics.get('precision', 0):.2%}"
            )

        st.subheader("Model Evaluation Metrics")

        metrics_df = pd.DataFrame({

            "Metric": [
                "Accuracy",
                "F1 Score",
                "Recall",
                "Precision"
            ],

            "Score": [
                metrics.get("accuracy", 0),
                metrics.get("f1_score", 0),
                metrics.get("recall", 0),
                metrics.get("precision", 0)
            ]

        })

        st.bar_chart(
            metrics_df.set_index("Metric")
        )

    else:

        st.info(
            "No training results available in this session. "
            "Run model retraining to retrieve evaluation metrics."
        )


# ==========================================
# FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "Powered by FastAPI, Streamlit and Machine Learning"
)
