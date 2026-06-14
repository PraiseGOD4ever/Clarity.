import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# -------------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------------
st.set_page_config(
    page_title="Clarity",
    page_icon="",
    layout="wide"
)

# -------------------------------------------------------
# CUSTOM CSS
# -------------------------------------------------------
st.markdown(
    """
    <style>
    .main {
        background-color: #0E1117;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #111827 0%, #172033 55%, #0F766E 130%);
        padding: 2.2rem;
        border-radius: 22px;
        border: 1px solid rgba(255,255,255,0.10);
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        color: #FFFFFF;
        margin-bottom: 0.3rem;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #D1D5DB;
        max-width: 900px;
    }
    .section-card {
        background-color: #111827;
        padding: 1.2rem;
        border-radius: 18px;
        border: 1px solid rgba(255,255,255,0.08);
        margin-bottom: 1rem;
    }
    .recommendation-box {
        background-color: #06281F;
        border-left: 5px solid #10B981;
        padding: 1rem 1.2rem;
        border-radius: 12px;
        color: #D1FAE5;
    }
    .warning-box {
        background-color: #2A1111;
        border-left: 5px solid #EF4444;
        padding: 1rem 1.2rem;
        border-radius: 12px;
        color: #FEE2E2;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------------
# CONSTANTS FROM YOUR NOTEBOOK
# -------------------------------------------------------
FEATURE_COLUMNS = ["Age", "Geography", "Balance", "Gender", "NumOfProducts", "IsActiveMember"]

GEOGRAPHY_MAP = {
    "France": 0,
    "Spain": 1,
    "Germany": 2
}

GENDER_MAP = {
    "Male": 0,
    "Female": 1
}

MODEL_PATH = "churn_model.pkl"
SCALER_PATH = "scaler.pkl"

POSSIBLE_DATA_FILES = [
    "customer_data.csv",
    "Churn_Modelling.csv",
    "churn_data.csv"
]

# -------------------------------------------------------
# LOADERS
# -------------------------------------------------------
@st.cache_resource
def load_model_and_scaler():
    if not os.path.exists(MODEL_PATH):
        return None, None, f"Missing `{MODEL_PATH}`. Run your notebook cell: joblib.dump(rf_model, 'churn_model.pkl')"
    if not os.path.exists(SCALER_PATH):
        return None, None, f"Missing `{SCALER_PATH}`. Run your notebook cell: joblib.dump(new_scaler, 'scaler.pkl')"

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler, None


@st.cache_data
def load_dataset():
    for file in POSSIBLE_DATA_FILES:
        if os.path.exists(file):
            df = pd.read_csv(file)
            return df, file
    return None, None


def prepare_display_data(df):
    """Prepare dataset for dashboard display without breaking original data."""
    display_df = df.copy()

    if "Exited" in display_df.columns and "Churn" not in display_df.columns:
        display_df = display_df.rename(columns={"Exited": "Churn"})

    if "Geography" in display_df.columns:
        if pd.api.types.is_numeric_dtype(display_df["Geography"]):
            geo_reverse = {0: "France", 1: "Spain", 2: "Germany"}
            display_df["Geography_Label"] = display_df["Geography"].map(geo_reverse).fillna(display_df["Geography"].astype(str))
        else:
            display_df["Geography_Label"] = display_df["Geography"].astype(str)

    if "Gender" in display_df.columns:
        if pd.api.types.is_numeric_dtype(display_df["Gender"]):
            gender_reverse = {0: "Male", 1: "Female"}
            display_df["Gender_Label"] = display_df["Gender"].map(gender_reverse).fillna(display_df["Gender"].astype(str))
        else:
            display_df["Gender_Label"] = display_df["Gender"].astype(str)

    return display_df


def risk_band(probability):
    if probability >= 0.70:
        return "HIGH", "error"
    if probability >= 0.40:
        return "MEDIUM", "warning"
    return "LOW", "success"


def build_recommendations(age, geography, balance, products, active, probability):
    recommendations = []

    if probability >= 0.70:
        recommendations.append("Assign a relationship manager for immediate follow-up.")
        recommendations.append("Offer a targeted loyalty reward or fee-reduction package.")
    elif probability >= 0.40:
        recommendations.append("Send a personalized engagement message and product education offer.")
        recommendations.append("Monitor the customer in the next retention campaign cycle.")
    else:
        recommendations.append("Maintain normal engagement and continue customer satisfaction tracking.")

    if active == 0:
        recommendations.append("Customer is inactive: trigger a reactivation campaign through SMS/email/app notification.")

    if products <= 1:
        recommendations.append("Customer uses few products: recommend a relevant bundle such as savings, cards, or digital banking services.")

    if balance >= 100000:
        recommendations.append("High-balance customer: prioritize premium support because losing this customer may affect deposit value.")

    if age >= 50:
        recommendations.append("Older customer segment: use human support, trust-building communication, and simple service guidance.")

    if geography == "Germany":
        recommendations.append("Geography segment shows higher churn tendency in the training data: review local service/pricing concerns.")

    return recommendations


def make_input_dataframe(age, geography, balance, gender, products, active):
    """Create model input in the exact feature order used in the notebook."""
    return pd.DataFrame(
        [[
            age,
            GEOGRAPHY_MAP[geography],
            balance,
            GENDER_MAP[gender],
            products,
            active
        ]],
        columns=FEATURE_COLUMNS
    )


# -------------------------------------------------------
# HEADER
# -------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Clarity</div>
        <div class="hero-subtitle">
            A fintech decision-support prototype that predicts bank customers likely to leave,
            explains the main churn drivers, and recommends practical retention actions.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------------
# LOAD FILES
# -------------------------------------------------------
model, scaler, model_error = load_model_and_scaler()
raw_df, data_file = load_dataset()

if raw_df is not None:
    df = prepare_display_data(raw_df)
else:
    df = None

# -------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------
st.sidebar.title("Customer Input")
st.sidebar.caption("These inputs match the exact features used in your notebook model.")

age = st.sidebar.slider("Age", 18, 100, 35)
geography = st.sidebar.selectbox("Geography", ["France", "Spain", "Germany"])
balance = st.sidebar.number_input("Account Balance", min_value=0.0, max_value=300000.0, value=50000.0, step=1000.0)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
products = st.sidebar.selectbox("Number of Products", [1, 2, 3, 4])
active = st.sidebar.selectbox("Active Member", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

predict_button = st.sidebar.button("Predict Churn", type="primary")

# -------------------------------------------------------
# TABS
# -------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Executive Dashboard",
    "Churn Prediction",
    "Retention Intelligence",
    "Model Notes"
])

# -------------------------------------------------------
# TAB 1: DASHBOARD
# -------------------------------------------------------
with tab1:
    st.subheader("Executive Dashboard")

    if df is None:
        st.warning(
            "Dataset not found. Put `customer_data.csv` or `Churn_Modelling.csv` in the same folder as this app "
            "to enable the dashboard."
        )
    else:
        churn_col = "Churn" if "Churn" in df.columns else None

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric("Total Customers", f"{len(df):,}")

        with c2:
            if churn_col:
                st.metric("Churn Rate", f"{df[churn_col].mean() * 100:.2f}%")
            else:
                st.metric("Churn Rate", "N/A")

        with c3:
            if "IsActiveMember" in df.columns:
                st.metric("Active Members", f"{int(df['IsActiveMember'].sum()):,}")
            else:
                st.metric("Active Members", "N/A")

        with c4:
            if "Balance" in df.columns:
                st.metric("Average Balance", f"{df['Balance'].mean():,.0f}")
            else:
                st.metric("Average Balance", "N/A")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            if churn_col:
                churn_counts = df[churn_col].map({0: "Stayed", 1: "Churned"}).value_counts().reset_index()
                churn_counts.columns = ["Customer Status", "Count"]
                fig = px.pie(
                    churn_counts,
                    names="Customer Status",
                    values="Count",
                    title="Customer Churn Distribution",
                    hole=0.45
                )
                st.plotly_chart(fig, use_container_width=True)

        with chart_col2:
            if "Geography_Label" in df.columns:
                geo_counts = df["Geography_Label"].value_counts().reset_index()
                geo_counts.columns = ["Geography", "Customers"]
                fig = px.bar(
                    geo_counts,
                    x="Geography",
                    y="Customers",
                    title="Customers by Geography",
                    text="Customers"
                )
                st.plotly_chart(fig, use_container_width=True)

        chart_col3, chart_col4 = st.columns(2)

        with chart_col3:
            if "Age" in df.columns and churn_col:
                fig = px.histogram(
                    df,
                    x="Age",
                    color=df[churn_col].map({0: "Stayed", 1: "Churned"}),
                    nbins=30,
                    title="Age Distribution by Churn Status",
                    labels={"color": "Status"}
                )
                st.plotly_chart(fig, use_container_width=True)

        with chart_col4:
            if "IsActiveMember" in df.columns and churn_col:
                active_summary = (
                    df.groupby("IsActiveMember")[churn_col]
                    .mean()
                    .reset_index()
                )
                active_summary["IsActiveMember"] = active_summary["IsActiveMember"].map({0: "Inactive", 1: "Active"})
                active_summary["Churn Rate (%)"] = active_summary[churn_col] * 100
                fig = px.bar(
                    active_summary,
                    x="IsActiveMember",
                    y="Churn Rate (%)",
                    title="Churn Rate by Activity Status",
                    text=active_summary["Churn Rate (%)"].round(2)
                )
                st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------------
# TAB 2: PREDICTION
# -------------------------------------------------------
with tab2:
    st.subheader("Real-Time Churn Prediction")

    if model_error:
        st.error(model_error)
    else:
        input_df = make_input_dataframe(age, geography, balance, gender, products, active)

        st.write("Model input used for prediction:")
        st.dataframe(input_df, use_container_width=True)

        if predict_button:
            scaled_input = scaler.transform(input_df)
            probability = float(model.predict_proba(scaled_input)[0][1])
            prediction = int(probability >= 0.50)
            band, alert_type = risk_band(probability)

            result_text = f"{band} CHURN RISK — Probability of leaving: {probability * 100:.2f}%"

            if alert_type == "error":
                st.error(result_text)
            elif alert_type == "warning":
                st.warning(result_text)
            else:
                st.success(result_text)

            if prediction == 1:
                st.markdown(
                    """
                    <div class="warning-box">
                    This customer is predicted to be likely to leave the bank. The bank should intervene before the customer becomes fully inactive or closes the account.
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    """
                    <div class="recommendation-box">
                    This customer is currently predicted to be less likely to leave. Continue regular engagement and satisfaction monitoring.
                    </div>
                    """,
                    unsafe_allow_html=True
                )
        else:
            st.info("Set customer details in the sidebar, then click **Predict Churn**.")

# -------------------------------------------------------
# TAB 3: RETENTION INTELLIGENCE
# -------------------------------------------------------
with tab3:
    st.subheader("Recommended Retention Actions")

    if model_error:
        st.error("Prediction model is not loaded, so recommendations cannot be risk-adjusted yet.")
    else:
        input_df = make_input_dataframe(age, geography, balance, gender, products, active)
        scaled_input = scaler.transform(input_df)
        probability = float(model.predict_proba(scaled_input)[0][1])
        band, _ = risk_band(probability)

        st.metric("Current Risk Band", band)
        st.metric("Estimated Churn Probability", f"{probability * 100:.2f}%")

        recommendations = build_recommendations(
            age=age,
            geography=geography,
            balance=balance,
            products=products,
            active=active,
            probability=probability
        )

        for rec in recommendations:
            st.markdown(f"- {rec}")

        st.markdown("---")
        st.subheader("Business Impact Logic")
        st.write(
            """
            The value of this system is not only the prediction. Its real value is early intervention:
            the bank can identify high-risk customers, prioritize retention resources, and reduce avoidable customer loss.
            """
        )

        estimated_customers = st.number_input("Bank Customer Base", min_value=1000, value=100000, step=1000)
        average_value = st.number_input("Estimated Annual Value per Retained Customer", min_value=0, value=25000, step=1000)
        assumed_churn_rate = st.slider("Assumed Churn Rate (%)", 1, 50, 20)
        save_rate = st.slider("Assumed Retention Campaign Success Rate (%)", 1, 50, 15)

        churners = estimated_customers * (assumed_churn_rate / 100)
        saved_customers = churners * (save_rate / 100)
        preserved_value = saved_customers * average_value

        st.success(
            f"Estimated customers saved: {saved_customers:,.0f} | Estimated annual value preserved: ₦{preserved_value:,.0f}"
        )

# -------------------------------------------------------
# TAB 4: MODEL NOTES
# -------------------------------------------------------
with tab4:
    st.subheader("Model Notes")

    st.write(
        """
        This app is connected to the Random Forest churn model from the notebook.
        The model was trained using six customer features:
        """
    )

    st.code(", ".join(FEATURE_COLUMNS))

    st.write(
        """
        Encoding used by the model:
        - Geography: France = 0, Spain = 1, Germany = 2
        - Gender: Male = 0, Female = 1
        - Target: Churn = 1 means the customer left; Churn = 0 means the customer stayed
        """
    )

    if model is not None and hasattr(model, "feature_importances_"):
        st.subheader("Global Feature Importance")
        importance_df = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)

        fig = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Random Forest Feature Importance"
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    st.info(
        """
        Important: do not add CreditScore, Tenure, HasCrCard, or EstimatedSalary to the prediction form unless you retrain the model with those features.
        The live app must use the same feature order used during training.
        """
    )
