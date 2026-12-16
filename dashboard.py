import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="AI Fraud Detection",
    page_icon="🔍",
    layout="wide"
)

# 2. LOAD TRAINED MODEL

@st.cache_resource
def load_model():
    model = joblib.load("xgb_frud_model.pkl")
    features = joblib.load("feature_columns.pkl")
    return model, features

try:
    model, feature_columns = load_model()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()

# 3. COMMON FUNCTIONS

def get_risk_category(score):
    if score < 40:
        return "Low Risk"
    elif score < 70:
        return "Medium Risk"
    else:
        return "High Risk"


def get_review_priority(category):
    if category == "High Risk":
        return "High Priority"
    elif category == "Medium Risk":
        return "Review Soon"
    else:
        return "Low Priority"


def get_warning_signals(row):
    signals = []

    amount = row["amount"]
    old_balance = row["oldbalanceOrg"]
    new_balance = row["newbalanceOrig"]

    if old_balance > 0 and amount > old_balance:
        signals.append("Amount exceeds original balance")

    if amount > 0 and old_balance == 0:
        signals.append("Original balance is zero")

    if not np.isclose(
        old_balance - amount,
        new_balance,
        rtol=0.01,
        atol=0.01
    ):
        signals.append("Original balance change is unusual")

    if not signals:
        signals.append("No warning from configured checks")

    return "; ".join(signals)

# 4. SIDEBAR NAVIGATION

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "Manual Fraud Detection",
        "Bulk Fraud Detection",
        "How to Use This App"
    ]
)

# PAGE 1: MANUAL FRAUD DETECTION

if page == "Manual Fraud Detection":

    st.title("AI Fraud Detection System")

    st.write(
        "Enter individual transaction details to assess "
        "fraud risk using the trained XGBoost model."
    )

    st.divider()

    st.subheader("Enter Transaction Details")

    with st.form("manual_fraud_form"):

        transaction_type = st.selectbox(
            "Transaction Type",
            ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
        )

        col1, col2 = st.columns(2)

        with col1:

            step = st.number_input(
                "Transaction Step",
                min_value=0,
                value=1
            )

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=5000.0
            )

            oldbalanceOrg = st.number_input(
                "Original Account Balance",
                min_value=0.0,
                value=10000.0
            )

        with col2:

            newbalanceOrig = st.number_input(
                "New Original Account Balance",
                min_value=0.0,
                value=5000.0
            )

            oldbalanceDest = st.number_input(
                "Destination Account Balance",
                min_value=0.0,
                value=2000.0
            )

            newbalanceDest = st.number_input(
                "New Destination Account Balance",
                min_value=0.0,
                value=7000.0
            )

        submitted = st.form_submit_button(
            "Predict Transaction",
            use_container_width=True
        )

    if submitted:
        transaction_data = {
            "step": step,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest,
            "type_CASH_OUT": int(transaction_type == "CASH_OUT"),
            "type_DEBIT": int(transaction_type == "DEBIT"),
            "type_PAYMENT": int(transaction_type == "PAYMENT"),
            "type_TRANSFER": int(transaction_type == "TRANSFER")
        }

        input_df = pd.DataFrame([transaction_data])

        # Arrange features in original training order
        input_df = input_df[feature_columns]

        # XGBoost prediction
        fraud_probability = model.predict_proba(input_df)[0][1]

        risk_score = fraud_probability * 100

        risk_category = get_risk_category(risk_score)
        priority = get_review_priority(risk_category)

        # Display prediction
        st.divider()
        st.subheader("Fraud Detection Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Risk Score",
            f"{risk_score:.2f}/100"
        )

        col2.metric(
            "Risk Category",
            risk_category
        )

        col3.metric(
            "Review Priority",
            priority
        )

        # Warning signals
        st.subheader("Warning Signals")

        warning_data = {
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig
        }

        signals = get_warning_signals(warning_data)

        if signals == "No warning from configured checks":
            st.info(signals)
        else:
            st.warning(signals)

        st.info(
            "This is an AI-generated risk assessment. "
            "A high-risk score does not confirm fraud. "
            "Human review is required."
        )

# PAGE 2: BULK FRAUD DETECTION

elif page == "Bulk Fraud Detection":

    st.title("AI Fraud Detection System")

    st.write(
        "Upload transaction data in CSV format to analyse "
        "multiple transactions using the XGBoost model."
    )

    st.divider()

    st.subheader("Upload Transaction Data")

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"]
    )
    with st.expander("View CSV File Requirements"):

        st.write(
            "Your CSV file must contain exactly these "
            "10 model features. Extra columns are allowed."
        )

        st.code("""
step
amount
oldbalanceOrg
newbalanceOrig
oldbalanceDest
newbalanceDest
type_CASH_OUT
type_DEBIT
type_PAYMENT
type_TRANSFER
        """)

        st.info(
            "All 10 model features are required. "
            "Use numeric values. The four transaction-type "
            "columns must contain only 0 or 1."
        )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            # Check missing columns
            missing_columns = [
                col for col in feature_columns
                if col not in df.columns
            ]

            if missing_columns:
                st.error(
                    f"Missing required columns: {missing_columns}"
                )
                st.stop()

            if df.empty:
                st.error("The uploaded CSV file is empty.")
                st.stop()

            # Select features
            X = df[feature_columns].copy()

            # Check numeric values
            for col in feature_columns:
                X[col] = pd.to_numeric(
                    X[col],
                    errors="coerce"
                )

            if X.isnull().any().any():
                st.error(
                    "The CSV contains missing or non-numeric "
                    "values in the required model features."
                )
                st.stop()

            # Check transaction type columns
            type_columns = [
                "type_CASH_OUT",
                "type_DEBIT",
                "type_PAYMENT",
                "type_TRANSFER"
            ]

            invalid_type_values = any(
                not X[col].isin([0, 1]).all()
                for col in type_columns
            )

            if invalid_type_values:
                st.error(
                    "Transaction type columns must contain "
                    "only 0 or 1."
                )
                st.stop()

            # Generate predictions
            fraud_probability = model.predict_proba(X)[:, 1]

            risk_score = fraud_probability * 100

            # Risk categories
            df["Risk Score"] = risk_score.round(2)

            df["Risk Category"] = [
                get_risk_category(score)
                for score in risk_score
            ]

            # Warning signals
            df["Warning Signals"] = df.apply(
                get_warning_signals,
                axis=1
            )

            # Review priority
            df["Suggested Review"] = df[
                "Risk Category"
            ].apply(get_review_priority)

            # Transaction reference
            if "Transaction ID" not in df.columns:
                df.insert(
                    0,
                    "Transaction ID",
                    [
                        f"TXN-{i:05d}"
                        for i in range(1, len(df) + 1)
                    ]
                )

            # Dashboard metrics
            st.subheader("Transaction Risk Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Transactions",
                len(df)
            )

            col2.metric(
                "High Risk Transactions",
                int(
                    (df["Risk Category"] == "High Risk").sum()
                )
            )

            col3.metric(
                "Medium Risk Transactions",
                int(
                    (df["Risk Category"] == "Medium Risk").sum()
                )
            )

            st.divider()
            st.subheader("Risk Assessment")

            output_columns = [
                "Transaction ID",
                "Risk Score",
                "Risk Category",
                "Warning Signals",
                "Suggested Review"
            ]

            results = df[output_columns].copy()

            results["Reviewer Outcome"] = "Pending Review"

            edited_results = st.data_editor(
                results,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Reviewer Outcome":
                    st.column_config.SelectboxColumn(
                        "Reviewer Outcome",
                        options=[
                            "Pending Review",
                            "Confirmed Fraud",
                            "Genuine Transaction",
                            "Needs Further Investigation"
                        ],
                        required=True
                    )
                },
                disabled=output_columns
            )

            # Download results
            csv_data = edited_results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Review Results",
                data=csv_data,
                file_name="fraud_detection_results.csv",
                mime="text/csv"
            )

            st.success(
                "Transaction risk assessment completed."
            )

        except Exception as e:
            st.error(f"Error processing CSV file: {e}")

    else:
        st.info(
            "Upload your prepared transaction CSV to begin."
        )

elif page == "How to Use This App":

    st.title("How to Use AI Fraud Detection System")

    st.write(
        "This application uses a trained XGBoost machine learning "
        "model to assess transaction risk and help prioritize "
        "suspicious transactions for human review."
    )

    st.divider()

    # STEP 1: MANUAL FRAUD DETECTION

    st.header("1. Manual Fraud Detection")

    st.write(
        "Select Manual Fraud Detection from the sidebar "
        "to analyse one transaction at a time."
    )
    st.write(
        "Enter the transaction details in the provided input "
        "fields and click the Predict Transaction button."
    )
    st.subheader("Understanding Transaction Fields")

    st.markdown("""
    - **Transaction Type:** Select the type of transaction, such as CASH_IN, CASH_OUT, DEBIT, PAYMENT or TRANSFER.

    - **Transaction Step:** Enter the transaction's time step (each step represents one hour in the dataset).

    - **Transaction Amount:** Enter the amount of money involved in the transaction.

    - **Original Account Balance:** Enter the sender's account balance before the transaction.

    - **New Original Account Balance:** Enter the sender's remaining account balance after the transaction.

    - **Destination Account Balance:** Enter the receiver's account balance before the transaction.

    - **New Destination Account Balance:** Enter the receiver's account balance after the transaction.
    """)

    st.info(
        "The original account represents the sender, "
        "while the destination account represents the receiver."
    )

    st.divider()

    # STEP 2: BULK FRAUD DETECTION

    st.header("2. Bulk Fraud Detection")

    st.write(
        "Select Bulk Fraud Detection from the sidebar "
        "to analyse multiple transactions by uploading a CSV file."
    )

    st.subheader("CSV File Requirements")

    st.write(
        "Your CSV file must contain all 10 required model features:"
    )

    st.code("""
step
amount
oldbalanceOrg
newbalanceOrig
oldbalanceDest
newbalanceDest
type_CASH_OUT
type_DEBIT
type_PAYMENT
type_TRANSFER
    """)

    st.info("""
    - All 10 model features are required.
    - Use numeric values for all columns.
    - The four transaction-type columns must contain only 0 or 1.
    - Column names must match the required names exactly.
    """)

    st.write(
        "After uploading the CSV file, the system will "
        "automatically generate risk scores and risk categories "
        "for each transaction."
    )

    st.divider()

    # STEP 3: UNDERSTAND RISK CATEGORIES

    st.header("3. Understanding Risk Categories")

    st.markdown("""
    - **Low Risk (0–39):** Low predicted fraud risk.

    - **Medium Risk (40–69):** Requires further review.

    - **High Risk (70–100):** Prioritize for human review.
    """)

    st.write(
        "The risk score represents the model's predicted "
        "fraud probability multiplied by 100."
    )

    st.divider()

    # STEP 4: WARNING SIGNALS

    st.header("4. Review Warning Signals")

    st.write(
        "Warning signals highlight unusual transaction balance "
        "patterns identified by the application's configured checks."
    )

    st.markdown("""
    Examples include:

    - Transaction amount exceeds the original account balance.
    - Original account balance is zero.
    - Original account balance change is unusual.
    """)

    st.divider()

    # STEP 5: REVIEW PRIORITY

    st.header("5. Suggested Review Priority")

    st.markdown("""
    - **Low Priority:** Low-risk transactions.
    - **Review Soon:** Medium-risk transactions.
    - **High Priority:** High-risk transactions.
    """)

    st.write(
        "Use the suggested priority to decide which transactions "
        "should be reviewed first."
    )

    st.divider()

    # STEP 6: REVIEWER OUTCOME

    st.header("6. Record Reviewer Outcome")

    st.write(
        "In the Bulk Fraud Detection page, select the appropriate "
        "outcome from the Reviewer Outcome column after reviewing "
        "a transaction."
    )

    st.markdown("""
    Available outcomes:

    - Pending Review
    - Confirmed Fraud
    - Genuine Transaction
    - Needs Further Investigation
    """)

    st.divider()

    # STEP 7: DOWNLOAD RESULTS

    st.header("7. Download Review Results")

    st.write(
        "Click the Download Review Results button to download "
        "the transaction risk assessments and reviewer outcomes "
        "as a CSV file."
    )

    st.divider()

    # IMPORTANT INFORMATION

    st.warning(
        "Important: A high-risk score indicates a transaction "
        "that requires human review. It does not automatically "
        "confirm fraud. Final decisions should be made after "
        "human investigation."
    )

    st.success(
        "You are now ready to use the AI Fraud Detection System!"
    )