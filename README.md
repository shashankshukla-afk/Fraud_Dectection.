AI Fraud Detection System

Project Overview

An AI-based fraud detection system that uses Machine Learning to assess transaction risk and help identify suspicious financial transactions. It provides a Streamlit dashboard for manual and bulk transaction analysis.

Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

Project Files

- "dashboard.py" – Main Streamlit application.
- "xgb_frud_model.pkl" – Trained XGBoost model.
- "feature_columns.pkl" – Model feature names.
- "requirements.txt" – Required Python libraries.

Installation and Setup

1. Install Python

Install Python 3.10 or a compatible version.

2. Download the Project

Clone the GitHub repository:

git clone https://github.com/shashankshukla-afk/Fraud_Detection.git

Open the project folder:

cd Fraud_Detection

3. Install Dependencies

pip install -r requirements.txt

4. Run the Application

streamlit run dashboard.py

The application will open in your web browser.

Dashboard Features

1. Manual Fraud Detection: Enter transaction details to get a risk score.
2. Bulk Fraud Detection: Upload a CSV file to analyse multiple transactions.
3. How to Use This App: Instructions for using the dashboard.

Important Note

This project is a Proof of Concept (POC). Risk scores and warning signals are intended to support human review. The system does not automatically block transactions or confirm fraud.

TO USE THE WEB APP.
https://frauddectection-ecb3mw4qsa4hyguwuaqsjc.streamlit.app/
