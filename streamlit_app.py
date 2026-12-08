import streamlit as st
import requests

# Adresse de l'API FastAPI (configurable avec Docker)
import os
API_URL = os.getenv("API_URL", "http://127.0.0.1:8001")

# Configuration de la page
st.set_page_config(
    page_title="Bank Churn Prediction", page_icon="🏦", layout="centered"
)

# Titre
st.title("🏦 Bank Churn Prediction")
st.write(
    "Cette application permet de prédire si un client "
    "risque de quitter sa banque."
)

# ==========================================
# ÉTAT DE L'API
# ==========================================

st.sidebar.title("État de l'API")

try:
    response = requests.get(f"{API_URL}/docs", timeout=3)

    if response.status_code == 200:
        st.sidebar.success("API disponible")
    else:
        st.sidebar.error("API indisponible")

except requests.exceptions.RequestException:
    st.sidebar.error("API non joignable")

# ==========================================
# FORMULAIRE DE PRÉDICTION
# ==========================================

st.subheader("Informations du client")

with st.form("prediction_form"):

    CreditScore = st.number_input(
        "Credit Score", min_value=0.0, max_value=850.0, value=650.0
    )

    Gender = st.selectbox("Gender", ["Female", "Male"])

    Age = st.number_input("Age", min_value=18.0, max_value=100.0, value=40.0)

    Tenure = st.number_input(
        "Tenure", min_value=0.0, max_value=10.0, value=5.0
    )

    Balance = st.number_input(
        "Balance", min_value=0.0, max_value=250000.0, value=60000.0
    )

    NumOfProducts = st.number_input(
        "Number of Products", min_value=1.0, max_value=4.0, value=2.0
    )

    HasCrCard = st.selectbox(
        "Has Credit Card",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    IsActiveMember = st.selectbox(
        "Is Active Member",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    EstimatedSalary = st.number_input(
        "Estimated Salary", min_value=0.0, max_value=200000.0, value=100000.0
    )

    submitted = st.form_submit_button("Predict Customer Churn")

# ==========================================
# APPEL DE L'API
# ==========================================

if submitted:

    data = {
        "CreditScore": CreditScore,
        "Gender": Gender,
        "Age": Age,
        "Tenure": Tenure,
        "Balance": Balance,
        "NumOfProducts": NumOfProducts,
        "HasCrCard": HasCrCard,
        "IsActiveMember": IsActiveMember,
        "EstimatedSalary": EstimatedSalary,
    }

    try:
        with st.spinner("Prediction in progress..."):

            response = requests.post(
                f"{API_URL}/predict", json=data, timeout=10
            )

        if response.status_code == 200:

            result = response.json()
            prediction = result["prediction"]

            st.subheader("Résultat de la prédiction")

            if prediction == 1:
                st.error(result["interpretation"])
                st.metric("Churn prediction", "1 - Churn")
            else:
                st.success(result["interpretation"])
                st.metric("Churn prediction", "0 - No Churn")

        elif response.status_code == 422:
            st.error("Données refusées : vérifiez les valeurs saisies.")
            st.write(response.json())

        elif response.status_code == 500:
            st.error("Erreur interne du serveur FastAPI.")

        else:
            st.error(f"Erreur API : code HTTP {response.status_code}")

    except requests.exceptions.ConnectionError:
        st.error(
            "Impossible de contacter l'API. "
            "Vérifiez que FastAPI est démarrée."
        )

    except requests.exceptions.Timeout:
        st.error("L'API met trop de temps à répondre. Réessayez.")

    except requests.exceptions.RequestException:
        st.error(
            "Une erreur est survenue lors de la communication avec l'API."
        )
