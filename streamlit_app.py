"""
streamlit_app.py - Atelier 4 bis : interface web qui appelle l'API FastAPI.
Lancement : streamlit run streamlit_app.py --server.port 8501
"""

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Prédiction Churn", page_icon="🏦", layout="centered")

# ---------- Barre latérale : état de l'API ----------
st.sidebar.header("État de l'API")
try:
    reponse_health = requests.get(f"{API_URL}/health", timeout=2)
    api_ok = reponse_health.status_code == 200
except requests.exceptions.RequestException:
    api_ok = False

if api_ok:
    st.sidebar.success("🟢 API joignable")
else:
    st.sidebar.error("🔴 API injoignable")
st.sidebar.caption(f"Adresse : {API_URL}")

# ---------- Titre ----------
st.title("🏦 Ce client va-t-il quitter la banque ?")
st.write(
    "Remplissez le profil du client puis cliquez sur **Prédire**. "
    "La prédiction est calculée par l'API FastAPI."
)

# ---------- Formulaire ----------
with st.form("formulaire_client"):
    col1, col2 = st.columns(2)
    with col1:
        credit_score = st.number_input(
            "Score de crédit", min_value=300, max_value=900, value=600
        )
        gender = st.selectbox("Sexe", ["Female", "Male"])
        age = st.number_input("Âge", min_value=18, max_value=100, value=45)
        tenure = st.slider("Années dans la banque", min_value=0, max_value=10, value=3)
        balance = st.number_input(
            "Solde du compte",
            min_value=0.0,
            max_value=300000.0,
            value=120000.0,
            step=1000.0,
        )
    with col2:
        num_products = st.slider(
            "Nombre de produits", min_value=1, max_value=4, value=1
        )
        has_card = st.selectbox("A une carte de crédit ?", ["Oui", "Non"])
        is_active = st.selectbox("Membre actif ?", ["Non", "Oui"])
        salary = st.number_input(
            "Salaire estimé",
            min_value=0.0,
            max_value=300000.0,
            value=80000.0,
            step=1000.0,
        )
    envoyer = st.form_submit_button("Prédire")

# ---------- Appel de l'API ----------
if envoyer:
    # Mêmes clés que le schéma Pydantic de app.py
    donnees = {
        "CreditScore": int(credit_score),
        "Gender": gender,
        "Age": int(age),
        "Tenure": int(tenure),
        "Balance": float(balance),
        "NumOfProducts": int(num_products),
        "HasCrCard": 1 if has_card == "Oui" else 0,
        "IsActiveMember": 1 if is_active == "Oui" else 0,
        "EstimatedSalary": float(salary),
    }
    try:
        with st.spinner("Prédiction en cours..."):
            reponse = requests.post(f"{API_URL}/predict", json=donnees, timeout=10)
    except requests.exceptions.ConnectionError:
        st.error(
            "❌ L'API est injoignable. Vérifiez qu'Uvicorn est démarré sur le port 8000."
        )
    except requests.exceptions.Timeout:
        st.error("⏱️ L'API met trop de temps à répondre. Réessayez.")
    else:
        if reponse.status_code == 200:
            resultat = reponse.json()
            if resultat["prediction"] == 1:
                st.error(f"⚠️ {resultat['resultat']}")
            else:
                st.success(f"✅ {resultat['resultat']}")
            st.metric("Prédiction brute (Exited)", resultat["prediction"])
        elif reponse.status_code == 422:
            st.error("Données refusées par l'API (422) : vérifiez les valeurs saisies.")
        else:
            st.error(
                f"Erreur interne de l'API ({reponse.status_code}). Consultez uvicorn.log."
            )
