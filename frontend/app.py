import streamlit as st
import requests
import pandas as pd

st.set_page_config(page_title="Fraud Detection MLOps", layout="wide")
st.title("🛡️ Fraud Detection MLOps Platform")

BASE_URL = "http://localhost:8000"

# ==================== BACKEND CONNECTION CHECK ====================
if "backend_checked" not in st.session_state:
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        st.session_state.backend_checked = r.status_code == 200
    except:
        st.session_state.backend_checked = False

if not st.session_state.backend_checked:
    st.error("❌ Backend non connecté")
    st.info("Run this command in the **backend** folder:")
    st.code("uvicorn main:app --reload --host 0.0.0.0 --port 8000", language="bash")
    st.stop()
else:
    st.sidebar.success("✅ Backend connected")

st.sidebar.header("Navigation")
page = st.sidebar.radio("Select Page", ["🏠 Home", "📊 Load Data", "🚀 Train Model", "🔮 Predict", "📈 Results"])

# ==================== PAGES ====================

if page == "🏠 Home":
    st.write("### Welcome to the complete Fraud Detection MLOps Platform")
    st.write("This project fulfills **Tâche 2** and **Tâche 3** requirements.")

elif page == "📊 Load Data":
    if st.button("Load creditcard.csv"):
        r = requests.post(f"{BASE_URL}/data/load")
        if r.status_code == 200:
            st.success("Data loaded!")
            st.json(r.json()["report"])

# ==================== TRAIN MODEL PAGE (UPDATED) ====================
elif page == "🚀 Train Model":
    st.subheader("🚀 Train a New Model")
    
    # Liste complète des modèles (obligatoires pour Tâche 3 + XGBoost)
    model_options = [
        "Logistic Regression",
        "KNN",
        "SVM",
        "Random Forest",
        "XGBoost"
    ]
    
    model_name = st.selectbox("Choose Model", model_options)
    
    # Options supplémentaires
    col1, col2 = st.columns(2)
    with col1:
        test_size = st.slider("Test Size (%)", 10, 40, 20) / 100
    with col2:
        resampling = st.selectbox("Resampling Method", ["none", "smote"])

    # Hyperparamètres simples (selon le modèle)
    hyperparams = {}
    if model_name == "KNN":
        hyperparams["n_neighbors"] = st.slider("Number of Neighbors (k)", 1, 15, 5)
    elif model_name == "SVM":
        hyperparams["C"] = st.slider("C (Regularization)", 0.1, 10.0, 1.0)
        hyperparams["kernel"] = st.selectbox("Kernel", ["rbf", "linear"])
    elif model_name == "Random Forest":
        hyperparams["n_estimators"] = st.slider("Number of Trees", 50, 300, 100)
        hyperparams["max_depth"] = st.slider("Max Depth", 3, 20, 10)
    elif model_name == "XGBoost":
        hyperparams["n_estimators"] = st.slider("Number of Estimators", 100, 500, 300)
        hyperparams["max_depth"] = st.slider("Max Depth", 3, 12, 6)

    if st.button("🚀 Start Training", type="primary"):
        with st.spinner(f"Training {model_name}..."):
            payload = {
                "model_name": model_name,
                "hyperparams": hyperparams,
                "test_size": test_size,
                "resampling": resampling
            }
            r = requests.post(f"{BASE_URL}/train", json=payload)
            
            if r.status_code == 200:
                st.success(f"✅ {model_name} trained successfully!")
                st.json(r.json())
            else:
                st.error(f"Error: {r.text}")

elif page == "🔮 Predict":
    st.subheader("🔮 Single Transaction Prediction")
    # (Je peux te donner cette partie plus tard si tu veux)

elif page == "📈 Results":
    st.subheader("📊 Comparaison des Modèles")

    # Récupérer l'historique des expériences MLflow
    try:
        r = requests.get(f"{BASE_URL}/mlops/history")
        if r.status_code == 200:
            history = r.json().get("history", [])
            
            if history:
                df_results = pd.DataFrame(history)
                
                # Affichage du tableau comparatif
                st.dataframe(
                    df_results.style.highlight_max(subset=["f1", "recall", "auc_roc"], color="lightgreen"),
                    use_container_width=True,
                    hide_index=True
                )

                # Graphique de comparaison
                st.subheader("Comparaison visuelle des métriques")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.bar_chart(df_results.set_index("model")["f1"], use_container_width=True)
                    st.caption("F1-Score")
                with col2:
                    st.bar_chart(df_results.set_index("model")["recall"], use_container_width=True)
                    st.caption("Recall")
                with col3:
                    st.bar_chart(df_results.set_index("model")["auc_roc"], use_container_width=True)
                    st.caption("AUC-ROC")
                
                # Meilleur modèle
                best_model = df_results.loc[df_results["f1"].idxmax()]
                st.success(f"🏆 **Meilleur modèle actuel : {best_model['model']}** avec F1-Score = {best_model['f1']}")
                
            else:
                st.info("Aucune expérience MLflow trouvée. Entraînez plusieurs modèles d'abord.")
        else:
            st.error("Impossible de récupérer l'historique MLflow")
    except:
        st.error("Erreur de connexion avec le backend")