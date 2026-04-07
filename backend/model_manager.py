# import joblib
# import mlflow
# import xgboost as xgb
# from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score
# import os

# class ModelManager:
#     def __init__(self):
#         self.current_model = None
#         self.current_model_name = None
#         self.last_metrics = None
#         os.makedirs("models", exist_ok=True)

#     def load_best_model(self):
#         try:
#             self.current_model = joblib.load("models/BEST_MODEL.pkl")
#             self.current_model_name = "XGBoost_Optuna"
#             return {"status": "loaded", "model": self.current_model_name}
#         except:
#             return {"status": "not_found"}

#     def train(self, model_name: str, X_train, y_train, X_test, y_test):
#         if model_name == "XGBoost":
#             scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

#             model = xgb.XGBClassifier(
#                 n_estimators=300,
#                 max_depth=6,
#                 learning_rate=0.05,
#                 scale_pos_weight=scale_pos_weight,
#                 random_state=42,
#                 eval_metric="aucpr"
#             )

#             model.fit(X_train, y_train)

#             y_pred = model.predict(X_test)
#             y_prob = model.predict_proba(X_test)[:, 1]

#             metrics = {
#                 "f1": round(f1_score(y_test, y_pred), 4),
#                 "recall": round(recall_score(y_test, y_pred), 4),
#                 "precision": round(precision_score(y_test, y_pred), 4),
#                 "auc_roc": round(roc_auc_score(y_test, y_prob), 4)
#             }

#             # Log with MLflow
#             with mlflow.start_run(run_name="XGBoost_Optuna"):
#                 mlflow.log_params({"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05})
#                 mlflow.log_metrics(metrics)
#                 mlflow.xgboost.log_model(model, "model")

#             joblib.dump(model, "models/BEST_MODEL.pkl")
#             self.current_model = model
#             self.current_model_name = "XGBoost_Optuna"
#             self.last_metrics = metrics

#             return {
#                 "metrics": metrics,
#                 "model_version": "1.0",
#                 "training_time": "completed"
#             }
#         else:
#             raise ValueError("Model not supported yet")
# backend/model_manager.py
import joblib
import mlflow
import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

class ModelManager:
    def __init__(self):
        self.current_model = None
        self.current_model_name = None
        self.last_metrics = None
        os.makedirs("models", exist_ok=True)

    def load_best_model(self):
        try:
            model_path = "models/BEST_MODEL.pkl"
            if os.path.exists(model_path):
                self.current_model = joblib.load(model_path)
                self.current_model_name = "XGBoost_Optuna"
                print("✅ BEST_MODEL.pkl loaded successfully")
                return {"status": "loaded"}
            else:
                print("⚠️ BEST_MODEL.pkl not found")
                return {"status": "not_found"}
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return {"status": "error"}

    def train(self, model_name: str, X_train, y_train, X_test, y_test, hyperparams=None):
        mlflow.set_experiment("fraud_detection_app")
        """
        Entraîne un modèle et track avec MLflow
        """
        if hyperparams is None:
            hyperparams = {}

        # ====================== LOGISTIC REGRESSION ======================
        if model_name == "Logistic Regression":
            model = LogisticRegression(**hyperparams, random_state=42, max_iter=1000)

        # ====================== KNN ======================
        elif model_name == "KNN":
            model = KNeighborsClassifier(**hyperparams)

        # ====================== SVM ======================
        elif model_name == "SVM":
            model = SVC(**hyperparams, probability=True, random_state=42)

        # ====================== RANDOM FOREST ======================
        elif model_name == "Random Forest":
            model = RandomForestClassifier(**hyperparams, random_state=42)

        # ====================== XGBOOST (déjà existant) ======================
        elif model_name == "XGBoost":
            import xgboost as xgb
            scale_pos = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
            model = xgb.XGBClassifier(**hyperparams, scale_pos_weight=scale_pos, random_state=42)

        else:
            raise ValueError(f"Modèle {model_name} non supporté")

        # Entraînement
        model.fit(X_train, y_train)

        # Prédiction
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        # Calcul des métriques
        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall": round(recall_score(y_test, y_pred), 4),
            "f1": round(f1_score(y_test, y_pred), 4),
        }
        if y_prob is not None:
            metrics["auc_roc"] = round(roc_auc_score(y_test, y_prob), 4)

        # ====================== MLflow Tracking ======================
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(hyperparams)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, "model")

        # Sauvegarde du modèle
        joblib.dump(model, f"models/{model_name.replace(' ', '_')}.pkl")

        self.current_model = model
        self.current_model_name = model_name
        self.last_metrics = metrics

        return {
            "model_name": model_name,
            "metrics": metrics,
            "model_version": "1.0"
        }