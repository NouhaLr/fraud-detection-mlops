from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
from schemas import TrainRequest
from data_processor import DataProcessor
from model_manager import ModelManager

app = FastAPI(title="Fraud Detection MLOps API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

data_processor = DataProcessor()
model_manager = ModelManager()

@app.get("/health")
def health():
    return {"status": "healthy", "message": "Backend is running"}

@app.post("/data/load")
def load_data():
    path = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")
    report = data_processor.load_data(path)
    return {"success": True, "report": report}

@app.post("/train")
def train_model(request: TrainRequest):
    if data_processor.df is None:
        raise HTTPException(400, "Veuillez charger les données d'abord (/data/load)")

    data_processor.prepare_features(request.test_size)

    # Utiliser les données (resampled ou originales)
    if request.resampling != "none" and data_processor.X_train_resampled is not None:
        X_tr = data_processor.X_train_resampled
        y_tr = data_processor.y_train_resampled
    else:
        X_tr = data_processor.X_train
        y_tr = data_processor.y_train

    result = model_manager.train(
        model_name=request.model_name,
        X_train=X_tr,
        y_train=y_tr,
        X_test=data_processor.X_test,
        y_test=data_processor.y_test,
        hyperparams=request.hyperparams
    )

    return {"success": True, **result}

@app.post("/predict")
def predict(features: dict):
    """
    Predict if a transaction is fraudulent
    """
    import pandas as pd
    if model_manager.current_model is None:
        result = model_manager.load_best_model()
        if result["status"] == "not_found":
            raise HTTPException(400, "No model loaded. Please train first.")

    try:
        # Convert input to DataFrame
        df = pd.DataFrame([features])

        # IMPORTANT: Reorder columns exactly as during training
        expected_columns = [
            'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9',
            'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18',
            'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27',
            'V28', 'Amount'
        ]

        # Add missing columns with 0 if necessary
        for col in expected_columns:
            if col not in df.columns:
                df[col] = 0.0

        # Reorder to match training
        df = df[expected_columns]

        # Make prediction
        pred = model_manager.current_model.predict(df)[0]
        prob = model_manager.current_model.predict_proba(df)[0][1]

        return {
            "success": True,
            "is_fraud": bool(pred),
            "fraud_probability": float(prob),
            "alert": "HIGH" if prob > 0.7 else "MEDIUM" if prob > 0.3 else "LOW"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)


@app.get("/mlops/history")
def experiment_history():
    """
    Retourne l'historique complet des expériences MLflow
    """
    try:
        import mlflow
        import pandas as pd

        # Recherche tous les runs (sans filtrer par nom d'expérience)
        runs = mlflow.search_runs(
            order_by=["start_time DESC"],
            max_results=30
        )

        if runs.empty:
            return {"history": [], "message": "Aucune expérience trouvée"}

        history = []
        for _, run in runs.iterrows():
            history.append({
                "run_id"    : str(run.get('run_id', ''))[:8],
                "model"     : run.get('params.model_name', run.get('tags.mlflow.runName', 'Unknown')),
                "accuracy"  : round(float(run.get('metrics.accuracy', 0)), 4),
                "precision" : round(float(run.get('metrics.precision', 0)), 4),
                "recall"    : round(float(run.get('metrics.recall', 0)), 4),
                "f1"        : round(float(run.get('metrics.f1', 0)), 4),
                "auc_roc"   : round(float(run.get('metrics.auc_roc', 0)), 4),
                "duration"  : round(float(run.get('metrics.training_time', 0)), 2),
                "date"      : str(run.get('start_time', ''))[:19]
            })

        return {"history": history}

    except Exception as e:
        return {"history": [], "error": str(e)}