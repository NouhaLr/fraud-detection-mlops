from pydantic import BaseModel
from typing import Dict, Any, Optional

class TrainRequest(BaseModel):
    model_name: str
    hyperparams: Dict[str, Any] = {}
    auto_tune: bool = False
    n_trials: int = 10
    test_size: float = 0.2
    resampling: str = "none"

class PredictRequest(BaseModel):
    Time: float
    Amount: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    class Config:
        extra = "allow"