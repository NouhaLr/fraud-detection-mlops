import pandas as pd
import os
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

class DataProcessor:
    def __init__(self):
        self.df = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.X_train_resampled = None
        self.y_train_resampled = None

    def load_data(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset not found: {path}")
        self.df = pd.read_csv(path)
        return {
            "rows": len(self.df),
            "fraud_count": int(self.df['Class'].sum()),
            "fraud_rate": round((self.df['Class'].mean() * 100), 4)
        }

    def prepare_features(self, test_size=0.2):
        X = self.df.drop(columns=['Class'])
        y = self.df['Class']
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )
        return {"train_shape": self.X_train.shape, "test_shape": self.X_test.shape}