# Utilities for loading models and making predictions.

import pickle
import os
import pandas as pd
import numpy as np
from typing import List, Dict, Optional


# Wrapper for XGBoost recommendation model
class RecommendationModel:
    def __init__(self, model_path: str = "models/xgboost_model.pkl"):
        self.model_path = model_path
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

        feature_names_path = model_path.replace("xgboost_model.pkl", "feature_names.pkl")
        with open(feature_names_path, "rb") as f:
            self.feature_names = pickle.load(f)

        metadata_path = model_path.replace("xgboost_model.pkl", "metadata.pkl")
        if os.path.exists(metadata_path):
            with open(metadata_path, "rb") as f:
                self.metadata = pickle.load(f)
        else:
            self.metadata = None
    
    # Predict ratings for given features
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        features = features[self.feature_names]
        return self.model.predict(features)
    
    # Predict rating for a single user-movie pair
    def predict_single(self, features_dict: Dict) -> float:
        features_df = pd.DataFrame([features_dict])
        for name in self.feature_names:
            if name not in features_df.columns:
                features_df[name] = 0
        features_df = features_df[self.feature_names]
        return float(self.model.predict(features_df)[0])


# Load the recommendation model
def load_model(model_path: Optional[str] = None) -> RecommendationModel:
    if model_path is None:
        model_path = "models/xgboost_model.pkl"
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
    
    return RecommendationModel(model_path)
