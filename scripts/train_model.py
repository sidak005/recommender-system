# Train XGBoost model for movie recommendations

import os
import sys
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def precision_at_k(y_true, y_pred, k=10):
    top_k_indices = np.argsort(y_pred)[-k:]
    top_k_true = y_true.iloc[top_k_indices] if hasattr(y_true, 'iloc') else y_true[top_k_indices]
    return (top_k_true >= 4).mean()


def recall_at_k(y_true, y_pred, k=10):
    positive_items = (y_true >= 4).sum()
    if positive_items == 0:
        return 0.0
    
    # Get top K predictions
    top_k_indices = np.argsort(y_pred)[-k:]
    top_k_true = y_true.iloc[top_k_indices] if hasattr(y_true, 'iloc') else y_true[top_k_indices]
    positives_in_top_k = (top_k_true >= 4).sum()
    
    return positives_in_top_k / positive_items


def evaluate_model(y_true, y_pred, k=10):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    precision_k = precision_at_k(y_true, y_pred, k)
    recall_k = recall_at_k(y_true, y_pred, k)
    
    return {
        "RMSE": rmse,
        "MAE": mae,
        f"Precision@{k}": precision_k,
        f"Recall@{k}": recall_k
    }


def main():
    data_dir = "data/processed"
    models_dir = "models"
    
    os.makedirs(models_dir, exist_ok=True)
    
    print("Loading processed data...")
    X = pd.read_csv(f"{data_dir}/features.csv")
    y = pd.read_csv(f"{data_dir}/target.csv").squeeze()
    metadata = pd.read_csv(f"{data_dir}/metadata.csv")
    
    print(f"Data shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Split data
    # 70% train, 15% val, 15% test
    print("\nSplitting data...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=None
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Train model
    print("\nTraining XGBoost model...")
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric="rmse"
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=True
    )
    
    # Evaluate on validation set
    print("\nEvaluating on validation set")
    y_val_pred = model.predict(X_val)
    val_metrics = evaluate_model(y_val, y_val_pred)
    
    print("Validation Metrics:")
    for metric, value in val_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Evaluate on test set
    print("\nEvaluating on test set")
    y_test_pred = model.predict(X_test)
    test_metrics = evaluate_model(y_test, y_test_pred)
    
    print("Test Metrics:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")

    print("\nTop 10 Most Important Features:")
    feature_importance = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    
    for idx, row in feature_importance.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")
    
    # Save model
    model_path = f"{models_dir}/xgboost_model.pkl"
    print(f"\nSaving model to {model_path}...")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    feature_names_path = f"{models_dir}/feature_names.pkl"
    with open(feature_names_path, "wb") as f:
        pickle.dump(list(X.columns), f)

    metadata_path = f"{models_dir}/metadata.pkl"
    with open(metadata_path, "wb") as f:
        pickle.dump({
            "user_ids": metadata["user_id"].unique().tolist(),
            "movie_ids": metadata["movie_id"].unique().tolist(),
        }, f)
    
    print("\nModel training complete!")
    print(f"Model saved to: {model_path}")

if __name__ == "__main__":
    main()
