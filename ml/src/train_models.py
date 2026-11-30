
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

from lightgbm import LGBMRegressor

# 1. Paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "splits"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 2. Features and target
FEATURES = [
    "momentum_5",
    "momentum_21",
    "momentum_63",
    "volatility_21",
    "rsi_14",
    "volume_ratio",
    "beta_63"
]

TARGET = "target_21d"

# 3. Load datasets
print("Loading datasets...")

train = pd.read_csv(SPLIT_DIR / "train.csv")
val = pd.read_csv(SPLIT_DIR / "validation.csv")

X_train = train[FEATURES]
y_train = train[TARGET]

X_val = val[FEATURES]
y_val = val[TARGET]

print("Training rows:", len(train))
print("Validation rows:", len(val))

# 4. Ridge Regression
print("\nTraining Ridge Regression...")

ridge_model = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=1.0))
])

ridge_model.fit(X_train, y_train)

ridge_predictions = ridge_model.predict(X_val)

# 5. LightGBM
print("\nTraining LightGBM...")

lgbm_model = LGBMRegressor(
    objective="regression",
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=15,
    max_depth=5,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

lgbm_model.fit(X_train, y_train)

lgbm_predictions = lgbm_model.predict(X_val)

# 6. Evaluation
def evaluate_model(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    print(f"\n{name}")
    print("-" * 35)
    print(f"MAE:  {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")

    return mae, rmse


print("\n========== VALIDATION RESULTS ==========")

ridge_metrics = evaluate_model(
    "RIDGE REGRESSION",
    y_val,
    ridge_predictions
)

lgbm_metrics = evaluate_model(
    "LIGHTGBM",
    y_val,
    lgbm_predictions
)

# 7. Save trained models
joblib.dump(ridge_model, MODEL_DIR / "ridge_model.pkl")
joblib.dump(lgbm_model, MODEL_DIR / "lightgbm_model.pkl")

# 8. Save validation predictions
results = val[["Date", "Stock", TARGET]].copy()

results["ridge_prediction"] = ridge_predictions
results["lightgbm_prediction"] = lgbm_predictions

results.to_csv(
    DATASET_DIR / "validation_predictions.csv",
    index=False
)

print("\n========== TRAINING COMPLETE ==========")
print("Models saved in:", MODEL_DIR)
print("Validation predictions saved.")
