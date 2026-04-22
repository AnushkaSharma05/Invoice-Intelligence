import joblib
import pandas as pd
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_CANDIDATES = [
    _PROJECT_ROOT / "models" / "predict_freight_model.pkl",
    _PROJECT_ROOT / "freight_cost_prediction" / "models" / "predict_freight_model.pkl",
]

FEATURES = [
    "Dollars"
]


def load_model_bundle():
    for model_path in MODEL_CANDIDATES:
        if model_path.exists():
            return joblib.load(model_path)
    raise FileNotFoundError("predict_freight_model.pkl not found in expected model paths")


def predict_freight_cost(input_data):
    bundle = load_model_bundle()

    # Backward compatibility: handle old artifact that saved model only.
    if isinstance(bundle, dict) and "model" in bundle:
        model = bundle["model"]
        scaler = bundle.get("scaler")
        features = bundle.get("feature_names", FEATURES)
    else:
        model = bundle
        scaler = None
        features = FEATURES

    # Convert to DataFrame
    input_df = pd.DataFrame(input_data)

    # Ensure same column order
    input_df = input_df[features]

    if scaler is not None:
        model_input = scaler.transform(input_df)
    else:
        model_input = input_df

    predictions = model.predict(model_input)

    input_df["Predicted_Freight"] = predictions

    return input_df


if __name__ == "__main__":
    sample_data = {
        "Dollars": [18500, 10000]
    }

    result = predict_freight_cost(sample_data)
    print(result)