import joblib
from pathlib import Path
import sqlite3
import sys
from sklearn.preprocessing import StandardScaler

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from data_preprocessing import load_vendor_invoice_data, prepare_features, split_data
from model_evaluation import (
    train_linear_regression,
    train_decision_tree,
    train_random_forest,
    evaluate_model,
)

def main():
    db_path = "/Users/anushkasharma/Desktop/Invoice Intelligence/data/inventory.db"
    model_dir=Path("models")
    model_dir.mkdir(exist_ok=True)

    #Load and preprocess data
    df= load_vendor_invoice_data(db_path)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Fit scaler on training data only, then transform train/test.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    #Train models
    lr_model = train_linear_regression(X_train_scaled, y_train)
    dt_model = train_decision_tree(X_train_scaled, y_train)
    rf_model = train_random_forest(X_train_scaled, y_train)

    #Evaluate models
    results = []
    results.append(evaluate_model(lr_model, X_test_scaled, y_test, "Linear Regression"))
    results.append(evaluate_model(dt_model, X_test_scaled, y_test, "Decision Tree"))
    results.append(evaluate_model(rf_model, X_test_scaled, y_test, "Random Forest"))

    #Save best model (lowest MAE)
    best_model = min(results, key=lambda x: x["mae"])
    best_model_name = best_model["model_name"]

    best_model={
        "Linear Regression": lr_model,
        "Decision Tree": dt_model,
        "Random Forest": rf_model
    }[best_model_name]

    # Save a bundle so inference can apply identical preprocessing.
    model_bundle = {
        "model": best_model,
        "scaler": scaler,
        "feature_names": list(X.columns),
    }

    #Save best model
    model_path= model_dir / "predict_freight_model.pkl"
    joblib.dump(model_bundle, model_path, protocol=4)

if __name__ == "__main__":    
    main()
