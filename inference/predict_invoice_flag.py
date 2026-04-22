import pandas as pd
import joblib
from pathlib import Path

MODEL_PATH = "models/predict_flag_invoice.pkl"
SCALER_PATH = "models/scaler.pkl"

FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars"
]

def load_model(model_path:str=MODEL_PATH):
    #Load trained classifier model
    with open(model_path, "rb") as f:
        model=joblib.load(f)
    return model

def load_scaler(scaler_path:str=SCALER_PATH):
    #Load scaler
    with open(scaler_path, "rb") as f:
        scaler=joblib.load(f)
    return scaler

def predict_invoice_flag(input_data):
    #Predict invoice flag
    model=load_model()
    scaler=load_scaler()
    
    input_df=pd.DataFrame(input_data)
    # Ensure same column order
    input_df = input_df[FEATURES]
    
    # Apply scaler
    input_scaled = scaler.transform(input_df)
    
    # Predict
    predictions = model.predict(input_scaled)
    input_df['Predicted_Flag']=predictions
    return input_df

if __name__ == "__main__":
    sample_data={
        "invoice_quantity": [10, 50],
        "invoice_dollars": [5000, 15000],
        "Freight": [500, 1000],
        "total_item_quantity": [50, 100],
        "total_item_dollars": [25000, 75000]
    }
    result=predict_invoice_flag(sample_data)
    print(result)