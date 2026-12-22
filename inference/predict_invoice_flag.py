from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "inovice_flagging"
    / "models"
)
MODEL_PATH = MODEL_DIR / "predict_flag_invoice.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars",
]


def load_model(model_path=MODEL_PATH):
    """
    Load trained classifier model.
    """
    return joblib.load(model_path)


def load_scaler(scaler_path=SCALER_PATH):
    """
    Load the feature scaler fitted during training.
    """
    return joblib.load(scaler_path)


def predict_invoice_flag(input_data):
    """
    Predict invoice flag for new vendor invoices.

    Parameters
    ----------
    input_data : dict

    Returns
    -------
    pd.DataFrame with predicted flag
    """
    model = load_model()
    scaler = load_scaler()
    if isinstance(input_data, dict) and all(
        pd.api.types.is_scalar(value) for value in input_data.values()
    ):
        input_data = [input_data]
    input_df = pd.DataFrame(input_data)
    features = input_df.loc[:, FEATURES]
    input_df["Predicted_Flag"] = model.predict(scaler.transform(features))
    return input_df
