# Vendor Invoice Intelligence Portal

An interactive Streamlit app for estimating vendor invoice freight costs and flagging invoices for manual review.

## Features

- **Freight cost prediction:** estimates freight from invoice dollars using a trained regression model.
- **Invoice review flagging:** predicts whether an invoice should be reviewed using invoice, freight, and purchase totals.
- **Streamlit interface:** select a prediction module and submit invoice values in the browser.

These predictions are decision support, not a substitute for reviewing an invoice.

## Run the app

Use a supported Python installation and run these commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The app loads the trained model files from `models/` and `inovice_flagging/models/`. Those files are included in the repository.

## Project structure

```text
app.py                         Streamlit application
inference/                     Prediction helpers used by the app
models/                        Freight regression model and scaler
freight_cost_prediction/       Freight model preprocessing, training, evaluation
inovice_flagging/              Invoice flagging preprocessing, training, evaluation, models
notebooks/                     Exploration and modeling notebooks
```

## Model inputs

- **Freight prediction:** `Dollars` (invoice amount).
- **Invoice flagging:** `invoice_quantity`, `invoice_dollars`, `Freight`, `total_item_quantity`, and `total_item_dollars`.

The invoice flagging training script derives labels from invoice-to-purchase dollar differences and receiving delays, then trains a random-forest classifier. Review flagged invoices before taking action.

## Training data

The SQLite database is not included. Invoice flagging training expects `data/inventory.db` with `vendor_invoice` and `purchases` tables containing the columns queried by `inovice_flagging/data_preprocessing.py`. Supply a compatible database before running:

```powershell
python inovice_flagging/train.py
```

Freight model training is in `freight_cost_prediction/train.py`. Its database path is currently set to `D:\desktop\Downloads\inventory.db`; update that path for your environment before running the script.
