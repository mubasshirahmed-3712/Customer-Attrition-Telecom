from flask import Flask, render_template, request
import os
import json
import joblib
import pandas as pd

app = Flask(__name__)

# ---------- Paths ----------
MODEL_PATH = os.path.join("app", "models", "best_model.pkl")
METRICS_PATH = os.path.join("results", "metrics.json")

# ---------- Load model & metrics ----------
model = joblib.load(MODEL_PATH)

# metrics.json is a list of dicts: [{model, accuracy, precision, recall, f1, roc_auc}, ...]
with open(METRICS_PATH, "r") as f:
    metrics = json.load(f)

# sort by F1 then ROC-AUC (desc)
metrics_sorted = sorted(metrics, key=lambda m: (m.get("f1", 0), m.get("roc_auc", 0)), reverse=True)
best_model_name = metrics_sorted[0]["model"]
best_f1 = round(metrics_sorted[0]["f1"], 3)
best_auc = round(metrics_sorted[0]["roc_auc"], 3)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None
    proba = None

    # Default form values to make testing quick
    defaults = {
        "gender": "Female",
        "SeniorCitizen": "0",
        "Partner": "No",
        "Dependents": "No",
        "tenure": "12",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",  # DSL | Fiber optic | No
        "OnlineSecurity": "No",    # Yes | No | No internet service
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",  # Month-to-month | One year | Two year
        "PaperlessBilling": "Yes",     # Yes | No
        "PaymentMethod": "Electronic check",  # Electronic check | Mailed check | Bank transfer (automatic) | Credit card (automatic)
        "MonthlyCharges": "70.7",
        "TotalCharges": "151.65",
    }

    if request.method == "POST":
        try:
            # Collect inputs exactly as the training columns expect (strings for categoricals)
            input_dict = {
                "gender": [request.form.get("gender", defaults["gender"])],
                "SeniorCitizen": [int(request.form.get("SeniorCitizen", defaults["SeniorCitizen"]))],
                "Partner": [request.form.get("Partner", defaults["Partner"])],
                "Dependents": [request.form.get("Dependents", defaults["Dependents"])],
                "tenure": [int(request.form.get("tenure", defaults["tenure"]))],
                "PhoneService": [request.form.get("PhoneService", defaults["PhoneService"])],
                "MultipleLines": [request.form.get("MultipleLines", defaults["MultipleLines"])],
                "InternetService": [request.form.get("InternetService", defaults["InternetService"])],
                "OnlineSecurity": [request.form.get("OnlineSecurity", defaults["OnlineSecurity"])],
                "OnlineBackup": [request.form.get("OnlineBackup", defaults["OnlineBackup"])],
                "DeviceProtection": [request.form.get("DeviceProtection", defaults["DeviceProtection"])],
                "TechSupport": [request.form.get("TechSupport", defaults["TechSupport"])],
                "StreamingTV": [request.form.get("StreamingTV", defaults["StreamingTV"])],
                "StreamingMovies": [request.form.get("StreamingMovies", defaults["StreamingMovies"])],
                "Contract": [request.form.get("Contract", defaults["Contract"])],
                "PaperlessBilling": [request.form.get("PaperlessBilling", defaults["PaperlessBilling"])],
                "PaymentMethod": [request.form.get("PaymentMethod", defaults["PaymentMethod"])],
                "MonthlyCharges": [float(request.form.get("MonthlyCharges", defaults["MonthlyCharges"]))],
                "TotalCharges": [float(request.form.get("TotalCharges", defaults["TotalCharges"]))],
            }

            input_df = pd.DataFrame(input_dict)

            # Predict
            pred = model.predict(input_df)[0]
            try:
                proba = float(model.predict_proba(input_df)[0][1])  # probability of churn class
                proba_pct = round(proba * 100, 2)
            except Exception:
                proba = None
                proba_pct = None

            if pred == 1:
                prediction_text = f"⚠️ Customer is LIKELY to Churn" + (f" ({proba_pct}% probability)" if proba_pct is not None else "")
            else:
                # Show the complement probability when available
                prediction_text = f"✅ Customer is NOT likely to Churn" + (f" ({round(100 - proba_pct, 2)}% probability)" if proba_pct is not None else "")

        except Exception as e:
            prediction_text = f"Error: {str(e)}"

    return render_template(
        "index.html",
        prediction_text=prediction_text,
        proba=proba,
        best_model=best_model_name,
        best_f1=best_f1,
        best_auc=best_auc,
    )


@app.route("/results")
def results():
    # Show a table of all models & metrics
    return render_template("results.html", metrics=metrics_sorted)


if __name__ == "__main__":
    # When running locally: python app.py
    app.run(debug=True)
