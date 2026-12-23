
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__, template_folder="web_templates")

# Load trained Random Forest model
model = joblib.load("models/random_forest.pkl")

# Load scaler
scaler = joblib.load("models/scaler.pkl")

# Load model comparison
comparison = pd.read_csv("results/model_comparison.csv")

# Load test data to get correct feature order
X_test = pd.read_csv("results/X_test.csv")

# Common dashboard information
dashboard_data = {
    "total_transactions": 284807,
    "fraud_transactions": 492,
    "genuine_transactions": 284315,
    "model_results": comparison.to_dict(orient="records")
}


@app.route("/")
def home():

    return render_template(
        "index.html",
        **dashboard_data,
        prediction=None,
        probability=None,
        upload_prediction=None,
        upload_probability=None,
        upload_error=None
    )


# Existing test transaction prediction
@app.route("/predict", methods=["POST"])
def predict():

    try:
        transaction_index = int(
            request.form["transaction_index"]
        )

        if transaction_index < 0 or transaction_index >= len(X_test):
            raise ValueError("Invalid transaction number.")

        transaction = X_test.iloc[[transaction_index]]

        prediction = model.predict(transaction)[0]

        probability = (
            model.predict_proba(transaction)[0][1] * 100
        )

        result = (
            "Fraudulent Transaction"
            if prediction == 1
            else "Genuine Transaction"
        )

        return render_template(
            "index.html",
            **dashboard_data,
            prediction=result,
            probability=round(probability, 2),
            transaction_index=transaction_index,
            upload_prediction=None,
            upload_probability=None,
            upload_error=None
        )

    except (ValueError, KeyError):

        return render_template(
            "index.html",
            **dashboard_data,
            prediction="Invalid transaction number",
            probability=None,
            upload_prediction=None,
            upload_probability=None,
            upload_error=None
        )


# New CSV upload prediction
@app.route("/upload", methods=["POST"])
def upload():

    try:

        if "file" not in request.files:
            raise ValueError("Please select a CSV file.")

        file = request.files["file"]

        if file.filename == "":
            raise ValueError("No file selected.")

        if not file.filename.lower().endswith(".csv"):
            raise ValueError("Please upload a CSV file.")

        # Read uploaded CSV
        new_data = pd.read_csv(file)

        # Required features
        required_columns = list(X_test.columns)

        # Check missing and extra columns
        if set(new_data.columns) != set(required_columns):
            raise ValueError(
                "CSV must contain exactly the 30 dataset features: "
                "Time, V1-V28 and Amount."
            )

        if new_data.empty:
            raise ValueError("CSV file is empty.")

        # Arrange features in correct order
        new_data = new_data[required_columns]

        # Check numerical values
        new_data = new_data.apply(
            pd.to_numeric,
            errors="raise"
        )

        if new_data.isnull().values.any():
            raise ValueError("CSV contains missing values.")

        # Apply the same preprocessing used during training
        new_data[["Amount", "Time"]] = scaler.transform(
            new_data[["Amount", "Time"]]
        )

        # Predict all uploaded transactions
        predictions = model.predict(new_data)

        probabilities = model.predict_proba(new_data)[:, 1] * 100

        # Prepare results
        results = []

        for i in range(len(new_data)):

            result = (
                "Fraudulent Transaction"
                if predictions[i] == 1
                else "Genuine Transaction"
            )

            results.append({
                "transaction_number": i + 1,
                "prediction": result,
                "probability": round(float(probabilities[i]), 2)
            })

        return render_template(
            "index.html",
            **dashboard_data,
            prediction=None,
            probability=None,
            upload_prediction=results,
            upload_probability=None,
            upload_error=None
        )

    except Exception as error:

        return render_template(
            "index.html",
            **dashboard_data,
            prediction=None,
            probability=None,
            upload_prediction=None,
            upload_probability=None,
            upload_error=str(error)
        )


if __name__ == "__main__":
    app.run(debug=True)
