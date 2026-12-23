
import pandas as pd
import joblib
import os

print("=" * 45)
print(" CREDIT CARD FRAUD DETECTION SYSTEM")
print("=" * 45)

# Load trained Random Forest model
model = joblib.load("models/random_forest.pkl")

# Load test dataset
X_test = pd.read_csv("results/X_test.csv")
y_test = pd.read_csv("results/y_test.csv").squeeze()

# Display available transactions
print("\nTotal transactions available:", len(X_test))

# Ask user for transaction number
try:
    index = int(input("\nEnter transaction number (0 to 56961): "))

    if index < 0 or index >= len(X_test):
        print("Invalid transaction number!")
    else:
        # Select transaction
        transaction = X_test.iloc[[index]]

        # Predict transaction
        prediction = model.predict(transaction)[0]
        probability = model.predict_proba(transaction)[0][1]

        print("\n" + "=" * 45)
        print("             PREDICTION RESULT")
        print("=" * 45)

        if prediction == 1:
            print("Result: FRAUDULENT TRANSACTION")
        else:
            print("Result: GENUINE TRANSACTION")

        print(f"Fraud Probability: {probability * 100:.2f}%")

        print("\nActual Transaction Class:",
              "Fraud" if y_test.iloc[index] == 1 else "Genuine")

        print("=" * 45)

except ValueError:
    print("Please enter a valid number.")

except Exception as error:
    print("Error:", error)
