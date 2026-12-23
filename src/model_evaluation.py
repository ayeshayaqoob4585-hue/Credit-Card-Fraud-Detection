
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    average_precision_score
)

# Load testing data
X_test = pd.read_csv("results/X_test.csv")
y_test = pd.read_csv("results/y_test.csv").squeeze()

# Model names and file paths
model_files = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Decision Tree": "models/decision_tree.pkl",
    "Random Forest": "models/random_forest.pkl"
}

os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid")

# Evaluate each model
for name, file_path in model_files.items():

    print(f"\n{'=' * 50}")
    print(name)
    print("=" * 50)

    model = joblib.load(file_path)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Genuine", "Fraud"],
        zero_division=0
    ))

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Genuine", "Fraud"]
    )

    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(f"results/{filename}_confusion_matrix.png")
    plt.show()
    plt.close()

    # Precision-Recall Curve
    precision, recall, thresholds = precision_recall_curve(
        y_test,
        probabilities
    )

    ap_score = average_precision_score(y_test, probabilities)

    plt.figure(figsize=(8, 5))
    plt.plot(recall, precision, label=f"AP = {ap_score:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{name} - Precision Recall Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"results/{filename}_pr_curve.png")
    plt.show()
    plt.close()

print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY!")
