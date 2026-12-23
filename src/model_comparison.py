
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("results/model_comparison.csv")

print("\nMODEL COMPARISON:")
print(df.to_string(index=False))

metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]

os.makedirs("results", exist_ok=True)

for metric in metrics:
    plt.figure(figsize=(9, 5))

    sns.barplot(data=df, x="Model", y=metric)

    plt.title(f"Model Comparison - {metric}")
    plt.ylabel(metric)
    plt.xlabel("Machine Learning Models")
    plt.xticks(rotation=15)
    plt.tight_layout()

    filename = metric.lower().replace(" ", "_")
    plt.savefig(f"results/comparison_{filename}.png")
    plt.show()
    plt.close()

print("\nMODEL COMPARISON COMPLETED SUCCESSFULLY!")
