
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

# Create results folder if it does not exist
os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Transaction Class Distribution
plt.figure(figsize=(8, 5))

class_counts = df["Class"].value_counts().sort_index()

sns.barplot(
    x=["Genuine", "Fraud"],
    y=class_counts.values
)

plt.title("Credit Card Transaction Class Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.yscale("log")

for i, value in enumerate(class_counts.values):
    plt.text(i, value * 1.1, f"{value:,}", ha="center")

plt.tight_layout()
plt.savefig("results/class_distribution.png")
plt.show()

# 2. Transaction Amount Distribution
plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="Amount",
    hue="Class",
    bins=50,
    element="step",
    stat="count",
    common_norm=False
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Number of Transactions")

plt.tight_layout()
plt.savefig("results/amount_distribution.png")
plt.show()

print("VISUALIZATION COMPLETED SUCCESSFULLY!")
print("Graphs saved in the results folder.")
