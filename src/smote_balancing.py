
import pandas as pd
from imblearn.over_sampling import SMOTE

# Load training data
X_train = pd.read_csv("results/X_train.csv")
y_train = pd.read_csv("results/y_train.csv").squeeze()

print("Before SMOTE:")
print(y_train.value_counts())

# Apply SMOTE only to training data
smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)

print("\nAfter SMOTE:")
print(y_train_balanced.value_counts())

# Save balanced training data
X_train_balanced.to_csv(
    "results/X_train_balanced.csv",
    index=False
)

y_train_balanced.to_csv(
    "results/y_train_balanced.csv",
    index=False
)

print("\nSMOTE BALANCING COMPLETED SUCCESSFULLY!")
