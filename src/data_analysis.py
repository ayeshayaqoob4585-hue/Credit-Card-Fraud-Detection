
import pandas as pd
import os

# Load dataset
file_path = "dataset/creditcard.csv"

df = pd.read_csv(file_path)

# Display dataset information
print("\nDATASET LOADED SUCCESSFULLY!")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nClass Distribution:")
print(df["Class"].value_counts())

print("\nStatistical Summary:")
print(df.describe())
