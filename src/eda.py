
import pandas as pd

df = pd.read_csv(
    "data/diabetes_binary_5050split_health_indicators_BRFSS2015.csv"
)

# Informasi dataset
print("=== DATASET INFO ===")
print("Shape:", df.shape)

print("\n=== 5 DATA PERTAMA ===")
print(df.head())

print("\n=== TIPE DATA ===")
print(df.dtypes)

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== DISTRIBUSI TARGET ===")
print(df["Diabetes_binary"].value_counts())

print("\n=== STATISTIK DESKRIPTIF ===")
print(df.describe())


import matplotlib.pyplot as plt
import seaborn as sns
import os

# Membuat folder results jika belum ada
os.makedirs("results", exist_ok=True)

# 1. Distribusi target
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Diabetes_binary")
plt.title("Distribution of Diabetes Status")
plt.xlabel("Diabetes Status (0 = No, 1 = Yes)")
plt.ylabel("Number of Respondents")
plt.savefig("results/target_distribution.png")
plt.show()

# 2. Distribusi BMI berdasarkan status diabetes
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Diabetes_binary", y="BMI")
plt.title("BMI Distribution by Diabetes Status")
plt.xlabel("Diabetes Status")
plt.ylabel("BMI")
plt.savefig("results/bmi_distribution.png")
plt.show()

# 3. Korelasi antarfitur
plt.figure(figsize=(16, 12))
correlation = df.corr()

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    linewidths=0.2
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("results/correlation_heatmap.png")
plt.show()

# 4. Jumlah data duplikat
print("\n=== DUPLICATE DATA ===")
print("Jumlah duplikat:", df.duplicated().sum())
