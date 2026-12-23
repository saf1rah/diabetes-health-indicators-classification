
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Load cleaned dataset
df = pd.read_csv("data/diabetes_clean.csv")

# Separate features and target
X = df.drop("Diabetes_binary", axis=1)
y = df["Diabetes_binary"]

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create output folders
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Save datasets
pd.DataFrame(X_train_scaled, columns=X.columns).to_csv(
    "data/processed/X_train.csv", index=False
)
pd.DataFrame(X_test_scaled, columns=X.columns).to_csv(
    "data/processed/X_test.csv", index=False
)

y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")

print("=== DATA SPLITTING RESULTS ===")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nDataset splitting and scaling completed!")
