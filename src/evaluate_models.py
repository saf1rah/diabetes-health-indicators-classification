
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from tensorflow.keras.models import load_model
from pytorch_tabnet.tab_model import TabNetClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Create results directory
os.makedirs("results", exist_ok=True)

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv").values.astype(np.float32)
y_test = pd.read_csv("data/processed/y_test.csv").values.ravel().astype(np.int64)

# Load ANN and DNN
ann_model = load_model("models/ann_model.keras")
dnn_model = load_model("models/dnn_model.keras")

# Load TabNet
tabnet_model = TabNetClassifier()
tabnet_model.load_model("models/tabnet_model.zip")

# Predict
ann_pred = (ann_model.predict(X_test, verbose=0).ravel() >= 0.5).astype(int)
dnn_pred = (dnn_model.predict(X_test, verbose=0).ravel() >= 0.5).astype(int)
tabnet_pred = tabnet_model.predict(X_test).ravel().astype(int)

# Store predictions
models = {
    "ANN": ann_pred,
    "DNN": dnn_pred,
    "TabNet": tabnet_pred
}

# Evaluate models
results = []

for model_name, y_pred in models.items():
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    print(f"\n===== {model_name} =====")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["No Diabetes", "Diabetes"]
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"]
    )
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(f"results/{model_name.lower()}_confusion_matrix.png")
    plt.close()

# Save comparison table
comparison_df = pd.DataFrame(results)
comparison_df.to_csv("results/model_comparison.csv", index=False)

print("\n===== MODEL COMPARISON =====")
print(comparison_df.to_string(index=False))

# Comparison chart
metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]

comparison_df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 1)
)

plt.title("ANN vs DNN vs TabNet Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Model")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("results/model_comparison.png")
plt.close()

print("\nEvaluasi ketiga model selesai!")
