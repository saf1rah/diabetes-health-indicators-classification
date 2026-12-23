
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from pytorch_tabnet.tab_model import TabNetClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

os.makedirs("results", exist_ok=True)

# Load test data
X_test = pd.read_csv(
    "data/processed/X_test.csv"
).values.astype(np.float32)

y_test = pd.read_csv(
    "data/processed/y_test.csv"
).values.ravel().astype(np.int64)

# Load models
ann = load_model("models/ann_model.keras")
dnn = load_model("models/dnn_model.keras")
ann_tuned = load_model("models/ann_tuned.keras")
dnn_tuned = load_model("models/dnn_tuned.keras")

tabnet = TabNetClassifier()
tabnet.load_model("models/tabnet_model.zip")

tabnet_tuned = TabNetClassifier()
tabnet_tuned.load_model("models/tabnet_tuned.zip")

# Predictions
predictions = {
    "ANN Baseline": (ann.predict(X_test, verbose=0).ravel() >= 0.5).astype(int),
    "DNN Baseline": (dnn.predict(X_test, verbose=0).ravel() >= 0.5).astype(int),
    "TabNet Baseline": tabnet.predict(X_test).ravel().astype(int),
    "ANN Tuned": (ann_tuned.predict(X_test, verbose=0).ravel() >= 0.5).astype(int),
    "DNN Tuned": (dnn_tuned.predict(X_test, verbose=0).ravel() >= 0.5).astype(int),
    "TabNet Tuned": tabnet_tuned.predict(X_test).ravel().astype(int)
}

results = []
reports = []

for name, y_pred in predictions.items():

    # Binary metrics (positive class = 1)
    accuracy = accuracy_score(y_test, y_pred)
    binary_precision = precision_score(y_test, y_pred, zero_division=0)
    binary_recall = recall_score(y_test, y_pred, zero_division=0)
    binary_f1 = f1_score(y_test, y_pred, zero_division=0)

    # Macro metrics
    macro_precision = precision_score(
        y_test, y_pred, average="macro", zero_division=0
    )
    macro_recall = recall_score(
        y_test, y_pred, average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    # Weighted metrics
    weighted_f1 = f1_score(
        y_test, y_pred, average="weighted", zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Binary Precision": binary_precision,
        "Binary Recall": binary_recall,
        "Binary F1": binary_f1,
        "Macro Precision": macro_precision,
        "Macro Recall": macro_recall,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1
    })

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        target_names=["No Diabetes", "Diabetes"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        f"results/{name.lower().replace(' ', '_')}_classification_report.csv"
    )

    print(f"\n===== {name} CLASSIFICATION REPORT =====")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["No Diabetes", "Diabetes"],
        zero_division=0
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
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(f"results/{filename}_confusion_matrix.png")
    plt.close()

# Save comparison
comparison_df = pd.DataFrame(results)

comparison_df.to_csv(
    "results/final_model_comparison_detailed.csv",
    index=False
)

print("\n===== FINAL MODEL COMPARISON =====")
print(comparison_df.to_string(index=False))

# Macro metrics chart
macro_columns = [
    "Macro Precision",
    "Macro Recall",
    "Macro F1"
]

comparison_df.set_index("Model")[macro_columns].plot(
    kind="bar",
    figsize=(12, 6),
    ylim=(0, 1)
)

plt.title("Macro Metrics Comparison - Baseline vs Tuned")
plt.ylabel("Score")
plt.xlabel("Model")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("results/macro_metrics_comparison.png")
plt.close()

print("\nEvaluasi detail selesai!")
