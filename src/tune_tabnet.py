
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from pytorch_tabnet.tab_model import TabNetClassifier

# Random seed
SEED = 42
np.random.seed(SEED)

# Load training data
X_train = pd.read_csv(
    "data/processed/X_train.csv"
).values.astype(np.float32)

y_train = pd.read_csv(
    "data/processed/y_train.csv"
).values.ravel().astype(np.int64)

# Split training and validation data
X_train_tune, X_val, y_train_tune, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=SEED,
    stratify=y_train
)

# Hyperparameter configurations
configs = [
    {
        "n_d": 8,
        "n_a": 8,
        "n_steps": 3,
        "gamma": 1.3,
        "learning_rate": 0.02
    },
    {
        "n_d": 16,
        "n_a": 16,
        "n_steps": 5,
        "gamma": 1.5,
        "learning_rate": 0.02
    },
    {
        "n_d": 24,
        "n_a": 24,
        "n_steps": 5,
        "gamma": 1.5,
        "learning_rate": 0.01
    },
    {
        "n_d": 16,
        "n_a": 16,
        "n_steps": 7,
        "gamma": 1.3,
        "learning_rate": 0.01
    }
]

results = []

for i, config in enumerate(configs, start=1):
    print(f"\n===== TABNET CONFIGURATION {i} =====")
    print(config)

    model = TabNetClassifier(
        n_d=config["n_d"],
        n_a=config["n_a"],
        n_steps=config["n_steps"],
        gamma=config["gamma"],
        lambda_sparse=1e-4,
        seed=SEED,
        verbose=10,
        optimizer_params={"lr": config["learning_rate"]}
    )

    model.fit(
        X_train=X_train_tune,
        y_train=y_train_tune,
        eval_set=[(X_val, y_val)],
        eval_name=["validation"],
        eval_metric=["accuracy"],
        max_epochs=50,
        patience=5,
        batch_size=1024,
        virtual_batch_size=128,
        num_workers=0,
        drop_last=False,
    )

    val_pred = model.predict(X_val).ravel()

    val_accuracy = np.mean(val_pred == y_val)

    results.append({
        **config,
        "val_accuracy": val_accuracy,
        "best_epoch": len(model.history["loss"])
    })

# Save results
os.makedirs("results", exist_ok=True)

results_df = pd.DataFrame(results)
results_df.to_csv(
    "results/tabnet_tuning_results.csv",
    index=False
)

print("\n===== TABNET TUNING RESULTS =====")
print(results_df.to_string(index=False))

best_index = results_df["val_accuracy"].idxmax()

print("\nBest configuration:")
print(results_df.loc[best_index].to_dict())
