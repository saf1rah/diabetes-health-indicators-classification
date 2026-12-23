
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Random seed
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Load training data
X_train = pd.read_csv("data/processed/X_train.csv").values.astype("float32")
y_train = pd.read_csv("data/processed/y_train.csv").values.ravel().astype("int32")

# Validation split
X_train_tune, X_val, y_train_tune, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=SEED,
    stratify=y_train
)

# Hyperparameter combinations
configs = [
    {"neurons": 64, "dropout": 0.2, "learning_rate": 0.001, "batch_size": 64},
    {"neurons": 128, "dropout": 0.2, "learning_rate": 0.001, "batch_size": 64},
    {"neurons": 64, "dropout": 0.3, "learning_rate": 0.001, "batch_size": 128},
    {"neurons": 128, "dropout": 0.3, "learning_rate": 0.0005, "batch_size": 128},
]

results = []

for i, config in enumerate(configs, start=1):
    print(f"\n===== ANN CONFIGURATION {i} =====")
    print(config)

    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(config["neurons"], activation="relu"),
        tf.keras.layers.Dropout(config["dropout"]),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=config["learning_rate"]
    )

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_train_tune,
        y_train_tune,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=config["batch_size"],
        callbacks=[early_stopping],
        verbose=1
    )

    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)

    results.append({
        **config,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

# Save tuning results
os.makedirs("results", exist_ok=True)

results_df = pd.DataFrame(results)
results_df.to_csv("results/ann_tuning_results.csv", index=False)

print("\n===== ANN TUNING RESULTS =====")
print(results_df.to_string(index=False))

best_index = results_df["val_accuracy"].idxmax()
print("\nBest configuration:")
print(results_df.loc[best_index].to_dict())
