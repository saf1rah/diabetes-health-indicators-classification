
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split

# Random seed
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Load training data
X_train = pd.read_csv("data/processed/X_train.csv").values.astype("float32")
y_train = pd.read_csv("data/processed/y_train.csv").values.ravel().astype("int32")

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
    {"neurons": [128, 64, 32], "dropout": 0.3, "learning_rate": 0.001, "batch_size": 64},
    {"neurons": [256, 128, 64], "dropout": 0.3, "learning_rate": 0.001, "batch_size": 64},
    {"neurons": [128, 64, 32], "dropout": 0.2, "learning_rate": 0.0005, "batch_size": 128},
    {"neurons": [256, 128, 64], "dropout": 0.4, "learning_rate": 0.0005, "batch_size": 128},
]

results = []

for i, config in enumerate(configs, start=1):
    print(f"\n===== DNN CONFIGURATION {i} =====")
    print(config)

    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(config["neurons"][0], activation="relu"),
        tf.keras.layers.Dropout(config["dropout"]),
        tf.keras.layers.Dense(config["neurons"][1], activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(config["neurons"][2], activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config["learning_rate"]
        ),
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
        "neurons": str(config["neurons"]),
        "dropout": config["dropout"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

# Save results
os.makedirs("results", exist_ok=True)

results_df = pd.DataFrame(results)
results_df.to_csv("results/dnn_tuning_results.csv", index=False)

print("\n===== DNN TUNING RESULTS =====")
print(results_df.to_string(index=False))

best_index = results_df["val_accuracy"].idxmax()

print("\nBest configuration:")
print(results_df.loc[best_index].to_dict())
