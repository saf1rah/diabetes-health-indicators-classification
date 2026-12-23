
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

# Random seed
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Load training data
X_train = pd.read_csv(
    "data/processed/X_train.csv"
).values.astype("float32")

y_train = pd.read_csv(
    "data/processed/y_train.csv"
).values.ravel().astype("int32")

# Split training and validation data
X_train_final, X_val, y_train_final, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=SEED,
    stratify=y_train
)

# Best ANN hyperparameters
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# Train tuned ANN
history = model.fit(
    X_train_final,
    y_train_final,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=64,
    callbacks=[early_stopping],
    verbose=1
)

# Save tuned model
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

model.save("models/ann_tuned.keras")

# Save training history
history_df = pd.DataFrame(history.history)
history_df.to_csv("results/ann_tuned_history.csv", index=False)

# Plot accuracy
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("ANN Tuned Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("results/ann_tuned_accuracy_history.png")
plt.close()

# Plot loss
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("ANN Tuned Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("results/ann_tuned_loss_history.png")
plt.close()

print("\nANN Tuned training selesai!")
print("Model tersimpan: models/ann_tuned.keras")
