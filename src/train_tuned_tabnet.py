
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from pytorch_tabnet.tab_model import TabNetClassifier

SEED = 42
np.random.seed(SEED)

# Load training data
X_train = pd.read_csv(
    "data/processed/X_train.csv"
).values.astype(np.float32)

y_train = pd.read_csv(
    "data/processed/y_train.csv"
).values.ravel().astype(np.int64)

# Split training and validation
X_train_final, X_val, y_train_final, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=SEED,
    stratify=y_train
)

# Best TabNet configuration
model = TabNetClassifier(
    n_d=16,
    n_a=16,
    n_steps=5,
    gamma=1.5,
    lambda_sparse=1e-4,
    seed=SEED,
    verbose=10,
    optimizer_params={"lr": 0.02}
)

# Train model
model.fit(
    X_train=X_train_final,
    y_train=y_train_final,
    eval_set=[(X_val, y_val)],
    eval_name=["validation"],
    eval_metric=["accuracy"],
    max_epochs=50,
    patience=5,
    batch_size=1024,
    virtual_batch_size=128,
    num_workers=0,
    drop_last=False
)

# Save model
os.makedirs("models", exist_ok=True)
model.save_model("models/tabnet_tuned")

print("\nTabNet Tuned training selesai!")
print("Model tersimpan: models/tabnet_tuned.zip")
