
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from src.explainability import explain_ann_prediction


FEATURE_NAMES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income"
]


def explain_ann_prediction(
    model,
    scaler,
    input_data,
    background_data,
    nsamples=200
):
    """
    Explain ANN Baseline prediction using SHAP KernelExplainer.

    input_data: one row of original, unscaled features.
    background_data: original, unscaled training features.
    """

    # Select a small background sample
    background = background_data.sample(
        n=min(50, len(background_data)),
        random_state=42
    )

    # Apply the existing training scaler
    background_scaled = scaler.transform(background).astype(np.float32)
    input_scaled = scaler.transform(input_data).astype(np.float32)

    # Explain probability of Diabetes (class 1)
    def predict_diabetes_probability(values):
        values = np.asarray(values, dtype=np.float32)

        probabilities = model.predict(
            values,
            verbose=0
        ).reshape(-1)

        return probabilities

    # Create SHAP explainer
    explainer = shap.KernelExplainer(
        predict_diabetes_probability,
        background_scaled
    )

    shap_values = explainer.shap_values(
        input_scaled,
        nsamples=nsamples
    )

    # Handle SHAP output formats across versions
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.asarray(shap_values).squeeze()

    if shap_values.ndim != 1:
        raise ValueError(
            f"Unexpected SHAP output shape: {shap_values.shape}"
        )

    base_value = np.asarray(explainer.expected_value).reshape(-1)[0]

    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_value,
        data=input_scaled[0],
        feature_names=FEATURE_NAMES
    )

    return explanation
