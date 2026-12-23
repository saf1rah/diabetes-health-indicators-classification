
# Diabetes Health Indicators Classification Using Deep Learning

## Project Overview
This project develops a web-based machine learning application
to classify diabetes status using health indicator data.

The application uses three deep learning architectures:
- Artificial Neural Network (ANN)
- Deep Neural Network (DNN)
- TabNet

## Dataset
Dataset: Diabetes Health Indicators Dataset
Source: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset

- Total records after preprocessing: 69,057
- Features: 21
- Target: Diabetes_binary
- Task: Binary Classification

## Models
- ANN Baseline and Tuned
- DNN Baseline and Tuned
- TabNet Baseline and Tuned

## Evaluation
Models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- Confusion Matrix

## Technologies
- Python
- TensorFlow / Keras
- PyTorch TabNet
- Scikit-learn
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Run the Application

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Streamlit:

```bash
streamlit run app/app.py
```

## Project Structure

- `app/`: Streamlit application
- `data/`: Dataset and processed data
- `models/`: Trained models and scaler
- `results/`: Evaluation results and visualizations
- `src/`: Training and evaluation scripts

## Disclaimer
This project is for educational purposes only.
It is not intended for medical diagnosis.
