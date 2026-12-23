import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from tensorflow.keras.models import load_model
from pytorch_tabnet.tab_model import TabNetClassifier

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Diabetes Health Indicators",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #F7F9FC;
}

.block-container {
    padding: 2.5rem 3rem;
    max-width: 1500px;
}



/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #10243A 0%,
        #173F60 100%
    );
    border-right: none;
}

section[data-testid="stSidebar"] > div {
    padding: 2rem 1.25rem;
}

/* BRAND TITLE */
.brand-title {
    color: #FFFFFF !important;
    font-size: 23px;
    font-weight: 800;
    line-height: 1.3;
}

.brand-subtitle {
    color: #B8CADB !important;
}

/* MENU LABEL */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 7px;
}

/* Hide radio circles */
section[data-testid="stSidebar"] div[role="radiogroup"] div[role="radio"] {
    display: none !important;
}

/* Default menu */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 5px;
    transition: background 0.2s ease;
}

/* Menu text */
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #E6EFF8 !important;
    font-size: 14px;
    font-weight: 500;
}

/* Hover - transparent navy */
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255,255,255,0.07) !important;
}

/* Active menu - slightly lighter navy */
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: rgba(100,170,230,0.18) !important;
    border: 1px solid rgba(160,200,240,0.18) !important;
}

/* Active menu text */
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 700;
}

/* Project card */
.project-card {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
}

.project-label,
.project-models {
    color: #B8CADB !important;
}

.project-name {
    color: #FFFFFF !important;
}

/* Main title */
.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #173B63;
}

.subtitle {
    font-size: 15px;
    color: #718096;
    margin-top: 8px;
}

/* Model cards */
.model-card {
    background: #FFFFFF;
    border: 1px solid #E7EDF5;
    border-radius: 14px;
    padding: 22px;
    min-height: 145px;
    box-shadow: 0 3px 12px rgba(30, 64, 100, 0.035);
}

.model-icon {
    font-size: 25px;
    margin-bottom: 12px;
}

.model-name {
    color: #174A78;
    font-size: 21px;
    font-weight: 750;
}

.model-description {
    color: #8492A6;
    font-size: 12px;
    margin-top: 5px;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E7EDF5;
    border-radius: 13px;
    padding: 19px;
    box-shadow: 0 3px 10px rgba(30, 64, 100, 0.03);
}

div[data-testid="stMetricValue"] {
    color: #174A78;
    font-weight: 750;
}

/* Sidebar project card */
.project-card {
    background: #F5F8FD;
    border: 1px solid #E5ECF5;
    padding: 14px;
    border-radius: 11px;
    margin-top: 35px;
}

.project-label {
    color: #94A3B8;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}

.project-name {
    color: #274766;
    font-size: 13px;
    font-weight: 700;
    margin-top: 8px;
}

.project-models {
    color: #8191A5;
    font-size: 11px;
    margin-top: 5px;
}

hr {
    border-color: #E8EDF4;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div class="brand-icon">🩺</div>

    <div class="brand-title">
        Diabetes<br>Classification
    </div>

    <div class="brand-subtitle">
        HEALTHCARE ANALYTICS
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()

    st.markdown("""
    <div style="
        color:#94A3B8;
        font-size:10px;
        font-weight:700;
        letter-spacing:1.4px;
        margin-bottom:12px;
    ">
        MENU
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "Dashboard Overview",
            "Dataset Overview",
            "EDA Visualization",
            "Model Comparison",
            "Diabetes Prediction"
        ],
        label_visibility="collapsed"
    )

    st.markdown("""
    <div class="project-card">
        <div class="project-label">PROJECT</div>
        <div class="project-name">
            Diabetes Health Indicators
        </div>
        <div class="project-models">
            ANN · DNN · TabNet
        </div>
    </div>

    <div style="
        color:#A0AEC0;
        font-size:10px;
        text-align:center;
        margin-top:22px;
    ">
        Deep Learning Classification<br>
        UAP Project
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown("""
<div class="main-title">
    Diabetes Health Indicators Classification
</div>

<div class="subtitle">
    Classification of Diabetes Using Deep Learning Models
</div>
""", unsafe_allow_html=True)

st.divider()

@st.cache_data
def load_training_data():
    return pd.read_csv("data/processed/X_train.csv")

def explain_ann_prediction(model, scaler, input_data, background_data):

    background = background_data.sample(
        n=min(25, len(background_data)),
        random_state=42
    )

    background_scaled = scaler.transform(
        background
    ).astype(np.float32)

    input_scaled = scaler.transform(
        input_data
    ).astype(np.float32)

    def predict_probability(values):
        values = np.asarray(values, dtype=np.float32)

        return model.predict(
            values,
            verbose=0
        ).reshape(-1)

    explainer = shap.KernelExplainer(
        predict_probability,
        background_scaled
    )

    shap_values = explainer.shap_values(
        input_scaled,
        nsamples=100
    )

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.asarray(shap_values).squeeze()

    base_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    return shap.Explanation(
        values=shap_values,
        base_values=base_value,
        data=input_scaled[0],
        feature_names=list(input_data.columns)
    )

# =====================================================
# DASHBOARD OVERVIEW
# =====================================================

@st.cache_data
def load_training_data():
    return pd.read_csv("data/processed/X_train.csv")

if page == "Dashboard Overview":

    st.markdown("## Welcome to Diabetes Classification Dashboard")

    st.write(
        "This dashboard presents a deep learning project that "
        "classifies diabetes status based on health indicators."
    )

    st.markdown("### Deep Learning Models")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="model-card">
            <div class="model-icon">🧠</div>
            <div class="model-name">ANN</div>
            <div class="model-description">
                Artificial Neural Network
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="model-card">
            <div class="model-icon">⚙️</div>
            <div class="model-name">DNN</div>
            <div class="model-description">
                Deep Neural Network
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="model-card">
            <div class="model-icon">📊</div>
            <div class="model-name">TabNet</div>
            <div class="model-description">
                Deep Learning for Tabular Data
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Project Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset Records", "69,057")

    with col2:
        st.metric("Features", "21")

    with col3:
        st.metric("Classification Classes", "2")

    st.divider()

    st.markdown("### Project Objective")

    st.write(
        "The objective of this project is to develop and compare "
        "deep learning models for binary diabetes classification "
        "using health indicator features."
    )

    st.info(
        "Select a menu from the sidebar to explore dataset "
        "information, visualizations, model performance, and prediction."
    )



# =====================================================
# DATASET OVERVIEW
# =====================================================

elif page == "Dataset Overview":

    st.header("Dataset Overview")

    st.write(
        "Explore the Diabetes Health Indicators dataset "
        "used in this deep learning classification project."
    )

    # Load cleaned dataset
    @st.cache_data
    def load_dataset():
        return pd.read_csv("data/diabetes_clean.csv")

    try:
        df = load_dataset()

        # Dataset metrics
        total_records = len(df)
        total_features = len(df.columns) - 1
        total_classes = df["Diabetes_binary"].nunique()

        st.markdown("### Dataset Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Records", f"{total_records:,}")

        with col2:
            st.metric("Total Features", total_features)

        with col3:
            st.metric("Target Classes", total_classes)

        st.divider()

        # Target distribution
        st.markdown("### Target Distribution")

        target_counts = df["Diabetes_binary"].value_counts().sort_index()

        col1, col2 = st.columns([1, 1])

        with col1:
            fig, ax = plt.subplots(figsize=(7, 4))

            ax.bar(
                ["No Diabetes", "Diabetes"],
                [
                    target_counts.get(0, 0),
                    target_counts.get(1, 0)
                ],
                color=["#60A5FA", "#2563EB"]
            )

            ax.set_ylabel("Number of Records")
            ax.set_title("Diabetes Class Distribution")

            st.pyplot(fig)
            plt.close(fig)

        with col2:
            for label, name in [
                (0, "No Diabetes"),
                (1, "Diabetes")
            ]:
                count = target_counts.get(label, 0)
                percentage = count / total_records * 100

                st.metric(
                    name,
                    f"{count:,}",
                    f"{percentage:.2f}%"
                )

        st.divider()

        # Dataset preview
        st.markdown("### Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )

        st.caption("Showing the first 10 records.")

        st.divider()

        # Feature information
        st.markdown("### Feature Information")

        feature_info = pd.DataFrame({
            "Feature": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            feature_info,
            use_container_width=True,
            hide_index=True
        )

    except FileNotFoundError:
        st.error(
            "Dataset file not found. Please check "
            "the location of data/diabetes_clean.csv."
        )



# =====================================================
# EDA VISUALIZATION
# =====================================================

elif page == "EDA Visualization":

    st.header("Exploratory Data Analysis")

    st.write(
        "Explore the distribution and relationships "
        "between health indicators in the diabetes dataset."
    )

    st.divider()

    # 1. Target Distribution
    st.subheader("1. Diabetes Class Distribution")

    st.write(
        "Distribution of records between No Diabetes "
        "and Diabetes classes."
    )

    if os.path.exists("results/target_distribution.png"):
        st.image(
            "results/target_distribution.png",
            use_container_width=True
        )
    else:
        st.warning("Target distribution chart not found.")

    st.divider()

    # 2. BMI Distribution
    st.subheader("2. BMI Distribution")

    st.write(
        "BMI distribution based on diabetes classification."
    )

    if os.path.exists("results/bmi_distribution.png"):
        st.image(
            "results/bmi_distribution.png",
            use_container_width=True
        )
    else:
        st.warning("BMI distribution chart not found.")

    st.divider()

    # 3. Correlation Heatmap
    st.subheader("3. Correlation Heatmap")

    st.write(
        "Correlation between health indicators "
        "and the diabetes target variable."
    )

    if os.path.exists("results/correlation_heatmap.png"):
        st.image(
            "results/correlation_heatmap.png",
            use_container_width=True
        )
    else:
        st.warning("Correlation heatmap not found.")

    st.divider()

    st.subheader("Key Findings")

    st.markdown("""
    - The dataset contains two relatively balanced classes.
    - BMI distribution differs between the diabetes groups,
      although their distributions overlap.
    - General Health, High Blood Pressure, and High Cholesterol
      show positive associations with the diabetes target.
    - Physical Activity, Education, and Income show negative
      associations with the diabetes target.
    
    **Note:** Correlation does not imply causation.
    """)



# =====================================================
# MODEL COMPARISON
# =====================================================

elif page == "Model Comparison":

    st.header("Model Performance Comparison")

    st.write(
        "Compare the performance of ANN, DNN, and TabNet "
        "models before and after hyperparameter tuning."
    )

    st.divider()

    comparison_path = "results/final_model_comparison_detailed.csv"

    if os.path.exists(comparison_path):

        results_df = pd.read_csv(comparison_path)

        # Convert metrics to percentage
        metric_columns = [
            "Accuracy",
            "Binary Precision",
            "Binary Recall",
            "Binary F1",
            "Macro Precision",
            "Macro Recall",
            "Macro F1",
            "Weighted F1"
        ]

        st.subheader("1. Overall Model Performance")

        display_df = results_df.copy()

        for col in metric_columns:
            display_df[col] = (
                display_df[col] * 100
            ).round(2)

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "All performance metrics are displayed in percentage (%)."
        )

        st.divider()

        # Macro metrics
        st.subheader("2. Macro Metrics Comparison")

        st.write(
            "Macro metrics calculate the average performance "
            "across both No Diabetes and Diabetes classes equally."
        )

        macro_columns = [
            "Macro Precision",
            "Macro Recall",
            "Macro F1"
        ]

        macro_chart = results_df.set_index("Model")[
            macro_columns
        ] * 100

        st.bar_chart(macro_chart)

        st.divider()

        # Accuracy comparison
        st.subheader("3. Accuracy Comparison")

        accuracy_chart = results_df[
            ["Model", "Accuracy"]
        ].set_index("Model") * 100

        st.bar_chart(accuracy_chart)

        st.divider()

        # Best model based on Macro F1
        st.subheader("4. Best Model")

        best_model = results_df.loc[
            results_df["Macro F1"].idxmax()
        ]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Best Model",
                best_model["Model"]
            )

        with col2:
            st.metric(
                "Accuracy",
                f"{best_model['Accuracy'] * 100:.2f}%"
            )

        with col3:
            st.metric(
                "Macro F1",
                f"{best_model['Macro F1'] * 100:.2f}%"
            )

        st.success(
            f"{best_model['Model']} achieved the highest "
            f"Macro F1 score of {best_model['Macro F1'] * 100:.2f}%."
        )

        st.divider()

        # Confusion matrices
        st.subheader("5. Confusion Matrix Comparison")

        st.write(
            "Explore the classification results of each model."
        )

        confusion_models = [
            ("ANN Baseline", "ann_baseline_confusion_matrix.png"),
            ("DNN Baseline", "dnn_baseline_confusion_matrix.png"),
            ("TabNet Baseline", "tabnet_baseline_confusion_matrix.png"),
            ("ANN Tuned", "ann_tuned_confusion_matrix.png"),
            ("DNN Tuned", "dnn_tuned_confusion_matrix.png"),
            ("TabNet Tuned", "tabnet_tuned_confusion_matrix.png")
        ]

        for i in range(0, len(confusion_models), 2):

            col1, col2 = st.columns(2)

            for col, item in zip(
                [col1, col2],
                confusion_models[i:i+2]
            ):

                model_name, image_path = item

                with col:

                    st.markdown(f"**{model_name}**")

                    if os.path.exists(
                        f"results/{image_path}"
                    ):
                        st.image(
                            f"results/{image_path}",
                            use_container_width=True
                        )
                    else:
                        st.warning(
                            f"Image not found: {image_path}"
                        )

    else:

        st.error(
            "Model comparison file not found. "
            "Please check results/final_model_comparison_detailed.csv."
        )

        # =====================================================
        # SHAP EXPLAINABILITY
        # =====================================================

        @st.cache_data
        def load_training_data():
            return pd.read_csv("data/processed/X_train.csv")


        def explain_ann_prediction(model, scaler, input_data, background_data):

            background = background_data.sample(
                n=min(25, len(background_data)),
                random_state=42
            )

            background_scaled = scaler.transform(background).astype(np.float32)
            input_scaled = scaler.transform(input_data).astype(np.float32)

            def predict_probability(values):
                values = np.asarray(values, dtype=np.float32)
                return model.predict(values, verbose=0).reshape(-1)

            explainer = shap.KernelExplainer(
                predict_probability,
                background_scaled
            )

            shap_values = explainer.shap_values(
                input_scaled,
                nsamples=100
            )

            if isinstance(shap_values, list):
                shap_values = shap_values[0]

            shap_values = np.asarray(shap_values).squeeze()

            base_value = float(
                np.asarray(explainer.expected_value).reshape(-1)[0]
            )

            return shap.Explanation(
                values=shap_values,
                base_values=base_value,
                data=input_scaled[0],
                feature_names=list(input_data.columns)
            )
            # =====================================================
            # LOAD TRAINING DATA FOR SHAP
            # =====================================================



# =====================================================
# DIABETES PREDICTION
# =====================================================

elif page == "Diabetes Prediction":

    st.header("Diabetes Prediction")

    st.write(
        "Enter health indicators below to classify the "
        "diabetes status using a trained deep learning model."
    )

    st.info(
        "This application provides an experimental classification "
        "result and is not a medical diagnosis."
    )

    # -------------------------------------------------
    # Load models and scaler
    # -------------------------------------------------

    @st.cache_resource
    def load_prediction_assets():

        scaler = joblib.load("models/scaler.pkl")

        models = {
            "ANN Baseline": load_model("models/ann_model.keras"),
            "ANN Tuned": load_model("models/ann_tuned.keras"),
            "DNN Baseline": load_model("models/dnn_model.keras"),
            "DNN Tuned": load_model("models/dnn_tuned.keras")
        }

        tabnet = TabNetClassifier()
        tabnet.load_model("models/tabnet_model.zip")
        models["TabNet Baseline"] = tabnet

        tabnet_tuned = TabNetClassifier()
        tabnet_tuned.load_model("models/tabnet_tuned.zip")
        models["TabNet Tuned"] = tabnet_tuned

        return scaler, models

    # -------------------------------------------------
    # Input form
    # -------------------------------------------------

    st.subheader("Health Indicator Input")

    st.caption(
        "Please enter values according to the feature definitions."
    )

    with st.form("diabetes_prediction_form"):

        st.markdown("### General Health Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            bmi = st.number_input(
                "BMI",
                min_value=10.0,
                max_value=100.0,
                value=25.0,
                step=0.1
            )

        with c2:
            age = st.selectbox(
                "Age Category",
                list(range(1, 14)),
                index=7
            )

        with c3:
            sex = st.selectbox(
                "Sex",
                options=[0, 1],
                format_func=lambda x: "Female (0)" if x == 0 else "Male (1)"
            )

        st.markdown("### Medical History")

        c1, c2, c3 = st.columns(3)

        with c1:
            high_bp = st.selectbox("High Blood Pressure", [0, 1])
            high_chol = st.selectbox("High Cholesterol", [0, 1])
            chol_check = st.selectbox("Cholesterol Check", [0, 1])

        with c2:
            smoker = st.selectbox("Smoker", [0, 1])
            stroke = st.selectbox("History of Stroke", [0, 1])
            heart = st.selectbox("Heart Disease or Attack", [0, 1])

        with c3:
            diff_walk = st.selectbox("Difficulty Walking", [0, 1])
            gen_health = st.selectbox(
                "General Health",
                [1, 2, 3, 4, 5],
                index=2,
                format_func=lambda x: {
                    1: "Excellent",
                    2: "Very Good",
                    3: "Good",
                    4: "Fair",
                    5: "Poor"
                }[x]
            )

        st.markdown("### Lifestyle Indicators")

        c1, c2, c3 = st.columns(3)

        with c1:
            phys_activity = st.selectbox("Physical Activity", [0, 1])
            fruits = st.selectbox("Consume Fruits", [0, 1])
            veggies = st.selectbox("Consume Vegetables", [0, 1])

        with c2:
            alcohol = st.selectbox("Heavy Alcohol Consumption", [0, 1])
            healthcare = st.selectbox("Any Healthcare Coverage", [0, 1])
            no_doc = st.selectbox("Unable to Visit Doctor Due to Cost", [0, 1])

        with c3:
            ment_health = st.number_input(
                "Poor Mental Health Days (0-30)",
                min_value=0,
                max_value=30,
                value=0
            )

            phys_health = st.number_input(
                "Poor Physical Health Days (0-30)",
                min_value=0,
                max_value=30,
                value=0
            )

        st.markdown("### Socioeconomic Indicators")

        c1, c2 = st.columns(2)

        with c1:
            education = st.selectbox(
                "Education Level",
                list(range(1, 7)),
                index=4
            )

        with c2:
            income = st.selectbox(
                "Income Category",
                list(range(1, 9)),
                index=4
            )

        st.divider()

        selected_model = st.selectbox(
            "Select Deep Learning Model",
            [
                "ANN Baseline",
                "ANN Tuned",
                "DNN Baseline",
                "DNN Tuned",
                "TabNet Baseline",
                "TabNet Tuned"
            ],
            index=0
        )

        submitted = st.form_submit_button(
            "Predict Diabetes Status",
            use_container_width=True
        )
    

    # -------------------------------------------------
    # Prediction
    # -------------------------------------------------

    if submitted:

        feature_order = [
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

        input_data = pd.DataFrame([[
            high_bp,
            high_chol,
            chol_check,
            bmi,
            smoker,
            stroke,
            heart,
            phys_activity,
            fruits,
            veggies,
            alcohol,
            healthcare,
            no_doc,
            gen_health,
            ment_health,
            phys_health,
            diff_walk,
            sex,
            age,
            education,
            income
        ]], columns=feature_order)

        try:

            scaler, models = load_prediction_assets()

            input_scaled = scaler.transform(input_data).astype(np.float32)

            model = models[selected_model]

            if selected_model.startswith("TabNet"):
                prediction = int(
                    model.predict(input_scaled).ravel()[0]
                )
                probability = model.predict_proba(input_scaled)[0][1]

            else:
                probability = float(
                    model.predict(input_scaled, verbose=0)[0][0]
                )
                prediction = int(probability >= 0.5)

            st.divider()

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:
                if prediction == 1:
                    st.error("Predicted Class: Diabetes")
                else:
                    st.success("Predicted Class: No Diabetes")

            with col2:
                st.metric(
                    "Predicted Diabetes Probability",
                    f"{probability * 100:.2f}%"
                )

            st.caption(
                f"Model used: {selected_model}"
            )

            st.warning(
                "This result is a model-generated classification, "
                "not a clinical diagnosis. Consult a qualified "
                "health professional for medical assessment."
            )

            # =====================================================
            # SHAP EXPLANATION
            # =====================================================

            if selected_model == "ANN Baseline":

                st.divider()
                st.subheader("Why This Prediction?")

                st.write(
                    "SHAP explains how each health indicator contributes "
                    "to the predicted diabetes probability."
                )

                if not SHAP_AVAILABLE:
                    st.info("Install SHAP using: pip install shap")

                else:
                    with st.spinner("Calculating SHAP values..."):

                        try:
                            background_data = load_training_data()

                            explanation = explain_ann_prediction(
                                model=model,
                                scaler=scaler,
                                input_data=input_data,
                                background_data=background_data
                            )

                            shap.plots.waterfall(
                                explanation,
                                max_display=12,
                                show=False
                            )

                            fig = plt.gcf()
                            st.pyplot(fig, clear_figure=True)
                            plt.close(fig)

                            st.caption(
                                "Positive SHAP values increase the predicted "
                                "Diabetes probability, while negative values "
                                "decrease it."
                            )

                        except Exception as e:
                            st.error(f"SHAP explanation failed: {e}")

            else:
                st.info(
                    "SHAP explanation is currently available "
                    "for ANN Baseline only."
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")