import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import tempfile

# ================= SIMPLE RESULT EXPLANATION =================
def interpret_results_simple(acc, prec, rec, f1):
    st.subheader("🧾 What the Result Means (Simple Words)")

    if acc >= 0.8:
        st.write("✔ The system gives correct results for most parts of the software.")
    else:
        st.write("⚠ The system is sometimes right and sometimes wrong.")

    if prec >= 0.6:
        st.write("✔ When the system says a part has defects, it is mostly correct.")
    else:
        st.write("⚠ Sometimes the system reports defects where there are none.")

    if rec >= 0.5:
        st.write("✔ The system is able to find many defective parts.")
    else:
        st.write("⚠ The system may miss some defective parts.")

    if f1 >= 0.5:
        st.write("✔ Overall, the system works in a balanced way.")
    else:
        st.write("⚠ Overall performance can be improved.")

    st.markdown("### 📌 Final Meaning")
    st.write(
        "This system helps developers understand **which parts of the software are risky**, "
        "so they can **test those parts first** and save time."
    )

# ================= PATH SETUP =================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(PROJECT_ROOT, "ml"))

from baseline_models import train_baseline_model
from hybrid_model import train_hybrid_model
from preprocess import load_and_preprocess_data
from pso_optimizer import pso_feature_selection

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Hybrid Software Defect Prediction",
    layout="wide"
)

# ================= HEADER =================
st.title("🧠 Hybrid Swarm-Optimized Software Defect Prediction System")
st.write(
    "This system predicts **which parts of a software are likely to have defects**, "
    "so testing teams can focus on risky parts first."
)

# ================= DATASETS =================
DATASETS = {
    "KC1 (NASA)": "data/kc1.csv",
    "JM1 (NASA)": "data/jm1.csv",
    "PC1 (NASA)": "data/pc1.csv",
    "CM1 (NASA)": "data/cm1.csv",
    "KC2 (NASA)": "data/kc2.csv",
}

# ================= HELPER FUNCTION =================
def save_uploaded_file(uploaded_file):
    temp_dir = tempfile.mkdtemp()
    file_path = os.path.join(temp_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path

# ================= SIDEBAR =================
st.sidebar.header("⚙️ Configuration")

data_mode = st.sidebar.radio(
    "📂 Choose Data Input Method",
    [
        "Use Sample Dataset (Already Available)",
        "Upload Your Own Dataset (Custom CSV)"
    ]
)

if data_mode == "Use Sample Dataset (Already Available)":
    st.sidebar.info(
        "ℹ️ These are standard software defect datasets already included in the system."
    )
else:
    st.sidebar.info(
        "ℹ️ Upload your own CSV file containing software metrics "
        "(each row = one software module)."
    )

model_type = st.sidebar.selectbox(
    "🤖 Select Prediction Model",
    ["Baseline Random Forest", "PSO-Optimized Hybrid Model"]
)

csv_path = None
uploaded_df = None

# ================= DATA SOURCE HANDLING =================
if data_mode == "Use Sample Dataset (Already Available)":
    dataset_name = st.sidebar.selectbox(
        "📁 Select Sample Dataset",
        list(DATASETS.keys())
    )
    csv_path = os.path.join(PROJECT_ROOT, DATASETS[dataset_name])
    st.sidebar.success(f"Using sample dataset: {dataset_name}")

else:
    uploaded_file = st.sidebar.file_uploader(
        "📤 Upload Your CSV File (Software Metrics)",
        type=["csv"]
    )
    if uploaded_file is not None:
        uploaded_df = pd.read_csv(uploaded_file)
        csv_path = save_uploaded_file(uploaded_file)
        st.sidebar.success("Custom dataset uploaded successfully")

run_btn = st.sidebar.button("🚀 Run Prediction")

# ================= MAIN MODEL RUN =================
if run_btn and csv_path is not None:

    st.subheader("📄 Dataset Preview")
    if uploaded_df is not None:
        st.dataframe(uploaded_df.head())
    else:
        st.dataframe(pd.read_csv(csv_path).head())

    with st.spinner("Training and evaluating the model..."):

        if model_type == "Baseline Random Forest":
            results = train_baseline_model(csv_path, verbose=False)
            st.subheader("📊 Baseline Model Results")

        else:
            results = train_hybrid_model(csv_path, verbose=False)
            st.subheader("🚀 PSO-Optimized Hybrid Model Results")
            st.write("Selected important metrics:")
            st.write(results["selected_features"])

    # ===== METRICS DISPLAY =====
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", round(results["accuracy"], 3))
    col2.metric("Precision", round(results["precision"], 3))
    col3.metric("Recall", round(results["recall"], 3))
    col4.metric("F1 Score", round(results["f1"], 3))

    st.success("✅ Prediction completed successfully")
    st.markdown("---")

    interpret_results_simple(
        results["accuracy"],
        results["precision"],
        results["recall"],
        results["f1"]
    )


# ================= FOOTER =================
st.info(
    "ℹ️ This system uses software metrics extracted from code. "
    "It helps identify risky parts early and reduce testing effort."
)
