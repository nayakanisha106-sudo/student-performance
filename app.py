app.py
------
Streamlit dashboard for the Student Performance Prediction minor project.

Run with:  streamlit run app.py
"""

import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import train_model  # reuses the cleaning + training code

PASS_COLOR = "#0F766E"  # teal
FAIL_COLOR = "#C2410C"  # burnt orange

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="wide")

# A little CSS for a clean look
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    h1, h2, h3 {color: #0F3D3E;}
    .notice {background:#FEF3C7; border-left:4px solid #D97706; padding:0.7rem 1rem;
             border-radius:4px; color:#78350F;}
    .card {background:#F1F5F4; border-radius:8px; padding:1rem 1.2rem; height:100%;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Loading data and model
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    return train_model.load_and_clean()


@st.cache_resource
def load_model():
    """Load the saved model. If it is missing or incompatible, train it again."""
    try:
        with open(train_model.MODEL_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        train_model.train_and_save()
        with open(train_model.MODEL_PATH, "rb") as f:
            return pickle.load(f)


df = load_data()
saved = load_model()
model = saved["model"]
FEATURES = saved["features"]


# ---------------------------------------------------------------------------
# Chart helpers (Matplotlib)
# ---------------------------------------------------------------------------
def result_counts_chart():
    counts = df["result"].value_counts().reindex([1, 0])
    fig, ax = plt.subplots(figsize=(4, 3.2))
    ax.bar(["Pass", "Fail"], counts.values, color=[PASS_COLOR, FAIL_COLOR])
    ax.set_ylabel("Number of students")
    ax.set_title("Pass vs Fail")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 2, str(v), ha="center")
    return fig


def histogram_chart(column, label):
    fig, ax = plt.subplots(figsize=(4, 3.2))
    ax.hist(df[df["result"] == 1][column], bins=12, alpha=0.75, color=PASS_COLOR, label="Pass")
    ax.hist(df[df["result"] == 0][column], bins=12, alpha=0.75, color=FAIL_COLOR, label="Fail")
    ax.set_xlabel(label)
    ax.set_ylabel("Students")
    ax.set_title(f"{label} distribution")
    ax.legend()
    return fig


def scatter_chart():
    fig, ax = plt.subplots(figsize=(4, 3.2))
    for value, name, color in [(1, "Pass", PASS_COLOR), (0, "Fail", FAIL_COLOR)]:
        part = df[df["result"] == value]
        ax.scatter(part["attendance"], part["previous_marks"], s=18, alpha=0.7, color=color, label=name)
    ax.set_xlabel("Attendance (%)")
    ax.set_ylabel("Previous marks")
    ax.set_title("Attendance vs previous marks")
    ax.legend()
    return fig


def correlation_chart():
    cols = FEATURES + ["result"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    im = ax.imshow(corr, cmap="BrBG", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Correlation between columns")
    return fig


def confusion_matrix_chart():
    cm = saved["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Fail", "Pass"])
    ax.set_yticklabels(["Fail", "Pass"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    return fig


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("🎓 Navigation")
page = st.sidebar.radio(
    "Go to", ["Home", "Data Analysis", "Model Performance", "Student Prediction"]
)
st.sidebar.markdown("---")
st.sidebar.caption("MCA Minor Project\n\nStudent Performance Prediction Using Machine Learning")


# ---------------------------------------------------------------------------
# Page 1: Home
# ---------------------------------------------------------------------------
if page == "Home":
    st.title("Student Performance Prediction Using Machine Learning")
    st.write(
        "This application predicts whether a student is likely to **Pass** or **Fail** "
        "using four inputs: study hours, attendance, previous exam marks and assignment scores."
    )
    st.markdown(
        '<div class="notice"><b>Note:</b> The dataset used in this project is <b>synthetic</b> '
        "(computer-generated). It does not contain any real student data.</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    c1, c2, c3 = st.columns(3)
    c1.metric("Student records", len(df))
    c2.metric("Input features", len(FEATURES))
    c3.metric("Model accuracy", f"{saved['accuracy']:.0%}")

    st.subheader("How it works")
    a, b, c = st.columns(3)
    a.markdown('<div class="card"><b>1. Data</b><br>A synthetic CSV of student records is '
               "cleaned and explored.</div>", unsafe_allow_html=True)
    b.markdown('<div class="card"><b>2. Model</b><br>A Logistic Regression model learns '
               "from 80% of the data and is tested on the other 20%.</div>", unsafe_allow_html=True)
    c.markdown('<div class="card"><b>3. Prediction</b><br>Enter a student\'s details to get a '
               "Pass or Fail prediction.</div>", unsafe_allow_html=True)

    st.subheader("Technologies used")
    st.write("Python, Pandas, NumPy, Matplotlib, Scikit-learn and Streamlit.")


# ---------------------------------------------------------------------------
# Page 2: Data Analysis
# ---------------------------------------------------------------------------
elif page == "Data Analysis":
    st.title("Data Analysis")
    st.caption("Synthetic dataset, after cleaning (duplicates removed, missing values filled with the median).")

    st.subheader("Dataset")
    st.dataframe(df, use_container_width=True, height=280)

    st.subheader("Summary statistics")
    st.dataframe(df[FEATURES].describe().round(2), use_container_width=True)

    st.subheader("Visualisations")
    col1, col2 = st.columns(2)
    with col1:
        show(result_counts_chart())
    with col2:
        show(scatter_chart())

    col3, col4 = st.columns(2)
    with col3:
        show(histogram_chart("study_hours", "Study hours per day"))
    with col4:
        show(histogram_chart("attendance", "Attendance (%)"))

    col5, col6 = st.columns(2)
    with col5:
        show(histogram_chart("previous_marks", "Previous marks"))
    with col6:
        show(correlation_chart())

    st.info("Students with higher attendance, more study hours and better marks tend to pass.")


# ---------------------------------------------------------------------------
# Page 3: Model Performance
# ---------------------------------------------------------------------------
elif page == "Model Performance":
    st.title("Model Performance")
    st.write(
        f"Model: **Logistic Regression** | Training records: **{saved['n_train']}** | "
        f"Testing records: **{saved['n_test']}**"
    )

    left, right = st.columns([1, 1.4])
    with left:
        st.metric("Accuracy on test data", f"{saved['accuracy']:.2%}")
        st.write("Accuracy is the share of test students whose result was predicted correctly.")
    with right:
        show(confusion_matrix_chart())

    st.subheader("Classification report")
    st.code(saved["report"])
    st.caption(
        "Precision: of the students predicted as a class, how many were correct. "
        "Recall: of the students actually in a class, how many were found. "
        "F1-score: the balance of precision and recall."
    )


# ---------------------------------------------------------------------------
# Page 4: Student Prediction
# ---------------------------------------------------------------------------
else:
    st.title("Student Prediction")
    st.write("Enter the student's details and click **Predict**.")

    col1, col2 = st.columns(2)
    with col1:
        study_hours = st.slider("Study hours per day", 0.0, 12.0, 4.0, 0.5)
        attendance = st.slider("Attendance (%)", 0, 100, 75)
    with col2:
        previous_marks = st.slider("Previous exam marks (out of 100)", 0, 100, 60)
        assignment_score = st.slider("Assignment score (out of 100)", 0, 100, 65)

    if st.button("Predict", type="primary"):
        student = pd.DataFrame(
            [[study_hours, attendance, previous_marks, assignment_score]], columns=FEATURES
        )
        prediction = model.predict(student)[0]
        pass_probability = model.predict_proba(student)[0][1]

        if prediction == 1:
            st.success(f"Prediction: PASS (probability {pass_probability:.0%})")
        else:
            st.error(f"Prediction: FAIL (probability of passing {pass_probability:.0%})")
        st.progress(float(pass_probability))
        st.caption("This is a demonstration model trained on synthetic data and is not a real assessment.")
