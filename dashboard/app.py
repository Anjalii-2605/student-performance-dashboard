import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="📊",
    layout="wide"
)

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv("data/StudentsPerformance.csv")

# ==========================
# FEATURE ENGINEERING
# ==========================

df["average_score"] = (
    df["math score"]
    + df["reading score"]
    + df["writing score"]
) / 3

# ==========================
# PERFORMANCE CATEGORY
# ==========================

def performance(score):
    if score >= 85:
        return "Excellent"
    elif score >= 70:
        return "Good"
    elif score >= 50:
        return "Average"
    else:
        return "Poor"

df["performance"] = df["average_score"].apply(performance)

# ==========================
# MACHINE LEARNING MODEL
# ==========================

X = df[["reading score", "writing score"]]
y = df["average_score"]

model = LinearRegression()
model.fit(X, y)

# ==========================
# TITLE
# ==========================

st.title("📊 Student Performance Analytics & Prediction Dashboard")
st.markdown("Analyze student performance using Data Analytics and Machine Learning")

# ==========================
# SIDEBAR FILTER
# ==========================

st.sidebar.header("Filters")

selected_gender = st.sidebar.selectbox(
    "Select Gender",
    ["All"] + list(df["gender"].unique())
)

if selected_gender != "All":
    filtered_df = df[df["gender"] == selected_gender]
else:
    filtered_df = df

# ==========================
# KPI CARDS
# ==========================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Average Score",
        round(filtered_df["average_score"].mean(), 2)
    )

with col2:
    st.metric(
        "Highest Score",
        round(filtered_df["average_score"].max(), 2)
    )

with col3:
    st.metric(
        "Lowest Score",
        round(filtered_df["average_score"].min(), 2)
    )

# ==========================
# PERFORMANCE DISTRIBUTION
# ==========================

st.subheader("Performance Distribution")

performance_counts = filtered_df["performance"].value_counts()

st.bar_chart(performance_counts)

# ==========================
# SUBJECT ANALYSIS
# ==========================

st.subheader("Subject-wise Average Scores")

subjects = [
    "math score",
    "reading score",
    "writing score"
]

avg_scores = filtered_df[subjects].mean()

st.bar_chart(avg_scores)

# ==========================
# GENDER ANALYSIS
# ==========================

st.subheader("Gender-wise Performance")

gender_scores = (
    df.groupby("gender")["average_score"]
    .mean()
)

st.bar_chart(gender_scores)

# ==========================
# DATASET PREVIEW
# ==========================

st.subheader("Dataset Preview")

st.dataframe(filtered_df.head(20))

# ==========================
# CORRELATION HEATMAP
# ==========================

st.subheader("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(8, 5))

sns.heatmap(
    filtered_df[
        [
            "math score",
            "reading score",
            "writing score",
            "average_score"
        ]
    ].corr(),
    annot=True,
    cmap="Blues",
    ax=ax
)

st.pyplot(fig)

# ==========================
# TOP STUDENT
# ==========================

st.subheader("🏆 Top Student")

top_student = filtered_df.loc[
    filtered_df["average_score"].idxmax()
]

st.write(top_student)

# ==========================
# LOWEST STUDENT
# ==========================

st.subheader("📉 Lowest Performing Student")

bottom_student = filtered_df.loc[
    filtered_df["average_score"].idxmin()
]

st.write(bottom_student)

# ==========================
# STUDENT SCORE PREDICTION
# ==========================

st.subheader("🎯 Student Score Prediction")

reading = st.slider(
    "Reading Score",
    0,
    100,
    50
)

writing = st.slider(
    "Writing Score",
    0,
    100,
    50
)

prediction = model.predict(
    [[reading, writing]]
)

st.success(
    f"Predicted Average Score: {prediction[0]:.2f}"
)