import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("data/StudentsPerformance.csv")

# ==========================
# CREATE AVERAGE SCORE
# ==========================

df["average_score"] = (
    df["math score"] +
    df["reading score"] +
    df["writing score"]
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
# DATASET INFORMATION
# ==========================

print("\n===== DATASET INFO =====")

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

# ==========================
# OVERALL STATISTICS
# ==========================

print("\n===== OVERALL STATISTICS =====")

print(f"Overall Average Score: {df['average_score'].mean():.2f}")
print(f"Highest Average Score: {df['average_score'].max():.2f}")
print(f"Lowest Average Score: {df['average_score'].min():.2f}")

# ==========================
# PERFORMANCE DISTRIBUTION
# ==========================

print("\n===== PERFORMANCE DISTRIBUTION =====")
print(df["performance"].value_counts())

# ==========================
# SUBJECT ANALYSIS
# ==========================

print("\n===== SUBJECT ANALYSIS =====")

print(f"Math Average: {df['math score'].mean():.2f}")
print(f"Reading Average: {df['reading score'].mean():.2f}")
print(f"Writing Average: {df['writing score'].mean():.2f}")

# ==========================
# TOP STUDENT
# ==========================

print("\n===== TOP STUDENT =====")
print(df.loc[df["average_score"].idxmax()])

# ==========================
# LOWEST STUDENT
# ==========================

print("\n===== LOWEST STUDENT =====")
print(df.loc[df["average_score"].idxmin()])

# ==========================
# GENDER ANALYSIS
# ==========================

print("\n===== GENDER ANALYSIS =====")

gender_scores = df.groupby("gender")["average_score"].mean()

print(gender_scores)

# ==========================
# CHART 1
# PERFORMANCE DISTRIBUTION
# ==========================

plt.figure(figsize=(8, 5))

df["performance"].value_counts().plot(kind="bar")

plt.title("Student Performance Distribution")
plt.xlabel("Performance Category")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.show()

# ==========================
# CHART 2
# SUBJECT-WISE AVERAGE
# ==========================

subjects = [
    "math score",
    "reading score",
    "writing score"
]

avg_scores = df[subjects].mean()

plt.figure(figsize=(8, 5))

avg_scores.plot(kind="bar")

plt.title("Average Marks in Each Subject")
plt.xlabel("Subjects")
plt.ylabel("Average Marks")

plt.tight_layout()
plt.show()

# ==========================
# CHART 3
# GENDER ANALYSIS
# ==========================

plt.figure(figsize=(6, 4))

gender_scores.plot(kind="bar")

plt.title("Average Score by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Score")

plt.tight_layout()
plt.show()

# ==========================
# CHART 4
# CORRELATION HEATMAP
# ==========================

plt.figure(figsize=(8, 6))

sns.heatmap(
    df[
        [
            "math score",
            "reading score",
            "writing score",
            "average_score"
        ]
    ].corr(),
    annot=True,
    cmap="Blues"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.show()