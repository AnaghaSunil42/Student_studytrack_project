import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Page config
st.set_page_config(page_title="Student Behavior Dashboard", layout="wide")

# Light theme CSS
st.markdown("""
<style>
body {
    font-family: Arial, sans-serif;
    background-color: white;
    color: black;
}
</style>
""", unsafe_allow_html=True)

st.title("Analytics: Student Behavior Analysis Dashboard")

# ------------------ Load Dataset ------------------
df = pd.read_csv(r"Students Performance Dataset.csv")

# =========================================================
# 🔹 DATA PREPROCESSING & EDA SECTION (TOP OF DASHBOARD)
# =========================================================

st.header("🔎 Data Preprocessing & Exploratory Data Analysis")

# Dataset Shape
st.subheader("Dataset Overview")
st.write("Shape of Dataset:", df.shape)

# Show first 5 rows
st.subheader("First 5 Rows")
st.dataframe(df.head())

# Missing Values
st.subheader("Missing Values")
missing = df.isnull().sum()
st.write(missing)

# Fill Missing Values (if any)
df.fillna(df.mean(numeric_only=True), inplace=True)

# Summary Statistics
st.subheader("Statistical Summary")
st.write(df.describe())

# Correlation Matrix Table
st.subheader("Correlation Matrix")
st.dataframe(df.corr(numeric_only=True))

st.markdown("---")

# =========================================================
# 🔹 VISUALIZATIONS
# =========================================================

# ------------------ Scatter Plot ------------------
st.subheader("Study Hours vs Quiz Score")

scatter_fig = px.scatter(
    df,
    x="Study_Hours",
    y="Quiz_Score",
    title="Study Hours vs Quiz Score",
    trendline="ols",
    template="plotly"
)

st.plotly_chart(scatter_fig)

# ------------------ Correlation Heatmap ------------------
st.subheader("Correlation Heatmap")

corr = df.corr(numeric_only=True)

heatmap_fig = go.Figure(
    data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale="Blues"
    )
)

heatmap_fig.update_layout(
    title="Correlation Heatmap",
    template="plotly"
)

st.plotly_chart(heatmap_fig)

# ------------------ Bar Chart ------------------
st.subheader("Subject vs Quiz Score")

bar_fig = px.bar(
    df,
    x="Subject",
    y="Quiz_Score",
    color="Subject",
    title="Subject vs Quiz Score",
    template="plotly"
)

st.plotly_chart(bar_fig)

# ------------------ Donut Chart ------------------
st.subheader("Subject Distribution")

donut_fig = px.pie(
    df,
    names="Subject",
    title="Subject Distribution",
    hole=0.5,
    template="plotly"
)

st.plotly_chart(donut_fig)

# =========================================================
# 🔹 ADDITIONAL CHARTS
# =========================================================

# Histogram
st.subheader("Distribution of Quiz Scores")

hist_fig = px.histogram(
    df,
    x="Quiz_Score",
    nbins=20,
    title="Quiz Score Distribution",
    template="plotly"
)

st.plotly_chart(hist_fig)

# Box Plot
st.subheader("Study Hours Distribution by Subject")

box_fig = px.box(
    df,
    x="Subject",
    y="Study_Hours",
    title="Study Hours by Subject",
    template="plotly"
)

st.plotly_chart(box_fig)

# Line Chart
st.subheader("Study Hours vs Quiz Score Trend")

line_fig = px.line(
    df.sort_values("Study_Hours"),
    x="Study_Hours",
    y="Quiz_Score",
    title="Trend of Study Hours vs Quiz Score",
    template="plotly"
)

st.plotly_chart(line_fig)

# Scatter Matrix (Pair Plot Style)
st.subheader("Feature Relationships (Scatter Matrix)")

scatter_matrix = px.scatter_matrix(
    df,
    dimensions=["Study_Hours", "Quiz_Score", "Study_Duration"],
    color="Subject",
    title="Scatter Matrix of Key Features",
    template="plotly"
)

st.plotly_chart(scatter_matrix)
