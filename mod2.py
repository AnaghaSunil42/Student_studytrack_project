import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ------------------------------------------------------------
# PAGE SETUP
# ------------------------------------------------------------
st.set_page_config(page_title="Student Clustering Dashboard", layout="wide")
st.title("🎓 Student Behavior Clustering Dashboard")

st.markdown("""
### 🔍 Clustering Technique Used
**Algorithm:** K-Means Clustering  
**Type:** Unsupervised Learning  
**Category:** Centroid-Based Clustering  
""")

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
df = pd.read_csv("Students Performance Dataset.csv")
st.subheader("📋 Original Dataset")
st.dataframe(df)

# ------------------------------------------------------------
# PREPROCESSING
# ------------------------------------------------------------
df_encoded = df.copy()
encoders = {}

for col in df_encoded.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
    encoders[col] = le

features = df_encoded.drop(columns=["Student_ID","First_Name","Last_Name"], errors="ignore")
features = features.fillna(features.mean())

scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

# ------------------------------------------------------------
# ELBOW METHOD
# ------------------------------------------------------------
st.subheader("📉 Elbow Method")

inertia = []
max_clusters = min(7, len(scaled_data))
if max_clusters < 2:
    st.warning("Not enough data for elbow analysis.")
else:
    k_range = range(2, max_clusters + 1)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42)
        km.fit(scaled_data)
        inertia.append(km.inertia_)

    fig1, ax1 = plt.subplots()
    ax1.plot(k_range, inertia, marker='o')
    ax1.set_title("Elbow Curve")
    ax1.set_xlabel("K")
    ax1.set_ylabel("Inertia")
    st.pyplot(fig1)

fig1, ax1 = plt.subplots()
ax1.plot(k_range, inertia, marker='o')
ax1.set_title("Elbow Curve")
ax1.set_xlabel("K")
ax1.set_ylabel("Inertia")
st.pyplot(fig1)

# ------------------------------------------------------------
# FINAL CLUSTERING
# ------------------------------------------------------------
cluster_count = min(3, len(scaled_data))
if cluster_count < 1:
    st.warning("Not enough data to perform clustering.")
    df['KMeans_Cluster'] = np.nan
    cluster_centers = np.array([])
else:
    kmeans = KMeans(n_clusters=cluster_count, random_state=42)
    df["KMeans_Cluster"] = kmeans.fit_predict(scaled_data)
    cluster_centers = kmeans.cluster_centers_

st.subheader("📌 Dataset with KMeans Cluster")
st.dataframe(df)
# Store cluster centers
cluster_centers = kmeans.cluster_centers_

# ------------------------------------------------------------
# CLUSTER VARIATION SCATTER
# ------------------------------------------------------------
st.subheader("Analytics: Cluster Variation (Study Hours vs Quiz Score)")

if 'KMeans_Cluster' in df.columns and df['KMeans_Cluster'].notna().any():
    fig2, ax2 = plt.subplots()
    scatter = ax2.scatter(
        df["Study_Hours"],
        df["Quiz_Score"],
        c=df["KMeans_Cluster"],
        cmap="viridis"
    )
    ax2.set_xlabel("Study Hours")
    ax2.set_ylabel("Quiz Score")
    ax2.set_title("Cluster Distribution")
    st.pyplot(fig2)

    # ------------------------------------------------------------
    # RADAR CHART (ROUND STRUCTURE)
    # ------------------------------------------------------------
    st.subheader("🔵 Cluster Profile Radar Chart")

    cluster_profile = df.groupby("KMeans_Cluster")[[
        "Study_Hours",
        "Quiz_Score",
        "Study_Duration"
    ]].mean()

    categories = list(cluster_profile.columns)

    fig_radar = go.Figure()

    for i in cluster_profile.index:
        fig_radar.add_trace(go.Scatterpolar(
            r=cluster_profile.loc[i].values,
            theta=categories,
            fill='toself',
            name=f"Cluster {i}"
        ))

    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True)),
        showlegend=True
    )

    st.plotly_chart(fig_radar, key='mod2_radar_profile')

else:
    st.warning("Clustering not available due to insufficient data points.")

# ------------------------------------------------------------
# NEW STUDENT FORM WITH SUBMIT BUTTON
# ------------------------------------------------------------
st.subheader("➕ Add New Student & Check Cluster Movement")

with st.form("student_form"):
    study_hours = st.number_input("Study Hours", 0.0, 50.0)
    quiz_score = st.number_input("Quiz Score", 0.0, 100.0)
    study_duration = st.number_input("Study Duration", 0.0, 12.0)

    submit_button = st.form_submit_button("Submit & Check Cluster")

if submit_button:

    if len(scaled_data) < 1:
        st.warning("Cannot add student: insufficient base data for clustering.")
    else:
        # Create dataframe
        new_student = pd.DataFrame([{
            "Study_Hours": study_hours,
            "Quiz_Score": quiz_score,
            "Study_Duration": study_duration
        }])

        # Fill missing columns
        for col in features.columns:
            if col not in new_student.columns:
                new_student[col] = features[col].mean()

        new_student = new_student[features.columns]

        # Scale
        new_scaled = scaler.transform(new_student)

        if cluster_count < 1:
            st.warning("Cannot generate recommendations: clustering is unavailable.")
        else:
            # Predict cluster
            predicted_cluster = kmeans.predict(new_scaled)[0]
            st.success(f"🎯 Assigned to Cluster {predicted_cluster}")

            # ----------------------------------------------------
            # Show distance from each cluster center
            # ----------------------------------------------------
            distances = np.linalg.norm(cluster_centers - new_scaled, axis=1)
            distance_df = pd.DataFrame({
                "Cluster": range(len(distances)),
                "Distance from Student": distances
            })
            st.subheader("📏 Distance from Each Cluster Center")
            st.dataframe(distance_df)

            # ----------------------------------------------------
            # Highlight student on scatter plot
            # ----------------------------------------------------
            st.subheader("📍 Student Position Among Clusters")
            fig, ax = plt.subplots()
            scatter = ax.scatter(
                df["Study_Hours"],
                df["Quiz_Score"],
                c=df["KMeans_Cluster"],
                cmap="viridis"
            )
            ax.scatter(study_hours, quiz_score,
                       color="red",
                       s=200,
                       label="New Student",
                       marker="X")
            ax.set_xlabel("Study Hours")
            ax.set_ylabel("Quiz Score")
            ax.legend()
            st.pyplot(fig)
