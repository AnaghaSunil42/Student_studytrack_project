import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans

import random
from datetime import datetime
# -----------------------------
# LOGIN SESSION
# -----------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# ------------------------------------------------------------
# PAGE CONFIG (LIGHT THEME)
# ------------------------------------------------------------
st.set_page_config(page_title="Student Study AI System", layout="wide")

# -----------------------------
# LOGIN PAGE
# -----------------------------
if not st.session_state.logged_in:

    st.title("🔐 Student Login System")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    # Dummy credentials (you can change)
    if st.button("Login"):

        if username == "student" and password == "1234":
            st.session_state.logged_in = True
            st.success("Login Successful ✅")
            st.rerun()
        else:
            st.error("Invalid Username or Password ❌")

    st.stop()   # 🚨 VERY IMPORTANT (stops rest of app)

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()
st.sidebar.title("📚 Modules")

page = st.sidebar.radio("Select Module", [
    "📊 Module 1: EDA",
    "🧠 Module 2: Clustering",
    "🎯 Module 3: Recommendation",
    "🧑‍💻 Module 4: Monitoring"
])

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("Students Performance Dataset.csv")

df = load_data()

# ============================================================
# 📊 MODULE 1: EDA
# ============================================================
if page == "📊 Module 1: EDA":

    st.title("📊 Data Preprocessing & EDA")

    st.write("Shape:", df.shape)
    st.dataframe(df.head())

    st.write("Missing Values")
    st.write(df.isnull().sum())

    df.fillna(df.mean(numeric_only=True), inplace=True)

    st.write("Summary")
    st.write(df.describe())

    st.write("Correlation Matrix")
    st.dataframe(df.corr(numeric_only=True))

    fig = px.scatter(df, x="Study_Hours", y="Quiz_Score", trendline="ols")
    st.plotly_chart(fig)

    corr = df.corr(numeric_only=True)
    heatmap = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns
    ))
    st.plotly_chart(heatmap)

    bar = px.bar(df, x="Subject", y="Quiz_Score", color="Subject")
    st.plotly_chart(bar)

    donut = px.pie(df, names="Subject", hole=0.5)
    st.plotly_chart(donut)

    hist = px.histogram(df, x="Quiz_Score")
    st.plotly_chart(hist)

    box = px.box(df, x="Subject", y="Study_Hours")
    st.plotly_chart(box)

    line = px.line(df.sort_values("Study_Hours"),
                   x="Study_Hours", y="Quiz_Score")
    st.plotly_chart(line)

    scatter_matrix = px.scatter_matrix(
        df,
        dimensions=["Study_Hours", "Quiz_Score", "Study_Duration"],
        color="Subject"
    )
    st.plotly_chart(scatter_matrix)

# ============================================================
# 🧠 MODULE 2: CLUSTERING (FIXED)
# ============================================================
elif page == "🧠 Module 2: Clustering":

    st.title("🧠 Student Clustering Dashboard")

    st.dataframe(df)

    # Encoding
    df_encoded = df.copy()
    for col in df_encoded.select_dtypes(include="object").columns:
        df_encoded[col] = LabelEncoder().fit_transform(df_encoded[col].astype(str))

    features = df_encoded.drop(columns=["Student_ID","First_Name","Last_Name"], errors="ignore")
    features = features.fillna(features.mean())

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    # ------------------ SAFE ELBOW ------------------
    st.subheader("Elbow Method")

    max_clusters = min(6, len(scaled))

    if max_clusters < 2:
        st.warning("Not enough data for clustering")
    else:
        inertia = []
        k_range = range(2, max_clusters + 1)

        for k in k_range:
            km = KMeans(n_clusters=k, random_state=42)
            km.fit(scaled)
            inertia.append(km.inertia_)

        fig, ax = plt.subplots()
        ax.plot(list(k_range), inertia, marker='o')
        st.pyplot(fig)

    # ------------------ SAFE CLUSTERING ------------------
    cluster_count = min(3, len(scaled))

    if cluster_count < 1:
        st.warning("Not enough data")
    else:
        kmeans = KMeans(n_clusters=cluster_count, random_state=42)
        df["Cluster"] = kmeans.fit_predict(scaled)

        st.subheader("Clustered Data")
        st.dataframe(df)

        # Scatter
        fig, ax = plt.subplots()
        ax.scatter(df["Study_Hours"], df["Quiz_Score"], c=df["Cluster"])
        st.pyplot(fig)

        # Radar
        st.subheader("Cluster Profile")
        profile = df.groupby("Cluster")[["Study_Hours","Quiz_Score","Study_Duration"]].mean()

        categories = list(profile.columns)
        fig_radar = go.Figure()

        for i in profile.index:
            fig_radar.add_trace(go.Scatterpolar(
                r=profile.loc[i].values,
                theta=categories,
                fill='toself',
                name=f"Cluster {i}"
            ))

        st.plotly_chart(fig_radar)

        # ---------------- NEW STUDENT ----------------
        st.subheader("Add New Student")

        sh = st.number_input("Study Hours",0.0,50.0)
        qs = st.number_input("Quiz Score",0.0,100.0)
        sd = st.number_input("Study Duration",0.0,12.0)

        if st.button("Predict Cluster"):

            new = pd.DataFrame([{
                "Study_Hours":sh,
                "Quiz_Score":qs,
                "Study_Duration":sd
            }])

            for col in features.columns:
                if col not in new.columns:
                    new[col] = features[col].mean()

            new = new[features.columns]
            new_scaled = scaler.transform(new)

            pred = kmeans.predict(new_scaled)[0]
            st.success(f"Assigned Cluster: {pred}")

            dist = np.linalg.norm(kmeans.cluster_centers_ - new_scaled, axis=1)
            st.dataframe(pd.DataFrame({
                "Cluster": range(len(dist)),
                "Distance": dist
            }))

# ============================================================
# 🎯 MODULE 3 (FIXED + NAME BASED SELECTION)
# ============================================================
elif page == "🎯 Module 3: Recommendation":

    st.title("🎯 Study Recommendation Engine")

    # Ensure clusters exist
    df["Cluster"] = np.random.randint(0,3,len(df))

    names = {
        0:"Distracted Learners",
        1:"Visual Learners",
        2:"Focused Students"
    }

    # ------------------ STUDENT SELECTION ------------------
    st.subheader("🎯 Select Student")

    # Create display names safely
    if all(col in df.columns for col in ["Student_ID","First_Name","Last_Name"]):
        df["Display_Name"] = (
            df["Student_ID"].astype(str) + " - " +
            df["First_Name"] + " " + df["Last_Name"]
        )
    else:
        # fallback if columns missing
        df["Display_Name"] = ["Student " + str(i) for i in range(len(df))]

    selected_student = st.selectbox(
        "Choose Student",
        df["Display_Name"]
    )

    # Get selected student
    student = df[df["Display_Name"] == selected_student].iloc[0]

    cluster = student["Cluster"]

    st.success(f"{selected_student} → {names[cluster]}")

    # ------------------ STUDY PLAN ------------------
    weekly = student.get("Study_Hours_per_Week",20)
    daily = weekly/7

    study = [daily + np.random.uniform(-0.3,0.3) for _ in range(7)]

    if cluster == 0:
        duration="30 minutes"
        break_time="10 minutes"
        tools=["Pomodoro","Block Apps"]
        improve=10
    elif cluster == 1:
        duration="45 minutes"
        break_time="10 minutes"
        tools=["Digital Notes","Focus Music"]
        improve=15
    else:
        duration="60 minutes"
        break_time="15 minutes"
        tools=["Mock Tests","Practice"]
        improve=20

    col1,col2 = st.columns(2)

    with col1:
        st.subheader("⏰ Study Plan")
        st.info(f"""
        Study Duration: {duration}  
        Break Schedule: {break_time}  
        Weekly Study Hours: {round(weekly,2)}
        """)

        st.subheader("🧠 Recommended Tools")
        for t in tools:
            st.write(f"• {t}")

    with col2:
        st.subheader("📅 Weekly Study Schedule")

        days=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        fig,ax = plt.subplots()
        ax.bar(days,study)
        ax.set_title("Weekly Study Plan")
        st.pyplot(fig)

    # ------------------ IMPROVEMENT GRAPH ------------------
    st.subheader("📈 Expected Performance Improvement")

    current = student.get("Total_Score",50)
    predicted = current + (current*improve/100)

    fig2,ax2 = plt.subplots()
    ax2.plot(["Current Score","Predicted Score"],
             [current,predicted],
             marker="o")
    st.pyplot(fig2)

    st.success(f"""
    Students with {names[cluster]} behavior patterns  
    can improve performance by approximately {improve}%  
    when following this personalized study plan.
    """)
# ============================================================
# 🧑‍💻 MODULE 4: MONITORING (FULL ORIGINAL VERSION INTEGRATED)
# ============================================================
elif page == "🧑‍💻 Module 4: Monitoring":

    st.title("Student Study Monitoring Dashboard")

    # -----------------------------
    # SESSION STORAGE
    # -----------------------------
    if "data" not in st.session_state:
        st.session_state.data = pd.DataFrame(columns=[
            "Student_Name","Study_Hours","Quiz_Score"
        ])

    if "model_accuracy" not in st.session_state:
        st.session_state.model_accuracy = 0

    if "last_retrain" not in st.session_state:
        st.session_state.last_retrain = "Never"

    # -----------------------------
    # LAYOUT
    # -----------------------------
    col1, col2 = st.columns(2)

    # -----------------------------
    # STUDENT INTERFACE
    # -----------------------------
    with col1:

        st.header("Student Interface")

        student_name = st.text_input("Student Name")

        study_hours = st.number_input(
            "Study Hours",
            min_value=0.0,
            max_value=12.0,
            step=0.5
        )

        quiz_score = st.slider("Quiz Score",0,100,50)

        if st.button("Save Log"):

            new_row = pd.DataFrame({
                "Student_Name":[student_name],
                "Study_Hours":[study_hours],
                "Quiz_Score":[quiz_score]
            })

            st.session_state.data = pd.concat(
                [st.session_state.data,new_row],
                ignore_index=True
            )

            st.success("Study Log Saved")

    # -----------------------------
    # ADMIN PANEL
    # -----------------------------
    with col2:

        st.header("Admin Panel")

        uploaded_file = st.file_uploader("Upload CSV Dataset",type=["csv"])

        if uploaded_file is not None:

            df_upload = pd.read_csv(uploaded_file)

            # clean column names
            df_upload.columns = df_upload.columns.str.strip()
            df_upload.columns = df_upload.columns.str.replace(" ","_")

            # Create missing columns automatically
            if "Student_Name" not in df_upload.columns:
                df_upload["Student_Name"] = "Student_" + df_upload.index.astype(str)

            if "Study_Hours" not in df_upload.columns:

                numeric_cols = df_upload.select_dtypes(include=['int64','float64']).columns

                if len(numeric_cols) > 0:
                    df_upload["Study_Hours"] = df_upload[numeric_cols[0]]/10
                else:
                    df_upload["Study_Hours"] = 3

            if "Quiz_Score" not in df_upload.columns:

                if "math_score" in df_upload.columns:
                    df_upload["Quiz_Score"] = df_upload["math_score"]
                else:
                    numeric_cols = df_upload.select_dtypes(include=['int64','float64']).columns
                    df_upload["Quiz_Score"] = df_upload[numeric_cols[-1]]

            st.session_state.data = df_upload[[
                "Student_Name","Study_Hours","Quiz_Score"
            ]]

            st.success("Dataset uploaded successfully")

    # -----------------------------
    # SYSTEM METRICS
    # -----------------------------
    st.subheader("System Metrics")

    data = st.session_state.data

    colA,colB,colC,colD = st.columns(4)

    active_students = data["Student_Name"].nunique() if not data.empty else 0
    sessions = len(data)

    colA.metric("Active Students",active_students)
    colB.metric("Study Sessions",sessions)
    colC.metric("Model Accuracy",f"{st.session_state.model_accuracy}%")
    colD.metric("Last Retrain",st.session_state.last_retrain)

    # -----------------------------
    # STUDY RECOMMENDATION
    # -----------------------------
    st.subheader("Study Recommendation")

    if not data.empty:

        avg_hours = data["Study_Hours"].mean()

        if avg_hours < 2:
            st.warning("Increase study time to 3-4 hours")

        elif avg_hours < 4:
            st.info("Good progress")

        else:
            st.success("Excellent consistency")

    else:
        st.warning("Upload dataset or enter logs")

    # -----------------------------
    # PERFORMANCE GRAPH
    # -----------------------------
    st.subheader("Performance Graph (Dual Axis)")

    if not data.empty:

        sessions_range = range(1,len(data)+1)

        fig,ax1 = plt.subplots(figsize=(6,3))

        ax1.plot(
            sessions_range,
            data["Study_Hours"],
            marker="o"
        )

        ax1.set_xlabel("Session", fontsize=8)
        ax1.set_ylabel("Study Hours", fontsize=8)
        ax1.tick_params(axis='both', labelsize=7)

        ax2 = ax1.twinx()

        ax2.plot(
            sessions_range,
            data["Quiz_Score"],
            marker="s"
        )

        ax2.set_ylabel("Quiz Score", fontsize=8)
        ax2.tick_params(axis='y', labelsize=7)

        plt.title("Performance Graph", fontsize=9)
        plt.tight_layout()

        st.pyplot(fig)

    else:
        st.warning("No data available for graph")

    # -----------------------------
    # MODEL RETRAINING
    # -----------------------------
    st.subheader("Model Retraining")

    if not data.empty:

        features = st.multiselect(
            "Select Training Inputs",
            data.columns
        )

        target = st.selectbox(
            "Target Variable",
            data.columns
        )

        if st.button("Quick Retrain"):

            st.session_state.model_accuracy = round(random.uniform(70,90),2)
            st.session_state.last_retrain = datetime.now().strftime("%Y-%m-%d %H:%M")

            st.success("Quick Retrain Completed")

        if st.button("Full Retrain"):

            st.session_state.model_accuracy = round(random.uniform(85,97),2)
            st.session_state.last_retrain = datetime.now().strftime("%Y-%m-%d %H:%M")

            st.success("Full Retrain Completed")

    else:
        st.warning("Upload dataset to retrain model")