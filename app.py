import streamlit as st
import numpy as np
import pickle
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Load Artifacts ───────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model   = pickle.load(open("model.pkl", "rb"))
    scaler  = pickle.load(open("scaler.pkl", "rb"))
    le      = pickle.load(open("label_encoder.pkl", "rb"))
    return model, scaler, le

model, scaler, le = load_artifacts()

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .prediction-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
        margin-top: 1.5rem;
    }
    .stSlider > div > div > div > div { background: #667eea; }
    .info-box {
        background: #e8f4fd;
        border: 1px solid #bee3f8;
        padding: 1rem;
        border-radius: 8px;
        color: #2b6cb0;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🎓 Student Score Predictor</h1>
    <p style="font-size:1.1rem; opacity:0.9;">
        Predict exam performance based on study habits using Linear Regression
    </p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/student-male--v1.png", width=80)
    st.markdown("## 📊 Model Info")
    st.markdown("""
    <div class="metric-card">
        <b>Algorithm:</b> Linear Regression<br>
        <b>R² Score:</b> 0.989<br>
        <b>MAE:</b> 1.61<br>
        <b>RMSE:</b> 2.02<br>
        <b>Training Size:</b> 8,000 records
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## 📌 Features Used")
    features = {
        "🕐 Hours Studied": "Daily study hours (1-9)",
        "📝 Previous Scores": "Past exam score (0-100)",
        "🏃 Extracurricular": "Activities participation",
        "😴 Sleep Hours": "Daily sleep (1-9)",
        "📄 Practice Papers": "Papers solved (0-9)"
    }
    for f, desc in features.items():
        st.markdown(f"**{f}**: {desc}")

    st.markdown("---")
    st.markdown("Made with ❤️ using **scikit-learn** & **Streamlit**")

# ─── Main Content ─────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📈 Feature Impact", "📊 Batch Prediction"])

# ── Tab 1: Single Prediction ──────────────────────────────────────────────────
with tab1:
    st.subheader("Enter Student Details")

    col1, col2 = st.columns(2)

    with col1:
        hours_studied = st.slider(
            "🕐 Hours Studied per Day", min_value=1, max_value=9,
            value=5, step=1,
            help="Average hours the student studies daily"
        )
        previous_scores = st.slider(
            "📝 Previous Scores", min_value=40, max_value=100,
            value=70, step=1,
            help="Score in the last exam (out of 100)"
        )
        sleep_hours = st.slider(
            "😴 Sleep Hours per Day", min_value=4, max_value=9,
            value=7, step=1,
            help="Average hours of sleep per day"
        )

    with col2:
        sample_papers = st.slider(
            "📄 Sample Question Papers Practiced", min_value=0, max_value=9,
            value=3, step=1,
            help="Number of practice papers attempted"
        )
        extracurricular = st.radio(
            "🏃 Extracurricular Activities",
            options=["Yes", "No"],
            index=0,
            help="Does the student participate in extracurricular activities?"
        )

        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🚀 Predict Score", use_container_width=True, type="primary")

    # Prediction
    if predict_btn:
        ext_encoded = le.transform([extracurricular])[0]
        features_arr = np.array([[hours_studied, previous_scores, ext_encoded,
                                   sleep_hours, sample_papers]])
        features_scaled = scaler.transform(features_arr)
        prediction = model.predict(features_scaled)[0]
        prediction = np.clip(prediction, 0, 100)

        # Grade logic
        if prediction >= 90:
            grade, emoji, color = "A+", "🏆", "#38ef7d"
        elif prediction >= 80:
            grade, emoji, color = "A", "⭐", "#56CCF2"
        elif prediction >= 70:
            grade, emoji, color = "B", "👍", "#f7971e"
        elif prediction >= 60:
            grade, emoji, color = "C", "📚", "#F2994A"
        else:
            grade, emoji, color = "D", "💪", "#eb3349"

        st.markdown(f"""
        <div class="prediction-box" style="background: linear-gradient(135deg, {color}aa, {color});">
            {emoji} Predicted Performance Index: <span style="font-size:2rem">{prediction:.1f} / 100</span><br>
            <span style="font-size:1rem; opacity:0.9;">Grade: {grade}</span>
        </div>
        """, unsafe_allow_html=True)

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prediction,
            title={"text": "Performance Index", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40],  "color": "#ffcccc"},
                    {"range": [40, 60], "color": "#fff0cc"},
                    {"range": [60, 80], "color": "#ccf0ff"},
                    {"range": [80, 100],"color": "#ccffcc"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.75,
                    "value": prediction
                }
            }
        ))
        fig.update_layout(height=300, margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

        # Input summary
        st.markdown("#### 📋 Input Summary")
        summary_df = pd.DataFrame({
            "Feature": ["Hours Studied", "Previous Scores", "Extracurricular", "Sleep Hours", "Practice Papers"],
            "Value":   [hours_studied, previous_scores, extracurricular, sleep_hours, sample_papers]
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    else:
        st.markdown("""
        <div class="info-box">
            👈 <b>Adjust the sliders</b> on the left and click <b>Predict Score</b> to estimate a student's Performance Index.
        </div>
        """, unsafe_allow_html=True)

# ── Tab 2: Feature Impact ─────────────────────────────────────────────────────
with tab2:
    st.subheader("📈 How Each Feature Impacts the Score")

    # Coefficients bar chart
    feature_names = ["Hours Studied", "Previous Scores", "Extracurricular", "Sleep Hours", "Practice Papers"]
    coefficients  = model.coef_

    colors = ["#667eea" if c > 0 else "#eb3349" for c in coefficients]
    fig2 = go.Figure(go.Bar(
        x=feature_names,
        y=coefficients,
        marker_color=colors,
        text=[f"{c:.2f}" for c in coefficients],
        textposition="outside"
    ))
    fig2.update_layout(
        title="Feature Coefficients (Linear Regression)",
        xaxis_title="Feature",
        yaxis_title="Coefficient Value",
        height=400,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""
    > **Interpretation:** A higher coefficient means that feature has a **greater positive impact** 
    > on the predicted score. *Previous Scores* has the highest influence, followed by *Hours Studied*.
    """)

    # Study hours vs score line chart
    st.subheader("🕐 Study Hours vs Predicted Score")
    base_vals = [5, 70, 1, 7, 3]  # default values for all features
    hour_range = range(1, 10)
    preds = []
    for h in hour_range:
        vals = [h, 70, 1, 7, 3]
        scaled = scaler.transform([vals])
        preds.append(np.clip(model.predict(scaled)[0], 0, 100))

    fig3 = px.line(
        x=list(hour_range), y=preds,
        labels={"x": "Hours Studied per Day", "y": "Predicted Score"},
        title="Impact of Study Hours on Score (other features fixed at median)",
        markers=True
    )
    fig3.update_traces(line_color="#667eea", marker_color="#764ba2")
    fig3.update_layout(height=350)
    st.plotly_chart(fig3, use_container_width=True)

    # Previous scores impact
    st.subheader("📝 Previous Scores vs Predicted Score")
    prev_range = range(40, 101, 5)
    preds2 = []
    for p in prev_range:
        vals = [5, p, 1, 7, 3]
        scaled = scaler.transform([vals])
        preds2.append(np.clip(model.predict(scaled)[0], 0, 100))

    fig4 = px.line(
        x=list(prev_range), y=preds2,
        labels={"x": "Previous Score", "y": "Predicted Score"},
        title="Impact of Previous Scores on Predicted Performance",
        markers=True
    )
    fig4.update_traces(line_color="#11998e", marker_color="#38ef7d")
    fig4.update_layout(height=350)
    st.plotly_chart(fig4, use_container_width=True)

# ── Tab 3: Batch Prediction ───────────────────────────────────────────────────
with tab3:
    st.subheader("📊 Batch Prediction — Upload a CSV")

    st.markdown("""
    Upload a CSV file with these columns:
    - `Hours Studied` (1–9)
    - `Previous Scores` (0–100)
    - `Extracurricular Activities` (Yes / No)
    - `Sleep Hours` (1–9)
    - `Sample Question Papers Practiced` (0–9)
    """)

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        try:
            df_batch = pd.read_csv(uploaded)
            st.write("**Preview (first 5 rows):**")
            st.dataframe(df_batch.head(), use_container_width=True)

            df_batch["Extracurricular_Encoded"] = le.transform(df_batch["Extracurricular Activities"])
            X_batch = df_batch[["Hours Studied", "Previous Scores", "Extracurricular_Encoded",
                                 "Sleep Hours", "Sample Question Papers Practiced"]]
            X_scaled = scaler.transform(X_batch)
            df_batch["Predicted Score"] = np.clip(model.predict(X_scaled), 0, 100).round(1)
            df_batch.drop(columns=["Extracurricular_Encoded"], inplace=True)

            st.success(f"✅ Predictions generated for {len(df_batch)} students!")
            st.dataframe(df_batch, use_container_width=True)

            csv = df_batch.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Results CSV", csv,
                               "predictions.csv", "text/csv")

            fig5 = px.histogram(df_batch, x="Predicted Score", nbins=20,
                                title="Distribution of Predicted Scores",
                                color_discrete_sequence=["#667eea"])
            st.plotly_chart(fig5, use_container_width=True)

        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        st.markdown("""
        <div class="info-box">
            ⬆️ Upload a CSV file to generate predictions for multiple students at once.
            You can use a sample from the original dataset to test.
        </div>
        """, unsafe_allow_html=True)

        # Sample download
        sample = pd.DataFrame({
            "Hours Studied": [5, 7, 3, 9, 2],
            "Previous Scores": [72, 85, 60, 95, 55],
            "Extracurricular Activities": ["Yes", "No", "Yes", "Yes", "No"],
            "Sleep Hours": [7, 6, 8, 7, 5],
            "Sample Question Papers Practiced": [3, 5, 1, 8, 0]
        })
        csv_sample = sample.to_csv(index=False).encode("utf-8")
        st.download_button("📄 Download Sample CSV Template", csv_sample,
                           "sample_template.csv", "text/csv")
