# 🎓 Student Score Predictor

Predict a student's exam Performance Index based on study habits using **Linear Regression**.

---

## 📁 Project Structure

```
student_score_predictor/
├── app.py                      # Streamlit web app
├── train_model.py              # Training script
├── Student_Performance.csv     # Dataset (place here)
├── model.pkl                   # Trained Linear Regression model
├── scaler.pkl                  # StandardScaler
├── label_encoder.pkl           # LabelEncoder for Extracurricular
├── requirements.txt            # Python dependencies
└── README.md
```

---

## 🔢 Dataset Features

| Feature | Type | Range |
|---|---|---|
| Hours Studied | Numeric | 1–9 |
| Previous Scores | Numeric | 40–100 |
| Extracurricular Activities | Categorical | Yes / No |
| Sleep Hours | Numeric | 4–9 |
| Sample Question Papers Practiced | Numeric | 0–9 |
| **Performance Index** (Target) | Numeric | 10–100 |

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| R² Score | **0.989** |
| MAE | 1.61 |
| RMSE | 2.02 |

---

## 🚀 Local Setup & Run

### Step 1 — Clone / Download the project files

Place all project files in a folder, e.g. `student_score_predictor/`.

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Train the model (generate pickle files)

> Skip this step if `model.pkl`, `scaler.pkl`, `label_encoder.pkl` are already present.

```bash
python train_model.py
```

### Step 5 — Run the Streamlit app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## ☁️ Deploy on Streamlit Community Cloud (Free)

### Step 1 — Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: Student Score Predictor"
git remote add origin https://github.com/<your-username>/student-score-predictor.git
git push -u origin main
```

**Important:** Make sure `model.pkl`, `scaler.pkl`, `label_encoder.pkl`, and `Student_Performance.csv` are all committed.

### Step 2 — Deploy

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app**.
3. Select your repository, branch (`main`), and set the **Main file path** to `app.py`.
4. Click **Deploy!**

Streamlit Cloud will automatically install packages from `requirements.txt`.

Your app will be live at:
```
https://<your-app-name>.streamlit.app
```

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **scikit-learn** — Linear Regression, StandardScaler, LabelEncoder
- **pandas / numpy** — data processing
- **Streamlit** — web application
- **Plotly** — interactive charts
