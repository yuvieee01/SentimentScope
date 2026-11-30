# 🎯 SentimentScope

**Real-time sentiment analysis powered by machine learning.**

Analyze any text and instantly know whether it carries a **positive** or **negative** sentiment — powered by a TF-IDF + Logistic Regression pipeline trained on 50,000 IMDB movie reviews.

### Live at: https://sentimentscope-4kes.onrender.com/
---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 **ML-Powered** | Binary sentiment classifier trained on balanced IMDB data |
| ⚡ **Real-Time Inference** | Sub-second predictions via a serialized sklearn pipeline |
| 🎨 **Modern UI** | Dark-mode glassmorphism design with animated gradients and emoji feedback |
| 📊 **Confidence Score** | Probability-calibrated output with a visual confidence bar |
| 🧹 **Text Preprocessing** | HTML stripping, regex normalization, URL removal — same pipeline used in training |
| 🚀 **One-Click Deploy** | Ready for Render with `render.yaml` blueprint |

---

## 📸 How It Works

1. **Enter text** in the input area
2. Click **✨ Analyze Sentiment**
3. Get instant results with emoji (😊 positive / 😞 negative) and a confidence percentage

---

## 🏗️ Architecture

```
User Input → Text Cleaning → TF-IDF Vectorization → Logistic Regression → Sentiment + Confidence
```

### ML Pipeline (Notebook)

The Jupyter notebook (`logregmodel.ipynb`) covers the full ML lifecycle:

1. **Data Loading** — IMDB dataset (50,000 reviews, balanced classes)
2. **EDA** — null checks, duplicate removal (418 dropped), class distribution
3. **Text Preprocessing** — HTML removal, lowercasing, regex cleaning via BeautifulSoup
4. **Feature Engineering** — `TfidfVectorizer` with 50K features, unigrams + bigrams, English stop words
5. **Model Training** — `LogisticRegression(max_iter=2000, C=1.0)` with 80/20 stratified split
6. **Evaluation** — accuracy, classification report, confusion matrix, ROC AUC curve
7. **Interpretation** — top predictive words via TF-IDF coefficients
8. **Serialization** — saved as sklearn `Pipeline` to `.joblib`

### Web Application

- **Backend** — Flask REST API (`app.py`) with `/predict` endpoint
- **Frontend** — Single-page HTML/CSS/JS with glassmorphism design
- **Model Serving** — Pre-loaded joblib pipeline at startup for zero-latency inference

---

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | ~90% |
| **ROC AUC** | 0.96 |
| **Precision (pos)** | ~0.90 |
| **Recall (pos)** | ~0.89 |
| **Precision (neg)** | ~0.89 |
| **Recall (neg)** | ~0.90 |

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|-------------|
| **ML / NLP** | Python, scikit-learn, TF-IDF, Logistic Regression |
| **Data** | pandas, NumPy, BeautifulSoup, seaborn, matplotlib |
| **Backend** | Flask, Gunicorn, joblib |
| **Frontend** | HTML5, CSS3, Vanilla JS |
| **Deployment** | Render |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- pip

### Local Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/sentiment-analysis.git
cd sentiment-analysis

# Create virtual environment
python -m venv venv
source venv/bin/activate   # macOS/Linux
# venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

Visit [http://localhost:5000](http://localhost:5000) in your browser.

---

## ☁️ Deploy to Render

1. Push this repo to GitHub
2. Go to [render.com](https://render.com) → **New** → **Web Service**
3. Connect your GitHub repo
4. Render will auto-detect `render.yaml` and configure everything
5. Click **Create Web Service** — your app will be live in ~2 minutes

> **Tip:** The free tier works perfectly for this project. The `.joblib` model is only 2.3 MB.

---

## 📁 Project Structure

```
├── app.py                          # Flask backend + prediction API
├── logregmodel.ipynb               # Full ML pipeline (training notebook)
├── tfidf_logreg_pipeline.joblib    # Serialized sklearn pipeline (TF-IDF + LogReg)
├── IMDB-Dataset.csv                # Training dataset (50K reviews)
├── requirements.txt                # Python dependencies
├── render.yaml                     # Render deployment blueprint
├── templates/
│   └── index.html                  # Frontend (dark-mode, glassmorphism UI)
├── .gitignore
└── README.md
```

---

## 📊 Dataset

- **Source:** [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- **Size:** 50,000 reviews (25K positive + 25K negative)
- **After cleaning:** 49,582 reviews (418 duplicates removed)

---

## 📝 License

This project is open source and available under the [MIT License](LICENSE).
