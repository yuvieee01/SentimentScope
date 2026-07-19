from flask import Flask, render_template, request, jsonify
import joblib
import re
import os

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load the pre-trained TF-IDF + Logistic Regression pipeline once at startup
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "tfidf_logreg_pipeline.joblib")
pipeline = joblib.load(MODEL_PATH)


def clean_text(text: str) -> str:
    """Apply the same preprocessing that was used during training."""
    # Remove HTML tags (lightweight regex instead of BeautifulSoup for speed)
    text = re.sub(r"<[^>]+>", " ", text)
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)
    # Remove non-alphanumeric characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.route("/")
def index():
    """Serve the main UI."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Return sentiment prediction for the given text."""
    data = request.get_json(force=True)
    raw_text = data.get("text", "").strip()

    if not raw_text:
        return jsonify({"error": "No text provided"}), 400

    cleaned = clean_text(raw_text)

    # The pipeline runs TF-IDF transform + LogisticRegression prediction
    prediction = pipeline.predict([cleaned])[0]            # 0 or 1
    probabilities = pipeline.predict_proba([cleaned])[0]   # [neg_prob, pos_prob]

    sentiment = "positive" if prediction == 1 else "negative"
    confidence = float(max(probabilities))

    return jsonify({
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
