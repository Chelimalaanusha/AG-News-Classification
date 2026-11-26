
import joblib
import re
import string

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="AG News Classification API"
)

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "ag_news_model.pkl")
tfidf = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")
category_mapping = joblib.load(BASE_DIR / "category_mapping.pkl")


class NewsInput(BaseModel):
    news: str


def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def predict_news(news):
    cleaned_news = clean_text(news)
    vectorized_news = tfidf.transform([cleaned_news])
    prediction = model.predict(vectorized_news)
    category = category_mapping[int(prediction[0])]
    return category


@app.get("/")
def home():
    return {
        "message": "AG News Classification API is running"
    }


@app.post("/predict")
def predict(input_data: NewsInput):

    if not input_data.news.strip():
        return {"error": "Please enter news article"}

    result = predict_news(input_data.news)

    return {
        "news": input_data.news,
        "predicted_category": result
    }
