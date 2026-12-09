import re
import streamlit as st
import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="IMDb Sentiment Analysis", page_icon="🎬", layout="wide")

st.title("🎬 IMDb Movie Review Sentiment Analysis")
st.write("Train a sentiment classifier and predict whether a movie review is positive or negative.")

@st.cache_resource
def prepare_nltk():
    for package in ("stopwords", "punkt", "punkt_tab"):
        nltk.download(package, quiet=True)
    return set(stopwords.words("english"))

STOP_WORDS = prepare_nltk()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [token for token in tokens if token not in STOP_WORDS]
    return " ".join(tokens)

def train_model(data):
    required = {"review", "sentiment"}
    if not required.issubset(data.columns):
        missing = required - set(data.columns)
        raise ValueError(
            "The dataset must contain columns named 'review' and 'sentiment'. "
            f"Missing: {', '.join(sorted(missing))}"
        )

    data = data[["review", "sentiment"]].dropna().copy()
    data["sentiment"] = data["sentiment"].astype(str).str.strip().str.lower()
    data = data[data["sentiment"].isin(["positive", "negative"])]

    if data.empty or data["sentiment"].nunique() < 2:
        raise ValueError("The dataset must contain both positive and negative reviews.")

    data["cleaned_review"] = data["review"].astype(str).apply(preprocess_text)

    vectorizer = CountVectorizer(binary=True)
    X = vectorizer.fit_transform(data["cleaned_review"])
    y = data["sentiment"].map({"positive": 1, "negative": 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return {
        "vectorizer": vectorizer,
        "model": model,
        "accuracy": accuracy,
        "y_test": y_test,
        "predictions": predictions,
        "rows": len(data),
        "features": X.shape[1],
    }

def predict_sentiment(review, vectorizer, model):
    cleaned = preprocess_text(review)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    return "Positive 😊" if prediction == 1 else "Negative 😞"

st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload IMDb Dataset CSV", type=["csv"],
    help="Your CSV should contain columns named review and sentiment."
)

st.sidebar.caption("Expected columns: review, sentiment")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success(f"Dataset loaded: {len(df):,} rows")
        with st.expander("Preview dataset"):
            st.dataframe(df.head())

        if st.button("Train Sentiment Model", type="primary"):
            with st.spinner("Preprocessing reviews and training the model... This may take a few minutes."):
                result = train_model(df)
                st.session_state["sentiment_model_result"] = result
            st.success("Model training completed!")
    except Exception as e:
        st.error(f"Could not load or train the dataset: {e}")
else:
    st.info("Upload your **IMDB Dataset.csv** file using the sidebar to begin.")

result = st.session_state.get("sentiment_model_result")

if result:
    st.subheader("Model Performance")
    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{result['accuracy'] * 100:.2f}%")
    col2.metric("Reviews Used", f"{result['rows']:,}")
    col3.metric("Vocabulary Features", f"{result['features']:,}")

    st.subheader("Test Set Evaluation")
    report = classification_report(
        result["y_test"], result["predictions"],
        labels=[0, 1], target_names=["Negative", "Positive"],
        output_dict=True, zero_division=0
    )
    st.dataframe(pd.DataFrame(report).transpose().round(3))

    cm = confusion_matrix(result["y_test"], result["predictions"], labels=[0, 1])
    st.write("Confusion Matrix (rows = actual, columns = predicted)")
    st.dataframe(
        pd.DataFrame(cm, index=["Actual Negative", "Actual Positive"],
                     columns=["Predicted Negative", "Predicted Positive"])
    )

    st.divider()
    st.subheader("Try Your Own Movie Review")
    review_text = st.text_area(
        "Enter a movie review:",
        placeholder="Example: The movie was fantastic. The performances were excellent!",
        height=130
    )

    if st.button("Predict Sentiment", type="primary"):
        if not review_text.strip():
            st.warning("Please enter a review first.")
        else:
            prediction = predict_sentiment(
                review_text, result["vectorizer"], result["model"]
            )
            if prediction.startswith("Positive"):
                st.success(f"Predicted Sentiment: {prediction}")
            else:
                st.error(f"Predicted Sentiment: {prediction}")
else:
    st.caption("After training, model accuracy, evaluation metrics, and the review prediction section will appear here.")
