import pandas as pd
import pickle
import json

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer

def main():
    # Load preprocessed text
    df = pd.read_csv("output/preprocessed_data.csv")

    # Load original dataset for sentiment labels
    raw_df = pd.read_csv("data/Tweets.csv")

    # Merge to get sentiment labels
    df["airline_sentiment"] = raw_df["airline_sentiment"]

    X_text = df["cleaned_text"].astype(str)
    y = df["airline_sentiment"]

    # Train-test split
    X_train, X_test, y_train, y_test, train_ids, test_ids = train_test_split(
        X_text,
        y,
        df["tweet_id"],
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Train Logistic Regression model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    # Predictions
    y_pred = model.predict(X_test_tfidf)

    # Evaluation metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
        "f1_score_macro": float(f1_score(y_test, y_pred, average="macro"))
    }

    # Save metrics
    with open("output/sentiment_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save predictions
    predictions_df = pd.DataFrame({
        "tweet_id": test_ids,
        "predicted_sentiment": y_pred
    })
    predictions_df.to_csv("output/sentiment_predictions.csv", index=False)

    # Save model
    with open("output/sentiment_model.pkl", "wb") as f:
        pickle.dump(model, f)

    # Save vectorizer (overwrite previous if exists)
    with open("output/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("STEP 5 DONE:")
    print("- sentiment_model.pkl")
    print("- sentiment_metrics.json")
    print("- sentiment_predictions.csv")

if __name__ == "__main__":
    main()
