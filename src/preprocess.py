import pandas as pd
import re
import nltk
import spacy
from nltk.corpus import stopwords

# Download stopwords (only first time)
nltk.download('stopwords')

# Load English NLP model
nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    if pd.isna(text):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)

    stop_words = set(stopwords.words("english"))
    doc = nlp(text)

    cleaned_words = []
    for token in doc:
        if token.text not in stop_words and token.is_alpha:
            cleaned_words.append(token.lemma_)

    return " ".join(cleaned_words)

def main():
    df = pd.read_csv("data/Tweets.csv")

    output_df = pd.DataFrame()
    output_df["tweet_id"] = df["tweet_id"]
    output_df["cleaned_text"] = df["text"].apply(clean_text)

    output_df.to_csv("output/preprocessed_data.csv", index=False)
    print("STEP 3 DONE: output/preprocessed_data.csv created")

if __name__ == "__main__":
    main()
