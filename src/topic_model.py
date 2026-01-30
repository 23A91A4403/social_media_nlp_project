import pandas as pd
import json
import pickle

from gensim import corpora
from gensim.models import LdaModel
import pyLDAvis
import pyLDAvis.gensim_models as gensimvis

def main():
    # Load preprocessed data
    df = pd.read_csv("output/preprocessed_data.csv")
    texts = df["cleaned_text"].astype(str)

    # Tokenize
    tokenized_texts = [text.split() for text in texts]

    # Create dictionary and corpus
    dictionary = corpora.Dictionary(tokenized_texts)
    dictionary.filter_extremes(no_below=10, no_above=0.95)

    corpus = [dictionary.doc2bow(text) for text in tokenized_texts]

    # Train LDA model (GENSIM)
    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=5,
        random_state=42,
        passes=10
    )

    # Save model
    with open("output/lda_model.pkl", "wb") as f:
        pickle.dump(lda_model, f)

    # Extract topics
    topics = {}
    for idx, topic in lda_model.show_topics(formatted=False):
        topics[f"topic_{idx}"] = [word for word, _ in topic]

    with open("output/topics.json", "w") as f:
        json.dump(topics, f, indent=2)

    # Create pyLDAvis visualization (GENSIM VERSION)
    vis = gensimvis.prepare(lda_model, corpus, dictionary)
    pyLDAvis.save_html(vis, "output/lda_visualization.html")

    print("STEP 7 DONE:")
    print("- lda_model.pkl")
    print("- topics.json")
    print("- lda_visualization.html")

if __name__ == "__main__":
    main()
