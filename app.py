import streamlit as st
import pandas as pd
import json
import plotly.express as px
from pathlib import Path
import streamlit.components.v1 as components

st.set_page_config(page_title="Social Media Sentiment & Topic Analysis", layout="wide")

st.title("📊 Social Media Sentiment & Topic Analysis Dashboard")

# Paths
OUTPUT_DIR = Path("output")

# --- Sentiment Metrics ---
st.header("📈 Sentiment Model Performance")

with open(OUTPUT_DIR / "sentiment_metrics.json") as f:
    metrics = json.load(f)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", round(metrics["accuracy"], 3))
col2.metric("Precision (Macro)", round(metrics["precision_macro"], 3))
col3.metric("Recall (Macro)", round(metrics["recall_macro"], 3))
col4.metric("F1 Score (Macro)", round(metrics["f1_score_macro"], 3))

# --- Sentiment Distribution ---
st.header("🧭 Sentiment Distribution")

pred_df = pd.read_csv(OUTPUT_DIR / "sentiment_predictions.csv")
sentiment_counts = pred_df["predicted_sentiment"].value_counts().reset_index()
sentiment_counts.columns = ["sentiment", "count"]

fig = px.pie(
    sentiment_counts,
    names="sentiment",
    values="count",
    title="Predicted Sentiment Distribution"
)
st.plotly_chart(fig, use_container_width=True)

# --- Topics ---
st.header("🧠 Discovered Topics")

with open(OUTPUT_DIR / "topics.json") as f:
    topics = json.load(f)

for topic, words in topics.items():
    st.subheader(topic)
    st.write(", ".join(words))

# --- LDA Visualization ---
st.header("🔍 Topic Visualization (pyLDAvis)")

lda_html = (OUTPUT_DIR / "lda_visualization.html").read_text(encoding="utf-8")
components.html(lda_html, height=800, scrolling=True)
