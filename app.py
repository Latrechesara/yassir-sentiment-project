import os
import gradio as gr
import pandas as pd
import numpy as np
from transformers import pipeline

# 1. Resolve Path to Scored Dataset (notebooks/yassir_reviews_fully_scored.csv)
DATASET_PATH = os.path.join("notebooks", "yassir_reviews_fully_scored.csv")

print("Loading pre-scored Yassir dataset...")
try:
    df_scored = pd.read_csv(DATASET_PATH)
    print(f"Successfully loaded {len(df_scored):,} scored reviews!")
except FileNotFoundError:
    print(f"Warning: '{DATASET_PATH}' not found. Falling back to root look-up...")
    try:
        df_scored = pd.read_csv("yassir_reviews_fully_scored.csv")
    except FileNotFoundError:
        df_scored = pd.DataFrame(columns=["cleaned_content", "score", "sentiment", "confidence_score"])

# 2. Load DziriBERT Pipeline for Real-Time Single Sentence Inference
print("Initializing DziriBERT model pipeline...")
try:
    classifier = pipeline(
        "text-classification",
        model="alger-ia/dziribert_sentiment",
        top_k=None,
        device=0
    )
    print("DziriBERT loaded on GPU (device=0)!")
except Exception as e:
    print(f"GPU loading failed, switching to CPU. Error: {e}")
    classifier = pipeline(
        "text-classification",
        model="alger-ia/dziribert_sentiment",
        top_k=None,
        device=-1
    )

# 3. Live Prediction Logic (Sentence-Level Max-Pooling)
def predict_live_sentiment(text):
    if not text or not text.strip():
        return "Please enter a review text.", {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
    
    # Split sentences for max pooling logic
    sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 2]
    if not sentences:
        sentences = [text]
        
    predictions = classifier(sentences)
    expected_labels = ["negative", "neutral", "positive"]
    per_sentiment_scores = {label: [] for label in expected_labels}
    
    for sentence_pred in predictions:
        score_dict = {str(item['label']).lower(): float(item['score']) for item in sentence_pred}
        for label in expected_labels:
            per_sentiment_scores[label].append(score_dict.get(label, 0.0))
            
    max_scores = {label: float(np.max(scores)) if scores else 0.0 for label, scores in per_sentiment_scores.items()}
    predicted_sentiment = max(max_scores, key=max_scores.get)
    
    emoji_map = {"positive": "🟢 Positive", "neutral": "🟡 Neutral", "negative": "🔴 Negative"}
    return emoji_map[predicted_sentiment], max_scores

# 4. Dataset Explorer Filter Function
def filter_yassir_reviews(sentiment_choice, min_stars, search_query):
    if df_scored.empty:
        return pd.DataFrame(columns=["cleaned_content", "score", "sentiment"])
    
    filtered = df_scored.copy()
    
    # Filter by Sentiment
    if sentiment_choice != "All":
        filtered = filtered[filtered["sentiment"].astype(str).str.lower() == sentiment_choice.lower()]
        
    # Filter by Star Rating
    if "score" in filtered.columns:
        filtered = filtered[filtered["score"] >= min_stars]
        
    # Filter by Keyword Search
    if search_query and search_query.strip():
        query = search_query.strip().lower()
        filtered = filtered[filtered["cleaned_content"].astype(str).str.lower().str.contains(query, na=False)]
        
    cols_to_show = [col for col in ["cleaned_content", "score", "sentiment", "confidence_score"] if col in filtered.columns]
    return filtered[cols_to_show].head(250)

# 5. Build Gradio App Layout
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🇩🇿 Yassir App Review Sentiment Intelligence Dashboard")
    gr.Markdown(
        f"Portfolio showcase leveraging **DziriBERT** and sentence-level max-pooling over **{len(df_scored):,} customer reviews**."
    )
    
    with gr.Tabs():
        # --- TAB 1: Dataset Explorer ---
        with gr.TabItem("📊 Scored Dataset Explorer (~23k Reviews)"):
            gr.Markdown("Search and filter pre-evaluated Yassir reviews from `yassir_reviews_fully_scored.csv`.")
            
            with gr.Row():
                sentiment_filter = gr.Dropdown(
                    choices=["All", "Positive", "Neutral", "Negative"],
                    value="All",
                    label="Sentiment Class Filter"
                )
                star_slider = gr.Slider(
                    minimum=1, maximum=5, value=1, step=1,
                    label="Minimum Star Rating (Google Play)"
                )
                search_box = gr.Textbox(
                    placeholder="Search keywords (e.g. chauffeur, prix, app, 3labali)...",
                    label="Search Review Text"
                )
                
            dataset_table = gr.Dataframe(
                value=filter_yassir_reviews("All", 1, ""),
                label="Evaluated Yassir Reviews Dataset",
                interactive=False
            )
            
            # Interactive Callbacks
            inputs_list = [sentiment_filter, star_slider, search_box]
            sentiment_filter.change(fn=filter_yassir_reviews, inputs=inputs_list, outputs=dataset_table)
            star_slider.change(fn=filter_yassir_reviews, inputs=inputs_list, outputs=dataset_table)
            search_box.change(fn=filter_yassir_reviews, inputs=inputs_list, outputs=dataset_table)

        # --- TAB 2: Live Inference Sandbox ---
        with gr.TabItem("⚡ Live Inference (New Unseen Reviews)"):
            gr.Markdown("Test how the fine-tuned DziriBERT model evaluates brand-new Arabic, French, or Darija comments live.")
            with gr.Row():
                with gr.Column(scale=2):
                    input_text = gr.Textbox(
                        label="Enter Custom Customer Review",
                        placeholder="Ex: l'application ne s'ouvre pas depuis un moment / تطبيق هايل بزاف / chauffeur ya3tik saha",
                        lines=4
                    )
                    submit_btn = gr.Button("Analyze Sentiment", variant="primary")
                with gr.Column(scale=1):
                    output_sentiment = gr.Textbox(label="Predicted Sentiment")
                    output_confidences = gr.Label(label="Probability Breakdown")
            
            gr.Examples(
                examples=[
                    ["l'application ne s'ouvre pas depuis un moment"],
                    ["application o estghlel yeser men nouvelle ariane"],
                    ["je suis content d a voir cette application application top"],
                    ["تطبيق ممتاز و الخدامات سرعة و في المستوى"]
                ],
                inputs=input_text
            )
            submit_btn.click(
                fn=predict_live_sentiment,
                inputs=input_text,
                outputs=[output_sentiment, output_confidences]
            )

# 6. Entrypoint
if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)