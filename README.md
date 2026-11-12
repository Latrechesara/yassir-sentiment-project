# 🚕 Yassir Sentiment Analyzer — DziriBERT Intelligence

<img width="1376" height="768" alt="Gemini_Generated_Image_zp2unzp2unzp2unz" src="https://github.com/user-attachments/assets/c99b8117-b422-4e40-afc5-fe513802e9f4" />


[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-yellow?style=for-the-badge)](https://huggingface.co/spaces/hellosara/yassir-sentiment-analyzer)
[![Model](https://img.shields.io/badge/Model-alger--ia%2Fdziribert__sentiment-blue?style=for-the-badge)](https://huggingface.co/alger-ia/dziribert_sentiment)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green?style=for-the-badge&logo=python)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-purple?style=for-the-badge)](https://github.com/astral-sh/uv)

👉 **[Check out the Live Demo on Hugging Face Spaces](https://huggingface.co/spaces/hellosara/yassir-sentiment-analyzer)** *(a Hugging Face Space by **hellosara**)*

---

## 🎯 Project Overview & Motivation

This end-to-end NLP project covers the complete lifecycle from **scraping real-world customer reviews** on the Google Play Store for the **Yassir** ride-hailing app (`com.yassir.passenger`) to **deploying an interactive sentiment intelligence dashboard** powered by **DziriBERT**.

Analyzing customer reviews at scale is crucial for Yassir to monitor product health, detect bugs instantly, and quantify user satisfaction. However, North African feedback presents a unique natural language challenge due to heavy code-switching between **French**, **Modern Standard Arabic**, and **unstandardized Algerian Darija** (written in both Arabic and Latin/Arabizi scripts).

Traditional NLP approaches—such as **TF-IDF**, **Bag-of-Words**, and **LSTMs**—struggle in this domain because they rely on rigid vocabularies and demand exhaustive, fragile preprocessing that collapses under regional slang and mixed scripts. By leveraging modern transformer architectures like **[DziriBERT](https://huggingface.co/alger-ia/dziribert_sentiment)**, we bypass these limitations: its contextual subword tokenization and self-attention mechanisms natively capture code-switched nuances while requiring significantly lighter, cleaner preprocessing than classical pipelines.

---

## ✨ Key Features

- **📊 Scored Dataset Explorer:** Filter and explore ~23k+ scraped and scored Yassir Play Store reviews by sentiment class (`positive`, `neutral`, `negative`), star rating, and keyword search.
- **⚡ Live Inference Sandbox:** Test unseen reviews in real time across Darija, French, and Arabic with instant sentiment classification and confidence scores.
- **📁 Batch CSV Analytics:** Upload custom CSV review datasets to generate automated global satisfaction metrics, sentiment distributions, and downloadable reports.
- **📓 Exploratory Data Analysis Notebook:** Full pipeline walkthrough inside `notebooks/` covering Play Store data collection (`google-play-scraper`), text cleaning, word-cloud/n-gram exploration, and transformer inference.

---

## 📂 Repository Structure

```text
yassir-sentiment-project/
├── assets/               # Dashboard banners, word clouds, and visual assets
├── data/                 # Scraped and processed Play Store review datasets (.csv)
├── notebooks/            # Exploratory Jupyter notebooks (scraping, EDA & modeling)
├── app.py                # Gradio web application entry point
├── pyproject.toml        # Project metadata and dependencies
├── uv.lock               # Reproducible dependency lockfile managed by uv
├── .python-version       # Pinned Python runtime version
└── README.md             # Project documentation

```
🚀 Quickstart & Local Installation
This project uses uv for fast, deterministic Python environment management.

1. Clone the repository
   ```bash
git clone [https://github.com/Latrechesara/yassir-sentiment-project.git](https://github.com/Latrechesara/yassir-sentiment-project.git)
cd yassir-sentiment-project
```
3. Sync dependencies
```bash
uv sync
```
3. Run the Gradio application
```bash
uv run python app.py
```
Once started, open your browser and navigate to the local port displayed in your terminal (typically http://127.0.0.1:7860).


🛠️ Tech Stack

Model & NLP: Hugging Face transformers, PyTorch, alger-ia/dziribert_sentiment

Data Collection & Processing: google-play-scraper, Pandas, NumPy

Frontend & Deployment: Gradio 6.0+, Hugging Face Spaces

Environment & Tooling: uv, Jupyter Notebooks

🙏 Acknowledgments
Pre-trained and fine-tuned Algerian dialect language model by alger-ia/dziribert_sentiment.



