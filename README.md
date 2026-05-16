markdown# 🎬 Customer Reviews Sentiment Analysis

A complete Natural Language Processing (NLP) pipeline for binary sentiment classification of movie reviews, achieving **88.34% accuracy** on the IMDB dataset.

## 📋 Project Overview

This project implements a full NLP pipeline from data exploration to deployment:

1. **Data Collection & Exploration** — IMDB Reviews (50,000 reviews)
2. **Text Preprocessing** — Tokenization, lemmatization, stopwords (with negation preservation)
3. **Text Representation** — Comparison of BoW vs TF-IDF (with bigrams)
4. **Model Building** — Comparison of Naive Bayes vs SVM
5. **Evaluation** — Accuracy, F1-score, Cross-Validation
6. **Web Interface** — Interactive Streamlit application

## 🏆 Final Results

| Metric | Value |
|--------|-------|
| Accuracy | **88.34%** |
| F1-score | **88.27%** |
| Cross-Val 5-fold | **88.26% (±0.25%)** |

**Best model**: SVM (LinearSVC) + TF-IDF (unigrams + bigrams)

## 📁 Project Structure
sentiment_analysis_project/
├── notebooks/              # Jupyter notebooks (pipeline steps)
│   ├── 01_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_representation.ipynb
│   ├── 04_models.ipynb
│   ├── 05_evaluation.ipynb
│   └── 06_ameliorations.ipynb
├── app/                    # Streamlit web interface
│   └── app.py
├── figures/                # Generated visualizations
└── data/                   # (Generated datasets — not in repo)

## 🚀 Installation & Usage

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn wordcloud
pip install scikit-learn nltk datasets
pip install streamlit plotly
```

### Run the notebooks
Open Jupyter and execute the notebooks in order (01 → 06).

### Launch the web interface
```bash
cd app
streamlit run app.py
```

The interface will open at `http://localhost:8501`.

## 📊 Key Findings

- **TF-IDF outperforms BoW** by up to 4.30% accuracy on SVM
- **Bigrams add +1.70%** accuracy by capturing compositional expressions like `not bad`, `must see`, `waste time`
- **SVM beats Naive Bayes** by 2.60% in accuracy
- The model exhibits **negativity bias**: negative words have larger absolute coefficients than positive ones

## 🛠️ Technologies

- **Python 3.13**
- **scikit-learn** — ML algorithms
- **NLTK** — Text preprocessing
- **HuggingFace datasets** — Data loading
- **Streamlit + Plotly** — Web interface

## 👥 Author

- **Lemghali Hamza**

## 🎓 Academic Context

- **University**: Sultan Moulay Slimane University
- **Faculty**: Polydisciplinary Faculty of Khouribga
- **Major**: SIIA (S6)
- **Module**: Natural Language Processing
- **Supervisor**: Prof. H. EL HAMDAOUI
- **Year**: 2025–2026

## 📜 License

This project is for academic purposes.