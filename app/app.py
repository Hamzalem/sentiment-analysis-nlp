import streamlit as st
import pickle
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

st.set_page_config(
    page_title="Analyse de Sentiment - IMDB",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 0;
    }
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .stButton>button {
        background: linear-gradient(90deg, #FF6B6B 0%, #4ECDC4 100%);
        color: white;
        font-weight: 600;
        border-radius: 25px;
        padding: 0.6rem 2rem;
        border: none;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    .result-card-pos {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 20px rgba(17, 153, 142, 0.3);
        animation: fadeIn 0.5s ease-in;
    }
    .result-card-neg {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 20px rgba(235, 51, 73, 0.3);
        animation: fadeIn 0.5s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .metric-box {
        background: rgba(255, 255, 255, 0.05);
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #4ECDC4;
        margin: 0.5rem 0;
    }
    .info-card {
        background: rgba(78, 205, 196, 0.1);
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #4ECDC4;
        margin: 0.5rem 0;
    }
    .stTextArea textarea {
        border-radius: 10px;
        border: 2px solid rgba(78, 205, 196, 0.3);
    }
    .stTextArea textarea:focus {
        border-color: #4ECDC4;
        box-shadow: 0 0 0 2px rgba(78, 205, 196, 0.2);
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.5rem;
        color: #4ECDC4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def download_nltk_resources():
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

download_nltk_resources()

@st.cache_resource
def load_model_and_vectorizer():
    with open("../data/best_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("../data/tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_model_and_vectorizer()

stop_words = set(stopwords.words('english'))
negations = {'no', 'not', 'nor', 'never', 'neither',
             "don't", "doesn't", "didn't", "isn't", "wasn't",
             "won't", "wouldn't", "couldn't", "shouldn't",
             "aren't", "weren't", "haven't", "hasn't", "hadn't"}
stop_words = stop_words - negations
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = text.lower()
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'re", " are", text)
    text = re.sub(r"'s",  " is",  text)
    text = re.sub(r"'ll", " will", text)
    text = re.sub(r"'ve", " have", text)
    text = re.sub(r"'d",  " would", text)
    text = re.sub(r"'m",  " am", text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens if len(w) > 2]
    return ' '.join(tokens)

def get_top_contributing_words(text_clean, vectorizer, model, top_n=10):
    vector = vectorizer.transform([text_clean])
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    nonzero_indices = vector.nonzero()[1]
    word_contributions = []
    for idx in nonzero_indices:
        word = feature_names[idx]
        tfidf_value = vector[0, idx]
        contribution = tfidf_value * coefs[idx]
        word_contributions.append((word, contribution))
    word_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return word_contributions[:top_n]

def create_gauge(confidence):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Confiance (%)", 'font': {'size': 16}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1},
            'bar': {'color': "#4ECDC4"},
            'steps': [
                {'range': [0, 30], 'color': '#FFE5E5'},
                {'range': [30, 70], 'color': '#FFF4E5'},
                {'range': [70, 100], 'color': '#E5F9F0'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def create_words_chart(top_words):
    words = [w[0] for w in top_words]
    contribs = [w[1] for w in top_words]
    colors = ['#11998e' if c > 0 else '#eb3349' for c in contribs]
    
    fig = go.Figure(go.Bar(
        x=contribs,
        y=words,
        orientation='h',
        marker=dict(color=colors),
        text=[f"{c:+.3f}" for c in contribs],
        textposition='outside'
    ))
    fig.update_layout(
        title="🎯 Mots les plus influents",
        xaxis_title="Contribution au sentiment",
        yaxis_title="",
        height=400,
        showlegend=False,
        yaxis=dict(autorange="reversed"),
        margin=dict(l=10, r=10, t=50, b=40)
    )
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    return fig

def create_radar_metrics():
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'Robustesse (CV)']
    values = [88.34, 88.77, 87.78, 88.27, 88.26]
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        fillcolor='rgba(78, 205, 196, 0.3)',
        line=dict(color='#4ECDC4', width=2),
        name='SVM + TF-IDF'
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[80, 95], tickfont=dict(size=10))
        ),
        showlegend=False,
        height=300,
        margin=dict(l=20, r=20, t=20, b=20)
    )
    return fig

if 'history' not in st.session_state:
    st.session_state.history = []

if 'user_text' not in st.session_state:
    st.session_state.user_text = ""

def set_example(text):
    st.session_state.user_text = text

with st.sidebar:
    st.markdown("### 📊 Performances du modèle")
    st.plotly_chart(create_radar_metrics(), use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 🔧 Configuration")
    st.markdown("""
    <div class="info-card">
    <b>🤖 Modèle</b><br>
    SVM (LinearSVC)<br><br>
    <b>📝 Représentation</b><br>
    TF-IDF (1-2 grammes)<br><br>
    <b>📚 Dataset</b><br>
    IMDB Reviews (50K avis)
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 📋 Pipeline NLP")
    st.markdown("""
    1. 🧹 Nettoyage HTML
    2. 🔤 Minuscules
    3. ✂️ Tokenisation
    4. 🛑 Stopwords *(négations conservées)*
    5. 📚 Lemmatisation
    6. 🔢 Vectorisation TF-IDF
    7. 🎯 Classification SVM
    """)
    
    st.markdown("---")
    if st.button("🗑️ Vider l'historique", use_container_width=True):
        st.session_state.history = []
        st.rerun()

st.markdown('<h1 class="main-header">🎬 Sentiment Analyzer</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Analyse de sentiment d\'avis cinématographiques • Projet NLP 2026</p>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Analyser", "📜 Historique", "ℹ️ À propos"])

with tab1:
    col_input, col_examples = st.columns([2, 1])
    
    with col_input:
        st.markdown("### ✍️ Saisis ton avis (en anglais)")
        user_input = st.text_area(
            "",
            height=180,
            placeholder="Type your movie review here...\n\nEx: 'This movie was absolutely wonderful!'",
            label_visibility="collapsed",
            key="user_text"
        )
    
    with col_examples:
        st.markdown("### 💡 Exemples rapides")
        examples = {
            "🟢 Très positif": "This movie was absolutely wonderful! Best film I've seen this year.",
            "🔴 Très négatif": "Worst movie ever. Complete waste of time and money.",
            "🤔 Avec négation": "The film was not bad at all, actually quite enjoyable.",
            "😐 Ambigu": "It was okay, nothing special but not bad either."
        }
        for label, text in examples.items():
            st.button(
                label,
                key=f"ex_{label}",
                use_container_width=True,
                on_click=set_example,
                args=(text,)
            )
    
    st.markdown("")
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        analyze_btn = st.button("🚀 Analyser le sentiment", use_container_width=True, type="primary")
    
    if analyze_btn:
        if not user_input.strip():
            st.warning("⚠️ Veuillez saisir un avis avant d'analyser.")
        else:
            with st.spinner("🔄 Analyse en cours..."):
                text_clean = preprocess(user_input)
                
                if not text_clean:
                    st.error("❌ Le texte ne contient aucun mot exploitable après prétraitement.")
                else:
                    vector = vectorizer.transform([text_clean])
                    prediction = model.predict(vector)[0]
                    score = model.decision_function(vector)[0]
                    confidence = min(abs(score) / 3.0, 1.0)
                    
                    st.session_state.history.append({
                        'Avis': user_input[:80] + ("..." if len(user_input) > 80 else ""),
                        'Prédiction': '🟢 POSITIF' if prediction == 1 else '🔴 NÉGATIF',
                        'Score': f"{score:+.3f}",
                        'Confiance': f"{confidence*100:.1f}%"
                    })
                    
                    st.markdown("---")
                    st.markdown("## 📊 Résultats")
                    
                    col_res, col_gauge = st.columns([1, 1])
                    
                    with col_res:
                        if prediction == 1:
                            st.markdown(f"""
                            <div class="result-card-pos">
                                <h1 style="margin:0; font-size: 3rem;">🟢</h1>
                                <h2 style="margin:0;">SENTIMENT POSITIF</h2>
                                <p style="font-size: 1.2rem; margin-top: 1rem;">Score : <b>{score:+.3f}</b></p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class="result-card-neg">
                                <h1 style="margin:0; font-size: 3rem;">🔴</h1>
                                <h2 style="margin:0;">SENTIMENT NÉGATIF</h2>
                                <p style="font-size: 1.2rem; margin-top: 1rem;">Score : <b>{score:+.3f}</b></p>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    with col_gauge:
                        st.plotly_chart(create_gauge(confidence), use_container_width=True)
                    
                    st.markdown("---")
                    
                    col_chart, col_stats = st.columns([2, 1])
                    
                    with col_chart:
                        top_words = get_top_contributing_words(text_clean, vectorizer, model, top_n=10)
                        if top_words:
                            st.plotly_chart(create_words_chart(top_words), use_container_width=True)
                    
                    with col_stats:
                        st.markdown("### 📈 Statistiques")
                        st.metric("Mots originaux", len(user_input.split()))
                        st.metric("Tokens nettoyés", len(text_clean.split()))
                        reduction = (1 - len(text_clean.split())/len(user_input.split()))*100 if len(user_input.split()) > 0 else 0
                        st.metric("Réduction", f"{reduction:.1f}%")
                        
                        if confidence > 0.7:
                            st.success("✅ Confiance élevée")
                        elif confidence > 0.3:
                            st.warning("⚠️ Confiance moyenne")
                        else:
                            st.error("❌ Confiance faible")
                    
                    with st.expander("🔬 Voir le texte après prétraitement"):
                        st.code(text_clean)

with tab2:
    st.markdown("### 📜 Historique des analyses")
    if st.session_state.history:
        df_history = pd.DataFrame(st.session_state.history)
        st.dataframe(df_history, use_container_width=True, hide_index=True)
        
        nb_pos = sum(1 for h in st.session_state.history if 'POSITIF' in h['Prédiction'])
        nb_neg = len(st.session_state.history) - nb_pos
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total analyses", len(st.session_state.history))
        col2.metric("🟢 Positifs", nb_pos)
        col3.metric("🔴 Négatifs", nb_neg)
        
        if len(st.session_state.history) > 0:
            fig_pie = go.Figure(go.Pie(
                labels=['🟢 Positif', '🔴 Négatif'],
                values=[nb_pos, nb_neg],
                marker=dict(colors=['#11998e', '#eb3349']),
                hole=0.5
            ))
            fig_pie.update_layout(
                title="Répartition des sentiments analysés",
                height=350,
                showlegend=True
            )
            st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("ℹ️ Aucune analyse pour l'instant. Lance ta première analyse dans l'onglet 'Analyser' !")

with tab3:
    st.markdown("### 🎓 Projet NLP - Analyse de Sentiment")
    
    col_info1, col_info2 = st.columns(2)
    
    with col_info1:
        st.markdown("""
        #### 📚 Contexte
        Ce projet implémente un **pipeline NLP complet** pour la classification automatique d'avis cinématographiques en deux catégories : positif ou négatif.
        
        #### 🛠️ Méthodologie
        - **Données** : 50 000 avis IMDB
        - **Prétraitement** : Tokenisation, lemmatisation, suppression de stopwords
        - **Représentation** : Comparaison BoW vs TF-IDF (uni + bi-grammes)
        - **Modèles** : Comparaison Naive Bayes vs SVM
        - **Évaluation** : Cross-validation 5-fold
        """)
    
    with col_info2:
        st.markdown("""
        #### 🏆 Résultats clés
        | Métrique | Valeur |
        |----------|--------|
        | Accuracy (test) | **88,34%** |
        | F1-score (test) | **88,27%** |
        | Cross-Val 5-fold | **88,26%** |
        | Écart-type CV | ±0,25% |
        
        #### 🎯 Modèle retenu
        **SVM (LinearSVC) + TF-IDF (1-2 grammes)**
        
        Diversité conceptuelle : approche géométrique (SVM) comparée à une approche probabiliste (Naive Bayes).
        """)
    
    st.markdown("---")
    st.markdown("""
    <p style='text-align: center; color: gray;'>
        Université Sultan Moulay Slimane • Faculté Polydisciplinaire de Khouribga<br>
        Major SIIA - S6 • Unité NLP • Pr. H. EL HAMDAOUI • 2026
    </p>
    """, unsafe_allow_html=True)