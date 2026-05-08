import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
import re

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# =========================
# CONFIG
# =========================
st.set_page_config(
    page_title="Sentiment Analysis App",
    layout="wide"
)

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    model = joblib.load('models/sentiment_pipeline.pkl')
    return model

pipeline = load_model()

# =========================
# LOAD STOPWORDS
# =========================
factory = StopWordRemoverFactory()
stopwords = set(factory.get_stop_words())

# =========================
# LOAD NORMALIZATION DICTIONARY
# =========================
alay_dict = pd.read_csv(
    'data/new_kamusalay.csv',
    encoding='latin-1',
    header=None
)

alay_dict = alay_dict.rename(
    columns={0: 'alay', 1: 'normal'}
)

normalization_dict = dict(
    zip(alay_dict['alay'], alay_dict['normal'])
)

# =========================
# TEXT PREPROCESSING
# =========================
def preprocess_text(text):

    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'(.)\1+', r'\1', text)
    
    # tokenisasi
    tokens = text.split()

    # normalisasi slang
    tokens = [
        normalization_dict.get(word, word)
        for word in tokens
    ]

    # stopword removal
    tokens = [
        word for word in tokens
        if word not in stopwords
    ]

    return " ".join(tokens)

# =========================
# PREPROCESS DATASET
# =========================
@st.cache_data
def preprocess_dataset(series):
    return series.apply(preprocess_text)

# =========================
# MOST FREQUENT WORDS
# =========================
def generate_word_frequency(texts, top_n=10):

    all_words = " ".join(texts).split()

    counter = Counter(all_words)

    return counter.most_common(top_n)

# =========================
# INSIGHT GENERATOR
# =========================
def generate_insight(sentiment_counts):

    sentiment_counts.index = sentiment_counts.index.str.lower()

    total = sentiment_counts.sum()

    positive = sentiment_counts.get("positive", 0)
    negative = sentiment_counts.get("negative", 0)

    positive_pct = (positive / total) * 100 if total > 0 else 0
    negative_pct = (negative / total) * 100 if total > 0 else 0

    if positive_pct > negative_pct:
        conclusion = "Mayoritas ulasan menunjukkan sentimen positif. Pertahankan performa pelayanan"
    else:
        conclusion = "Mayoritas ulasan menunjukkan sentimen negatif. Lakukan evaluasi dan tingkatkan performa pelayanan"

    insight = f"""
    ### Insight Otomatis

    - Total data dianalisis: **{total}**
    - Sentimen Positif: **{positive_pct:.2f}%**
    - Sentimen Negatif: **{negative_pct:.2f}%**

    ### Kesimpulan
    {conclusion}
    """

    return insight

# =========================
# TITLE
# =========================
st.title("Sentiment Analysis Web App")
st.markdown("Analisis sentimen berbasis Machine Learning")

# =========================
# MODE
# =========================
mode = st.sidebar.selectbox(
    "Pilih Mode",
    ["Input Text", "Upload Dataset"]
)

# ==================================================
# INPUT TEXT MODE
# ==================================================
if mode == "Input Text":

    st.header("Input Text")

    user_input = st.text_area(
        "Masukkan teks review:",
        height=150
    )

    if st.button("Predict Sentiment"):

        if user_input.strip() == "":
            st.warning("Masukkan teks terlebih dahulu.")

        else:
            cleaned_text = preprocess_text(user_input)
            prediction = pipeline.predict([cleaned_text])[0]
            probability = pipeline.predict_proba([cleaned_text])[0]
            confidence = max(probability)
            st.subheader("Hasil Prediksi")
            st.success(f"Sentiment: {prediction}")
            st.info(f"Confidence Score: {confidence:.2%}")

# ==================================================
# UPLOAD DATASET MODE
# ==================================================
elif mode == "Upload Dataset":
    st.header("Upload Dataset")
    uploaded_file = st.file_uploader(
        "Upload file CSV",
        type=["csv"]
    )
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.subheader("Preview Dataset")
        st.dataframe(df.head())
        text_column = st.selectbox(
            "Pilih kolom review:",
            df.columns
        )
        if st.button("Analyze Dataset"):
            result_df = df.copy()
            # =========================
            # PREPROCESSING
            # =========================
            result_df[text_column] = result_df[text_column].astype(str)
            with st.spinner("Melakukan preprocessing..."):
                result_df['clean_text'] = preprocess_dataset(
                    result_df[text_column]
                )
            # =========================
            # PREDICTION
            # =========================
            with st.spinner("Melakukan prediksi sentimen..."):
                result_df['sentiment'] = pipeline.predict(
                    result_df['clean_text']
                )
            # =========================
            # DISTRIBUSI SENTIMEN
            # =========================
            st.subheader("Distribusi Sentimen")
            sentiment_counts = result_df['sentiment'].value_counts()
            fig, ax = plt.subplots(figsize=(6,4))
            ax.bar(
                sentiment_counts.index,
                sentiment_counts.values
            )
            ax.set_xlabel("Sentiment")
            ax.set_ylabel("Jumlah")
            ax.set_title("Distribusi Sentimen")

            st.pyplot(fig)

            # =========================
            # MOST FREQUENT WORDS
            # =========================
            st.subheader("Most Frequent Words")

            top_words = generate_word_frequency(
                result_df['clean_text'],
                top_n=10
            )

            freq_df = pd.DataFrame(
                top_words,
                columns=['Word', 'Frequency']
            )

            st.dataframe(freq_df)

            # =========================
            # WORDCLOUD
            # =========================
            st.subheader("WordCloud")

            text_data = " ".join(
                result_df['clean_text']
            )

            wordcloud = WordCloud(
                width=1000,
                height=500,
                background_color='white'
            ).generate(text_data)

            fig_wc, ax_wc = plt.subplots(figsize=(12,6))

            ax_wc.imshow(wordcloud, interpolation='bilinear')

            ax_wc.axis('off')

            st.pyplot(fig_wc)

            # =========================
            # INSIGHT
            # =========================
            st.markdown(
                generate_insight(sentiment_counts)
            )

            # =========================
            # RESULT TABLE
            # =========================
            st.subheader("Hasil Prediksi")

            st.dataframe(
                result_df[[text_column, 'sentiment']]
            )

            # =========================
            # DOWNLOAD CSV
            # =========================
            csv = result_df.to_csv(index=False).encode('utf-8')

            st.download_button(
                label="Download Result CSV",
                data=csv,
                file_name='sentiment_result.csv',
                mime='text/csv'
            )