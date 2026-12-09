
import streamlit as st
import numpy as np
import pickle
import tensorflow as tf

from pathlib import Path
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="WordFlow | Next Word AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ---------------- CUSTOM CSS ---------------- #

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

.stApp {
    background: #0b1020;
    color: #f1f5f9;
    font-family: 'DM Sans', sans-serif;
}

header {visibility: hidden;}

.block-container {
    padding-top: 2rem;
    max-width: 1050px;
}

.hero {
    text-align: center;
    padding: 35px 15px 25px;
}

.hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3.3rem;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: -2px;
}

.gradient {
    background: linear-gradient(90deg, #a78bfa, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #94a3b8;
    font-size: 1.05rem;
}

.panel {
    background: #141c30;
    border: 1px solid #26334c;
    border-radius: 18px;
    padding: 25px;
    margin-top: 15px;
}

.section-label {
    color: #a5b4fc;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.result {
    background: linear-gradient(120deg, #222c49, #192a42);
    border: 1px solid #455b86;
    padding: 25px;
    border-radius: 16px;
    text-align: center;
    margin-top: 15px;
}

.result-word {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.5rem;
    font-weight: 700;
    color: #7dd3fc;
}

div.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.5rem;
    font-weight: 700;
    transition: 0.2s;
}

div.stButton > button:hover {
    border: 1px solid #a78bfa;
    transform: translateY(-2px);
}

textarea {
    background: #0f172a !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    color: white !important;
}

div[data-testid="stMetric"] {
    background: #141c30;
    padding: 15px;
    border: 1px solid #26334c;
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 35px 0 10px;
    font-size: 0.85rem;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ---------------- #

@st.cache_resource
def load_artifacts():

    base_dir = Path(__file__).parent

    with open(base_dir / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open(base_dir / "max_len.pkl", "rb") as f:
        max_len = pickle.load(f)

    model = tf.keras.models.load_model(
        base_dir / "lstm_model_final.h5",
        compile=False
    )

    return tokenizer, max_len, model


# ---------------- PREDICTION ---------------- #

def predict_next_word(seed_text, tokenizer, max_len, model):

    sequence = tokenizer.texts_to_sequences([seed_text])

    if not sequence or not sequence[0]:
        return None

    padded = pad_sequences(
        sequence,
        maxlen=max_len - 1,
        padding="pre",
        truncating="pre"
    )

    prediction = model.predict(padded, verbose=0)

    predicted_index = int(np.argmax(prediction, axis=-1)[0])

    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word

    return None


def generate_text(seed_text, tokenizer, max_len, model, num_words):

    generated = seed_text

    for _ in range(num_words):

        next_word = predict_next_word(
            generated,
            tokenizer,
            max_len,
            model
        )

        if next_word is None:
            break

        generated += " " + next_word

    return generated


# ---------------- HEADER ---------------- #

st.markdown("""
<div class="hero">
    <h1>Word<span class="gradient">Flow</span> ✦</h1>
    <p class="subtitle">
        An AI-powered next word prediction experience.
        <br>
        Type a sentence and let your LSTM model complete your thoughts.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- MODEL INITIALIZATION ---------------- #

try:
    tokenizer, max_len, model = load_artifacts()

    vocab_size = len(tokenizer.word_index)

    col1, col2, col3 = st.columns(3)

    col1.metric("Model", "LSTM")
    col2.metric("Vocabulary", f"{vocab_size:,}")
    col3.metric("Sequence Length", max_len)

except Exception as e:

    st.error(f"Unable to load model artifacts: {e}")
    st.info(
        "Make sure tokenizer.pkl, max_len.pkl and "
        "lstm_model_final.h5 are in the same folder as app.py."
    )
    st.stop()


# ---------------- MAIN INTERFACE ---------------- #

st.markdown('<div class="panel">', unsafe_allow_html=True)

st.markdown(
    '<p class="section-label">01 / Your text prompt</p>',
    unsafe_allow_html=True
)

seed_text = st.text_area(
    "Enter your starting sentence",
    placeholder="Example: Artificial intelligence is transforming...",
    height=130,
    label_visibility="collapsed"
)

st.markdown('</div>', unsafe_allow_html=True)


# ---------------- SETTINGS ---------------- #

st.markdown('<div class="panel">', unsafe_allow_html=True)

st.markdown(
    '<p class="section-label">02 / Generation settings</p>',
    unsafe_allow_html=True
)

num_words = st.slider(
    "Number of words to generate",
    min_value=1,
    max_value=20,
    value=5
)

st.caption(
    "The model predicts one word at a time, "
    "using each prediction to generate the next."
)

st.markdown('</div>', unsafe_allow_html=True)


# ---------------- GENERATE BUTTON ---------------- #

st.write("")

if st.button("✦ Generate Next Words", use_container_width=True):

    if not seed_text.strip():

        st.warning("Please enter some text first.")

    else:

        try:

            with st.spinner("Your AI is thinking..."):

                first_word = predict_next_word(
                    seed_text,
                    tokenizer,
                    max_len,
                    model
                )

                generated_text = generate_text(
                    seed_text,
                    tokenizer,
                    max_len,
                    model,
                    num_words
                )

            if first_word is None:

                st.warning(
                    "Could not predict a word. "
                    "Try entering a different sentence."
                )

            else:

                st.markdown("---")

                st.markdown(
                    '<p class="section-label">03 / Next word prediction</p>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"""
                    <div class="result">
                        <p style="color:#94a3b8;">
                            Your next predicted word
                        </p>
                        <div class="result-word">{first_word}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.write("")

                st.markdown(
                    '<p class="section-label">04 / Generated sentence</p>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"""
                    <div class="result" style="text-align:left;">
                        <p style="font-size:1.2rem;line-height:1.8;">
                            {generated_text}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.write("")

                st.download_button(
                    "Download Generated Text",
                    data=generated_text,
                    file_name="generated_text.txt",
                    mime="text/plain",
                    use_container_width=True
                )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# ---------------- FOOTER ---------------- #

st.markdown("""
<div class="footer">
    Built with Python · Streamlit · TensorFlow · LSTM
    <br>
    WordFlow — Predicting one word at a time.
</div>
""", unsafe_allow_html=True)
