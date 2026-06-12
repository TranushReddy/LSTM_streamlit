import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

# -------------------------------------------------
# Streamlit page config (must be first Streamlit call)
# -------------------------------------------------
st.set_page_config(
    page_title="LSTM Next Word Predictor",
    page_icon="✍️",
    layout="centered"
)

# -------------------------------------------------
# Model path
# -------------------------------------------------
MODEL_PATH = "notebook/next_word_lstm.keras"  # Change if needed

# -------------------------------------------------
# Load model and tokenizer
# -------------------------------------------------
@st.cache_resource
def load_resources():
    # Load trained model
    model = load_model(MODEL_PATH)

    # Load the same dataset used for training
    path = tf.keras.utils.get_file(
        "nietzsche.txt",
        origin="https://s3.amazonaws.com/text-datasets/nietzsche.txt"
    )

    with open(path, "r", encoding="utf-8") as f:
        text = f.read().lower()

    # Recreate tokenizer
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([text])

    # Must match the value used during training
    max_sequence_len = 17

    return model, tokenizer, max_sequence_len


model, tokenizer, max_sequence_len = load_resources()

# -------------------------------------------------
# Predict next word
# -------------------------------------------------
def predict_next_word(seed_text):
    token_list = tokenizer.texts_to_sequences([seed_text])[0]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_len - 1,
        padding="pre"
    )

    prediction = model.predict(token_list, verbose=0)
    predicted_index = np.argmax(prediction, axis=-1)[0]

    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word

    return "No prediction"


# -------------------------------------------------
# UI
# -------------------------------------------------
st.title("✍️ LSTM Next Word Predictor")

st.write("Enter a phrase and predict the next word.")

user_input = st.text_input(
    "Input Text",
    placeholder="Enter text here..."
)

if st.button("Predict"):
    if user_input.strip():
        prediction = predict_next_word(user_input.strip())
        st.success(f"**Predicted Next Word:** {prediction}")
    else:
        st.warning("Please enter some text.")