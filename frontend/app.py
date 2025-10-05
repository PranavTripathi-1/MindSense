import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from services import predict_mindsense

st.set_page_config(page_title="MindSense", layout="centered")

st.title("🧠 MindSense – Early Mental Health Detection")

mode = st.radio("Select Input Type", ["Text", "Audio", "Both"])

text_input, audio_file = None, None

if mode in ["Text", "Both"]:
    text_input = st.text_area("Enter your text:", placeholder="Type how you feel...")

if mode in ["Audio", "Both"]:
    audio_file = st.file_uploader("Upload an audio file (WAV/MP3)", type=["wav", "mp3"])

if st.button("Predict"):
    if not text_input and not audio_file:
        st.warning("Please provide at least one input.")
    else:
        result = predict_mindsense(text_input, audio_file)
        preds = result.get("prediction", {})

        if "error" in preds:
            st.error(preds["error"])
        else:
            st.subheader("Prediction Results:")
            st.json(preds)

            # Bar chart
            labels = list(preds.keys())
            values = list(preds.values())
            fig, ax = plt.subplots()
            ax.bar(labels, values)
            ax.set_title("Emotion Probabilities")
            st.pyplot(fig)
