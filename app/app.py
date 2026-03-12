import streamlit as st
import joblib
import re

# Load model
model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Text cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


st.title("📧 Spam Email Detector")

st.write("Enter an email message to check if it is spam.")

message = st.text_area("Email message")

if st.button("Detect Spam"):

    cleaned = clean_text(message)
    msg_vector = vectorizer.transform([cleaned])

    prediction = model.predict(msg_vector)[0]
    probs = model.predict_proba(msg_vector)[0]

    ham_prob = probs[0]
    spam_prob = probs[1]

    if prediction == 1:
        st.error("🚨 Spam Detected")
    else:
        st.success("✅ Ham (Not Spam)")

    st.write(f"Ham probability: {ham_prob:.2f}")
    st.write(f"Spam probability: {spam_prob:.2f}")