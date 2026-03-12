import joblib
import re

# Load saved model and vectorizer
model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Text cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("Spam Email Detector Ready!")
print("Type 'exit' to quit.\n")

while True:
    msg = input("Enter an email message (or type 'exit'): ")

    if msg.lower() == "exit":
        print("Exiting detector...")
        break

    cleaned = clean_text(msg)
    msg_vector = vectorizer.transform([cleaned])

    prediction = model.predict(msg_vector)[0]

    probs = model.predict_proba(msg_vector)[0]
    ham_prob = probs[0]
    spam_prob = probs[1]

    label = "spam" if prediction == 1 else "ham"

    print("\nPrediction:", label)
    print(f"Ham probability: {ham_prob:.2f}")
    print(f"Spam probability: {spam_prob:.2f}")
    print()