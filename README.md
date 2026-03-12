# 📧 ML Spam Email Detector

A Machine Learning project that detects whether an email/message is **Spam or Ham (Not Spam)** using Natural Language Processing (NLP) techniques and Logistic Regression.

---

## 🚀 Project Overview

Spam emails are a major problem in communication systems.
This project builds a **machine learning model** that can automatically classify emails as:

* **Spam** – promotional, scam, phishing messages
* **Ham** – legitimate messages

The model is trained using publicly available spam datasets and achieves **~99% accuracy** after preprocessing and balancing the dataset.

---

## 🧠 Machine Learning Pipeline

1. Data Collection
   Two spam datasets were used and merged.

2. Data Preprocessing

   * Lowercasing text
   * Removing punctuation
   * Removing extra spaces
   * Cleaning email content

3. Feature Extraction

   * **TF-IDF Vectorization** converts text into numerical features.

4. Model Training

   * **Logistic Regression** classifier.

5. Model Evaluation

   * Accuracy
   * Precision
   * Recall
   * F1-Score
   * Classification Report

6. Model Saving

   * Model and vectorizer saved using **Joblib**.

---

## 📊 Final Model Performance

| Metric         | Score   |
| -------------- | ------- |
| Accuracy       | **99%** |
| Spam Precision | 1.00    |
| Spam Recall    | 0.98    |
| F1 Score       | 0.99    |

Example prediction:

```
Input:
"Dear user, you have been selected to receive a free iPhone."

Prediction:
Spam (Probability: 0.94)
```

---

## 📁 Project Structure

```
ML-Spam-Detector
│
├── data
│   ├── spam_mail.csv
│   ├── spam_msgs.csv
│   └── combined_balanced_dataset.csv
│
├── models
│   ├── spam_model.pkl
│   └── vectorizer.pkl
│
├── notebooks
│   └── spam_detection.ipynb
│
├── src
│   └── spam_detector.py
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```
git clone https://github.com/yourusername/ML-Spam-Detector.git
```

Navigate to the project:

```
cd ML-Spam-Detector
```

Create virtual environment:

```
python -m venv venv
```

Activate environment:

Windows:

```
venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

## ▶️ Run the Spam Detector

Run the Python script:

```
python spam_detector.py
```

Example usage:

```
Enter an email message: Win a free iPhone now
Prediction: spam (spam probability: 0.92)
```

---

## 🛠 Libraries Used

* Python
* Scikit-learn
* Streamlit
* Joblib

## 👨‍💻 Author

**Ahmed Raza**

Machine Learning / AI enthusiast building practical ML projects.

---
