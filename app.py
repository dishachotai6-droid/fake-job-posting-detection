"""
Fake Job Posting Detection — Streamlit App
============================================
A simple web UI where you paste a job posting and get an instant
Fake/Real prediction with a confidence score.

This file is self-contained: it loads the dataset, cleans it, trains
the model, and serves the UI — all in one script. The training only
happens once per session (cached), so the app feels instant after
the first load.
"""

import re
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(page_title="Fake Job Posting Detector", page_icon="🕵️", layout="centered")

# ---------------------------------------------------------
# TEXT CLEANING (same logic as the notebook)
# ---------------------------------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ---------------------------------------------------------
# LOAD DATA + TRAIN MODEL (cached so it only runs once)
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Loading data and training model (first run only, ~30-60s)...")
def load_and_train():
    mirror_url = "https://raw.githubusercontent.com/abbylmm/fake_job_posting/main/data/fake_job_postings.csv"
    df = pd.read_csv(mirror_url)

    text_cols = ['title', 'company_profile', 'description', 'requirements', 'benefits']
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna('')

    df['full_text'] = (
        df['title'] + ' ' + df['company_profile'] + ' ' +
        df['description'] + ' ' + df['requirements'] + ' ' + df['benefits']
    )
    df['clean_text'] = df['full_text'].apply(clean_text)

    X_text = df['clean_text']
    y = df['fraudulent']

    tfidf = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
    X = tfidf.fit_transform(X_text)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
    }

    return model, tfidf, metrics

model, tfidf, metrics = load_and_train()

# ---------------------------------------------------------
# UI
# ---------------------------------------------------------
st.title("🕵️ Fake Job Posting Detector")
st.write(
    "Paste the text of a job posting below (title, description, requirements — "
    "as much as you have) and the model will predict whether it's **real** or **fake**."
)

with st.expander("Model performance on test data"):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['Accuracy']*100:.1f}%")
    col2.metric("Precision", f"{metrics['Precision']*100:.1f}%")
    col3.metric("Recall", f"{metrics['Recall']*100:.1f}%")
    col4.metric("F1-Score", f"{metrics['F1-Score']*100:.1f}%")
    st.caption("Model: Logistic Regression, trained on the EMSCAD job postings dataset.")

sample_texts = {
    "-- Choose a sample (optional) --": "",
    "Scam-style example": (
        "Data Entry Clerk needed urgently! Work from home, no experience required. "
        "Earn $5000 per week. Send your bank details and a $50 registration fee "
        "to get started immediately. Limited spots available!"
    ),
    "Genuine-style example": (
        "Software Engineer - Backend. We are a growing fintech startup based in Bangalore "
        "looking for a backend engineer with 2+ years experience in Python and Django. "
        "You will work closely with our product and design team to build new features. "
        "Requirements: Bachelor's degree in Computer Science or related field, experience "
        "with REST APIs and SQL databases. We offer competitive salary, health insurance, "
        "and flexible working hours."
    ),
}

choice = st.selectbox("Try a sample posting:", list(sample_texts.keys()))
default_text = sample_texts[choice]

job_text = st.text_area(
    "Job posting text",
    value=default_text,
    height=220,
    placeholder="Paste the job title, description, requirements, company profile, etc. here...",
)

if st.button("🔍 Predict", type="primary", use_container_width=True):
    if not job_text.strip():
        st.warning("Please paste some job posting text first.")
    else:
        cleaned = clean_text(job_text)
        vector = tfidf.transform([cleaned])
        prediction = model.predict(vector)[0]
        probability = model.predict_proba(vector)[0][1]

        st.divider()
        if prediction == 1:
            st.error(f"### ⚠️ Prediction: FAKE\n**Fraud probability: {probability*100:.2f}%**")
        else:
            st.success(f"### ✅ Prediction: REAL\n**Fraud probability: {probability*100:.2f}%**")

        st.progress(min(float(probability), 1.0))

st.divider()
st.caption(
    "Note: this is a text-pattern-based classifier trained on a public dataset — "
    "it does not verify the company or perform background checks, and should be "
    "treated as a supporting signal, not a final verdict."
)
