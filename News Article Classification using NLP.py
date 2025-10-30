# =====================================================
# Project 2: News Article Classification using NLP
# Dataset: bbc_news_text_complexity_summarization.csv
# =====================================================

import pandas as pd
import numpy as np
import re, string
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =====================================================
# Step 1: Load Dataset
# =====================================================
df = pd.read_csv("bbc_news_text_complexity_summarization.csv")
print("✅ Dataset Loaded Successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# =====================================================
# Step 2: Identify text and label columns automatically
# =====================================================
text_col_candidates = [c for c in df.columns if 'text' in c.lower()]
label_col_candidates = [c for c in df.columns if 'category' in c.lower() or 'topic' in c.lower() or 'label' in c.lower()]

if not text_col_candidates:
    raise ValueError("❌ No text column found (should contain 'text' in name).")

text_col = text_col_candidates[0]
print(f"\n📝 Using text column: {text_col}")

if label_col_candidates:
    label_col = label_col_candidates[0]
    print(f"🏷️  Using label column: {label_col}")
else:
    # fallback: create dummy label if none found
    label_col = None
    print("⚠️ No label column found; using dummy labels.")
    df["category"] = "unknown"

# Rename for uniformity
df.rename(columns={text_col: "text"}, inplace=True)
if label_col:
    df.rename(columns={label_col: "category"}, inplace=True)

# =====================================================
# Step 3: Text Cleaning
# =====================================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub("[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)
print("\n✅ Text cleaned successfully!")

# =====================================================
# Step 4: Vectorization (TF-IDF)
# =====================================================
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X = vectorizer.fit_transform(df["clean_text"])

if label_col:
    y = df["category"]
else:
    y = pd.Series(np.zeros(len(df)))  # dummy

# Split data (only if labels exist)
if label_col:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # =====================================================
    # Step 5: Model Training (Naive Bayes)
    # =====================================================
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # =====================================================
    # Step 6: Evaluation
    # =====================================================
    y_pred = model.predict(X_test)
    print("\n📈 Model Performance:")
    print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu",
                xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title("Confusion Matrix - News Article Classification")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

else:
    print("\n⚠️ No label column found. Model training skipped.")
    print("You can still use the TF-IDF embeddings for summarization or clustering.")

# =====================================================
# Step 7: Custom Predictions
# =====================================================
sample_articles = [
    "The government introduced a new policy for clean energy.",
    "India won the cricket world cup after an exciting match!",
    "Google announced a breakthrough in quantum computing.",
    "The actor won an award for his role in the new movie."
]

sample_clean = [clean_text(t) for t in sample_articles]
sample_vec = vectorizer.transform(sample_clean)

if label_col:
    preds = model.predict(sample_vec)
    print("\n📰 Custom Article Predictions:")
    for art, label in zip(sample_articles, preds):
        print(f"Text: {art}\nPredicted Category: {label}\n")
else:
    print("\n📰 TF-IDF vectors created — but dataset has no labels for training.")
