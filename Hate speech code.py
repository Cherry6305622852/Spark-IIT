# ===============================
# Hate Speech Detection Project
# ===============================

# Import libraries
import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt
import seaborn as sns

# NLP & ML Libraries
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ===============================
# Step 1: Load Dataset
# ===============================
# You can download a sample dataset from: https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset
# Example: 'twitter_hate_speech.csv'

df = pd.read_csv("twitter_hate_speech.csv")  # replace with your dataset name
print("Data Loaded Successfully!")
print(df.head())

# Assuming dataset has columns: ['tweet', 'class']
# class: 0 - hate speech, 1 - offensive language, 2 - neither

# ===============================
# Step 2: Data Preprocessing
# ===============================

def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r'http\S+', '', text)  # remove URLs
    text = re.sub(r'@\w+', '', text)  # remove mentions
    text = re.sub(r'#\w+', '', text)  # remove hashtags
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)  # remove punctuation
    text = re.sub(r'\d+', '', text)  # remove numbers
    text = re.sub(r'\s+', ' ', text).strip()  # remove extra spaces
    return text

df['clean_tweet'] = df['tweet'].apply(clean_text)

print("\nCleaned Tweets Sample:")
print(df[['tweet', 'clean_tweet']].head())

# ===============================
# Step 3: Feature Extraction
# ===============================
vectorizer = CountVectorizer(stop_words='english', max_features=5000)
X = vectorizer.fit_transform(df['clean_tweet']).toarray()

y = df['class']

# Split data into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ===============================
# Step 4: Model Building
# ===============================
model = MultinomialNB()
model.fit(X_train, y_train)

# ===============================
# Step 5: Evaluation
# ===============================
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Hate Speech Detection")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ===============================
# Step 6: Test with Custom Input
# ===============================
sample_text = ["I hate you", "Have a wonderful day!", "You are so stupid!"]
sample_clean = [clean_text(t) for t in sample_text]
sample_vec = vectorizer.transform(sample_clean)
pred = model.predict(sample_vec)

print("\nCustom Predictions:")
for txt, label in zip(sample_text, pred):
    print(f"Text: '{txt}' --> Predicted Class: {label}")
