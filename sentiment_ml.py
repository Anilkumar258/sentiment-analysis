# sentiment_ml.py

import pandas as pd
import re
import string
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# ✅ Hardcoded stopwords
stop_words = set([
    "i", "me", "my", "myself", "we", "our", "you", "your", "yours", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their", "what", "which", "who", "whom",
    "this", "that", "am", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "but", "if", "or", "because", "as", "until",
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here",
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "can", "will", "just"
])

# ✅ Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)         # remove URLs
    text = re.sub(r"@\w+|#\w+", "", text)              # remove mentions and hashtags
    text = ''.join([c for c in text if c not in string.punctuation])  # remove punctuations
    text = ' '.join([word for word in text.split() if word not in stop_words])  # remove stopwords
    return text

# ✅ Load dataset
df = pd.read_csv("data/tweets.csv")
df["clean"] = df["text"].apply(clean_text)

# ✅ TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=500)
X = vectorizer.fit_transform(df["clean"])
y = df["sentiment"]

# ✅ Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ Train SVM
svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)
print("✅ SVM Trained")
print(classification_report(y_test, svm_model.predict(X_test)))

# ✅ Train Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
print("✅ Random Forest Trained")
print(classification_report(y_test, rf_model.predict(X_test)))

# ✅ Save models and vectorizer
os.makedirs("models", exist_ok=True)

with open("models/svm_model.pkl", "wb") as f:
    pickle.dump(svm_model, f)

with open("models/rf_model.pkl", "wb") as f:
    pickle.dump(rf_model, f)

with open("models/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ All models and vectorizer saved in models/ directory.")
