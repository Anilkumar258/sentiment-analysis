import pickle
import re
import string

# ✅ Load model
with open("models/svm_model.pkl", "rb") as f:
    model = pickle.load(f)

# ✅ Load vectorizer
with open("models/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# ✅ Minimal stop words list
stop_words = set(["i", "me", "my", "is", "am", "are", "the", "this", "that", "it", "and", "a", "an"])

# ✅ Clean text function (matches training logic)
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)       # Remove URLs
    text = re.sub(r"@\w+|#\w+", "", text)             # Remove mentions/hashtags
    text = re.sub(r"[^\w\s]", "", text)               # Remove special characters
    text = ''.join([c for c in text if c not in string.punctuation])
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

# ✅ Input text
text = "I love this product! It's really good."

# ✅ Preprocess and predict
cleaned = clean_text(text)
vector = vectorizer.transform([cleaned])
prediction = model.predict(vector)

# ✅ Output
print("📄 Original Text:", text)
print("🧹 Cleaned Text:", cleaned)
print("🎯 Predicted Sentiment:", prediction[0])
