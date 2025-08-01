import pickle

# Load saved model and vectorizer
with open("models/svm_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Input text
text = "This is absolutely amazing!"

# Minimal cleaning
cleaned = ' '.join([w for w in text.lower().split() if w not in [
    "i", "me", "my", "is", "am", "are", "the", "this", "that", "it", "and", "a", "an"
]])
vec = vectorizer.transform([cleaned])

# Predict
pred = model.predict(vec)
print("Sentiment:", pred[0])
