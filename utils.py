# utils.py

import re
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download only if not already present (optional)
import nltk
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

stemmer = PorterStemmer()

def clean_text(text):
    text = text.lower()  # Lowercase
    text = re.sub(r"http\S+|www\S+", "", text)  # Remove URLs
    text = re.sub(r"@\w+|#\w+", "", text)       # Remove mentions/hashtags
    text = re.sub(r"[^a-zA-Z\s]", "", text)     # Remove special characters and digits
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)
