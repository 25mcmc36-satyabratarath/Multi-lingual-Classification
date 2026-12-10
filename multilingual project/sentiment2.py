import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("imdb_data/IMDB Dataset.csv")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<br\s*/?>', ' ', text)  
    text = re.sub(r'[^a-z\s]', '', text)    
    text = re.sub(r'\s+', ' ', text).strip() 
    return text

df['clean_review'] = df['review'].apply(clean_text)

X_train_text, X_test_text, y_train, y_test = train_test_split(
    df['clean_review'], df['sentiment'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

print(f"Training data shape (Features include pairs of words): {X_train.shape}")

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


true_accuracy = accuracy_score(y_test, y_pred)

print("\n--- EVALUATION RESULTS ---")
print(f"True, Unfiltered Accuracy: {true_accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
