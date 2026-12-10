import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Loading data...")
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

vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

print(f"Training data shape (Vocabulary size): {X_train.shape}")


model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
total_negatives = tn + fp
total_positives = fn + tp

print("")
print("       LOGISTIC REGRESSION PERFORMANCE       ")
print("")
print(f"True, Unfiltered Accuracy: {accuracy_score(y_test, y_pred):.4f}")

print("\n--- Error Breakdown ---")
print(f"Total Actual Negative Reviews: {total_negatives}")
print(f"  -> False Positives (Guessed Positive): {fp} ({(fp/total_negatives)*100:.1f}%)")

print(f"\nTotal Actual Positive Reviews: {total_positives}")
print(f"  -> False Negatives (Guessed Negative): {fn} ({(fn/total_positives)*100:.1f}%)")

print("\n--- Detailed Classification Report ---")
print(classification_report(y_test, y_pred))
