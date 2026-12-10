
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# 1. Load original IMDb dataset

df = pd.read_csv("imdb_data/IMDB Dataset.csv")

print("Dataset Shape:", df.shape)
print(df.head())

print("\nSentiment Distribution:")
print(df['sentiment'].value_counts())


# 2. Clean the reviews

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<br\s*/?>', ' ', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


df['clean_review'] = df['review'].apply(clean_text)


# 3. Split data into training and testing

X_train_text, X_test_text, y_train, y_test = train_test_split(
    df['clean_review'],
    df['sentiment'],
    test_size=0.2,
    random_state=42,
    stratify=df['sentiment']
)

print("\nTraining samples:", len(X_train_text))
print("Testing samples:", len(X_test_text))


# 4. Convert text into TF-IDF features

vectorizer = TfidfVectorizer(max_features=5000)

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

print("\nTraining Matrix:", X_train.shape)
print("Testing Matrix:", X_test.shape)


# 5. Train Multinomial Naive Bayes

model = MultinomialNB()

model.fit(X_train, y_train)


# 6. Predict sentiment

y_pred = model.predict(X_test)

probs = model.predict_proba(X_test)

confidence = probs.max(axis=1)


# 7. Create results dataframe

results = pd.DataFrame({
    'review': X_test_text,
    'actual': y_test,
    'predicted': y_pred,
    'confidence': confidence
})

# print("\nSample Predictions:")
# print(results.head())


# 8. Find False Positives

false_positives = results[
    (results['actual'] == 'negative') &
    (results['predicted'] == 'positive')
]

# print("\nFalse Positives:", false_positives.shape[0])
# print(false_positives.head())


# 9. Find False Negatives

false_negatives = results[
    (results['actual'] == 'positive') &
    (results['predicted'] == 'negative')
]

# print("\nFalse Negatives:", false_negatives.shape[0])
# print(false_negatives.head())


# 10. Evaluate model accuracy

print("\nAccuracy:", accuracy_score(y_test, y_pred))


# 11. Classification Report

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# 12. Confusion Matrix

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# 13. Display Top 3 Confident False Positives

# print("\n--- TOP 3 CONFIDENT FALSE POSITIVES ---")

# for idx, row in false_positives.sort_values(
#     by='confidence', ascending=False
# ).head(3).iterrows():

#     print(f"\nConfidence: {row['confidence']:.2f}")
#     print("Review:", row['review'])


# 14. Display Top 3 Confident False Negatives

# print("\n--- TOP 3 CONFIDENT FALSE NEGATIVES ---")

# for idx, row in false_negatives.sort_values(
#     by='confidence', ascending=False
# ).head(3).iterrows():

#     print(f"\nConfidence: {row['confidence']:.2f}")
#     print("Review:", row['review'])


# 15. Save prediction results

results.to_csv("binary_sentiment_results.csv", index=False)

print("\nResults saved successfully!")
