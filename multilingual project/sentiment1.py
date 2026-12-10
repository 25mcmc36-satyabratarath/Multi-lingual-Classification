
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


# 1. Load the updated three-label dataset

df = pd.read_csv("imdb_dataset_with_maybe_label.csv")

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


# 3. Split dataset into training and testing data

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


# 5. Train Multinomial Naive Bayes model

model = MultinomialNB()

model.fit(X_train, y_train)


# 6. Predict sentiment

y_pred = model.predict(X_test)

probs = model.predict_proba(X_test)

classes = model.classes_

confidence = probs.max(axis=1)

# print("\nModel Classes:", classes)


# 7. Apply confidence-based MAYBE prediction

threshold = 0.95

def label_with_maybe(prob_row):

    max_prob = prob_row.max()

    predicted_class = classes[prob_row.argmax()]

    if predicted_class == "maybe":
        return "maybe"

    if max_prob < threshold:
        return "maybe"

    return predicted_class


y_pred_with_maybe = [
    label_with_maybe(row) for row in probs
]


# 8. Create results dataframe

results = pd.DataFrame({
    'review': X_test_text,
    'actual': y_test,
    'predicted': y_pred,
    'predicted_with_maybe': y_pred_with_maybe,
    'confidence': confidence
})

# print("\nSample Predictions:")
# print(results.head())


# 9. Find False Positives and False Negatives

false_positives = results[
    (results['actual'] == 'negative') &
    (results['predicted'] == 'positive')
]

false_negatives = results[
    (results['actual'] == 'positive') &
    (results['predicted'] == 'negative')
]

# print("\nFalse Positives:", false_positives.shape[0])
# print(false_positives.head())

# print("\nFalse Negatives:", false_negatives.shape[0])
# print(false_negatives.head())


# 10. Find mistakes changed into MAYBE

false_positives_maybe = results[
    (results['actual'] == 'negative') &
    (results['predicted_with_maybe'] == 'maybe')
]

false_negatives_maybe = results[
    (results['actual'] == 'positive') &
    (results['predicted_with_maybe'] == 'maybe')
]

# print("\nNegative reviews now labelled MAYBE:",
#       false_positives_maybe.shape[0])

# print(false_positives_maybe.head())

# print("\nPositive reviews now labelled MAYBE:",
#       false_negatives_maybe.shape[0])

# print(false_negatives_maybe.head())


# 11. Evaluate normal three-class predictions

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=['negative', 'maybe', 'positive'],
    zero_division=0
))


# 12. Confusion Matrix

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=['negative', 'maybe', 'positive']
))


# 13. Distribution of predictions after confidence threshold

print("\nPredicted Sentiment Distribution:")
print(results['predicted_with_maybe'].value_counts())


# 14. Evaluate confident predictions only

confident_mask = results['predicted_with_maybe'] != 'maybe'

confident_results = results[confident_mask]

if len(confident_results) > 0:

    confident_accuracy = accuracy_score(
        confident_results['actual'],
        confident_results['predicted_with_maybe']
    )

    print("\nAccuracy on confident predictions only:",
          confident_accuracy)

else:
    print("\nNo confident predictions found.")

print("Number of confident predictions:",
      confident_results.shape[0])

print("Number of MAYBE predictions:",
      (results['predicted_with_maybe'] == 'maybe').sum())


# 15. Find confident mistakes

confident_errors = confident_results[
    confident_results['actual'] !=
    confident_results['predicted_with_maybe']
]

# print("\n-------------------------------")
# print("TOTAL CONFIDENT MISTAKES:",
#       confident_errors.shape[0])
# print("-------------------------------")


# 16. Confident False Positives and False Negatives

confident_false_positives = confident_errors[
    (confident_errors['actual'] == 'negative') &
    (confident_errors['predicted_with_maybe'] == 'positive')
]

confident_false_negatives = confident_errors[
    (confident_errors['actual'] == 'positive') &
    (confident_errors['predicted_with_maybe'] == 'negative')
]


# 17. Display Top 3 Confident False Positives

# print("\n--- TOP 3 CONFIDENT FALSE POSITIVES ---")

# for idx, row in confident_false_positives.sort_values(
#     by='confidence', ascending=False
# ).head(3).iterrows():

#     print(f"\nConfidence: {row['confidence']:.2f}")
#     print("Actual:", row['actual'])
#     print("Predicted:", row['predicted_with_maybe'])
#     print("Review:", row['review'])


# 18. Display Top 3 Confident False Negatives

# print("\n--- TOP 3 CONFIDENT FALSE NEGATIVES ---")

# for idx, row in confident_false_negatives.sort_values(
#     by='confidence', ascending=False
# ).head(3).iterrows():

#     print(f"\nConfidence: {row['confidence']:.2f}")
#     print("Actual:", row['actual'])
#     print("Predicted:", row['predicted_with_maybe'])
#     print("Review:", row['review'])


# 19. Save prediction results

results.to_csv("sentiment_analysis_results.csv", index=False)

print("\nResults saved successfully!")
