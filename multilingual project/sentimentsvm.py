import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the dataset
print("Loading IMDB dataset...")
df = pd.read_csv("imdb_data/IMDB Dataset.csv")

# 2. Clean the text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<br\s*/?>', ' ', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_review'] = df['review'].apply(clean_text)

# 3. Split into Train (80%) and Test (20%) sets
X_train_text, X_test_text, y_train, y_test = train_test_split(
    df['clean_review'], df['sentiment'], test_size=0.2, random_state=42
)

# 4. Vectorize using Unigrams + Bigrams
vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# 5. Train the Support Vector Machine (SVM) Model
print("Training SVM model...")
svm_model = LinearSVC(random_state=42)
svm_model.fit(X_train, y_train)

# 6. Make predictions on the test set
y_pred = svm_model.predict(X_test)

# 7. Calculate Error Breakdown
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print("\n==========================================")
print("         SVM MODEL PERFORMANCE            ")
print("==========================================")
print(f"True, Unfiltered Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"False Positives (Wrongly guessed Positive): {fp} out of {tn + fp}")
print(f"False Negatives (Wrongly guessed Negative): {fn} out of {fn + tp}")
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))
