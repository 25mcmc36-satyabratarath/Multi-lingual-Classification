import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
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
# Using 10,000 features keeps the neural network memory-friendly and faster
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# 5. Train the Multi-Layer Perceptron (Neural Network)
# hidden_layer_sizes=(64,) creates 1 hidden layer with 64 neurons
# early_stopping=True automatically stops training once accuracy peaks so it doesn't overfit
print("Training Neural Network (MLP)... Please wait 1-2 minutes...")
mlp_model = MLPClassifier(
    hidden_layer_sizes=(64,), 
    max_iter=15, 
    early_stopping=True, 
    random_state=42,
    verbose=True  # Prints progress after each training loop!
)
mlp_model.fit(X_train, y_train)

# 6. Make predictions on the test set
y_pred = mlp_model.predict(X_test)

# 7. Calculate Error Breakdown
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print("\n==========================================")
print("    NEURAL NETWORK (MLP) PERFORMANCE      ")
print("==========================================")
print(f"True, Unfiltered Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"False Positives (Wrongly guessed Positive): {fp} out of {tn + fp}")
print(f"False Negatives (Wrongly guessed Negative): {fn} out of {fn + tp}")
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))
