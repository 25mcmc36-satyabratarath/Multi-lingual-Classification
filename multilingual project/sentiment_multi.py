import time
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

# 1. Load your merged dataset
#df = pd.read_csv("combined_hate_speech_dataset.csv")
df = pd.read_csv("dataset_100k_text_label.csv")
# # Clean any accidental nulls and ensure proper types
# df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
X = df["text"].astype(str)


# Print column names so you can see the exact header
print("Columns in CSV:", df.columns.tolist())

# Replace 'YOUR_LABEL_COLUMN' with the actual name (e.g., 'sentiment' or 'target')
# Or if your CSV has two label columns (col index 1 and col index 3), pick one by index:
df = df.rename(columns={df.columns[1]: "label"})

df = df.dropna(subset=["text", "label"]).reset_index(drop=True)

y = df["label"].astype(int)

print(f"Total rows loaded: {len(df)}")
print("Class distribution:\n", y.value_counts(), "\n")

# 2. Train / Test Split (80% Train, 20% Test, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Helper function to train, time, and print metrics
def evaluate_model(name, model, X_tr, X_te):
    print(f"--- Training {name} ---")
    start = time.time()
    model.fit(X_tr, y_train)
    train_time = round(time.time() - start, 2)

    preds = model.predict(X_te)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")

    print(f"Time: {train_time}s | Accuracy: {acc:.4f} | Macro F1: {f1:.4f}")
    print(classification_report(y_test, preds))
    print("=" * 55 + "\n")

# ==============================================================================
# MODEL 1: SVM (LinearSVC) with UNIGRAM TF-IDF (ngram_range=(1, 1))
# ==============================================================================
tfidf_unigram = TfidfVectorizer(
    ngram_range=(1, 1),
    max_features=30000,
    sublinear_tf=True,
)
X_train_uni = tfidf_unigram.fit_transform(X_train)
X_test_uni = tfidf_unigram.transform(X_test)

svm_unigram = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
evaluate_model("SVM (LinearSVC) - Unigram", svm_unigram, X_train_uni, X_test_uni)

# ==============================================================================
# MODEL 2: SVM (LinearSVC) with BIGRAM TF-IDF (ngram_range=(1, 2))
# ==============================================================================
# Note: Change ngram_range to (2, 2) if you want strictly pure bigrams only
tfidf_bigram = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=50000,
    sublinear_tf=True,
)
X_train_bi = tfidf_bigram.fit_transform(X_train)
X_test_bi = tfidf_bigram.transform(X_test)

svm_bigram = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
evaluate_model("SVM (LinearSVC) - Bigram", svm_bigram, X_train_bi, X_test_bi)

# ==============================================================================
# MODEL 3: MLP (Multi-Layer Perceptron) with TF-IDF
# ==============================================================================
# Capping max_features=15000 keeps MLP memory usage low and speeds up convergence
tfidf_mlp = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=15000,
    sublinear_tf=True,
)
X_train_mlp = tfidf_mlp.fit_transform(X_train)
X_test_mlp = tfidf_mlp.transform(X_test)

mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    alpha=1e-4,
    batch_size=256,
    max_iter=10,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=42,
    verbose=True,
)
evaluate_model("MLP Classifier", mlp, X_train_mlp, X_test_mlp)
