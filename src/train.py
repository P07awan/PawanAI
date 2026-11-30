
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

from model import PawanNet


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
EPOCHS = 8
BATCH_SIZE = 128
MAX_FEATURES = 5000
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)

print("Using device:", DEVICE)


# ==========================================
# 2. LOAD DATASET
# ==========================================

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

X_train_text = train_df["text"].fillna("").astype(str)
y_train = train_df["label"].to_numpy()

X_val_text = val_df["text"].fillna("").astype(str)
y_val = val_df["label"].to_numpy()

X_test_text = test_df["text"].fillna("").astype(str)
y_test = test_df["label"].to_numpy()

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Test samples:", len(test_df))


# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

vectorizer = TfidfVectorizer(
    max_features=MAX_FEATURES,
    ngram_range=(1, 2),
    min_df=2
)

X_train = vectorizer.fit_transform(X_train_text)
X_val = vectorizer.transform(X_val_text)
X_test = vectorizer.transform(X_test_text)

print("Vocabulary size:", len(vectorizer.vocabulary_))


# ==========================================
# 4. CREATE NEURAL NETWORK
# ==========================================

model = PawanNet(
    input_size=X_train.shape[1],
    num_classes=3
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 5. TRAINING
# ==========================================

best_val_accuracy = 0.0
best_state = None

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    model.train()

    indices = np.random.permutation(X_train.shape[0])
    total_loss = 0.0
    batches = 0

    # Mini-batch training
    for start in range(0, len(indices), BATCH_SIZE):

        batch_indices = indices[start:start + BATCH_SIZE]

        xb = torch.tensor(
            X_train[batch_indices].toarray(),
            dtype=torch.float32,
            device=DEVICE
        )

        yb = torch.tensor(
            y_train[batch_indices],
            dtype=torch.long,
            device=DEVICE
        )

        optimizer.zero_grad()

        logits = model(xb)
        loss = criterion(logits, yb)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batches += 1

    avg_loss = total_loss / batches


    # ======================================
    # 6. VALIDATION
    # ======================================

    model.eval()
    val_predictions = []

    with torch.no_grad():

        for start in range(0, X_val.shape[0], BATCH_SIZE):

            xb = torch.tensor(
                X_val[start:start + BATCH_SIZE].toarray(),
                dtype=torch.float32,
                device=DEVICE
            )

            logits = model(xb)
            preds = torch.argmax(logits, dim=1)

            val_predictions.extend(preds.cpu().numpy())

    val_accuracy = accuracy_score(
        y_val,
        val_predictions
    )


    # ======================================
    # 7. SAVE BEST MODEL
    # ======================================

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        print("  -> Best model updated!")


    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {avg_loss:.4f} | "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )


# ==========================================
# 8. RESTORE BEST MODEL
# ==========================================

if best_state is None:
    raise RuntimeError("Training failed: no model checkpoint was saved.")

model.load_state_dict(best_state)
model.to(DEVICE)
model.eval()

print("\nBest Validation Accuracy:", round(best_val_accuracy, 4))


# ==========================================
# 9. TEST ON UNSEEN DATA
# ==========================================

test_predictions = []

with torch.no_grad():

    for start in range(0, X_test.shape[0], BATCH_SIZE):

        xb = torch.tensor(
            X_test[start:start + BATCH_SIZE].toarray(),
            dtype=torch.float32,
            device=DEVICE
        )

        logits = model(xb)
        preds = torch.argmax(logits, dim=1)

        test_predictions.extend(preds.cpu().numpy())


test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print("\n" + "=" * 45)
print("FINAL TEST RESULTS")
print("=" * 45)

print(f"Best Validation Accuracy: {best_val_accuracy:.4f}")
print(f"Test Accuracy:           {test_accuracy:.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        test_predictions,
        labels=[0, 1, 2],
        target_names=["Negative", "Neutral", "Positive"],
        zero_division=0
    )
)


# ==========================================
# 10. SAVE MODEL & VECTORIZER
# ==========================================

model_path = MODEL_DIR / "pawan_net.pth"
vectorizer_path = MODEL_DIR / "tfidf_vectorizer.joblib"

torch.save(
    model.state_dict(),
    model_path
)

dump(
    vectorizer,
    vectorizer_path
)

print("\n" + "=" * 45)
print("TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 45)

print("Model saved:", model_path)
print("Vectorizer saved:", vectorizer_path)
