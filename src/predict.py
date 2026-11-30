
import torch
from pathlib import Path
from joblib import load

from model import PawanNet


# ==========================================
# 1. PATHS & CONFIG
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

MODEL_PATH = MODEL_DIR / "pawan_net.pth"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

vectorizer = load(VECTORIZER_PATH)

input_size = len(vectorizer.vocabulary_)

model = PawanNet(
    input_size=input_size,
    num_classes=3
).to(DEVICE)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()



# ==========================================
# 3. PREDICTION FUNCTION
# ==========================================

def predict_sentiment(text):

    if not text.strip():
        return None

    # Convert text into TF-IDF features
    features = vectorizer.transform([text])

    # Convert to PyTorch tensor
    x = torch.tensor(
        features.toarray(),
        dtype=torch.float32,
        device=DEVICE
    )

    # Prediction
    with torch.no_grad():
        logits = model(x)
        probabilities = torch.softmax(logits, dim=1)[0]

        predicted_class = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class].item() * 100

    return {
        "sentiment": LABELS[predicted_class],
        "confidence": confidence,
        # Score for every class, in percent (used by the web interface)
        "scores": {
            LABELS[i]: probabilities[i].item() * 100
            for i in range(len(LABELS))
        }
    }


# ==========================================
# 4. INTERACTIVE CHAT LOOP
# ==========================================

def main():

    print("=" * 40)
    print("          PAWANAI SENTIMENT AI")
    print("=" * 40)
    print("Model loaded successfully!")
    print("Device:", DEVICE)

    while True:

        text = input("\nEnter a sentence (or type exit): ")

        if text.lower().strip() in ["exit", "quit", "stop"]:
            print("PawanAI shutting down. Goodbye!")
            break

        result = predict_sentiment(text)

        if result is None:
            print("Please enter some text.")
            continue

        print("\n--- PawanAI Prediction ---")
        print("Sentiment:", result["sentiment"])
        print(f"Model score: {result['confidence']:.2f}%")


if __name__ == "__main__":
    main()
