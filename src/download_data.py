
from datasets import load_dataset
import pandas as pd
from pathlib import Path

# Project root (PawanAI)
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

# Load sentiment dataset from a namespaced Hugging Face mirror
print("Downloading sentiment dataset...")

dataset = load_dataset("Wosqa/tweet_eval", "sentiment")

label_map = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

for split in ["train", "validation", "test"]:
    df = pd.DataFrame(dataset[split])
    df["label_name"] = df["label"].map(label_map)

    output_path = DATA_DIR / f"{split}.csv"
    df.to_csv(output_path, index=False)

    print(f"Saved {split}: {len(df)} rows")

print("\nDataset downloaded successfully!")
