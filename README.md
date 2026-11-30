# PawanAI – Tweet Sentiment Classifier

PawanAI labels short texts such as tweets as **Negative**, **Neutral** or **Positive**.
It turns text into TF-IDF features and classifies them with a small PyTorch neural network, **PawanNet**.
You can use it from a web interface, a JSON API or an interactive command line.

## Features

- Three-class sentiment classification trained on the TweetEval sentiment dataset
- Web interface for single sentences and batch analysis, with a per-class score breakdown and a list of recent results
- REST API built with FastAPI, with interactive docs at `/docs`
- Command-line chat mode for quick checks
- Runs on CPU; uses CUDA automatically when a GPU is available

## Project structure

```
PawanAI/
├── data/                     # Dataset CSVs (created by download_data.py)
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── models/                   # Trained artifacts (created by train.py)
│   ├── pawan_net.pth         # PawanNet weights
│   └── tfidf_vectorizer.joblib
├── src/
│   ├── download_data.py      # Downloads TweetEval sentiment and writes data/*.csv
│   ├── model.py              # PawanNet model definition
│   ├── train.py              # Trains the model and saves the artifacts
│   ├── predict.py            # Loads the model; predict_sentiment() and CLI chat
│   └── app.py                # FastAPI server for the web interface and API
├── web/
│   └── index.html            # Web interface (single page, no build step)
└── requirements.txt
```

## How it works

1. **Data**: `download_data.py` loads the `sentiment` subset of TweetEval from Hugging Face
   (labels `0 = negative`, `1 = neutral`, `2 = positive`) and saves the train, validation and test splits as CSV.
2. **Features**: a `TfidfVectorizer` (up to 5,000 features, unigrams and bigrams, `min_df=2`) is fitted on the training split only.
3. **Model**: PawanNet is a feed-forward network:

   ```
   Input (TF-IDF, 5000) → Linear 256 → ReLU → Dropout 0.3
                        → Linear 64  → ReLU → Dropout 0.2
                        → Linear 3   (logits)
   ```

4. **Training**: Adam (lr `0.001`), cross-entropy loss, batch size 128, 8 epochs, seed 42.
   The checkpoint with the best validation accuracy is kept and then evaluated on the test split.
5. **Inference**: text → TF-IDF → PawanNet → softmax. The class with the highest probability is the prediction,
   and its probability is reported as the confidence.

## Setup

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Usage

The trained model is already in `models/`. To run the app, skip to step 3.

### 1. Download the data

```powershell
python src/download_data.py
```

### 2. Train the model

```powershell
python src/train.py
```

This prints training loss and validation accuracy for each epoch, then the test accuracy and a classification report.
It overwrites `models/pawan_net.pth` and `models/tfidf_vectorizer.joblib`.

### 3. Start the web interface

```powershell
python src/app.py
```

Open <http://127.0.0.1:8000> in your browser.

- **Single** tab: type a sentence and press **Analyze** (or Ctrl + Enter) to see the label, the confidence and the score for each class.
- **Batch** tab: paste up to 100 sentences, one per line, to get a table of results and a count per label.
- **Recent** keeps your last 20 results in the browser.

For development with auto-reload:

```powershell
uvicorn app:app --app-dir src --reload
```

### 4. Use the command line instead

```powershell
python src/predict.py
```

```
Enter a sentence (or type exit): I love this!

--- PawanAI Prediction ---
Sentiment: Positive
Model score: 91.37%
```

Type `exit`, `quit` or `stop` to leave.

## API

Interactive documentation is available at <http://127.0.0.1:8000/docs> while the server is running.

| Method | Endpoint             | Body                          | Description                     |
|--------|----------------------|-------------------------------|---------------------------------|
| GET    | `/api/health`        |                               | Server status, device and labels |
| POST   | `/api/predict`       | `{"text": "..."}`             | Classify one text (max 2,000 characters) |
| POST   | `/api/predict/batch` | `{"texts": ["...", "..."]}`   | Classify up to 100 texts        |

Example:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/predict -ContentType "application/json" -Body '{"text": "Worst service ever"}'
```

Response:

```json
{
  "text": "Worst service ever",
  "sentiment": "Negative",
  "confidence": 94.12,
  "scores": { "Negative": 94.12, "Neutral": 5.11, "Positive": 0.77 }
}
```

All scores are percentages. Empty text returns `400`.

### Use from Python

```python
import sys
sys.path.append("src")

from predict import predict_sentiment

print(predict_sentiment("This movie was fantastic"))
# {'sentiment': 'Positive', 'confidence': 88.4, 'scores': {...}}
```

## Limitations

- TF-IDF ignores word order beyond bigrams, so sarcasm and negation spread across a sentence are often misread.
- The model was trained on English tweets and is less reliable on long or formal text and on other languages.
- Words that are not in the training vocabulary are ignored.

## Dataset

TweetEval sentiment: Barbieri et al., *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification*, Findings of EMNLP 2020.
