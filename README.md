# Explainable Fake News / Misinformation Detection System

**NorthCap University — B.Tech Semester 7 — NLP Project**

---

## Project Overview

This project builds an end-to-end NLP system that takes a news headline or short article as input and predicts whether it resembles **FAKE** or **REAL** news, along with a visual explanation of which words influenced the prediction.

The system demonstrates:
- **Traditional NLP:** TF-IDF vectorisation + Logistic Regression
- **Modern NLP:** Fine-tuned DistilBERT transformer
- **Explainable AI:** LIME (Local Interpretable Model-agnostic Explanations)
- **Frontend:** Streamlit web interface

> ⚠️ **Disclaimer:** This system predicts text patterns from training data. It does not independently verify facts. A "REAL" prediction does not confirm accuracy. A "FAKE" prediction does not prove falsehood.

---

## Features

- Binary classification: FAKE / REAL
- Confidence score (probability)
- LIME word-level explanations with colour-highlighted text
- Side-by-side model comparison (TF-IDF + LR vs DistilBERT)
- Classroom Demo Mode with predefined examples
- Fully offline after initial setup
- Professional project structure

---

## Architecture

```
User Input (Streamlit)
        │
        ▼
  Input Validation
        │
        ├──────────────────────────┐
        ▼                          ▼
 Text Cleaning              Raw Text
 (lowercase, remove          (DistilBERT
  URLs, stopwords)           tokenizer)
        │                          │
        ▼                          ▼
 TF-IDF Vectorizer       DistilBERT Encoder
        │                          │
        ▼                          ▼
 Logistic Regression     Classification Head
        │                          │
        └──────────┬───────────────┘
                   ▼
            Prediction + Confidence
                   │
                   ▼
            LIME Explainer
                   │
                   ▼
        Word Contributions + Highlighted Text
```

---

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.10 / 3.11 |
| Baseline model | scikit-learn (TF-IDF + LogisticRegression) |
| Advanced model | HuggingFace Transformers (DistilBERT) |
| Deep learning framework | PyTorch |
| Explainability | LIME |
| Frontend | Streamlit |
| Data | WELFake dataset (CC BY 4.0) |
| Serialisation | joblib (baseline), HuggingFace save_pretrained (DistilBERT) |
| Configuration | YAML (configs/config.yaml) |
| Testing | pytest |

---

## Dataset

**WELFake** — Word Embedding over Linguistic Features for Fake News Detection

| Property | Value |
|---|---|
| Source | Hugging Face: `davanstrien/WELFake` |
| License | CC BY 4.0 |
| Total samples | 72,134 articles |
| Real news | 35,028 (48.6%) |
| Fake news | 37,106 (51.4%) |
| Download | **Automatic** (via `datasets` library) |
| Size | ~180 MB |

Training uses a **16,000-sample stratified subset** to keep training fast on a laptop.
DistilBERT fine-tuning uses an **8,000-sample subset**.

---

## Installation

### Requirements

- Python **3.10** or **3.11** (recommended: 3.11)
- 8+ GB RAM
- ~2 GB free disk space
- Internet connection (for initial data/model download only)

### Step 1 — Create a virtual environment

```bash
python -m venv .venv
```

### Step 2 — Activate the environment

**Windows (PowerShell):**
```bash
.venv\Scripts\activate
```

**Windows (Command Prompt):**
```bash
.venv\Scripts\activate.bat
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> On Windows, if PyTorch installation is slow, you can install the CPU-only version directly:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

---

## Environment Setup

Copy the example environment file:

```bash
copy .env.example .env
```

No secrets are required. The `.env` file is optional — defaults work out of the box.

---

## Dataset Setup

Download all datasets automatically:

```bash
python scripts/download_data.py
```

This will:
- Download WELFake (~180 MB) from Hugging Face
- Download LIAR (~2.5 MB) from Hugging Face
- Download NLTK stopwords
- Save files to `data/raw/`

Then prepare and split the data:

```bash
python scripts/prepare_data.py
```

This will:
- Clean and validate the data
- Split into train / validation / test sets (80/10/10)
- Save to `data/processed/`

---

## Training

### Train the baseline model (~30-60 seconds)

```bash
python scripts/train_baseline.py
```

Outputs:
- `artifacts/models/baseline_lr.joblib`
- `artifacts/vectorizers/tfidf_vectorizer.joblib`
- `artifacts/metrics/baseline_metrics.json`

### Train DistilBERT (~25-45 min on CPU, ~5 min on GPU)

```bash
python scripts/train_distilbert.py
```

Outputs:
- `artifacts/models/distilbert_finetuned/` (complete model directory)
- `artifacts/metrics/distilbert_metrics.json`

> GPU is used automatically if CUDA is available. No configuration needed.

---

## Evaluation

Generate comparison plots and report:

```bash
python scripts/evaluate.py
```

Outputs:
- `artifacts/metrics/model_comparison.json`
- `artifacts/metrics/confusion_matrices.png`
- `artifacts/metrics/metrics_comparison.png`

---

## Running the Application

```bash
streamlit run frontend/app.py
```

Open your browser at `http://localhost:8501`

---

## Using the Application

### Detection Page
1. Select a model in the sidebar (TF-IDF + LR or DistilBERT)
2. Enter a news headline or article in the text box
3. Click **Analyze**
4. View: Prediction, Confidence, Highlighted explanation

### Demo Mode
1. Navigate to **Demo Mode** in the sidebar
2. Select a demonstration example from the dropdown
3. Click **Run Model on This Example**
4. The actual trained model runs on the example in real time

### Evaluation Page
View saved accuracy, F1, confusion matrices, and model comparison charts.

### Model Info Page
Educational explanations of TF-IDF, DistilBERT, LIME, and the dataset.

---

## Explainability

The system uses **LIME** (Local Interpretable Model-agnostic Explanations):

1. LIME creates ~500 perturbed versions of your input by randomly masking words
2. It queries the model for each perturbed version
3. It fits a local linear model to find which words matter most
4. Words are highlighted: 🟢 green = toward REAL, 🔴 red = toward FAKE

**Important:** LIME explanations show model attention patterns, not factual verification.

---

## Demo Mode

Demo Mode provides 6 pre-built classroom examples (3 FAKE, 3 REAL) across different categories: policy, health, science, economics, politics, entertainment.

The examples run through the **actual trained ML model** — predictions are live, not scripted. The expected label is shown alongside the model's prediction. If they differ, that becomes a teaching opportunity about model limitations.

Demo examples are stored in `demo_examples/demo_cases.json` and can be edited.

---

## Testing

Run all tests:

```bash
pytest
```

Run with coverage:

```bash
pytest --cov=backend --cov-report=term-missing
```

Tests cover:
- Text preprocessing pipeline
- Baseline model training and inference
- Input validation and edge cases
- Demo example file integrity
- Predictor error handling

---

## Folder Structure

```
NlpProject/
├── backend/                    # All ML and processing logic
│   ├── preprocessing/          # Text cleaning pipeline
│   ├── models/                 # Baseline + DistilBERT model classes
│   ├── training/               # Training utilities
│   ├── inference/              # Unified predictor interface
│   ├── explainability/         # LIME explainer
│   ├── evaluation/             # Metrics and reporting
│   └── utils/                  # Config, logging, helpers
├── frontend/                   # Streamlit application
│   ├── app.py                  # Main entry point
│   ├── components/             # Reusable UI components
│   └── pages/                  # Individual page modules
├── data/
│   ├── raw/                    # Downloaded raw datasets
│   └── processed/              # Cleaned, split CSVs
├── scripts/                    # Runnable pipeline scripts
├── tests/                      # pytest test suite
├── configs/config.yaml         # All hyperparameters and settings
├── demo_examples/demo_cases.json  # Classroom demo examples
├── artifacts/
│   ├── models/                 # Trained model files
│   ├── vectorizers/            # TF-IDF vectorizer
│   ├── metrics/                # Evaluation JSON + plots
│   └── explanations/           # Saved explanation outputs
├── logs/                       # Application logs
├── .env.example                # Environment variable template
├── .gitignore                  # Git exclusion rules
└── requirements.txt            # Python dependencies
```

---

## Security

- No API keys or secrets in code
- `.env` is in `.gitignore` — never committed
- Large dataset and model files are excluded from Git
- User input validated (max 5,000 characters, type checking)
- No `eval()`, no `exec()`, no shell injection
- Safe model serialisation (joblib for sklearn, HuggingFace format for transformers)

---

## Limitations

1. English-language only
2. Training data from ~2018 — may not detect modern misinformation
3. Domain-specific (mostly political/world news)
4. Cannot verify facts — only matches patterns
5. Short texts may give low-confidence predictions
6. LIME explanations are local approximations

---

## Reproducibility

| Setting | Value |
|---|---|
| Random seed | 42 |
| Python | 3.10 or 3.11 |
| Dataset | WELFake via davanstrien/WELFake on Hugging Face |
| Base model | distilbert-base-uncased |
| Train split | 80% (stratified) |
| Val split | 10% |
| Test split | 10% |

All hyperparameters are in `configs/config.yaml`.

---

## Cloning on Another Machine

```bash
# 1. Clone the repository
git clone <repo-url>
cd NlpProject

# 2. Create environment
python -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download data (automatic)
python scripts/download_data.py
python scripts/prepare_data.py

# 5. Train models
python scripts/train_baseline.py
python scripts/train_distilbert.py

# 6. Run app
streamlit run frontend/app.py
```

---

## Project Information

**Course:** Natural Language Processing (Semester 7)  
**Institution:** NorthCap University, Gurugram  
**Academic Year:** 2024–25
