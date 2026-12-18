# Next-Word Prediction with LSTM (Shakespeare's *Hamlet*)

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://predictnextworde.streamlit.app/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

A production-structured LSTM language modeling application trained on Shakespeare's *Hamlet* to predict top-K next words with probabilities and generate multi-word continuations.

**Live Demo:** https://predictnextworde.streamlit.app/

---

## Features

- **Top-K Next-Word Suggestions:** View ranked candidate words with probability bar charts and tables.
- **Multi-Word Text Generator:** Autoregressive generation (1–25 words) with greedy mode or temperature-scaled sampling.
- **Cached Loading & O(1) Lookup:** `@st.cache_resource` loads the 16 MB LSTM once per session, and `index_word` lookup replaces the original O(V) loop.
- **Sample Hamlet Prompts:** One-click starter phrases in the sidebar.
- **Input Validation:** Clean handling for empty input or out-of-vocabulary phrases.
- **Safe Retraining Pipeline:** `src/train.py` uses `sparse_categorical_crossentropy`, `EarlyStopping`, native `.keras`, and JSON tokenizer (`tokenizer.json`).

---

## Architecture & Corpus

- **Corpus:** `data/hamlet.txt` (Shakespeare's *Hamlet*, NLTK Gutenberg)
- **Vocabulary:** **4,817** words (`4,818` classes including padding index `0`)
- **Context Window:** **13** preceding words (`max_sequence_len = 14`)
- **Model:** `Embedding(4818, 100)` → `LSTM(150)` → `Dropout(0.2)` → `Dense(4818, softmax)`
- **Honest Note on Legacy Model:** The shipped `artifacts/next_word.h5` was trained for 200 epochs without `EarlyStopping` in the original notebook (train accuracy `~83.9%`, val accuracy `~6.0%`, `val_loss: 13.80` — heavily overfit). Run `python -m src.train` to retrain with `EarlyStopping` and save `artifacts/next_word.keras` + `artifacts/tokenizer.json`.

---

## Project Structure

```text
Predict-Next-Word/
├── app.py                   # Streamlit web application
├── src/
│   ├── __init__.py
│   ├── predict.py           # Loader, O(1) top-k predictor & text generator
│   └── train.py             # Reproducible training with EarlyStopping
├── tests/
│   └── test_predict.py      # Unit tests for pure-Python helpers
├── artifacts/
│   ├── next_word.h5         # Shipped legacy LSTM model (16 MB)
│   └── tokenizer.pickle     # Shipped fitted Keras Tokenizer
├── data/
│   └── hamlet.txt           # Shakespeare's Hamlet corpus
├── notebooks/
│   └── training.ipynb       # Original exploration notebook (paths fixed)
├── requirements.txt         # Clean pinned runtime dependencies
├── requirements-dev.txt     # Training, notebook & test dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/SHAxSOURAV/Predict-Next-Word.git
cd Predict-Next-Word

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

---

## Retraining & Tests

```bash
pip install -r requirements-dev.txt
python -m src.train --epochs 60 --batch-size 64
pytest
```

Once retrained, `app.py` automatically detects and loads `artifacts/next_word.keras` + `artifacts/tokenizer.json`.

---

## Security & Notes

- Removed leftover `.vscode/` malware-kit configs and purged legacy malware commits from Git history.
- Removed invalid `sequence` entry from `requirements.txt`.
- Only load `.pickle` / `.h5` artifacts from trusted sources.

## License

Licensed under the [GNU General Public License v3.0](LICENSE).
