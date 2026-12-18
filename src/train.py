"""Reproducible training script for the Hamlet Next-Word LSTM model.

Improvements over the original notebook:
- Uses ``sparse_categorical_crossentropy`` (avoids huge one-hot matrix in RAM).
- Adds ``EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)``
  to prevent the severe overfitting seen at epoch 200 in the original notebook.
- Saves safe artifacts: ``artifacts/next_word.keras``, ``artifacts/tokenizer.json``,
  and ``artifacts/metrics.json`` (no unsafe pickle needed for retrained models).

Usage:
    python -m src.train
    python -m src.train --epochs 60 --batch-size 64
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from src.predict import ARTIFACTS_DIR, PROJECT_ROOT

DEFAULT_CORPUS = PROJECT_ROOT / "data" / "hamlet.txt"


def build_sequences(text: str, tokenizer):
    """Build padded n-gram input/target arrays from lowercase text."""
    import numpy as np
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    input_sequences: list[list[int]] = []
    for line in text.splitlines():
        token_list = tokenizer.texts_to_sequences([line])[0]
        for i in range(1, len(token_list)):
            input_sequences.append(token_list[: i + 1])

    max_sequence_len = max(len(seq) for seq in input_sequences)
    padded = np.array(
        pad_sequences(input_sequences, maxlen=max_sequence_len, padding="pre"),
        dtype=np.int32,
    )
    return padded[:, :-1], padded[:, -1], max_sequence_len


def train(
    corpus_path: Path = DEFAULT_CORPUS,
    artifacts_dir: Path = ARTIFACTS_DIR,
    epochs: int = 60,
    batch_size: int = 64,
    embedding_dim: int = 100,
    lstm_units: int = 150,
    random_state: int = 42,
) -> dict:
    """Train, evaluate, and save the LSTM next-word model and JSON tokenizer."""
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding, Input
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.preprocessing.text import Tokenizer

    corpus_path = Path(corpus_path)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    text = corpus_path.read_text(encoding="utf-8", errors="replace").lower()
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([text])
    total_words = len(tokenizer.word_index) + 1

    X, y, max_sequence_len = build_sequences(text, tokenizer)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = Sequential(
        [
            Input(shape=(max_sequence_len - 1,)),
            Embedding(total_words, embedding_dim),
            LSTM(lstm_units),
            Dropout(0.2),
            Dense(total_words, activation="softmax"),
        ]
    )
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    metrics = {
        "model_format": "keras",
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "vocab_size": int(len(tokenizer.word_index)),
        "max_sequence_len": int(max_sequence_len),
        "total_sequences": int(len(X)),
        "epochs_run": int(len(history.history["loss"])),
        "best_val_loss": round(float(val_loss), 4),
        "best_val_accuracy": round(float(val_acc), 4),
    }

    model.save(artifacts_dir / "next_word.keras")
    (artifacts_dir / "tokenizer.json").write_text(tokenizer.to_json(), encoding="utf-8")
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Saved artifacts to:", artifacts_dir)
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Hamlet Next-Word LSTM model.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        corpus_path=args.corpus,
        artifacts_dir=args.artifacts,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
