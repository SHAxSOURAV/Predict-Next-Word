"""Inference and autoregressive text-generation helpers for Hamlet LSTM.

Supports:
- Upgraded safe artifacts: ``artifacts/next_word.keras`` + ``artifacts/tokenizer.json``
- Legacy fallback: ``artifacts/next_word.h5`` + ``artifacts/tokenizer.pickle``
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def apply_temperature(probs, temperature: float = 1.0):
    """Apply temperature scaling to a 1D probability vector safely."""
    import numpy as np

    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    if temperature <= 0:
        raise ValueError("temperature must be > 0.")
    if abs(temperature - 1.0) < 1e-9:
        return p / p.sum()
    logits = np.log(p) / temperature
    logits -= np.max(logits)
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum()


def build_index_word(tokenizer: Any) -> dict[int, str]:
    """Return an O(1) index -> word mapping from a Keras Tokenizer."""
    index_word = getattr(tokenizer, "index_word", None)
    if index_word:
        return {int(k): str(v) for k, v in index_word.items()}
    return {int(v): str(k) for k, v in tokenizer.word_index.items()}


def load_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Load the best available LSTM model and tokenizer bundle."""
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    artifacts_dir = Path(artifacts_dir)
    metrics_path = artifacts_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

    keras_path = artifacts_dir / "next_word.keras"
    tok_json_path = artifacts_dir / "tokenizer.json"
    if keras_path.exists() and tok_json_path.exists():
        model = tf.keras.models.load_model(keras_path, compile=False)
        tokenizer = tokenizer_from_json(tok_json_path.read_text(encoding="utf-8"))
        mode = "keras"
    else:
        h5_path = artifacts_dir / "next_word.h5"
        tok_pkl_path = artifacts_dir / "tokenizer.pickle"
        if not h5_path.exists() or not tok_pkl_path.exists():
            raise FileNotFoundError(
                f"Model/tokenizer artifacts missing in {artifacts_dir}. Run `python -m src.train`."
            )
        model = tf.keras.models.load_model(h5_path, compile=False)
        with tok_pkl_path.open("rb") as f:
            tokenizer = pickle.load(f)
        mode = "legacy"

    input_len = int(model.input_shape[1])
    index_word = build_index_word(tokenizer)

    return {
        "mode": mode,
        "model": model,
        "tokenizer": tokenizer,
        "index_word": index_word,
        "max_sequence_len": input_len + 1,
        "vocab_size": len(tokenizer.word_index),
        "metrics": metrics,
    }


def predict_top_k(
    text: str,
    bundle: dict[str, Any],
    top_k: int = 5,
    temperature: float = 1.0,
) -> list[dict[str, Any]]:
    """Return top-k next-word candidates with probabilities (O(1) word lookup)."""
    import numpy as np
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    cleaned = str(text or "").strip().lower()
    if not cleaned:
        raise ValueError("Please enter at least one word.")

    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    index_word: dict[int, str] = bundle["index_word"]
    seq_len = bundle["max_sequence_len"] - 1

    token_list = tokenizer.texts_to_sequences([cleaned])[0]
    if not token_list:
        raise ValueError(
            "None of the entered words were found in the Hamlet vocabulary. Try another phrase."
        )

    token_list = token_list[-seq_len:]
    padded = pad_sequences([token_list], maxlen=seq_len, padding="pre")

    raw_probs = np.asarray(model.predict(padded, verbose=0)[0], dtype=np.float64)
    scaled_probs = apply_temperature(raw_probs, temperature=temperature)
    # Mask padding index 0 so we never return None/empty tokens
    scaled_probs[0] = 0.0
    total = scaled_probs.sum()
    if total > 0:
        scaled_probs /= total

    k = max(1, min(int(top_k), len(scaled_probs) - 1))
    top_indices = np.argsort(scaled_probs)[::-1][:k]

    results: list[dict[str, Any]] = []
    for idx in top_indices:
        word = index_word.get(int(idx))
        if not word:
            continue
        prob = float(scaled_probs[int(idx)])
        results.append(
            {
                "word": word,
                "probability": prob,
                "percentage": round(prob * 100.0, 2),
            }
        )
    return results


def generate_text(
    seed_text: str,
    bundle: dict[str, Any],
    num_words: int = 10,
    temperature: float = 0.8,
    greedy: bool = False,
    random_seed: int | None = None,
) -> str:
    """Generate ``num_words`` words autoregressively from ``seed_text``."""
    import numpy as np

    cleaned = str(seed_text or "").strip()
    if not cleaned:
        raise ValueError("Please enter a seed phrase.")

    rng = np.random.default_rng(random_seed)
    words = cleaned.split()

    for _ in range(max(1, int(num_words))):
        candidates = predict_top_k(
            " ".join(words),
            bundle,
            top_k=1 if greedy else 10,
            temperature=temperature,
        )
        if not candidates:
            break
        if greedy or len(candidates) == 1:
            next_word = candidates[0]["word"]
        else:
            weights = np.array([c["probability"] for c in candidates], dtype=np.float64)
            weights /= weights.sum()
            next_word = str(rng.choice([c["word"] for c in candidates], p=weights))
        words.append(next_word)

    return " ".join(words)
