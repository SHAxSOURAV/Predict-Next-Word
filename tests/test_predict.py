"""Unit tests for pure-Python helpers in src.predict."""

from __future__ import annotations

import numpy as np

from src.predict import apply_temperature, build_index_word


class _DummyTokenizer:
    def __init__(self, word_index, index_word=None):
        self.word_index = word_index
        self.index_word = index_word


def test_apply_temperature_preserves_sum():
    probs = [0.1, 0.2, 0.7]
    out = apply_temperature(probs, temperature=1.0)
    assert np.isclose(out.sum(), 1.0)
    assert np.allclose(out, probs)


def test_apply_temperature_sharpens_when_low():
    probs = [0.2, 0.3, 0.5]
    cool = apply_temperature(probs, temperature=0.3)
    warm = apply_temperature(probs, temperature=1.8)
    assert cool[2] > probs[2] > warm[2]
    assert np.isclose(cool.sum(), 1.0)
    assert np.isclose(warm.sum(), 1.0)


def test_apply_temperature_invalid_raises():
    try:
        apply_temperature([0.5, 0.5], temperature=0.0)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for temperature=0")


def test_build_index_word_prefers_index_word():
    tok = _DummyTokenizer({"a": 1, "b": 2}, {1: "a", 2: "b"})
    assert build_index_word(tok) == {1: "a", 2: "b"}


def test_build_index_word_fallback():
    tok = _DummyTokenizer({"hamlet": 1, "king": 2})
    assert build_index_word(tok) == {1: "hamlet", 2: "king"}
