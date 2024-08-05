"""Tests for PAVE metric components."""

import pytest
import torch
import numpy as np
import tempfile
import os
import soundfile as sf

from pave.metrics.types import MetricResult
from pave.metrics.signal import PESQScorer, STOIScorer
from pave.metrics.phoneme import PhonemeAccuracyScorer, _edit_distance, _phonemize


# Helper: create a temporary sine-wave wav file
def make_wav(path: str, freq: float = 440.0, duration: float = 1.0, sr: int = 16_000):
    t = np.linspace(0, duration, int(sr * duration))
    wav = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(path, wav, sr)


class TestMetricResult:
    def test_from_scores_basic(self):
        pairs = [("a", 1.0), ("b", 2.0), ("c", 3.0)]
        result = MetricResult.from_scores("test_metric", pairs)
        assert result.mean == pytest.approx(2.0)
        assert result.std == pytest.approx(np.std([1.0, 2.0, 3.0]))
        assert len(result.failed) == 0

    def test_from_scores_with_failures(self):
        pairs = [("a", 1.0), ("b", None), ("c", 3.0)]
        result = MetricResult.from_scores("test_metric", pairs)
        assert len(result.failed) == 1
        assert result.failed[0] == "b"
        assert len(result.scores) == 2

    def test_from_scores_all_failed(self):
        pairs = [("a", None), ("b", None)]
        result = MetricResult.from_scores("test_metric", pairs)
        assert result.mean != result.mean  # NaN check
        assert len(result.failed) == 2

    def test_to_dict(self):
        pairs = [("a", 0.9), ("b", 0.8)]
        result = MetricResult.from_scores("utmos", pairs)
        d = result.to_dict()
        assert d["metric"] == "utmos"
        assert "mean" in d
        assert "std" in d

    def test_repr(self):
        result = MetricResult("foo", [1.0, 2.0], 1.5, 0.5)
        assert "foo" in repr(result)


class TestEditDistance:
    def test_identical(self):
        assert _edit_distance(["a", "b", "c"], ["a", "b", "c"]) == 0

    def test_empty(self):
        assert _edit_distance([], []) == 0
        assert _edit_distance(["a"], []) == 1
        assert _edit_distance([], ["a"]) == 1

    def test_single_sub(self):
        assert _edit_distance(["a", "b", "c"], ["a", "x", "c"]) == 1

    def test_insert_delete(self):
        assert _edit_distance(["a", "b"], ["a", "b", "c"]) == 1


class TestPhonemeAccuracy:
    def test_per_identical(self):
        scorer = PhonemeAccuracyScorer(language="zh")
        # Identical text -> PER should be 0
        per = scorer.phoneme_error_rate("hello world", "hello world")
        assert per == 0.0

    def test_per_empty_ref(self):
        scorer = PhonemeAccuracyScorer(language="en")
        assert scorer.phoneme_error_rate("hello", "") == 0.0


class TestSignalMetrics:
    @pytest.fixture
    def tmp_wavs(self, tmp_path):
        ref_path = str(tmp_path / "ref.wav")
        deg_path = str(tmp_path / "deg.wav")
        make_wav(ref_path, freq=440.0)
        make_wav(deg_path, freq=440.0)  # identical = best case
        return ref_path, deg_path

    def test_stoi_identical(self, tmp_wavs):
        ref, deg = tmp_wavs
        scorer = STOIScorer(extended=False)
        score = scorer.score_pair(ref, deg)
        assert score is not None
        # Identical signals should give STOI close to 1.0
        assert score > 0.9

    def test_stoi_batch(self, tmp_wavs):
        ref, deg = tmp_wavs
        scorer = STOIScorer()
        result = scorer.score_batch([ref], [deg], ["test"])
        assert result.mean > 0.9
        assert len(result.failed) == 0

    def test_stoi_missing_file(self, tmp_path):
        scorer = STOIScorer()
        score = scorer.score_pair(
            str(tmp_path / "nonexistent_ref.wav"),
            str(tmp_path / "nonexistent_deg.wav"),
        )
        assert score is None
