"""Phoneme accuracy metric using wav2vec2 CTC forced alignment."""

import torch
import torchaudio
from typing import List, Optional, Tuple
from .types import MetricResult


def _phonemize(text: str, language: str = "en") -> List[str]:
    """Convert text to phoneme sequence."""
    if language == "zh":
        from pypinyin import lazy_pinyin, Style
        return lazy_pinyin(text, style=Style.TONE3, errors="ignore")
    else:
        try:
            from phonemizer import phonemize
            result = phonemize(
                text, backend="espeak", language="en-us",
                with_stress=False, preserve_punctuation=False, njobs=1
            )
            return result.strip().split()
        except Exception:
            return text.lower().split()


def _edit_distance(a: List[str], b: List[str]) -> int:
    """Levenshtein distance between two sequences."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[j] = prev[j - 1]
            else:
                dp[j] = 1 + min(prev[j], dp[j - 1], prev[j - 1])
    return dp[n]


class PhonemeAccuracyScorer:
    """Estimate phoneme accuracy using ASR-decoded phoneme sequences.

    Pipeline:
      1. Transcribe synthesized audio with Whisper (word-level)
      2. Phonemize the Whisper output and the reference text
      3. Compute phoneme error rate (PER) = 1 - PER_normalized

    This is a proxy metric — it does not do true acoustic phoneme alignment.
    For production use, consider wav2vec2 CTC forced alignment (torchaudio 2.1+).

    Args:
        language: Language code for phonemization.
        asr_model: Whisper model size for transcription.
        device: Inference device.
    """

    def __init__(
        self,
        language: str = "en",
        asr_model: str = "base",
        device: str = "cpu",
    ):
        self.language = language
        self.asr_model = asr_model
        self.device = device
        self._whisper = None

    def _get_whisper(self):
        if self._whisper is None:
            from .asr_wer import ASRWERScorer
            self._whisper = ASRWERScorer(
                model_size=self.asr_model,
                device=self.device,
                language=self.language if self.language != "en" else None,
            )
        return self._whisper

    def phoneme_error_rate(
        self,
        hyp_text: str,
        ref_text: str,
    ) -> float:
        """Compute phoneme error rate between two text strings.

        PER = edit_distance(phonemes_hyp, phonemes_ref) / len(phonemes_ref)
        Returns 0.0 if reference is empty.
        """
        hyp_phones = _phonemize(hyp_text, self.language)
        ref_phones = _phonemize(ref_text, self.language)

        if not ref_phones:
            return 0.0

        dist = _edit_distance(hyp_phones, ref_phones)
        return dist / len(ref_phones)

    def score_batch(
        self,
        synth_paths: List[str],
        references: List[str],
        sample_ids: Optional[List[str]] = None,
    ) -> MetricResult:
        """Compute phoneme accuracy (1 - PER) for a batch.

        Args:
            synth_paths: Paths to synthesized audio.
            references: Reference transcripts.
            sample_ids: Optional sample IDs.

        Returns:
            MetricResult with per-sample phoneme accuracy scores (higher = better).
        """
        from tqdm import tqdm

        if sample_ids is None:
            sample_ids = [str(i) for i in range(len(synth_paths))]

        whisper = self._get_whisper()

        id_score_pairs = []
        for sid, path, ref in tqdm(
            zip(sample_ids, synth_paths, references),
            total=len(synth_paths),
            desc="Phoneme Acc",
        ):
            hyp = whisper.transcribe(path)
            if hyp is None:
                id_score_pairs.append((sid, None))
                continue

            per = self.phoneme_error_rate(hyp, ref)
            accuracy = max(0.0, 1.0 - per)
            id_score_pairs.append((sid, accuracy))

        return MetricResult.from_scores(
            "phoneme_acc",
            id_score_pairs,
            meta={"language": self.language, "asr_model": self.asr_model},
        )
