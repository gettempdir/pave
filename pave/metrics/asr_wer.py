"""ASR-based Word Error Rate (WER) evaluation using Whisper."""

import torch
import torchaudio
from typing import List, Optional
from .types import MetricResult


def _normalize_text(text: str) -> str:
    """Basic text normalization for WER comparison."""
    import re
    text = text.lower()
    text = re.sub(r"[^\w\s']", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class ASRWERScorer:
    """Compute WER by transcribing synthesized audio with Whisper.

    Args:
        model_size: Whisper model size ("tiny", "base", "small", "medium", "large").
        device: Inference device.
        language: Language code for Whisper (None = auto-detect).
        normalize: Apply basic text normalization before WER computation.
    """

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        language: Optional[str] = None,
        normalize: bool = True,
    ):
        self.model_size = model_size
        self.device = device
        self.language = language
        self.normalize = normalize
        self._model = None
        self._processor = None

    def _load(self):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        model_id = f"openai/whisper-{self.model_size}"
        self._processor = WhisperProcessor.from_pretrained(model_id)
        self._model = WhisperForConditionalGeneration.from_pretrained(model_id)
        self._model.eval().to(self.device)

    @torch.no_grad()
    def transcribe(self, wav_path: str) -> Optional[str]:
        """Transcribe a single audio file. Returns None on failure."""
        if self._model is None:
            self._load()

        try:
            wav, sr = torchaudio.load(wav_path)
            if sr != 16_000:
                wav = torchaudio.functional.resample(wav, sr, 16_000)
            if wav.shape[0] > 1:
                wav = wav.mean(0)

            inputs = self._processor(
                wav.numpy(),
                sampling_rate=16_000,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(self.device)

            gen_kwargs = {}
            if self.language:
                forced_id = self._processor.get_decoder_prompt_ids(
                    language=self.language, task="transcribe"
                )
                gen_kwargs["forced_decoder_ids"] = forced_id

            generated = self._model.generate(input_features, **gen_kwargs)
            text = self._processor.batch_decode(generated, skip_special_tokens=True)[0]
            return text.strip()
        except Exception:
            return None

    def score_batch(
        self,
        synth_paths: List[str],
        references: List[str],
        sample_ids: Optional[List[str]] = None,
    ) -> MetricResult:
        """Compute WER for a batch of (synthesized audio, reference text) pairs.

        Args:
            synth_paths: Paths to synthesized audio files.
            references: Reference transcripts (ground-truth text).
            sample_ids: Optional identifiers for reporting.

        Returns:
            MetricResult with per-sample WER values (0 = perfect, >1 = worse than random).
        """
        from tqdm import tqdm
        from jiwer import wer

        assert len(synth_paths) == len(references)

        if sample_ids is None:
            sample_ids = [str(i) for i in range(len(synth_paths))]

        id_score_pairs = []
        for sid, path, ref in tqdm(
            zip(sample_ids, synth_paths, references),
            total=len(synth_paths),
            desc="ASR WER",
        ):
            hyp = self.transcribe(path)
            if hyp is None:
                id_score_pairs.append((sid, None))
                continue

            if self.normalize:
                hyp = _normalize_text(hyp)
                ref_norm = _normalize_text(ref)
            else:
                ref_norm = ref

            score = wer(ref_norm, hyp)
            id_score_pairs.append((sid, score))

        return MetricResult.from_scores(
            "wer",
            id_score_pairs,
            meta={"asr_model": f"whisper-{self.model_size}", "language": self.language},
        )
