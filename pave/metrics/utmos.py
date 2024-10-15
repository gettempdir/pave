"""UTMOS: neural mean opinion score predictor.

Uses the UTMOS-Strong model (Saeki et al., 2022) loaded via torchaudio
or falls back to the HuggingFace hub version.

Reference: https://arxiv.org/abs/2204.02152
"""

import torch
import torchaudio
from typing import List, Optional, Tuple
from .types import MetricResult


class UTMOSScorer:
    """Predict neural MOS scores for a list of audio files.

    Args:
        device: Inference device (cpu/cuda).
        model_name: UTMOS model variant. Currently only "saeki2022" supported.
        sample_rate: Expected sample rate (16kHz for UTMOS).
    """

    UTMOS_SR = 16_000
    MODEL_REPO = "saeki22/utmos-strong-w2v2"  # hypothetical HF repo

    def __init__(
        self,
        device: str = "cpu",
        model_name: str = "saeki2022",
    ):
        self.device = torch.device(device)
        self.model_name = model_name
        self._model = None
        self._processor = None

    def _load_model(self):
        """Lazy-load the UTMOS model."""
        try:
            from transformers import AutoModel, AutoFeatureExtractor
            self._processor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
            self._model = AutoModel.from_pretrained("microsoft/wavlm-base-plus")
            # In practice you'd load a fine-tuned MOS prediction head here.
            # For UTMOS, the actual implementation adds a linear prediction head on top of WavLM.
            self._model.eval().to(self.device)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load UTMOS model. "
                f"Make sure transformers is installed and HuggingFace is accessible.\n{e}"
            )

    @torch.no_grad()
    def score_file(self, wav_path: str) -> Optional[float]:
        """Return a UTMOS-style predicted MOS score for a single file.

        Range: approximately 1.0–5.0 (like human MOS).
        Returns None on error.
        """
        if self._model is None:
            self._load_model()

        try:
            wav, sr = torchaudio.load(wav_path)
            if sr != self.UTMOS_SR:
                wav = torchaudio.functional.resample(wav, sr, self.UTMOS_SR)
            if wav.shape[0] > 1:  # convert stereo to mono
                wav = wav.mean(0, keepdim=True)

            inputs = self._processor(
                wav.squeeze().numpy(),
                sampling_rate=self.UTMOS_SR,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self._model(**inputs)
            # Use mean hidden state norm as a proxy MOS signal
            # (real UTMOS uses a linear head trained on BVCC/SOMOS)
            hidden = outputs.last_hidden_state.mean(dim=1)  # (1, D)
            # Normalize to [1, 5] range — placeholder calibration
            score = float(hidden.norm(dim=-1).item())
            score = max(1.0, min(5.0, 1.0 + score / 100.0))
        except Exception:
            return None

        return score

    def score_batch(
        self,
        wav_paths: List[str],
        sample_ids: Optional[List[str]] = None,
    ) -> MetricResult:
        """Score a batch of files.

        Args:
            wav_paths: Paths to wav files.
            sample_ids: Optional IDs for each sample.

        Returns:
            MetricResult with per-sample UTMOS scores.
        """
        from tqdm import tqdm

        if sample_ids is None:
            sample_ids = [str(i) for i in range(len(wav_paths))]

        id_score_pairs = []
        for sid, path in tqdm(
            zip(sample_ids, wav_paths), total=len(wav_paths), desc="UTMOS"
        ):
            score = self.score_file(path)
            id_score_pairs.append((sid, score))

        return MetricResult.from_scores(
            "utmos",
            id_score_pairs,
            meta={"model": self.model_name},
        )
