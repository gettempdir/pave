"""Speaker similarity metric via WavLM speaker embeddings."""

import torch
import torchaudio
import torch.nn.functional as F
from typing import List, Optional, Tuple
from .types import MetricResult


class SpeakerSimilarityScorer:
    """Compute cosine similarity between synthesized and reference speaker embeddings.

    Uses WavLM Large (or WavLM Base+) as a speaker encoder — specifically
    the averaged hidden states from selected layers.

    A score near 1.0 means the speakers sound very similar.
    Typical range for same-speaker pairs: 0.75–0.95.
    Different-speaker pairs: 0.2–0.5.

    Args:
        model_name: HuggingFace model ID for WavLM.
        layer: Which WavLM layer to use for embeddings (default: 6).
        device: Inference device.
    """

    TARGET_SR = 16_000

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-base-plus",
        layer: int = 6,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.layer = layer
        self.device = torch.device(device)
        self._model = None
        self._feature_extractor = None

    def _load(self):
        from transformers import WavLMModel, AutoFeatureExtractor

        self._feature_extractor = AutoFeatureExtractor.from_pretrained(self.model_name)
        self._model = WavLMModel.from_pretrained(self.model_name, output_hidden_states=True)
        self._model.eval().to(self.device)

    @torch.no_grad()
    def embed(self, wav_path: str) -> Optional[torch.Tensor]:
        """Compute L2-normalized speaker embedding for a wav file."""
        if self._model is None:
            self._load()

        try:
            wav, sr = torchaudio.load(wav_path)
            if sr != self.TARGET_SR:
                wav = torchaudio.functional.resample(wav, sr, self.TARGET_SR)
            if wav.shape[0] > 1:
                wav = wav.mean(0, keepdim=True)

            inputs = self._feature_extractor(
                wav.squeeze().numpy(),
                sampling_rate=self.TARGET_SR,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self._model(**inputs)
            # Use selected hidden layer, mean-pool over time
            hidden = out.hidden_states[self.layer]  # (1, T, D)
            embedding = hidden.mean(dim=1)           # (1, D)
            embedding = F.normalize(embedding, dim=-1)
            return embedding.squeeze(0).cpu()
        except Exception as e:
            return None

    def similarity(self, emb1: torch.Tensor, emb2: torch.Tensor) -> float:
        return float(F.cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)).item())

    def score_batch(
        self,
        synth_paths: List[str],
        ref_paths: List[str],
        sample_ids: Optional[List[str]] = None,
    ) -> MetricResult:
        """Compute speaker similarity for paired (synth, ref) files.

        Args:
            synth_paths: Synthesized audio file paths.
            ref_paths: Reference (ground truth) audio file paths.
            sample_ids: Optional sample identifiers.

        Returns:
            MetricResult with per-sample cosine similarities.
        """
        from tqdm import tqdm

        assert len(synth_paths) == len(ref_paths), \
            "synth_paths and ref_paths must have the same length"

        if sample_ids is None:
            sample_ids = [str(i) for i in range(len(synth_paths))]

        id_score_pairs = []
        for sid, sp, rp in tqdm(
            zip(sample_ids, synth_paths, ref_paths),
            total=len(synth_paths),
            desc="Speaker Sim",
        ):
            e_synth = self.embed(sp)
            e_ref = self.embed(rp)
            if e_synth is None or e_ref is None:
                id_score_pairs.append((sid, None))
            else:
                id_score_pairs.append((sid, self.similarity(e_synth, e_ref)))

        return MetricResult.from_scores(
            "speaker_sim",
            id_score_pairs,
            meta={"model": self.model_name, "layer": self.layer},
        )
