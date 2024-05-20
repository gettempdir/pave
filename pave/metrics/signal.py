"""Signal-level quality metrics: PESQ and STOI."""

import numpy as np
import torch
import torchaudio
from typing import List, Optional
from .types import MetricResult


def _load_mono_16k(path: str) -> Optional[np.ndarray]:
    try:
        wav, sr = torchaudio.load(path)
        if sr != 16_000:
            wav = torchaudio.functional.resample(wav, sr, 16_000)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        return wav.squeeze().numpy()
    except Exception:
        return None


class PESQScorer:
    """Perceptual Evaluation of Speech Quality (ITU-T P.862).

    Computes wideband PESQ (wb mode, 16kHz) or narrowband (nb, 8kHz).
    Requires: pip install pesq

    Scores range from -0.5 to 4.5 (higher = better).
    Typical TTS range: 2.5–3.8

    Args:
        mode: "wb" (wideband, 16kHz) or "nb" (narrowband, 8kHz).
    """

    def __init__(self, mode: str = "wb"):
        assert mode in ("wb", "nb"), "mode must be 'wb' or 'nb'"
        self.mode = mode
        self.sr = 16_000 if mode == "wb" else 8_000

    def score_pair(self, ref_path: str, deg_path: str) -> Optional[float]:
        """Compute PESQ for a (reference, degraded) pair."""
        from pesq import pesq as pesq_fn, NoUtterancesError

        ref = _load_mono_16k(ref_path)
        deg = _load_mono_16k(deg_path)

        if ref is None or deg is None:
            return None

        # Align lengths (truncate to shorter)
        min_len = min(len(ref), len(deg))
        ref, deg = ref[:min_len], deg[:min_len]

        try:
            score = pesq_fn(self.sr, ref, deg, self.mode)
            return float(score)
        except (NoUtterancesError, Exception):
            return None

    def score_batch(
        self,
        ref_paths: List[str],
        deg_paths: List[str],
        sample_ids: Optional[List[str]] = None,
    ) -> MetricResult:
        from tqdm import tqdm

        if sample_ids is None:
            sample_ids = [str(i) for i in range(len(ref_paths))]

        id_score_pairs = [
            (sid, self.score_pair(rp, dp))
            for sid, rp, dp in tqdm(
                zip(sample_ids, ref_paths, deg_paths),
                total=len(ref_paths),
                desc="PESQ",
            )
        ]
        return MetricResult.from_scores(
            "pesq",
            id_score_pairs,
            meta={"mode": self.mode},
        )


class STOIScorer:
    """Short-Time Objective Intelligibility (Taal et al., 2010).

    Scores range from 0 to 1 (higher = more intelligible).
    Requires: pip install pystoi

    Args:
        extended: Use extended STOI (ESTOI) for better correlation in music/noise.
    """

    def __init__(self, extended: bool = False):
        self.extended = extended

    def score_pair(self, ref_path: str, deg_path: str) -> Optional[float]:
        from pystoi import stoi

        ref = _load_mono_16k(ref_path)
        deg = _load_mono_16k(deg_path)
        if ref is None or deg is None:
            return None

        min_len = min(len(ref), len(deg))
        try:
            return float(stoi(ref[:min_len], deg[:min_len], 16_000, extended=self.extended))
        except Exception:
            return None

    def score_batch(
        self,
        ref_paths: List[str],
        deg_paths: List[str],
        sample_ids: Optional[List[str]] = None,
    ) -> MetricResult:
        from tqdm import tqdm

        if sample_ids is None:
            sample_ids = [str(i) for i in range(len(ref_paths))]

        id_score_pairs = [
            (sid, self.score_pair(rp, dp))
            for sid, rp, dp in tqdm(
                zip(sample_ids, ref_paths, deg_paths),
                total=len(ref_paths),
                desc="STOI",
            )
        ]
        return MetricResult.from_scores(
            "stoi",
            id_score_pairs,
            meta={"extended": self.extended},
        )
