"""Shared types for metric results."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MetricResult:
    """Container for a single metric evaluated on a set of samples.

    Attributes:
        name: Metric name (e.g. "utmos", "wer", "speaker_sim")
        scores: Per-sample scores.
        mean: Mean score across all samples.
        std: Standard deviation of scores.
        meta: Optional extra info (model name, config, etc.)
        failed: List of sample IDs that failed evaluation.
    """

    name: str
    scores: List[float]
    mean: float
    std: float
    meta: Dict[str, Any] = field(default_factory=dict)
    failed: List[str] = field(default_factory=list)

    @classmethod
    def from_scores(
        cls,
        name: str,
        id_score_pairs: List[tuple],  # (sample_id, score or None)
        meta: Optional[Dict] = None,
    ) -> "MetricResult":
        """Build from a list of (id, score) pairs where None = failed."""
        import numpy as np

        failed = [sid for sid, s in id_score_pairs if s is None]
        valid = [s for _, s in id_score_pairs if s is not None]

        if not valid:
            return cls(
                name=name,
                scores=[],
                mean=float("nan"),
                std=float("nan"),
                meta=meta or {},
                failed=failed,
            )

        arr = np.array(valid, dtype=float)
        return cls(
            name=name,
            scores=valid,
            mean=float(arr.mean()),
            std=float(arr.std()),
            meta=meta or {},
            failed=failed,
        )

    def to_dict(self) -> Dict:
        return {
            "metric": self.name,
            "mean": round(self.mean, 4),
            "std": round(self.std, 4),
            "n": len(self.scores),
            "n_failed": len(self.failed),
            **{k: v for k, v in self.meta.items()},
        }

    def __repr__(self) -> str:
        return (
            f"MetricResult({self.name}: mean={self.mean:.4f} ± {self.std:.4f}, "
            f"n={len(self.scores)}, failed={len(self.failed)})"
        )
