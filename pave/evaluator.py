"""Main PAVEEvaluator: orchestrates all metrics and produces a results table."""

import os
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Set, Union
from dataclasses import dataclass, field

from .metrics import (
    MetricResult,
    UTMOSScorer,
    SpeakerSimilarityScorer,
    ASRWERScorer,
    PESQScorer,
    STOIScorer,
    PhonemeAccuracyScorer,
)

AVAILABLE_METRICS = {
    "utmos", "speaker_sim", "wer", "pesq", "stoi", "phoneme_acc"
}


@dataclass
class EvalConfig:
    """Configuration for a PAVE evaluation run.

    Args:
        synth_dir: Directory containing synthesized audio files.
        ref_dir: Directory containing reference audio files (required for speaker_sim, pesq, stoi).
        manifest: Path to JSONL manifest. Each entry must have "id", "text", "synth", and optionally "ref".
        metrics: Which metrics to compute. Defaults to all.
        device: Inference device.
        asr_model: Whisper model size for WER/phoneme_acc.
        wavlm_model: HuggingFace ID for WavLM (speaker_sim).
        language: Language for phonemization/ASR.
        output_dir: Where to write results CSV/JSON.
    """

    synth_dir: Optional[str] = None
    ref_dir: Optional[str] = None
    manifest: Optional[str] = None
    metrics: Set[str] = field(default_factory=lambda: set(AVAILABLE_METRICS))
    device: str = "cpu"
    asr_model: str = "small"
    wavlm_model: str = "microsoft/wavlm-base-plus"
    language: str = "en"
    output_dir: str = "./pave_results"


class PAVEEvaluator:
    """Run a suite of metrics on a TTS or voice conversion output directory.

    Example usage::

        from pave import PAVEEvaluator

        evaluator = PAVEEvaluator(EvalConfig(
            manifest="eval_manifest.jsonl",
            metrics={"utmos", "wer", "speaker_sim"},
            device="cuda",
            asr_model="small",
        ))
        results = evaluator.run()
        evaluator.print_summary(results)
        evaluator.save_results(results)

    The manifest should be a JSONL file where each line has:
        {
            "id": "utt0001",
            "text": "The quick brown fox.",
            "synth": "/path/to/synthesized/utt0001.wav",
            "ref": "/path/to/reference/utt0001.wav"    // optional
        }
    """

    def __init__(self, config: EvalConfig):
        self.config = config
        os.makedirs(config.output_dir, exist_ok=True)

    def _load_manifest(self) -> List[Dict]:
        """Load and validate manifest entries."""
        if self.config.manifest:
            with open(self.config.manifest) as f:
                entries = [json.loads(l) for l in f if l.strip()]
        elif self.config.synth_dir:
            # Auto-build manifest from directory
            entries = []
            synth_dir = Path(self.config.synth_dir)
            for i, wav_path in enumerate(sorted(synth_dir.glob("*.wav"))):
                entry = {"id": wav_path.stem, "text": "", "synth": str(wav_path)}
                if self.config.ref_dir:
                    ref_path = Path(self.config.ref_dir) / wav_path.name
                    if ref_path.exists():
                        entry["ref"] = str(ref_path)
                entries.append(entry)
        else:
            raise ValueError("Either manifest or synth_dir must be provided")

        return entries

    def run(self) -> Dict[str, MetricResult]:
        """Run all configured metrics and return results dict."""
        entries = self._load_manifest()
        cfg = self.config
        metrics = cfg.metrics & AVAILABLE_METRICS

        ids = [e["id"] for e in entries]
        synth_paths = [e["synth"] for e in entries]
        ref_paths = [e.get("ref") for e in entries]
        texts = [e.get("text", "") for e in entries]

        results: Dict[str, MetricResult] = {}

        if "utmos" in metrics:
            scorer = UTMOSScorer(device=cfg.device)
            results["utmos"] = scorer.score_batch(synth_paths, sample_ids=ids)

        if "speaker_sim" in metrics:
            valid_ref = [r for r in ref_paths if r]
            if len(valid_ref) == len(ref_paths):
                scorer = SpeakerSimilarityScorer(
                    model_name=cfg.wavlm_model, device=cfg.device
                )
                results["speaker_sim"] = scorer.score_batch(synth_paths, ref_paths, ids)
            else:
                print("[PAVE] Skipping speaker_sim: some entries missing ref audio")

        if "wer" in metrics:
            valid_text = [t for t in texts if t]
            if len(valid_text) == len(texts):
                scorer = ASRWERScorer(
                    model_size=cfg.asr_model,
                    device=cfg.device,
                    language=cfg.language if cfg.language != "en" else None,
                )
                results["wer"] = scorer.score_batch(synth_paths, texts, ids)
            else:
                print("[PAVE] Skipping wer: some entries missing text")

        if "pesq" in metrics and all(ref_paths):
            scorer = PESQScorer(mode="wb")
            results["pesq"] = scorer.score_batch(ref_paths, synth_paths, ids)

        if "stoi" in metrics and all(ref_paths):
            scorer = STOIScorer()
            results["stoi"] = scorer.score_batch(ref_paths, synth_paths, ids)

        if "phoneme_acc" in metrics:
            valid_text = [t for t in texts if t]
            if len(valid_text) == len(texts):
                scorer = PhonemeAccuracyScorer(
                    language=cfg.language,
                    asr_model=cfg.asr_model,
                    device=cfg.device,
                )
                results["phoneme_acc"] = scorer.score_batch(synth_paths, texts, ids)
            else:
                print("[PAVE] Skipping phoneme_acc: some entries missing text")

        return results

    def print_summary(self, results: Dict[str, MetricResult]) -> None:
        """Pretty-print a summary table to stdout."""
        from rich.table import Table
        from rich.console import Console

        console = Console()
        table = Table(title="PAVE Evaluation Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Mean", justify="right")
        table.add_column("Std", justify="right")
        table.add_column("N", justify="right")
        table.add_column("Failed", justify="right", style="red")

        for name, result in results.items():
            table.add_row(
                name,
                f"{result.mean:.4f}",
                f"{result.std:.4f}",
                str(len(result.scores)),
                str(len(result.failed)),
            )

        console.print(table)

    def save_results(
        self,
        results: Dict[str, MetricResult],
        prefix: str = "pave",
    ) -> str:
        """Save results to CSV and JSON summary in output_dir.

        Returns path to the CSV file.
        """
        summary = [r.to_dict() for r in results.values()]

        # JSON summary
        json_path = os.path.join(self.config.output_dir, f"{prefix}_summary.json")
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)

        # Per-sample CSV
        rows = []
        for name, result in results.items():
            for i, score in enumerate(result.scores):
                rows.append({"metric": name, "idx": i, "score": score})

        csv_path = os.path.join(self.config.output_dir, f"{prefix}_scores.csv")
        if rows:
            pd.DataFrame(rows).to_csv(csv_path, index=False)

        print(f"[PAVE] Results saved to {self.config.output_dir}/")
        return csv_path

    def export_markdown(
        self,
        results: Dict[str, MetricResult],
        title: str = "Evaluation Results",
    ) -> str:
        """Return a Markdown-formatted results table string."""
        header = f"## {title}\n\n"
        table = "| Metric | Mean | Std | N | Failed |\n"
        table += "|--------|------|-----|---|--------|\n"
        for name, r in results.items():
            table += f"| {name} | {r.mean:.4f} | {r.std:.4f} | {len(r.scores)} | {len(r.failed)} |\n"
        return header + table
