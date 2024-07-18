#!/usr/bin/env python3
"""PAVE CLI entry point.

Usage:
    pave run --manifest eval.jsonl --metrics utmos wer speaker_sim --device cuda
    pave run --synth_dir outputs/ --ref_dir refs/ --metrics all
    pave run --manifest eval.jsonl --output_dir results/ --asr_model medium
"""

import click
from ..evaluator import PAVEEvaluator, EvalConfig, AVAILABLE_METRICS


@click.group()
def cli():
    """PAVE — Phoneme-Aware Voice Evaluator."""
    pass


@cli.command()
@click.option("--manifest", "-m", default=None, help="JSONL manifest file")
@click.option("--synth_dir", "-s", default=None, help="Directory of synthesized wavs")
@click.option("--ref_dir", "-r", default=None, help="Directory of reference wavs")
@click.option(
    "--metrics",
    "-M",
    multiple=True,
    default=["all"],
    show_default=True,
    help='Metrics to run (space-separated). "all" runs everything.',
)
@click.option("--device", "-d", default="cpu", show_default=True)
@click.option("--asr_model", default="small", show_default=True, help="Whisper size")
@click.option("--language", "-l", default="en", show_default=True)
@click.option("--output_dir", "-o", default="./pave_results", show_default=True)
@click.option("--prefix", default="pave", help="Output file prefix")
def run(manifest, synth_dir, ref_dir, metrics, device, asr_model, language, output_dir, prefix):
    """Run PAVE evaluation."""
    if "all" in metrics:
        metric_set = set(AVAILABLE_METRICS)
    else:
        metric_set = set(m.lower() for m in metrics)
        unknown = metric_set - AVAILABLE_METRICS
        if unknown:
            click.echo(f"Warning: unknown metrics {unknown}. Available: {AVAILABLE_METRICS}")
            metric_set -= unknown

    config = EvalConfig(
        manifest=manifest,
        synth_dir=synth_dir,
        ref_dir=ref_dir,
        metrics=metric_set,
        device=device,
        asr_model=asr_model,
        language=language,
        output_dir=output_dir,
    )

    evaluator = PAVEEvaluator(config)
    results = evaluator.run()
    evaluator.print_summary(results)
    evaluator.save_results(results, prefix=prefix)


@cli.command()
@click.argument("wav_path")
@click.option("--device", "-d", default="cpu")
def score_file(wav_path, device):
    """Quick score a single wav file with UTMOS."""
    from ..metrics.utmos import UTMOSScorer

    scorer = UTMOSScorer(device=device)
    score = scorer.score_file(wav_path)
    if score is None:
        click.echo("Failed to score file.")
    else:
        click.echo(f"UTMOS: {score:.4f}")


if __name__ == "__main__":
    cli()
