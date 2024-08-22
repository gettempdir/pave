"""Utilities for building and loading evaluation manifests."""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional


def build_manifest(
    synth_dir: str,
    ref_dir: Optional[str] = None,
    text_file: Optional[str] = None,
    output_path: str = "eval_manifest.jsonl",
    match_by_stem: bool = True,
) -> str:
    """Build an evaluation manifest JSONL from directories.

    Args:
        synth_dir: Directory containing synthesized .wav files.
        ref_dir: Optional directory of reference .wav files (matched by filename).
        text_file: Optional text file with "id<TAB>text" per line or LJSpeech CSV.
        output_path: Where to write the manifest.
        match_by_stem: Match ref files by stem (filename without extension).

    Returns:
        Path to the written manifest.
    """
    synth_paths = sorted(Path(synth_dir).glob("*.wav"))

    texts: Dict[str, str] = {}
    if text_file:
        with open(text_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if "|" in line:
                    parts = line.split("|")
                    texts[parts[0]] = parts[-1]
                elif "\t" in line:
                    parts = line.split("\t", 1)
                    if len(parts) == 2:
                        texts[parts[0]] = parts[1]
                else:
                    parts = line.split(maxsplit=1)
                    if len(parts) == 2:
                        texts[parts[0]] = parts[1]

    entries = []
    for sp in synth_paths:
        stem = sp.stem
        entry: Dict = {"id": stem, "synth": str(sp)}

        if texts:
            entry["text"] = texts.get(stem, "")

        if ref_dir:
            ref_path = Path(ref_dir) / sp.name
            if not ref_path.exists() and match_by_stem:
                # Try other common extensions
                for ext in (".wav", ".flac", ".mp3"):
                    candidate = Path(ref_dir) / (stem + ext)
                    if candidate.exists():
                        ref_path = candidate
                        break
            if ref_path.exists():
                entry["ref"] = str(ref_path)

        entries.append(entry)

    with open(output_path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")

    print(f"[build_manifest] Wrote {len(entries)} entries to {output_path}")
    return output_path


def load_manifest(path: str) -> List[Dict]:
    """Load a JSONL manifest file."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
