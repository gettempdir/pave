# PAVE — Phoneme-Aware Voice Evaluator

**Batch evaluation toolkit for TTS and voice conversion systems.**

PAVE runs a standardized set of metrics across a directory of synthesized audio:
- **UTMOS** — neural MOS prediction
- **Speaker similarity** — WavLM-based cosine similarity against reference
- **WER** — word error rate via ASR (Whisper)
- **PESQ / STOI** — signal quality metrics against clean reference
- **Phoneme accuracy** — phoneme alignment score using wav2vec2

Designed for quick iteration when tuning TTS or voice conversion systems. Give it a folder of `.wav` files and a manifest, get a results table.

---

Work in progress. More docs soon.

## License
MIT
