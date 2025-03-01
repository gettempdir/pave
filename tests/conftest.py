"""Test configuration and shared fixtures."""
import pytest
import numpy as np
import soundfile as sf
from pathlib import Path


@pytest.fixture(scope="session")
def tmp_audio_dir(tmp_path_factory):
    """Create a temp directory with some test wav files."""
    d = tmp_path_factory.mktemp("audio")
    sr = 16_000

    for i, freq in enumerate([220, 440, 880]):
        t = np.linspace(0, 1.0, sr)
        wav = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        sf.write(str(d / f"test{i:02d}.wav"), wav, sr)

    return d
