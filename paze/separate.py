"""High-quality stem separation using Demucs.

We use the lower-level Demucs API (pretrained + apply) so we keep the separated
audio in memory as float tensors for analysis, and write lossless float32 WAV
stems to disk for archival / re-use.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from demucs.pretrained import get_model
from demucs.apply import apply_model
from demucs.audio import AudioFile, save_audio


def separate(
    input_path: str | Path,
    model_name: str = "htdemucs_ft",
    device: str | None = None,
    shifts: int = 1,
    overlap: float = 0.25,
    stems_dir: str | Path | None = None,
    save_float: bool = True,
    progress: bool = True,
):
    """Separate ``input_path`` into stems.

    Returns ``(samplerate, stem_names, stems)`` where ``stems`` is a float32
    numpy array of shape ``[n_stems, channels, samples]`` (the exact model
    output, nothing lost).
    """
    input_path = Path(input_path)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[separate] loading model '{model_name}' on {device} ...")
    model = get_model(model_name)
    model.to(device)
    model.eval()

    sr = model.samplerate
    channels = model.audio_channels
    stem_names = list(model.sources)
    print(f"[separate] model samplerate={sr} channels={channels} stems={stem_names}")

    # Read + resample to the model's native rate (the model is trained at this
    # rate, so this is the highest-fidelity representation it can act on).
    wav = AudioFile(input_path).read(streams=0, samplerate=sr, channels=channels)
    wav = wav.to(torch.float32)

    # Demucs' standard per-track normalization.
    ref = wav.mean(0)
    mean = ref.mean()
    std = ref.std() + 1e-8
    wav_n = (wav - mean) / std

    t0 = time.time()
    print(f"[separate] running apply_model (shifts={shifts}, overlap={overlap}) ...")
    with torch.no_grad():
        out = apply_model(
            model,
            wav_n[None].to(device),
            shifts=shifts,
            split=True,
            overlap=overlap,
            progress=progress,
            device=device,
        )[0]
    out = out * std + mean  # [n_stems, channels, samples]
    print(f"[separate] done in {time.time() - t0:.1f}s")

    stems = out.cpu().numpy().astype(np.float32)

    if stems_dir is not None:
        stems_dir = Path(stems_dir)
        stems_dir.mkdir(parents=True, exist_ok=True)
        for name, source in zip(stem_names, out):
            dst = stems_dir / f"{name}.wav"
            save_audio(source.cpu(), str(dst), samplerate=sr, as_float=save_float)
            print(f"[separate] wrote {dst}")

    # free GPU
    del model, out, wav, wav_n
    if device == "cuda":
        torch.cuda.empty_cache()

    return sr, stem_names, stems
