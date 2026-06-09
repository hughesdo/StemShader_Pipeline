#!/usr/bin/env python
"""PAZe Sprite Compositor — audio-reactive sprite music videos.

Pipeline (reusable: drop in any song, no code changes):

    audio file
      -> Demucs stem separation         (bass / drums / other / vocals)   [reused]
      -> per-stem 512-bin spectrum       (Web-Audio AnalyserNode emulation)
      -> 4 sprite renders                (each shader fed one stem, masked into a
                                          soft circular orb that breathes + meanders
                                          on pure black; lossless FFV1 per sprite)
      -> screen-blend composite          (black-key the four orbs together)
      -> mux the original full song      (-> YouTube-ready H.264 mp4)

Usage:
    python paze_video.py "Audio_Input/Heavy Metal Reply.wav"
    python paze_video.py song.wav --res 1080p --fps 30
    python paze_video.py song.wav --duration 12 --reuse-stems   # smoke test
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from paze import composite, motion, render, separate, spectro  # noqa: E402

# Fixed shader set (spec section 2), in a stable order.
SHADERS = ["Dice", "Meh", "Quantum", "Stellar"]
RES_PRESETS = {"4k": (3840, 2160), "1080p": (1920, 1080)}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="paze_video",
        description="Render an audio-reactive sprite music video from one song.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", help="path to the input audio file")
    p.add_argument("-o", "--outdir", default=None, help="output dir (default: Output/<song>)")
    p.add_argument("--res", choices=list(RES_PRESETS), default="4k", help="output resolution")
    p.add_argument("--fps", type=float, default=30.0, help="frames per second")
    p.add_argument("--seed", type=int, default=None, help="RNG seed (default: random each run)")
    p.add_argument("--duration", type=float, default=None,
                   help="render only the first N seconds (smoke test)")
    p.add_argument("--feather", type=float, default=0.16, help="orb soft-edge fraction 0..1")
    p.add_argument("--shaders-dir", default=str(HERE / "Sprites"), help="folder with the 4 .glsl shaders")
    p.add_argument("--model", default="htdemucs_ft", help="Demucs model")
    p.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    p.add_argument("--reuse-stems", action="store_true", help="reuse stems on disk if present")
    p.add_argument("--reuse-spectra", action="store_true", help="reuse cached spectra if present")
    p.add_argument("--crf", type=int, default=16, help="final H.264 CRF (lower = higher quality)")
    p.add_argument("--tag", default=None, help="suffix for the final filename (e.g. 'test')")
    p.add_argument("--waveform-stem", default="vocals",
                   help="which stem drives the Waveform background layer")
    p.add_argument("--no-waveform", action="store_true", help="disable the Waveform background")
    p.add_argument("--waveform-only", action="store_true",
                   help="render only the Waveform background (for solo testing)")
    return p


def _load_stems_from_disk(stems_dir: Path):
    import soundfile as sf
    wavs = sorted(stems_dir.glob("*.wav"))
    loaded, names, sr = [], [], None
    for w in wavs:
        audio, sr = sf.read(w, always_2d=True)  # [n, ch]
        loaded.append(audio.T)                  # [ch, n]
        names.append(w.stem)
    m = min(a.shape[1] for a in loaded)
    stems = np.stack([a[:, :m] for a in loaded], axis=0).astype("float32")
    return sr, names, stems


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    in_path = Path(args.input)
    if not in_path.exists():
        print(f"error: input not found: {in_path}", file=sys.stderr)
        return 2

    song = in_path.stem
    out_dir = Path(args.outdir) if args.outdir else (HERE / "Output" / song)
    out_dir.mkdir(parents=True, exist_ok=True)
    stems_dir = out_dir / "stems"
    W, H = RES_PRESETS[args.res]
    seed = args.seed if args.seed is not None else int(time.time()) & 0x7FFFFFFF

    print("=" * 72)
    print(f"PAZe Sprite Compositor :: {song}")
    print(f"  input : {in_path}")
    print(f"  output: {out_dir}")
    print(f"  res   : {W}x{H}  fps: {args.fps}  seed: {seed}"
          + (f"  duration: {args.duration}s" if args.duration else ""))
    print("=" * 72)

    # 1) stems ------------------------------------------------------------
    reuse = args.reuse_stems and stems_dir.exists() and any(stems_dir.glob("*.wav"))
    if reuse:
        print("[separate] reusing stems on disk")
        sr, stem_names, stems = _load_stems_from_disk(stems_dir)
    else:
        sr, stem_names, stems = separate.separate(
            in_path, model_name=args.model, device=args.device, stems_dir=stems_dir)
    print(f"[separate] sr={sr} stems={stem_names} shape={stems.shape}")

    # 2) per-stem spectra -------------------------------------------------
    cached = spectro.load_spectra(out_dir) if args.reuse_spectra else None
    if cached is not None and cached[0].shape[0] == len(stem_names):
        spectra, _ = cached
        frames = spectra.shape[1]
        print(f"[spectro] reusing cached spectra {spectra.shape}")
        sinfo = {"frames": int(frames), "fps": float(args.fps)}
    else:
        spectra, frames, sinfo = spectro.analyze_spectra(stems, sr, fps=args.fps)
        spectro.save_spectra(spectra, stem_names, out_dir)
    print(f"[spectro] {frames} frames @ {args.fps} fps, spectra={spectra.shape}")

    n_frames = frames if args.duration is None else min(frames, int(args.duration * args.fps))
    shaders_dir = Path(args.shaders_dir)
    sprites_dir = out_dir / "sprites"
    sprites_dir.mkdir(exist_ok=True)

    renderer = render.Renderer(W, H)
    layer_videos = []          # composite order: waveform background first, then orbs
    pairing = []
    waveform_info = None
    try:
        # --- Waveform background layer (full-screen, driven by one stem) ----
        if not args.no_waveform:
            widx = stem_names.index(args.waveform_stem) if args.waveform_stem in stem_names \
                else (stem_names.index("vocals") if "vocals" in stem_names else 0)
            waveform = spectro.compute_waveform(stems[widx], sr, args.fps)
            wf_out = sprites_dir / f"waveform_bg_{stem_names[widx]}.mkv"
            renderer.render_waveform(
                shaders_dir / "WaveForm_Image.glsl", shaders_dir / "WaveForm_BufferA.glsl",
                waveform, args.fps, wf_out, n_frames=n_frames)
            layer_videos.append(wf_out)
            waveform_info = {"stem": stem_names[widx], "video": wf_out.name}

        # --- 4 orb sprites (randomized shader<->stem pairing) --------------
        if not args.waveform_only:
            rng = np.random.default_rng(seed)
            shader_order = list(SHADERS)
            rng.shuffle(shader_order)
            # distinct starting regions so no two sprites begin in the same place
            anchors = [(0.27, 0.30), (0.73, 0.30), (0.27, 0.70), (0.73, 0.70)]
            rng.shuffle(anchors)
            for i, shader in enumerate(shader_order):
                pairing.append({
                    "sprite": i, "shader": shader, "stem": stem_names[i], "stem_index": i,
                    "motion_seed": int(rng.integers(0, 2**31 - 1)), "start_anchor": anchors[i],
                })
            print("[pair] " + ", ".join(f"{p['shader']}<-{p['stem']}" for p in pairing))

            for i, p in enumerate(pairing):
                presence = spectro.stem_presence(spectra[p["stem_index"]])  # shrink on silence
                centers, radii, mparams = motion.build_sprite_motion(
                    W, H, args.fps, frames, seed=p["motion_seed"],
                    start_anchor=p["start_anchor"], presence=presence,
                    phase_offset=i * (math.pi / 2.0))     # spread start sizes
                p["motion"] = mparams
                out_v = sprites_dir / f"sprite_{p['sprite']}_{p['shader']}_{p['stem']}.mkv"
                renderer.render_sprite(
                    shaders_dir / f"{p['shader']}.glsl", spectra[p["stem_index"]],
                    centers, radii, args.fps, out_v, feather=args.feather, n_frames=n_frames)
                layer_videos.append(out_v)
    finally:
        renderer.release()

    # composite + mux original song --------------------------------------
    tag = args.tag if args.tag is not None else (
        "waveform_test" if args.waveform_only else ("test" if args.duration else None))
    final_name = f"{song}_{tag}.mp4" if tag else f"{song}_final.mp4"
    final_path = out_dir / final_name
    composite.composite(layer_videos, in_path, final_path, fps=args.fps, crf=args.crf)

    # metadata -----------------------------------------------------------
    meta = {
        "song": song, "input": str(in_path), "resolution": [W, H],
        "fps": float(args.fps), "frames_rendered": int(n_frames), "frames_total": int(frames),
        "seed": int(seed), "feather": float(args.feather),
        "spectrum": {k: sinfo.get(k) for k in ("n_bins", "n_fft", "min_db", "max_db", "smoothing")},
        "waveform": waveform_info,
        "pairing": pairing,
        "layers": [v.name for v in layer_videos],
        "final": final_path.name,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"DONE -> {final_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
