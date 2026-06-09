#!/usr/bin/env python
"""PAZe Stem Shader — bake audio into a lossless, shader-readable data texture.

Pipeline:
    audio file
      -> Demucs stem separation        (lossless float WAV stems)
      -> per-stem spectral analysis     (bass/mid/treble = R/G/B per frame)
      -> lossless PNG "data texture"    (exact, what the shader samples)
      -> lossless FFV1 "blocks" video   (the watchable colored-blocks artifact)
      -> self-contained WebGL2 player    (shader reads the texture, synced to audio)

Usage:
    python paze_stem_shader.py "Audio_Input/Flying In A Wet Dream.wav"
    python paze_stem_shader.py song.wav --fps 60 --model htdemucs_ft --serve

Run with --help for all options.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from paze import analyze, encode, separate  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="paze_stem_shader",
        description="Bake an audio file into a lossless, shader-readable audio-reactive data texture.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", help="path to the input audio file (wav/flac/mp3/...)")
    p.add_argument("-o", "--outdir", default=None,
                   help="output directory (default: Output/<song name>)")

    g = p.add_argument_group("separation")
    g.add_argument("--model", default="htdemucs_ft",
                   help="Demucs model (htdemucs_ft = best 4-stem; htdemucs_6s adds guitar+piano)")
    g.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    g.add_argument("--shifts", type=int, default=1,
                   help="test-time shifts; higher = better & slower")
    g.add_argument("--overlap", type=float, default=0.25, help="segment overlap")
    g.add_argument("--reuse-stems", action="store_true",
                   help="reuse previously separated stems in the output folder if present")

    g = p.add_argument_group("analysis")
    g.add_argument("--fps", type=float, default=60.0, help="frames per second to bake")
    g.add_argument("--nfft", type=int, default=4096, help="FFT window size")
    g.add_argument("--gamma", type=float, default=0.7, help="perceptual gamma on the color values")
    g.add_argument("--smooth", type=float, default=0.0,
                   help="temporal smoothing 0..0.95 (0 = off)")

    g = p.add_argument_group("encode")
    g.add_argument("--no-blocks-video", action="store_true",
                   help="skip rendering the lossless FFV1 blocks video")
    g.add_argument("--cell", type=int, default=256, help="blocks-video cell size in px")
    g.add_argument("--serve", action="store_true",
                   help="launch a local web server and open the player in the browser")
    g.add_argument("--port", type=int, default=8000, help="port for --serve")
    return p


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

    print("=" * 70)
    print(f"PAZe Stem Shader :: {song}")
    print(f"  input : {in_path}")
    print(f"  output: {out_dir}")
    print("=" * 70)

    # 1) separate -----------------------------------------------------------
    sr = None
    stem_names = None
    stems = None
    reuse = args.reuse_stems and stems_dir.exists() and any(stems_dir.glob("*.wav"))
    if reuse:
        import soundfile as sf
        import numpy as np
        print("[separate] reusing existing stems")
        wavs = sorted(stems_dir.glob("*.wav"))
        loaded = []
        stem_names = []
        for w in wavs:
            audio, sr = sf.read(w, always_2d=True)  # [n, ch]
            loaded.append(audio.T)  # [ch, n]
            stem_names.append(w.stem)
        m = min(a.shape[1] for a in loaded)
        stems = np.stack([a[:, :m] for a in loaded], axis=0).astype("float32")
    else:
        sr, stem_names, stems = separate.separate(
            in_path,
            model_name=args.model,
            device=args.device,
            shifts=args.shifts,
            overlap=args.overlap,
            stems_dir=stems_dir,
        )

    # 2) analyze ------------------------------------------------------------
    print("[analyze] computing per-stem bass/mid/treble ...")
    data, frames, info = analyze.analyze_stems(
        stems, sr,
        fps=args.fps,
        n_fft=args.nfft,
        gamma=args.gamma,
        smooth=args.smooth,
    )
    info["song"] = song
    info["stem_names"] = stem_names
    print(f"[analyze] {frames} frames @ {args.fps} fps, stems={stem_names}")

    # 3) encode -------------------------------------------------------------
    data_png = out_dir / "data_texture.png"
    layout = encode.write_data_texture(data, data_png, info)

    # copy the source audio next to the player for in-browser playback
    audio_dst = out_dir / ("audio" + in_path.suffix.lower())
    if audio_dst.resolve() != in_path.resolve():
        shutil.copyfile(in_path, audio_dst)

    if not args.no_blocks_video:
        try:
            encode.write_blocks_video(
                data, out_dir / "blocks_lossless.mkv", info,
                audio_path=audio_dst, cell=args.cell,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[encode] WARNING: blocks video failed ({exc}); continuing")

    encode.write_metadata(out_dir / "metadata.json", info, layout,
                          extra={"data_texture": data_png.name, "audio": audio_dst.name})
    encode.write_player(
        HERE / "paze" / "player_template.html",
        out_dir / "player.html",
        info, layout, data_png.name, audio_dst.name, stem_names,
    )
    encode.write_play_bat(out_dir, port=args.port)

    print("=" * 70)
    print("DONE. Artifacts:")
    for f in sorted(out_dir.iterdir()):
        print(f"  {f.relative_to(HERE)}")
    print("=" * 70)
    print("Play it:  double-click  Output/%s/play.bat" % song)
    print("          (or run with --serve to open it now)")

    if args.serve:
        _serve(out_dir, args.port)
    return 0


def _serve(out_dir: Path, port: int) -> None:
    import functools
    import http.server
    import socketserver

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(out_dir))
    url = f"http://localhost:{port}/player.html"
    print(f"\nserving {out_dir} at {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    with socketserver.TCPServer(("", port), handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nserver stopped.")


if __name__ == "__main__":
    raise SystemExit(main())
