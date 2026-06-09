# StemShader_Pipeline — PAZe Sprite Compositor

Turn one song into an **audio-reactive sprite music video**. The track is
stem-separated, each stem drives one already-reactive GLSL shader, each shader is
rendered as a soft-edged circular **orb** that slowly **breathes** and
**meanders** on pure black, and the four orbs (plus a waveform background) are
composited by keying out the black and muxed back with the original song.

```
audio (wav / flac / mp3)
  ─►  Demucs stem separation        bass / drums / other / vocals
  ─►  per-stem 512-bin spectrum     (emulates the Web-Audio AnalyserNode the shaders expect)
  ─►  waveform background layer      full-screen, driven by one stem
  ─►  4 sprite renders               each shader fed one stem, masked into a soft orb that
                                     breathes (1/32–1/4 screen area) + meanders (Bézier paths)
                                     on pure black  →  lossless Ut Video .mkv per sprite
  ─►  screen-blend composite         black-keys the layers together (Linear-Color-Key on black)
  ─►  mux the original full song     →  YouTube-ready H.264 .mp4
```

The pipeline is **reusable**: drop any song into `Audio_Input/` and run — no code
changes. The shader↔stem pairing is reshuffled every run (the only randomized
asset choice); pass `--seed` to make a run reproducible.

---

## Requirements

- **Python 3.11+**
- An **NVIDIA / AMD / Intel GPU** with current drivers (rendering uses a headless
  OpenGL context via `moderngl`, GLSL 330; `glfw` is a fallback context path).
- **ffmpeg** on your `PATH` (used for the lossless sprite intermediates, the
  screen-blend composite, and the final mux).
- A CUDA-capable GPU is strongly recommended for Demucs separation (CPU works but
  is much slower).

## Install

```powershell
# 1) Install torch + torchaudio for YOUR CUDA build first (example: CUDA 11.8)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118

# 2) Then the rest of the deps
pip install -r requirements.txt   # demucs, moderngl, glfw, numpy, scipy, soundfile, pillow

# 3) Make sure ffmpeg is installed and on PATH
ffmpeg -version
```

## Usage

Drop a song into `Audio_Input/`, then:

```powershell
# Recommended first run: a 12-second smoke test to validate the whole chain fast.
# (This also performs the one-time Demucs separation + spectra caching.)
python paze_video.py "Audio_Input/your song.wav" --res 1080p --fps 30 --duration 12

# Full-length render at 1080p/30, reusing the stems + spectra from the smoke test:
python paze_video.py "Audio_Input/your song.wav" --res 1080p --fps 30 --reuse-stems --reuse-spectra

# 4K (spec default) — slow; no code change, just a flag:
python paze_video.py "Audio_Input/your song.wav" --res 4k --reuse-stems --reuse-spectra
```

> **Tip:** stem separation is the slow, one-time step. Always smoke-test a short
> clip first, then re-run the full length with `--reuse-stems --reuse-spectra`
> so you only pay for separation once.

### Options

```
--res {4k,1080p}    output resolution (default: 4k)
--fps 30            frame rate (default: 30)
--seed N            fix the RNG (pairing + motion); omit for random each run
--duration S        render only the first S seconds (smoke test)
--feather 0.16      orb soft-edge fraction (0..1)
--reuse-stems       reuse stems already in Output/<song>/stems
--reuse-spectra     reuse the cached spectra (Output/<song>/spectra.npz)
--crf 16            final H.264 quality (lower = better/bigger)
--tag NAME          suffix for the final filename (e.g. "test")
--waveform-stem S   which stem drives the waveform background (default: vocals)
--no-waveform       disable the waveform background layer
--waveform-only     render only the waveform background (for solo testing)
--model NAME        Demucs model (default: htdemucs_ft)
--device cuda|cpu   compute device (default: auto)
```

## Outputs (`Output/<song>/`)

| File | What |
|------|------|
| `stems/*.wav` | lossless separated stems (reused via `--reuse-stems`) |
| `spectra.npz` | cached per-stem 512-bin spectra + `spectrogram_<stem>.png` previews |
| `sprites/waveform_bg_<stem>.mkv` | the full-screen waveform background (lossless) |
| `sprites/sprite_<i>_<Shader>_<stem>.mkv` | the 4 per-sprite orb videos (lossless Ut Video, black bg) |
| `<song>_final.mp4` | the finished, composited, muxed music video |
| `<song>_test.mp4` | the short smoke-test render (when `--duration` is used) |
| `metadata.json` | resolution, fps, seed, shader↔stem pairing, motion params |

> The `Output/` folder is kept in the repo but its **contents are git-ignored** —
> renders stay on your machine. Likewise, drop your own audio into `Audio_Input/`;
> its contents are git-ignored too.

## How the shaders are fed (the one integration point)

The four shaders in `Sprites/` (`Dice`, `Meh`, `Quantum`, `Stellar`) are
Shadertoy-style and read their audio from `iChannel0` — a frequency spectrum laid
out along **x**, sampled from the frequency row (`texelFetch(...,0)` /
`texture(...,0.25)`). `paze/spectro.py` reproduces that texture per frame by
emulating the Web Audio `AnalyserNode` (fftSize 1024 → 512 bins, Blackman window,
−100…−30 dB → 0…1, smoothing 0.8). The renderer uploads each frame's row as a
512×2 `iChannel0` texture. Size and position are **audio-independent**
(`paze/motion.py`); the shaders' built-in reactivity is untouched.

## Project structure

```
StemShader_Pipeline/
├── paze_video.py          # end-to-end orchestrator (CLI) — the entry point
├── paze/
│   ├── separate.py        # Demucs stem separation
│   ├── spectro.py         # per-stem Web-Audio-style spectrum baking
│   ├── motion.py          # per-sprite breathing + Catmull-Rom meander (edge-safe)
│   ├── render.py          # headless moderngl renderer: shader → soft orb → lossless video
│   └── composite.py       # ffmpeg screen-blend of the layers + mux original song
├── Sprites/               # the GLSL shaders (Dice, Meh, Quantum, Stellar, WaveForm_*)
├── Audio_Input/           # drop your songs here (contents git-ignored)
├── Output/                # renders land here (contents git-ignored)
├── requirements.txt
└── sprite-compositor-spec.md   # design spec
```

| Module | Role |
|--------|------|
| `paze/separate.py` | Demucs stem separation |
| `paze/spectro.py` | per-stem Web-Audio-style spectrum baking |
| `paze/motion.py` | per-sprite breathing + Catmull-Rom meander (edge-safe, distinct starts) |
| `paze/render.py` | headless moderngl renderer: shader → soft orb → lossless video |
| `paze/composite.py` | ffmpeg screen-blend of the layers + mux original song |
| `paze_video.py` | end-to-end orchestrator (CLI) |

> **Legacy:** the original "stem → colored-blocks data texture → WebGL player"
> system (`paze_stem_shader.py`, `paze/analyze.py`, `paze/encode.py`,
> `paze/player_template.html`) has been superseded by this sprite compositor and
> is kept only for reference.
