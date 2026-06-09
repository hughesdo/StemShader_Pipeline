# Audio-Reactive Sprite Compositor: Coding Spec

## 0. Context for the Coding Agent

This is a **total rework** of an existing project. The existing project's only valuable, reusable component is its **stem-separation pipeline** (one music file in, four stems out). Everything else from the old concept is discarded. Open the existing project, keep the stemming, replace the rest with the system described below.

The pipeline must stay **reusable**: dropping in a different song later should produce a new video through the same flow with no code changes.

---

## 1. High-Level Concept

Separate one song into 4 stems. Each stem feeds one already-audio-reactive shader. Each shader renders as a soft-edged circular "orb" sprite that meanders and breathes (grows/shrinks) on a pure black background, rendered to its own full-length video. The 4 sprite videos are then composited via black-color keying into a single final video, with the original song muxed in.

---

## 2. Fixed Assets

**Stems (always these 4):**
- `bass.wav`
- `drums.wav`
- `other.wav`
- `vocals.wav`

**Shaders (always these 4):**
- `Dice.glsl`
- `Meh.glsl`
- `Quantum.glsl`
- `Stellar.glsl`

All 4 shaders are always used and always visible in the final render. There are exactly 4 sprites, always.

**Shader-to-stem pairing:** Randomized on every render. The 4 shaders are shuffled against the 4 stems so each shader is fed a different stem each run. Which named stem lands on which shader does not matter. The pairing is the only randomized asset choice.

---

## 3. Output / Resolution

- 16:9 landscape, YouTube-style.
- Resolution is a **setting**: 4K (3840x2160) default, 1080p (1920x1080) option.
- Final render duration = full length of the original song. Rendering stops when the song ends.
- Final audio track = the **original full song** (not the stems). Stems are used only to drive per-sprite reactivity, never muxed.

---

## 4. The Sprite (per shader)

Each sprite is one shader masked into an invisible circular boundary, animated in size and position, on a black matte.

### 4.1 Containment / Mask
- Each shader currently tends to fill the whole screen. This is not allowed. Each must be **masked and contained within a circular boundary**.
- The circle is **not drawn**. It is purely a containment mask, never a visible ring.
- The mask edge is **soft / feathered**: the shader fades gradually to black at the rim so it keys cleanly and the circular shape is not obvious.
- Everything outside the orb is **pure black** (the matte used for keying).

### 4.2 Size / "Breathing"
- The orb scales as a single unit (shader content + mask scale together), simulating moving toward and away from the camera.
- **Max size:** never larger than **1/4 of total screen area**. If it reaches the cap, it must begin shrinking. No sprite ever dominates the screen.
- **Min size:** never smaller than **~1/32 of total screen area**.
- Breathing is **constant**, **slow**, and **smooth** (gentle gliding grow/shrink).
- Each sprite breathes at its **own rate**, all different, all leaning slow.
- Breathing is **independent of audio** and independent of the position motion.

### 4.3 Position / Motion
- Sprites **meander smoothly** across the **whole screen**.
- Paths are **S-curves / Bézier curves or a mix**: smooth, organic, non-repeating.
- Motion is **slow and smooth**.
- Motion is **independent of audio**.
- **Per-sprite independence:** each sprite has its own path and its own breathing phase/rate. No two sprites move in sync. They must **start on different paths/positions** (never all begin the same way), so crossings and overlaps occur organically and look random.

### 4.4 Edge Behavior
- The orb may **touch** the edge of the viewing area but must **never render onto or past** the boundary. The entire orb stays fully on-screen at all times.
- Reaching an edge **influences direction**: the sprite gently **drifts away in the opposite direction** along a smooth curve. Not a hard bounce, just a smooth redirection back inward.

### 4.5 Audio Reactivity
- Reactivity is **already built into the shaders**. Do not rewrite that logic. The shaders simply need to be **fed their stem's audio**.
- Reactivity has **nothing to do with size or position** (those are the new, audio-independent animations added by this system).
- Each sprite is reactive **only to its assigned stem**.
- The shaders have a **natural animation that continues even when the stem is silent** at a given moment. Silence does not pause a sprite. All sprites render continuously for the full song.

> **INTEGRATION POINT (must be resolved by inspecting existing shader code):**
> Determine the audio input interface each shader expects, e.g. a Shadertoy-style FFT/audio texture (`iChannel0`) vs. an amplitude/frequency-band uniform. Wire each stem's per-frame audio into that interface. This is the single connection that must be correct; do not guess it, inspect the shaders.

---

## 5. Render Architecture (two-pass)

**Pass 1: Per-sprite render (4 separate files)**
- Render **4 separate video files**, one per sprite, each the **full duration** of the song.
- Each file: the soft-edged orb (breathing + meandering, audio-reactive to its stem) on a **pure black** background.
- These intermediate files are an intentional deliverable.

**Pass 2: Composite**
- Merge the 4 sprite videos into one final video by **keying out black** (equivalent to Adobe's **Linear Color Key** on black).
- Sprites **collide and overlap freely**: that is acceptable and expected.
- Layering order of overlapping orbs is not specified as critical (all are glow-on-black). The agent may pick a stable order.
- Mux the **original full song** onto the final composite.

---

## 6. Pipeline Summary (end to end)

1. Input: one music file.
2. Stem separation (reuse existing pipeline): produce `bass.wav`, `drums.wav`, `other.wav`, `vocals.wav`.
3. Randomly assign the 4 shaders (`Dice`, `Meh`, `Quantum`, `Stellar`) to the 4 stems.
4. For each of the 4 sprites, render a full-length video: shader fed its stem's audio, masked into a soft circular orb, breathing (slow, capped 1/4 to ~1/32 screen area) and meandering (smooth Bezier/S-curve paths, edge-avoiding, independent starts) on pure black.
5. Composite the 4 sprite videos with a black color key (Linear Color Key) into one video; overlaps allowed.
6. Mux the original full song.
7. Output final video at the chosen resolution (4K default / 1080p option).

---

## 7. Open Item for Planning Mode

The **shader audio input interface** (Section 4.5) is the one detail that must be discovered from the existing shader source rather than assumed. Everything else above is fully specified.
