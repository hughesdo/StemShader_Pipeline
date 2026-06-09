"""Headless sprite renderer.

Each of the four Shadertoy shaders (`Sprites/*.glsl`) is wrapped in a fragment
shell that:

* feeds the shader its stem's per-frame spectrum as ``iChannel0`` (Shadertoy
  audio-texture convention), and
* masks the (otherwise full-screen) shader into a **soft-edged circular orb**
  that **scales** (breathing) and **moves** (meander) as a single unit on a
  **pure black** background.

Because the shaders normalise ``fragCoord`` by ``iResolution``, setting
``iResolution`` to the orb's bounding box (``2R``) makes the shader content grow
and shrink with the orb (a "toward / away from camera" effect). Cost is kept
proportional to orb area by discarding pixels outside the orb before the
expensive shader loop runs.

Frames are read back from a 1080p/4K framebuffer and piped as raw RGB into an
ffmpeg process that writes a lossless FFV1 ``.mkv`` per sprite (mostly-black
frames compress very well and keep the glow clean for black-keying).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

try:
    import moderngl
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"moderngl is required for rendering: {exc}")


VERTEX_SRC = """#version 330 core
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
"""

# Wrapper around each Shadertoy shader. The shader source (helpers + mainImage)
# is spliced in at {SHADER}. iResolution is the orb's square box (2R); uCanvas is
# the full frame so we can flip gl_FragCoord to a top-left origin to match the
# CPU-side motion coordinates (the final image is vflipped by ffmpeg).
FRAG_TEMPLATE = """#version 330 core
uniform vec3 iResolution;     // orb box: vec3(2R, 2R, 1)
uniform float iTime;          // global song time (s)
uniform sampler2D iChannel0;  // 512x2 stem spectrum, row 0 = FFT
uniform vec2 uCanvas;         // full frame (W, H)
uniform vec2 uOrbCenter;      // orb centre in px, top-left origin
uniform float uOrbRadius;     // orb radius in px
uniform float uFeather;       // soft-edge fraction (0..1)

out vec4 outColor;

// ----- shader source -----
{SHADER}
// ----- end shader source -----

void main() {
    vec2 fc = vec2(gl_FragCoord.x, uCanvas.y - gl_FragCoord.y); // top-left origin
    float dist = distance(fc, uOrbCenter);
    if (dist > uOrbRadius) { outColor = vec4(0.0, 0.0, 0.0, 1.0); return; }

    vec2 localFC = fc - (uOrbCenter - vec2(uOrbRadius)); // 0..2R, matches iResolution
    vec4 col = vec4(0.0);
    mainImage(col, localFC);

    float edge = uOrbRadius * (1.0 - clamp(uFeather, 0.0, 0.95));
    float m = 1.0 - smoothstep(edge, uOrbRadius, dist);   // soft circular mask
    outColor = vec4(max(col.rgb, 0.0) * m, 1.0);          // glow on pure black
}
"""


# Waveform is a full-screen *background* (no orb mask) rendered in two passes,
# like its Shadertoy original: BufferA is a feedback buffer that scrolls a
# time-domain waveform history; Image raymarches that buffer. fragCoord is fed
# Shadertoy-native (bottom-origin) and the final frame is vflipped by ffmpeg.
WF_BUFFER_TEMPLATE = """#version 330 core
uniform vec3 iResolution;
uniform float iTime;
uniform sampler2D iChannel0;   // BufferA feedback (previous frame)
uniform sampler2D iChannel1;   // audio waveform (512x2, 0.5 = silence)
out vec4 outColor;
{SHADER}
void main() {
    vec4 c = vec4(0.0);
    mainImage(c, gl_FragCoord.xy);
    outColor = c;
}
"""

WF_IMAGE_TEMPLATE = """#version 330 core
uniform vec3 iResolution;
uniform float iTime;
uniform sampler2D iChannel0;   // BufferA
out vec4 outColor;
{SHADER}
void main() {
    vec4 c = vec4(0.0);
    mainImage(c, gl_FragCoord.xy);
    // Small black-floor so the raymarch fog keys to true black (clean compositing)
    outColor = vec4(max(c.rgb - 0.03, 0.0), 1.0);
}
"""


def _set(prog, name, value) -> None:
    """Set a uniform only if the (possibly optimised-out) uniform exists."""
    u = prog.get(name, None)
    if u is not None:
        u.value = value


def _ffmpeg_writer(out_path: Path, width: int, height: int, fps: float,
                   ffmpeg: str = "ffmpeg") -> subprocess.Popen:
    # Ut Video: fast, lossless, robust planar-RGB intermediate. (FFV1's
    # slice-CRC path occasionally produced corrupt slices that surfaced as a
    # decode error in the final mux; Ut Video has no such fragility.)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-",
        "-vf", "vflip",                      # GL is bottom-origin
        "-c:v", "utvideo", "-pix_fmt", "gbrp",
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


class Renderer:
    """Reusable headless GL renderer (one context, many sprites)."""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        try:
            self.ctx = moderngl.create_standalone_context()
        except Exception:  # pragma: no cover - fallback path
            import glfw
            if not glfw.init():
                raise RuntimeError("could not init glfw for GL context fallback")
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
            self._win = glfw.create_window(64, 64, "paze", None, None)
            glfw.make_context_current(self._win)
            self.ctx = moderngl.create_context()

        self.fbo = self.ctx.framebuffer(
            color_attachments=[self.ctx.texture((width, height), 4)]
        )
        self.vbo = self.ctx.buffer(
            np.array([-1, -1, 3, -1, -1, 3], dtype="f4").tobytes()
        )
        # iChannel0: 512 (freq) x 2 (rows), single float channel, linear-filtered.
        self.chan = self.ctx.texture((512, 2), 1, dtype="f4")
        self.chan.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.chan.repeat_x = False
        self.chan.repeat_y = False

    def _program(self, shader_path: Path):
        src = Path(shader_path).read_text(encoding="utf-8")
        frag = FRAG_TEMPLATE.replace("{SHADER}", src)
        try:
            prog = self.ctx.program(vertex_shader=VERTEX_SRC, fragment_shader=frag)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"shader compile failed for {shader_path.name}:\n{exc}")
        vao = self.ctx.simple_vertex_array(prog, self.vbo, "aPos")
        return prog, vao

    def render_sprite(
        self,
        shader_path: str | Path,
        spectrum: np.ndarray,      # [frames, 512] float32 0..1
        centers: np.ndarray,       # [frames, 2] px (top-left origin)
        radii: np.ndarray,         # [frames] px
        fps: float,
        out_path: str | Path,
        feather: float = 0.16,
        n_frames: int | None = None,
        progress_every: int = 300,
        ffmpeg: str = "ffmpeg",
    ) -> Path:
        shader_path = Path(shader_path)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        prog, vao = self._program(shader_path)

        total = spectrum.shape[0] if n_frames is None else min(n_frames, spectrum.shape[0])
        W, H = self.width, self.height

        # static uniforms
        prog["iChannel0"].value = 0
        prog["uCanvas"].value = (float(W), float(H))
        prog["uFeather"].value = float(feather)

        writer = _ffmpeg_writer(out_path, W, H, fps, ffmpeg=ffmpeg)
        print(f"[render] {shader_path.stem:8s} -> {out_path.name}  ({total} frames @ {W}x{H})")
        try:
            for f in range(total):
                r = float(radii[f])
                cx, cy = float(centers[f, 0]), float(centers[f, 1])
                # upload this frame's spectrum into both rows of iChannel0
                row = spectrum[f].astype("f4")
                self.chan.write(np.repeat(row[None, :], 2, axis=0).tobytes())
                self.chan.use(0)

                prog["iResolution"].value = (2.0 * r, 2.0 * r, 1.0)
                prog["iTime"].value = f / float(fps)
                prog["uOrbCenter"].value = (cx, cy)
                prog["uOrbRadius"].value = r

                self.fbo.use()
                self.ctx.clear(0.0, 0.0, 0.0, 1.0)
                vao.render(moderngl.TRIANGLES, vertices=3)

                writer.stdin.write(self.fbo.read(components=3, alignment=1))
                if progress_every and (f + 1) % progress_every == 0:
                    print(f"[render]   {shader_path.stem}: {f + 1}/{total}")
        finally:
            writer.stdin.close()
            ret = writer.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited {ret} for {out_path}")
        prog.release()
        vao.release()
        return out_path

    def render_waveform(
        self,
        image_path: str | Path,
        buffer_path: str | Path,
        waveform: np.ndarray,      # [frames, 512] float32 0..1 (0.5 = silence)
        fps: float,
        out_path: str | Path,
        n_frames: int | None = None,
        progress_every: int = 300,
        ffmpeg: str = "ffmpeg",
    ) -> Path:
        """Render the two-pass Waveform background to a full-screen video."""
        image_path, buffer_path = Path(image_path), Path(buffer_path)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        W, H = self.width, self.height

        try:
            buf_prog = self.ctx.program(
                vertex_shader=VERTEX_SRC,
                fragment_shader=WF_BUFFER_TEMPLATE.replace("{SHADER}", buffer_path.read_text(encoding="utf-8")))
            img_prog = self.ctx.program(
                vertex_shader=VERTEX_SRC,
                fragment_shader=WF_IMAGE_TEMPLATE.replace("{SHADER}", image_path.read_text(encoding="utf-8")))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"waveform shader compile failed:\n{exc}")
        buf_vao = self.ctx.simple_vertex_array(buf_prog, self.vbo, "aPos")
        img_vao = self.ctx.simple_vertex_array(img_prog, self.vbo, "aPos")

        # ping-pong feedback buffers (float, full resolution)
        bufs = [self.ctx.texture((W, H), 4, dtype="f4") for _ in range(2)]
        buf_fbos = []
        for b in bufs:
            b.filter = (moderngl.LINEAR, moderngl.LINEAR)
            b.repeat_x = b.repeat_y = False
            fbo = self.ctx.framebuffer(color_attachments=[b])
            fbo.use(); self.ctx.clear(0.0, 0.0, 0.0, 1.0)
            buf_fbos.append(fbo)

        wave = self.ctx.texture((512, 2), 1, dtype="f4")
        wave.filter = (moderngl.LINEAR, moderngl.LINEAR)
        wave.repeat_x = wave.repeat_y = False

        total = waveform.shape[0] if n_frames is None else min(n_frames, waveform.shape[0])
        _set(buf_prog, "iChannel0", 0)
        _set(buf_prog, "iChannel1", 1)
        _set(buf_prog, "iResolution", (float(W), float(H), 1.0))
        _set(img_prog, "iChannel0", 0)
        _set(img_prog, "iResolution", (float(W), float(H), 1.0))

        writer = _ffmpeg_writer(out_path, W, H, fps, ffmpeg=ffmpeg)
        print(f"[render] Waveform -> {out_path.name}  ({total} frames @ {W}x{H}, 2-pass)")
        cur = 0
        try:
            for f in range(total):
                row = waveform[f].astype("f4")
                wave.write(np.repeat(row[None, :], 2, axis=0).tobytes())
                nxt = cur ^ 1
                t = f / float(fps)

                # Pass 1: BufferA (feedback + new audio) -> bufs[nxt]
                _set(buf_prog, "iTime", t)
                bufs[cur].use(0); wave.use(1)
                buf_fbos[nxt].use()
                buf_vao.render(moderngl.TRIANGLES, vertices=3)

                # Pass 2: Image raymarch of BufferA -> screen
                _set(img_prog, "iTime", t)
                bufs[nxt].use(0)
                self.fbo.use(); self.ctx.clear(0.0, 0.0, 0.0, 1.0)
                img_vao.render(moderngl.TRIANGLES, vertices=3)

                writer.stdin.write(self.fbo.read(components=3, alignment=1))
                cur = nxt
                if progress_every and (f + 1) % progress_every == 0:
                    print(f"[render]   Waveform: {f + 1}/{total}")
        finally:
            writer.stdin.close()
            ret = writer.wait()
        for fbo in buf_fbos:
            fbo.release()
        for b in bufs:
            b.release()
        wave.release(); buf_prog.release(); img_prog.release()
        buf_vao.release(); img_vao.release()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited {ret} for {out_path}")
        return out_path

    def release(self):
        try:
            self.chan.release()
            self.fbo.release()
            self.vbo.release()
            self.ctx.release()
        except Exception:  # noqa: BLE001
            pass
