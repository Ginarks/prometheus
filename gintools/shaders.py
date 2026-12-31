"""Pluggable GLSL 3.30 Style & Post-Process Shader Manager (`gintools/shaders.py`).

Lets users **and Prometheus** inspect, register, hot-swap, save, and load custom screen-space
GLSL 3.30 Core shaders directly inside our in-house GPU EGL engine (`gpu_renderer.py`),
`world-view` (`world_inspect.py`), and `studio_inspect.py` — zero Blender, zero browser, 60+ FPS!

Built-in presets:
  - `default` : Native PBR + ACES shoulder + atmospheric sky dome & fog
  - `pixel`   : Retro pixel-art (4x4 Bayer ordered dithering + color quantization)
  - `cel`     : Anime / toon cel-shading (stepped luminance bands + Sobel ink outlines)
  - `crt`     : Retro CRT monitor (barrel curve, scanlines, chromatic aberration, vignette)
  - `wave`    : Audio/pulse-reactive sonar sound-wave shader (ripples + live waveform ribbon!)
  - `echo`    : True 3D depth-buffer echolocation — pitch-black void revealed ONLY by vibration shells!
  - `cyber`   : Cyberpunk neon Sobel hologram edge glow (cyan/magenta scan sweep)
  - `noir`    : High-contrast film noir monochrome (+ subtle crimson accent & film grain)

Every post-process fragment shader receives:
  - `in vec2 v_uv;`
  - `uniform sampler2D u_scene;`      (unit 0, RGBA8 scene render)
  - `uniform sampler2D u_depth;`      (unit 1, hardware 24-bit depth buffer [0..1])
  - `uniform vec2 u_resolution;`      (width, height in pixels)
  - `uniform float u_time;`           (animation / elapsed time in seconds)
  - `uniform float u_audio;`          (0..1 live audio/pulse amplitude for reactive shaders)
  - `uniform float u_intensity;`      (0..2 effect strength, default 1.0)
  - `uniform float u_znear;`          (camera near clip plane)
  - `uniform float u_zfar;`           (camera far clip plane)
  - `uniform mat4 u_inv_vp;`          (inverse View-Projection for true 3D world position!)
  - `uniform vec3 u_pulse_origin;`    (3D world origin of footstep / sonar / roar vibration!)
  - `uniform float u_pulse_age;`      (seconds since last vibration pulse)
  - `uniform vec3 u_cam_pos;`         (camera world position)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

POST_VERT_SRC = """#version 330 core
out vec2 v_uv;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

BUILTIN_SHADERS: dict[str, dict[str, Any]] = {
    "default": {
        "desc": "Native PBR + filmic shoulder + sky/fog",
        "frag": None,
    },
    "pixel": {
        "desc": "Retro pixel-art with 4x4 Bayer dithering & quantized palette",
        "frag": """#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform vec2 u_resolution;
uniform float u_time;
uniform float u_audio;
uniform float u_intensity;
out vec4 frag_col;

float bayer4(vec2 p) {
    ivec2 ip = ivec2(mod(floor(p), 4.0));
    int m[16] = int[16](
         0,  8,  2, 10,
        12,  4, 14,  6,
         3, 11,  1,  9,
        15,  7, 13,  5
    );
    return (float(m[ip.y * 4 + ip.x]) + 0.5) / 16.0 - 0.5;
}

void main() {
    float px = max(2.0, round(mix(2.0, 6.0, clamp(u_intensity, 0.0, 1.6))));
    vec2 grid = max(vec2(16.0), u_resolution / px);
    vec2 puv = (floor(v_uv * grid) + 0.5) / grid;
    vec3 col = texture(u_scene, puv).rgb;
    float levels = mix(20.0, 8.0, clamp(u_intensity * 0.7, 0.0, 1.0));
    float dither = bayer4(v_uv * grid) / levels * 0.9;
    col = floor(clamp(col + dither, 0.0, 1.0) * levels + 0.5) / levels;
    // Slight warm saturation boost for crisp retro pop
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(lum), col, 1.18);
    frag_col = vec4(clamp(col, 0.0, 1.0), 1.0);
}
""",
    },
    "cel": {
        "desc": "Anime toon cel-shading with crisp Sobel ink outlines",
        "frag": """#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform vec2 u_resolution;
uniform float u_time;
uniform float u_audio;
uniform float u_intensity;
out vec4 frag_col;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

void main() {
    vec2 t = 1.15 / max(vec2(1.0), u_resolution);
    float tl = luma(texture(u_scene, v_uv + vec2(-t.x,  t.y)).rgb);
    float tc = luma(texture(u_scene, v_uv + vec2( 0.0,  t.y)).rgb);
    float tr = luma(texture(u_scene, v_uv + vec2( t.x,  t.y)).rgb);
    float ml = luma(texture(u_scene, v_uv + vec2(-t.x,  0.0)).rgb);
    float mr = luma(texture(u_scene, v_uv + vec2( t.x,  0.0)).rgb);
    float bl = luma(texture(u_scene, v_uv + vec2(-t.x, -t.y)).rgb);
    float bc = luma(texture(u_scene, v_uv + vec2( 0.0, -t.y)).rgb);
    float br = luma(texture(u_scene, v_uv + vec2( t.x, -t.y)).rgb);
    float gx = -tl - 2.0*ml - bl + tr + 2.0*mr + br;
    float gy = -tl - 2.0*tc - tr + bl + 2.0*bc + br;
    float edge = smoothstep(0.16, 0.34, sqrt(gx*gx + gy*gy) * clamp(u_intensity, 0.4, 2.0));

    vec3 col = texture(u_scene, v_uv).rgb;
    float lum = luma(col);
    float band = (lum < 0.22) ? 0.20 : (lum < 0.48 ? 0.46 : (lum < 0.74 ? 0.72 : 0.96));
    vec3 toon = col * (band / max(0.05, lum));
    toon = mix(vec3(luma(toon)), toon, 1.24);
    vec3 out_col = mix(toon, vec3(0.06, 0.07, 0.11), edge * 0.92);
    frag_col = vec4(clamp(out_col, 0.0, 1.0), 1.0);
}
""",
    },
    "crt": {
        "desc": "Retro CRT monitor with barrel curve, scanlines & RGB fringe",
        "frag": """#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform vec2 u_resolution;
uniform float u_time;
uniform float u_audio;
uniform float u_intensity;
out vec4 frag_col;

void main() {
    vec2 cc = v_uv * 2.0 - 1.0;
    float r2 = dot(cc, cc);
    vec2 cuv = (cc * (1.0 + 0.065 * clamp(u_intensity, 0.0, 1.5) * r2)) * 0.5 + 0.5;
    if (cuv.x < 0.0 || cuv.x > 1.0 || cuv.y < 0.0 || cuv.y > 1.0) {
        frag_col = vec4(0.02, 0.02, 0.03, 1.0);
        return;
    }
    float ca = 0.0022 * clamp(u_intensity, 0.0, 2.0);
    float r = texture(u_scene, cuv + vec2( ca, 0.0)).r;
    float g = texture(u_scene, cuv).g;
    float b = texture(u_scene, cuv - vec2( ca, 0.0)).b;
    vec3 col = vec3(r, g, b);
    float scan = 0.86 + 0.14 * sin(cuv.y * u_resolution.y * 1.9);
    float triad = 0.95 + 0.05 * sin(cuv.x * u_resolution.x * 2.6);
    float vig = 1.0 - 0.34 * pow(clamp(r2 * 0.55, 0.0, 1.0), 1.4);
    float flick = 0.985 + 0.015 * sin(u_time * 38.0);
    frag_col = vec4(clamp(col * scan * triad * vig * flick * 1.08, 0.0, 1.0), 1.0);
}
""",
    },
    "wave": {
        "desc": "Audio/pulse-reactive sonar sound-wave shader with oscilloscope ribbon",
        "frag": """#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform vec2 u_resolution;
uniform float u_time;
uniform float u_audio;
uniform float u_intensity;
out vec4 frag_col;

void main() {
    float aspect = u_resolution.x / max(1.0, u_resolution.y);
    float amp = max(0.32, clamp(u_audio, 0.0, 1.0) + 0.32 * (0.5 + 0.5 * sin(u_time * 2.6)));
    vec2 ctr = vec2(0.5, 0.48);
    vec2 dvec = (v_uv - ctr) * vec2(aspect, 1.0);
    float dist = length(dvec);

    // Acoustic radial ripple distortion
    float ripple = sin(dist * 34.0 - u_time * 6.5) * exp(-dist * 1.5);
    vec2 dir = (dist > 1e-4) ? (dvec / dist) : vec2(0.0);
    vec2 wuv = v_uv + dir * ripple * 0.006 * amp * clamp(u_intensity, 0.0, 2.0);
    float shift = abs(ripple) * 0.0035 * amp;
    vec3 col = vec3(
        texture(u_scene, wuv + vec2( shift, 0.0)).r,
        texture(u_scene, wuv).g,
        texture(u_scene, wuv - vec2( shift, 0.0)).b
    );

    // Darken slightly into cool sonar night so glowing sound waves pop vividly
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    vec3 base = mix(vec3(0.04, 0.10, 0.18), col * vec3(0.58, 0.92, 1.12), 0.72);

    // Sweeping concentric sonar wave rings
    float ring1 = pow(max(0.0, sin(dist * 26.0 - u_time * 5.2)), 14.0) * exp(-dist * 0.9);
    float ring2 = pow(max(0.0, sin(dist * 14.0 - u_time * 2.8 + 1.4)), 10.0) * 0.65;
    vec3 wave_col = vec3(0.18, 0.92, 1.0) * ring1 + vec3(0.95, 0.28, 0.78) * ring2 * (0.45 + 0.55 * amp);

    // Edge highlight energized by the acoustic pulse
    vec2 t = 1.1 / max(vec2(1.0), u_resolution);
    float e = abs(lum - dot(texture(u_scene, v_uv + vec2(t.x, 0.0)).rgb, vec3(0.299, 0.587, 0.114)))
            + abs(lum - dot(texture(u_scene, v_uv + vec2(0.0, t.y)).rgb, vec3(0.299, 0.587, 0.114)));
    wave_col += vec3(0.20, 0.95, 0.85) * smoothstep(0.04, 0.18, e) * (0.55 + 0.75 * abs(ripple));

    // Bottom horizontal oscilloscope sound-wave ribbon
    float wy = 0.12
        + 0.042 * amp * sin(v_uv.x * 26.0 - u_time * 7.2)
        + 0.018 * amp * sin(v_uv.x * 62.0 + u_time * 11.4)
        + 0.012 * amp * cos(v_uv.x * 11.0 - u_time * 3.1);
    float d_rib = abs(v_uv.y - wy);
    float rib = exp(-d_rib * 165.0) + 0.35 * exp(-d_rib * 38.0);
    wave_col += mix(vec3(0.20, 0.92, 1.0), vec3(1.0, 0.35, 0.82), v_uv.x) * rib * 1.15;

    frag_col = vec4(clamp(base + wave_col * clamp(u_intensity, 0.2, 2.0), 0.0, 1.0), 1.0);
}
""",
    },
    "echo": {
        "desc": "True 3D echolocation — pitch-black void visible ONLY through expanding vibration shells!",
        "frag": """#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform sampler2D u_depth;
uniform vec2 u_resolution;
uniform float u_time;
uniform float u_audio;
uniform float u_intensity;
uniform float u_znear;
uniform float u_zfar;
uniform mat4 u_inv_vp;
uniform vec3 u_pulse_origin;
uniform float u_pulse_age;
uniform vec3 u_cam_pos;
out vec4 frag_col;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

float linear_depth(float d) {
    float ndc = d * 2.0 - 1.0;
    return (2.0 * u_znear * u_zfar) / max(1e-4, u_zfar + u_znear - ndc * (u_zfar - u_znear));
}

vec3 world_pos_from_depth(vec2 uv, float d) {
    vec4 clip = vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
    vec4 wp = u_inv_vp * clip;
    return wp.xyz / max(1e-5, wp.w);
}

void main() {
    float d0 = texture(u_depth, v_uv).r;
    // Empty sky stays PURE pitch-black void — you can ONLY see solid vibrating geometry!
    if (d0 >= 0.9994) {
        frag_col = vec4(0.0, 0.002, 0.006, 1.0);
        return;
    }
    vec3 wp = world_pos_from_depth(v_uv, d0);
    float dist = length(wp - u_pulse_origin);
    float ld0 = linear_depth(d0);

    // True 3D geometric edge detector (depth silhouette + surface normal/albedo creases)
    vec2 t = 1.25 / max(vec2(1.0), u_resolution);
    float d_r = linear_depth(texture(u_depth, v_uv + vec2( t.x, 0.0)).r);
    float d_l = linear_depth(texture(u_depth, v_uv + vec2(-t.x, 0.0)).r);
    float d_u = linear_depth(texture(u_depth, v_uv + vec2( 0.0,  t.y)).r);
    float d_d = linear_depth(texture(u_depth, v_uv + vec2( 0.0, -t.y)).r);
    float dep_edge = (abs(d_r - ld0) + abs(d_l - ld0) + abs(d_u - ld0) + abs(d_d - ld0)) / max(0.35, ld0);
    dep_edge = smoothstep(0.025, 0.14, dep_edge);

    float l0 = luma(texture(u_scene, v_uv).rgb);
    float col_edge = abs(luma(texture(u_scene, v_uv + vec2(t.x, 0.0)).rgb) - l0)
                   + abs(luma(texture(u_scene, v_uv + vec2(0.0, t.y)).rgb) - l0);
    col_edge = smoothstep(0.04, 0.22, col_edge);
    float contour = clamp(dep_edge * 1.15 + col_edge * 0.72, 0.0, 1.0);

    // Expanding 3D spherical vibration shells (primary footstep/sonar + trailing harmonic waves!)
    float max_r = max(14.0, length(u_cam_pos - u_pulse_origin) * 1.75);
    float speed = max_r * 0.36;
    float p_amp = max(0.55, clamp(u_audio, 0.0, 1.0) + 0.35);
    float r_main = mod(u_pulse_age * speed, max_r * 1.18);
    float r_harm1 = mod((u_pulse_age + 1.15) * speed, max_r * 1.18);
    float r_harm2 = mod((u_pulse_age + 2.30) * speed, max_r * 1.18);

    // Sharp bright leading wavefront + exponentially fading echo wake behind it
    float front_m = exp(-pow((dist - r_main) / max(0.30, max_r * 0.028), 2.0));
    float wake_m  = (dist < r_main) ? exp(-(r_main - dist) / max(1.2, max_r * 0.22)) * 0.85 : 0.0;
    float front_1 = exp(-pow((dist - r_harm1) / max(0.36, max_r * 0.036), 2.0)) * 0.65;
    float wake_1  = (dist < r_harm1) ? exp(-(r_harm1 - dist) / max(1.2, max_r * 0.16)) * 0.42 : 0.0;
    float front_2 = exp(-pow((dist - r_harm2) / max(0.42, max_r * 0.044), 2.0)) * 0.45;

    // Fine standing-wave micro-rings shimmering inside the echo wake (surface vibration feel!)
    float micro = 0.55 + 0.45 * sin(dist * (38.0 / max(1.0, max_r * 0.08)) - u_time * 9.0);
    float reveal = clamp((front_m + wake_m + front_1 + wake_1 + front_2) * p_amp, 0.0, 1.35);

    // Subtle origin glow right under hero's feet / sound source
    float origin_glow = exp(-dist * 1.15) * 0.55 * p_amp;

    // Palette: ice-white leading vibration crest -> electric cyan contours -> deep indigo fade -> black
    vec3 c_crest = vec3(0.88, 0.99, 1.0);
    vec3 c_edge  = vec3(0.14, 0.88, 1.0);
    vec3 c_harm  = vec3(0.42, 0.48, 1.0);
    vec3 c_surf  = vec3(0.03, 0.14, 0.26);

    vec3 out_col = vec3(0.0);
    out_col += c_surf * reveal * micro * (0.55 + 0.45 * l0);
    out_col += c_edge * contour * (wake_m * 1.25 + front_m * 1.8 + origin_glow);
    out_col += c_harm * contour * (wake_1 + front_1 + front_2);
    out_col += c_crest * (front_m * (0.55 + 0.95 * contour) + front_1 * 0.32 * contour);
    out_col += vec3(0.16, 0.94, 0.88) * origin_glow * (0.4 + 0.8 * contour);

    // Faint pitch-black edge vignette so darkness wraps cleanly around the vibration field
    frag_col = vec4(clamp(out_col * clamp(u_intensity, 0.3, 2.0), 0.0, 1.0), 1.0);
}
""",
    },
    "cyber": {
        "desc": "Cyberpunk neon hologram Sobel edges & cyan/magenta scan beam",
        "frag": """#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform vec2 u_resolution;
uniform float u_time;
uniform float u_audio;
uniform float u_intensity;
out vec4 frag_col;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

void main() {
    vec2 t = 1.2 / max(vec2(1.0), u_resolution);
    float gx = -luma(texture(u_scene, v_uv + vec2(-t.x, 0.0)).rgb) + luma(texture(u_scene, v_uv + vec2(t.x, 0.0)).rgb);
    float gy = -luma(texture(u_scene, v_uv + vec2(0.0, -t.y)).rgb) + luma(texture(u_scene, v_uv + vec2(0.0, t.y)).rgb);
    float edge = smoothstep(0.04, 0.22, sqrt(gx*gx + gy*gy) * 2.2);

    vec3 col = texture(u_scene, v_uv).rgb;
    float lum = luma(col);
    vec3 tint = mix(vec3(0.06, 0.03, 0.14), vec3(0.08, 0.42, 0.62), smoothstep(0.1, 0.85, lum));
    float beam = exp(-pow((fract(v_uv.y - u_time * 0.22) - 0.5) * 10.0, 2.0));
    float scan = 0.88 + 0.12 * sin(v_uv.y * u_resolution.y * 1.4);
    vec3 neon = mix(vec3(0.0, 0.96, 1.0), vec3(1.0, 0.14, 0.72), v_uv.y) * edge * (1.25 + 0.6 * beam);
    vec3 out_col = (tint + col * 0.28 + neon + vec3(0.05, 0.24, 0.30) * beam) * scan;
    frag_col = vec4(clamp(out_col, 0.0, 1.0), 1.0);
}
""",
    },
    "noir": {
        "desc": "High-contrast film noir monochrome with crimson accent & grain",
        "frag": """#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform vec2 u_resolution;
uniform float u_time;
uniform float u_audio;
uniform float u_intensity;
out vec4 frag_col;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

void main() {
    vec3 col = texture(u_scene, v_uv).rgb;
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    float c = smoothstep(0.10, 0.90, lum);
    c = pow(c, 1.15);
    // Preserve vivid crimson highlights (dragon wings, blood, banners!)
    float red_dom = clamp((col.r - max(col.g, col.b)) * 3.8, 0.0, 1.0);
    vec3 out_col = mix(vec3(c), vec3(col.r * 1.18, col.g * 0.28, col.b * 0.28), red_dom * 0.85);
    float grain = (hash(floor(v_uv * u_resolution) + floor(u_time * 24.0)) - 0.5) * 0.055;
    vec2 cc = v_uv - 0.5;
    float vig = 1.0 - 0.42 * dot(cc, cc) * 2.2;
    frag_col = vec4(clamp((out_col + grain) * vig, 0.0, 1.0), 1.0);
}
""",
    },
}

DEFAULT_SHADERS_DIR = Path(
    os.environ.get("GIN_SHADERS_DIR", "/home/ginarks/.gintools/data/shaders")
)

_CUSTOM_SHADERS: dict[str, dict[str, Any]] = {}


def list_shaders() -> list[str]:
    """Return ordered shader names (built-ins + any registered or saved `.glsl` custom shaders)."""
    names = list(BUILTIN_SHADERS.keys())
    for k in _CUSTOM_SHADERS:
        if k not in names:
            names.append(k)
    if DEFAULT_SHADERS_DIR.is_dir():
        for p in sorted(DEFAULT_SHADERS_DIR.glob("*.glsl")):
            if p.stem not in names:
                names.append(p.stem)
    return names


def get_shader_frag(name: str) -> str | None:
    """Return GLSL 3.30 fragment shader source for `name` (or `None` for `default`)."""
    key = (name or "default").strip().lower()
    if key in ("", "default", "none", "pbr"):
        return None
    if key in _CUSTOM_SHADERS:
        return _CUSTOM_SHADERS[key]["frag"]
    if key in BUILTIN_SHADERS:
        return BUILTIN_SHADERS[key]["frag"]
    cand = DEFAULT_SHADERS_DIR / f"{key}.glsl"
    if cand.is_file():
        return cand.read_text(encoding="utf-8")
    raise KeyError(f"Unknown shader {name!r}; available: {list_shaders()}")


def get_shader_desc(name: str) -> str:
    key = (name or "default").strip().lower()
    if key in _CUSTOM_SHADERS:
        return str(_CUSTOM_SHADERS[key].get("desc", "custom shader"))
    if key in BUILTIN_SHADERS:
        return str(BUILTIN_SHADERS[key]["desc"])
    return f"custom shader ({key}.glsl)"


def register_shader(name: str, frag_src: str, *, desc: str = "custom GLSL shader", save: bool = False) -> str:
    """Register a custom GLSL 3.30 fragment shader at runtime (optionally persisting to `data/shaders/`)."""
    key = (name or "").strip().lower()
    if not key or not key.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"Invalid shader name {name!r}")
    if "main()" not in frag_src and "main (" not in frag_src:
        raise ValueError("GLSL fragment shader must define void main()")
    _CUSTOM_SHADERS[key] = {"desc": desc, "frag": frag_src}
    if save:
        DEFAULT_SHADERS_DIR.mkdir(parents=True, exist_ok=True)
        (DEFAULT_SHADERS_DIR / f"{key}.glsl").write_text(frag_src, encoding="utf-8")
    return key


def load_shader_file(name: str, path: str | Path) -> str:
    """Load and register a custom `.glsl` fragment shader from disk."""
    p = Path(path).expanduser().resolve()
    return register_shader(name, p.read_text(encoding="utf-8"), desc=f"file:{p.name}")


def compute_wav_rms(wav_path: str | Path, t_sec: float, *, window_s: float = 0.05) -> float:
    """Sample normalized RMS amplitude `[0..1]` from a PCM `.wav` file at `t_sec` (pure stdlib + NumPy)."""
    import wave

    import numpy as np

    p = Path(wav_path).expanduser().resolve()
    if not p.is_file():
        return 0.0
    try:
        with wave.open(str(p), "rb") as wf:
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            nch = max(1, wf.getnchannels())
            total = wf.getnframes()
            if total <= 0 or sr <= 0:
                return 0.0
            win = max(64, int(sr * max(0.01, window_s)))
            start = int((max(0.0, t_sec) * sr) % max(1, total))
            wf.setpos(min(start, max(0, total - 1)))
            raw = wf.readframes(min(win, total - min(start, total)))
        if not raw:
            return 0.0
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            return 0.0
        if nch > 1 and arr.size >= nch:
            arr = arr[: (arr.size // nch) * nch].reshape(-1, nch).mean(axis=1)
        rms = float(np.sqrt(np.mean(np.square(arr))))
        return max(0.0, min(1.0, rms * 2.8))
    except Exception:
        return 0.0


def create_shader_template(name: str, *, overwrite: bool = False) -> Path:
    """Write an editable starter GLSL 3.30 shader file under `data/shaders/<name>.glsl`."""
    DEFAULT_SHADERS_DIR.mkdir(parents=True, exist_ok=True)
    key = (name or "custom").strip().lower()
    if not key.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"Invalid shader name {name!r}")
    out_p = DEFAULT_SHADERS_DIR / f"{key}.glsl"
    if out_p.exists() and not overwrite:
        return out_p
    out_p.write_text(
        """#version 330 core
// Custom programmable post-process shader for Prometheus GPU EGL Engine.
// Available uniforms: u_scene, u_depth, u_resolution, u_time, u_audio,
//                     u_intensity, u_znear, u_zfar, u_inv_vp, u_pulse_origin, u_pulse_age, u_cam_pos
in vec2 v_uv;
uniform sampler2D u_scene;
uniform sampler2D u_depth;
uniform vec2 u_resolution;
uniform float u_time;
uniform float u_audio;
uniform float u_intensity;
out vec4 frag_col;

void main() {
    vec3 col = texture(u_scene, v_uv).rgb;
    float pulse = 0.85 + 0.15 * sin(u_time * 4.0) * max(0.25, u_audio);
    frag_col = vec4(clamp(col * pulse * u_intensity, 0.0, 1.0), 1.0);
}
""",
        encoding="utf-8",
    )
    return out_p


def validate_shader(frag_src: str) -> tuple[bool, str]:
    """Quick structural & headless GPU EGL compile check for a custom GLSL fragment shader."""
    if "main()" not in frag_src and "main (" not in frag_src:
        return False, "missing void main()"
    if "frag_col" not in frag_src:
        return False, "missing out vec4 frag_col assignment"
    try:
        import os

        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        from OpenGL import GL
        from OpenGL.GL import shaders as gl_shaders

        gl_shaders.compileShader(POST_VERT_SRC, GL.GL_VERTEX_SHADER)
        gl_shaders.compileShader(frag_src, GL.GL_FRAGMENT_SHADER)
        return True, "ok"
    except Exception as exc:
        return False, str(exc)
