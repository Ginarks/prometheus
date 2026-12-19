"""Yazi-style inline terminal image preview (Kitty Graphics, iTerm2 OSC 1337, Sixel/Chafa, 24-bit half-block)."""

from __future__ import annotations

import base64
import os
from pathlib import Path
import shutil
import struct
import subprocess
import zlib

from core.settings import normalize_preview_mode
from engine.fs_ops import resolve_cwd_path

_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def detect_image_protocol(mode: str = "auto") -> str:
    """Resolve effective terminal graphics protocol: kitty | iterm2 | sixel | blocks | off."""
    norm = normalize_preview_mode(mode)
    if norm == "auto":
        env_mode = normalize_preview_mode(os.environ.get("GIN_IMAGE_PREVIEW"))
        if env_mode != "auto":
            norm = env_mode
    if norm != "auto":
        return norm

    term = os.environ.get("TERM", "").lower()
    term_prog = os.environ.get("TERM_PROGRAM", "").lower()
    if os.environ.get("KITTY_WINDOW_ID") or "kitty" in term or term_prog in ("ghostty", "wezterm"):
        return "kitty"
    if term_prog == "iterm.app" or os.environ.get("LC_TERMINAL", "").lower() == "iterm2":
        return "iterm2"
    return "blocks"


def _read_png_dimensions(raw: bytes) -> tuple[int, int] | None:
    if len(raw) < 24 or raw[:8] != _PNG_SIG or raw[12:16] != b"IHDR":
        return None
    w, h = struct.unpack(">II", raw[16:24])
    if w <= 0 or h <= 0:
        return None
    return w, h


def _fit_cells(width_px: int, height_px: int, *, max_cols: int = 52, max_rows: int = 18) -> tuple[int, int]:
    """Fit pixel dimensions into terminal (cols, rows) assuming ~1:2 character cell aspect."""
    aspect = height_px / max(1, width_px)
    cols = max(8, max_cols)
    rows = max(4, round(cols * aspect * 0.5))
    if rows > max_rows:
        rows = max(4, max_rows)
        cols = max(8, min(max_cols, round(rows / (aspect * 0.5))))
    return cols, rows


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _decode_png_rgb(raw: bytes) -> tuple[int, int, bytes] | None:
    """Decode non-interlaced 8-bit RGB/RGBA/Grayscale/Indexed PNGs using pure Python stdlib zlib."""
    dims = _read_png_dimensions(raw)
    if dims is None:
        return None
    w, h = dims
    bit_depth, color_type, comp, flt, interlace = raw[24], raw[25], raw[26], raw[27], raw[28]
    if bit_depth != 8 or comp != 0 or flt != 0 or interlace != 0:
        return None
    bpp_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    bpp = bpp_map.get(color_type)
    if bpp is None:
        return None

    pos = 8
    idat_chunks: list[bytes] = []
    palette = b""
    trns = b""
    while pos + 8 <= len(raw):
        clen = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + clen]
        pos += 12 + clen
        if ctype == b"PLTE":
            palette = cdata
        elif ctype == b"tRNS":
            trns = cdata
        elif ctype == b"IDAT":
            idat_chunks.append(cdata)
        elif ctype == b"IEND":
            break
    if not idat_chunks or (color_type == 3 and len(palette) < 3):
        return None

    try:
        decomp = zlib.decompress(b"".join(idat_chunks))
    except zlib.error:
        return None

    stride = w * bpp
    if len(decomp) < h * (stride + 1):
        return None

    prev_row = bytearray(stride)
    rgb = bytearray(w * h * 3)
    bg = (28, 32, 40)

    idx = 0
    out_pos = 0
    for _row in range(h):
        ftype = decomp[idx]
        idx += 1
        row_data = bytearray(decomp[idx : idx + stride])
        idx += stride
        if ftype == 1:
            for i in range(bpp, stride):
                row_data[i] = (row_data[i] + row_data[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row_data[i] = (row_data[i] + prev_row[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                a = row_data[i - bpp] if i >= bpp else 0
                row_data[i] = (row_data[i] + ((a + prev_row[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = row_data[i - bpp] if i >= bpp else 0
                b = prev_row[i]
                c = prev_row[i - bpp] if i >= bpp else 0
                row_data[i] = (row_data[i] + _paeth(a, b, c)) & 0xFF
        elif ftype != 0:
            return None

        if bpp == 3:
            rgb[out_pos : out_pos + w * 3] = row_data
            out_pos += w * 3
        elif bpp == 4:
            for x in range(0, stride, 4):
                a = row_data[x + 3]
                if a == 255:
                    rgb[out_pos] = row_data[x]
                    rgb[out_pos + 1] = row_data[x + 1]
                    rgb[out_pos + 2] = row_data[x + 2]
                elif a == 0:
                    rgb[out_pos], rgb[out_pos + 1], rgb[out_pos + 2] = bg
                else:
                    inv = 255 - a
                    rgb[out_pos] = (row_data[x] * a + bg[0] * inv) // 255
                    rgb[out_pos + 1] = (row_data[x + 1] * a + bg[1] * inv) // 255
                    rgb[out_pos + 2] = (row_data[x + 2] * a + bg[2] * inv) // 255
                out_pos += 3
        elif color_type == 3:
            pal_n = len(palette) // 3
            for x in range(stride):
                pidx = row_data[x]
                if pidx >= pal_n:
                    rgb[out_pos], rgb[out_pos + 1], rgb[out_pos + 2] = bg
                else:
                    p3 = pidx * 3
                    pr, pg, pb = palette[p3], palette[p3 + 1], palette[p3 + 2]
                    a = trns[pidx] if pidx < len(trns) else 255
                    if a == 255:
                        rgb[out_pos], rgb[out_pos + 1], rgb[out_pos + 2] = pr, pg, pb
                    elif a == 0:
                        rgb[out_pos], rgb[out_pos + 1], rgb[out_pos + 2] = bg
                    else:
                        inv = 255 - a
                        rgb[out_pos] = (pr * a + bg[0] * inv) // 255
                        rgb[out_pos + 1] = (pg * a + bg[1] * inv) // 255
                        rgb[out_pos + 2] = (pb * a + bg[2] * inv) // 255
                out_pos += 3
        elif bpp == 1:
            for x in range(stride):
                v = row_data[x]
                rgb[out_pos] = v
                rgb[out_pos + 1] = v
                rgb[out_pos + 2] = v
                out_pos += 3
        else:  # Gray + Alpha
            for x in range(0, stride, 2):
                v, a = row_data[x], row_data[x + 1]
                inv = 255 - a
                rgb[out_pos] = (v * a + bg[0] * inv) // 255
                rgb[out_pos + 1] = (v * a + bg[1] * inv) // 255
                rgb[out_pos + 2] = (v * a + bg[2] * inv) // 255
                out_pos += 3
        prev_row = row_data

    return w, h, bytes(rgb)


def _render_halfblocks(w: int, h: int, rgb: bytes, cols: int, rows: int) -> str:
    lines: list[str] = []
    px_rows = rows * 2
    for r in range(rows):
        y_top = min(h - 1, int(((r * 2) + 0.5) * h / px_rows))
        y_bot = min(h - 1, int(((r * 2 + 1) + 0.5) * h / px_rows))
        row_parts = ["  "]
        for c in range(cols):
            x = min(w - 1, int((c + 0.5) * w / cols))
            t_off = (y_top * w + x) * 3
            b_off = (y_bot * w + x) * 3
            row_parts.append(
                f"\x1b[38;2;{rgb[t_off]};{rgb[t_off + 1]};{rgb[t_off + 2]}m"
                f"\x1b[48;2;{rgb[b_off]};{rgb[b_off + 1]};{rgb[b_off + 2]}m▀"
            )
        row_parts.append("\x1b[0m")
        lines.append("".join(row_parts))
    return "\n".join(lines) + "\n"


def _encode_kitty_png(raw: bytes, cols: int, rows: int) -> str:
    b64 = base64.standard_b64encode(raw).decode("ascii")
    chunks: list[str] = [f"{'\n' * rows}\x1b[{rows}A  "]
    step = 4096
    for idx in range(0, len(b64), step):
        part = b64[idx : idx + step]
        more = 1 if idx + step < len(b64) else 0
        if idx == 0:
            chunks.append(f"\x1b_Ga=T,f=100,t=d,c={cols},r={rows},C=1,m={more};{part}\x1b\\")
        else:
            chunks.append(f"\x1b_Gm={more};{part}\x1b\\")
    chunks.append("\n" * rows + "\r")
    return "".join(chunks)


def _encode_iterm2(raw: bytes, cols: int, rows: int) -> str:
    b64 = base64.standard_b64encode(raw).decode("ascii")
    return f"{'\n' * rows}\x1b[{rows}A  \x1b]1337;File=inline=1;width={cols};height={rows};preserveAspectRatio=1:{b64}\a{'\n' * rows}\r"


def _run_chafa(path: Path, fmt: str, cols: int, rows: int) -> str | None:
    chafa = shutil.which("chafa")
    if not chafa:
        return None
    try:
        proc = subprocess.run(
            [chafa, f"--format={fmt}", f"--size={cols}x{rows}", str(path)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None


def resolve_preview_target(raw_arg: str = "", cwd: str | None = None, base_dir: Path | None = None) -> Path | None:
    """Resolve an image path, .glb -> .preview.png sidecar, or newest generated asset."""
    cleaned = (raw_arg or "").strip()
    if cleaned:
        cands = [resolve_cwd_path(cleaned, cwd)]
        if not Path(cleaned).is_absolute():
            if cwd:
                cands.append(Path(cwd) / "assets" / cleaned)
            if base_dir is not None:
                cands.append(base_dir / "assets" / cleaned)
        for p in cands:
            if p.suffix.lower() in (".glb", ".gltf", ".obj", ".stl"):
                for sidecar in (p.with_suffix(".preview.png"), p.with_suffix(".concept.png")):
                    if sidecar.is_file():
                        return sidecar
            if p.is_file():
                return p
        return None

    cands: list[Path] = []
    roots: list[Path] = []
    if cwd:
        roots.append(Path(cwd))
    if base_dir is not None:
        roots.append(base_dir)
    for root in roots:
        assets_dir = root / "assets"
        if assets_dir.is_dir():
            for pat in ("*.preview.png", "*.png", "*.jpg", "*.jpeg", "*.webp"):
                cands.extend(assets_dir.glob(pat))
    return max(cands, key=lambda item: item.stat().st_mtime) if cands else None


def render_image_preview(
    path: str | os.PathLike[str],
    *,
    mode: str = "auto",
    max_cols: int = 52,
    max_rows: int = 18,
) -> tuple[str, str, bool]:
    """Render terminal preview for an image file -> (payload, protocol_used, is_raw_escape)."""
    proto = detect_image_protocol(mode)
    if proto == "off":
        return "", "off", False

    img_path = Path(path).expanduser()
    if not img_path.is_file():
        return "", "missing", False

    try:
        raw = img_path.read_bytes()
    except OSError:
        return "", "error", False

    term = shutil.get_terminal_size(fallback=(100, 32))
    eff_max_cols = min(max_cols, max(12, term.columns - 6))
    eff_max_rows = min(max_rows, max(6, term.lines - 6))

    dims = _read_png_dimensions(raw)
    if dims is not None:
        cols, rows = _fit_cells(dims[0], dims[1], max_cols=eff_max_cols, max_rows=eff_max_rows)
        if proto == "kitty" and len(raw) <= 6 * 1024 * 1024:
            return _encode_kitty_png(raw, cols, rows), "kitty", True
        if proto == "iterm2" and len(raw) <= 6 * 1024 * 1024:
            return _encode_iterm2(raw, cols, rows), "iterm2", True
        if proto == "blocks":
            decoded = _decode_png_rgb(raw)
            if decoded is not None:
                return _render_halfblocks(decoded[0], decoded[1], decoded[2], cols, rows), "blocks", False
    else:
        cols, rows = eff_max_cols, eff_max_rows

    chafa_fmt = {"kitty": "kitty", "iterm2": "iterm", "sixel": "sixels"}.get(proto, "symbols")
    chafa_out = _run_chafa(img_path, chafa_fmt, cols, rows)
    if chafa_out:
        return chafa_out, proto if chafa_fmt != "symbols" else "blocks", chafa_fmt != "symbols"

    if proto != "blocks" and dims is not None:
        decoded = _decode_png_rgb(raw)
        if decoded is not None:
            return _render_halfblocks(decoded[0], decoded[1], decoded[2], cols, rows), "blocks", False

    return "", "unsupported", False
