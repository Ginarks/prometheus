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


def _cell_aspect_ratio() -> float:
    """Return terminal cell width/height pixel ratio via TIOCGWINSZ when available (fallback 0.5)."""
    try:
        import array
        import fcntl
        import sys
        import termios

        for stream in (sys.stdout, sys.stdin):
            try:
                if not hasattr(stream, "fileno") or not os.isatty(stream.fileno()):
                    continue
                buf = array.array("H", [0, 0, 0, 0])
                fcntl.ioctl(stream.fileno(), termios.TIOCGWINSZ, buf)
                rows, cols, xpx, ypx = int(buf[0]), int(buf[1]), int(buf[2]), int(buf[3])
                if rows > 0 and cols > 0 and xpx > 0 and ypx > 0:
                    ratio = (xpx / cols) / (ypx / rows)
                    if 0.25 <= ratio <= 1.25:
                        return ratio
            except Exception:
                continue
    except Exception:
        pass
    return 0.5


def _fit_cells(width_px: int, height_px: int, *, max_cols: int = 68, max_rows: int = 24) -> tuple[int, int]:
    """Fit pixel dimensions into terminal (cols, rows) using live cell pixel aspect ratio."""
    aspect = height_px / max(1, width_px)
    cell_ratio = _cell_aspect_ratio()
    cols = max(8, max_cols)
    rows = max(4, round(cols * aspect * cell_ratio))
    if rows > max_rows:
        rows = max(4, max_rows)
        cols = max(8, min(max_cols, round(rows / max(1e-4, aspect * cell_ratio))))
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


_KITTY_DIACRITICS: tuple[int, ...] = (
    0x0305, 0x030D, 0x030E, 0x0310, 0x0312, 0x033D, 0x033E, 0x033F,
    0x0346, 0x034A, 0x034B, 0x034C, 0x0350, 0x0351, 0x0352, 0x0357,
    0x035B, 0x0363, 0x0364, 0x0365, 0x0366, 0x0367, 0x0368, 0x0369,
    0x036A, 0x036B, 0x036C, 0x036D, 0x036E, 0x036F, 0x0483, 0x0484,
    0x0485, 0x0486, 0x0487, 0x0592, 0x0593, 0x0594, 0x0595, 0x0597,
    0x0598, 0x0599, 0x059C, 0x059D, 0x059E, 0x059F, 0x05A0, 0x05A1,
    0x05A8, 0x05A9, 0x05AB, 0x05AC, 0x05AF, 0x05C4, 0x0610, 0x0611,
    0x0612, 0x0613, 0x0614, 0x0615, 0x0616, 0x0617, 0x0657, 0x0658,
    0x0659, 0x065A, 0x065B, 0x065D, 0x065E, 0x06D6, 0x06D7, 0x06D8,
    0x06D9, 0x06DA, 0x06DB, 0x06DC, 0x06DF, 0x06E0, 0x06E1, 0x06E2,
    0x06E4, 0x06E7, 0x06E8, 0x06EB, 0x06EC, 0x0730, 0x0732, 0x0733,
    0x0735, 0x0736, 0x073A, 0x073D, 0x073F, 0x0740, 0x0741, 0x0743,
    0x0745, 0x0747, 0x0749, 0x074A, 0x07EB, 0x07EC, 0x07ED, 0x07EE,
    0x07EF, 0x07F0, 0x07F1, 0x07F3, 0x0816, 0x0817, 0x0818, 0x0819,
    0x081B, 0x081C, 0x081D, 0x081E, 0x081F, 0x0820, 0x0821, 0x0822,
    0x0823, 0x0825, 0x0826, 0x0827, 0x0829, 0x082A, 0x082B, 0x082C,
)
_KITTY_IMG_SEQ = 0


def _next_kitty_image_id() -> int:
    """Allocate a non-zero 24-bit Kitty image ID scoped to this process."""
    global _KITTY_IMG_SEQ
    _KITTY_IMG_SEQ = (_KITTY_IMG_SEQ % 0xFFFF) + 1
    pid_byte = ((os.getpid() & 0xFE) or 0x02)
    return (pid_byte << 16) | _KITTY_IMG_SEQ


def _encode_kitty_png(raw: bytes, cols: int, rows: int, *, img_id: int | None = None) -> str:
    """Encode a PNG via Kitty Unicode placeholders (U=1) so cells scroll and clip with text."""
    max_dim = len(_KITTY_DIACRITICS)
    eff_cols = max(1, min(int(cols), max_dim))
    eff_rows = max(1, min(int(rows), max_dim))
    eff_id = (int(img_id) & 0xFFFFFF) if img_id else _next_kitty_image_id()
    if eff_id == 0:
        eff_id = 1

    b64 = base64.standard_b64encode(raw).decode("ascii")
    chunks: list[str] = []
    step = 4096
    for idx in range(0, len(b64), step):
        part = b64[idx : idx + step]
        more = 1 if idx + step < len(b64) else 0
        if idx == 0:
            chunks.append(
                f"\x1b_Ga=T,f=100,U=1,C=1,q=2,i={eff_id},t=d,c={eff_cols},r={eff_rows},m={more};{part}\x1b\\"
            )
        else:
            chunks.append(f"\x1b_Gq=2,m={more};{part}\x1b\\")

    r_byte, g_byte, b_byte = (eff_id >> 16) & 0xFF, (eff_id >> 8) & 0xFF, eff_id & 0xFF
    fg = f"\x1b[38;2;{r_byte};{g_byte};{b_byte}m"
    col_marks = [chr(_KITTY_DIACRITICS[c]) for c in range(eff_cols)]
    lines = [
        f"  {fg}"
        + "".join(f"\U0010EEEE{chr(_KITTY_DIACRITICS[r])}{col_marks[c]}" for c in range(eff_cols))
        + "\x1b[39m"
        for r in range(eff_rows)
    ]
    return "".join(chunks) + "\n".join(lines) + "\n"


def _encode_iterm2(raw: bytes, cols: int, rows: int) -> str:
    b64 = base64.standard_b64encode(raw).decode("ascii")
    return f"  \x1b]1337;File=inline=1;width={cols};height={rows};preserveAspectRatio=1:{b64}\a\n"


def _coerce_to_png_bytes(raw: bytes, *, max_dim: int = 1280) -> bytes | None:
    """Convert non-PNG images (JPEG/WebP/misnamed files) or >6MB PNGs into PNG bytes without requiring venv Pillow."""
    if not raw:
        return None
    try:
        import io
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as im:
            if max(im.width, im.height) > max_dim:
                im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            elif im.mode not in ("RGB", "RGBA"):
                im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            out = buf.getvalue()
            if len(out) <= 6 * 1024 * 1024:
                return out
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "image2pipe",
                    "-i",
                    "pipe:0",
                    "-vf",
                    f"scale='min({max_dim},iw)':'min({max_dim},ih)':force_original_aspect_ratio=decrease",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "pipe:1",
                ],
                input=raw,
                capture_output=True,
                timeout=8,
            )
            if proc.returncode == 0 and proc.stdout[:8] == _PNG_SIG and len(proc.stdout) <= 6 * 1024 * 1024:
                return proc.stdout
        except (OSError, subprocess.TimeoutExpired):
            pass

    magick_bin = shutil.which("magick") or shutil.which("convert")
    if magick_bin:
        try:
            proc = subprocess.run(
                [magick_bin, "-", "-resize", f"{max_dim}x{max_dim}>", "png:-"],
                input=raw,
                capture_output=True,
                timeout=8,
            )
            if proc.returncode == 0 and proc.stdout[:8] == _PNG_SIG and len(proc.stdout) <= 6 * 1024 * 1024:
                return proc.stdout
        except (OSError, subprocess.TimeoutExpired):
            pass

    return None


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
    eff_max_cols = min(max_cols, max(12, term.columns - 8))
    eff_max_rows = min(max_rows, max(4, term.lines - 8))

    dims = _read_png_dimensions(raw)
    if dims is None or (proto in ("kitty", "iterm2") and len(raw) > 6 * 1024 * 1024):
        converted = _coerce_to_png_bytes(raw)
        if converted is not None:
            raw = converted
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

    # Never emit non-U=1 classic kitty overlays via chafa; use symbol half-blocks if PNG conversion failed.
    chafa_fmt = {"iterm2": "iterm", "sixel": "sixels"}.get(proto, "symbols")
    chafa_out = _run_chafa(img_path, chafa_fmt, cols, rows)
    if chafa_out:
        return chafa_out, proto if chafa_fmt != "symbols" else "blocks", chafa_fmt != "symbols"

    if proto != "blocks" and dims is not None:
        decoded = _decode_png_rgb(raw)
        if decoded is not None:
            return _render_halfblocks(decoded[0], decoded[1], decoded[2], cols, rows), "blocks", False

    return "", "unsupported", False
