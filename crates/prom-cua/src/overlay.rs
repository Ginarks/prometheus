//! Transparent click-through Wayland `wlr-layer-shell` visual HUD overlay for **Argus**.
//!
//! Tails `/tmp/prom_argus_overlay.json` at 20 Hz via `Gtk 3.0` + `GtkLayerShell 0.1` + `Cairo`,
//! drawing target bounding boxes, corner reticles, cursor indicators, and a compact status pill
//! while passing 100% of mouse/keyboard input through to underlying windows.

use std::process::{Child, Command, Stdio};

use anyhow::{Context, Result, bail};

use crate::argus::DEFAULT_ARGUS_OVERLAY_PATH;

pub const DEFAULT_ARGUS_OVERLAY_PID_PATH: &str = "/tmp/prom_argus_overlay.pid";

const OVERLAY_PY_SCRIPT: &str = r#"import json, math, os, signal, sys
import gi
gi.require_version("Gtk", "3.0")
gi.require_version("GtkLayerShell", "0.1")
import cairo
from gi.repository import Gdk, GLib, Gtk, GtkLayerShell

cue_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/prom_argus_overlay.json"
pid_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/prom_argus_overlay.pid"
try:
    with open(pid_path, "w") as f:
        f.write(str(os.getpid()))
except OSError:
    pass

state = {"ts": -1, "cue": None}

win = Gtk.Window()
win.set_app_paintable(True)
screen = win.get_screen()
visual = screen.get_rgba_visual()
if visual is not None:
    win.set_visual(visual)

GtkLayerShell.init_for_window(win)
GtkLayerShell.set_namespace(win, "prom_argus_overlay")
GtkLayerShell.set_layer(win, GtkLayerShell.Layer.OVERLAY)
GtkLayerShell.set_keyboard_mode(win, GtkLayerShell.KeyboardMode.NONE)
GtkLayerShell.set_exclusive_zone(win, -1)
for edge in (
    GtkLayerShell.Edge.TOP,
    GtkLayerShell.Edge.BOTTOM,
    GtkLayerShell.Edge.LEFT,
    GtkLayerShell.Edge.RIGHT,
):
    GtkLayerShell.set_anchor(win, edge, True)

area = Gtk.DrawingArea()
win.add(area)

def make_click_through(_widget, *_args):
    gdk_win = win.get_window()
    if gdk_win is not None:
        empty = cairo.Region(cairo.RectangleInt(0, 0, 0, 0))
        gdk_win.input_shape_combine_region(empty, 0, 0)

def draw_rounded_pill(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()

def on_draw(widget, ctx):
    ctx.set_operator(cairo.OPERATOR_SOURCE)
    ctx.set_source_rgba(0, 0, 0, 0)
    ctx.paint()
    ctx.set_operator(cairo.OPERATOR_OVER)

    cue = state.get("cue")
    if not cue or not cue.get("active"):
        return False

    W = widget.get_allocated_width()
    mode = str(cue.get("mode") or "watch").upper()
    label = str(cue.get("label") or "")[:96]
    act = str(cue.get("action") or "")

    if mode in ("ACTING", "DRY-RUN"):
        col = (0.98, 0.75, 0.14)  # amber
    elif mode == "LISTENING":
        col = (0.20, 0.83, 0.60)  # emerald
    else:
        col = (0.22, 0.74, 0.97)  # sky cyan

    # Draw bounding box highlight + corner brackets
    bounds = cue.get("bounds")
    if isinstance(bounds, list) and len(bounds) == 4:
        bx, by, bw, bh = [float(v) for v in bounds]
        if bw > 4 and bh > 4:
            ctx.set_source_rgba(col[0], col[1], col[2], 0.10)
            ctx.rectangle(bx, by, bw, bh)
            ctx.fill()
            ctx.set_line_width(2.0)
            ctx.set_source_rgba(col[0], col[1], col[2], 0.75)
            ctx.rectangle(bx, by, bw, bh)
            ctx.stroke()
            # Bright corner brackets
            c = min(18.0, bw * 0.25, bh * 0.25)
            ctx.set_line_width(3.5)
            ctx.set_source_rgba(col[0], col[1], col[2], 0.98)
            for (px, py, dx, dy) in (
                (bx, by, 1, 1),
                (bx + bw, by, -1, 1),
                (bx, by + bh, 1, -1),
                (bx + bw, by + bh, -1, -1),
            ):
                ctx.move_to(px, py + dy * c)
                ctx.line_to(px, py)
                ctx.line_to(px + dx * c, py)
                ctx.stroke()

    # Draw cursor reticle
    cur = cue.get("cursor")
    if isinstance(cur, list) and len(cur) == 2:
        cx, cy = float(cur[0]), float(cur[1])
        ctx.set_line_width(2.2)
        ctx.set_source_rgba(col[0], col[1], col[2], 0.90)
        ctx.arc(cx, cy, 14.0, 0, 2 * math.pi)
        ctx.stroke()
        ctx.set_source_rgba(1.0, 1.0, 1.0, 0.95)
        ctx.arc(cx, cy, 3.0, 0, 2 * math.pi)
        ctx.fill()

    # Top-center HUD pill
    text = f"ARGUS · {mode}"
    if label:
        text += f"  |  {label}"
    if act:
        text += f"  [{act}]"
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(14.0)
    ext = ctx.text_extents(text)
    pw = min(W - 40.0, ext.width + 36.0)
    ph = 34.0
    px = (W - pw) / 2.0
    py = 14.0
    draw_rounded_pill(ctx, px, py, pw, ph, 17.0)
    ctx.set_source_rgba(0.06, 0.09, 0.16, 0.86)
    ctx.fill_preserve()
    ctx.set_line_width(1.6)
    ctx.set_source_rgba(col[0], col[1], col[2], 0.92)
    ctx.stroke()
    ctx.set_source_rgba(0.95, 0.97, 1.0, 0.98)
    ctx.move_to(px + 18.0, py + 22.0)
    ctx.show_text(text)
    return False

def poll_cue():
    try:
        with open(cue_path, "r") as f:
            data = json.load(f)
        ts = data.get("ts_ms")
        if ts != state["ts"] or data != state["cue"]:
            state["ts"] = ts
            state["cue"] = data
            area.queue_draw()
    except Exception:
        if state["cue"] is not None:
            state["cue"] = None
            area.queue_draw()
    return True

area.connect("draw", on_draw)
win.connect("realize", make_click_through)
win.connect("map-event", make_click_through)
win.show_all()
make_click_through(win)
GLib.timeout_add(50, poll_cue)

def stop_sig(*_):
    Gtk.main_quit()

signal.signal(signal.SIGTERM, stop_sig)
signal.signal(signal.SIGINT, stop_sig)
Gtk.main()
"#;

/// Check whether `python3` has GTK3 + `GtkLayerShell` + `cairo` available on this host.
pub fn overlay_supported() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some()
        && Command::new("python3")
            .args([
                "-c",
                "import gi; gi.require_version('Gtk','3.0'); gi.require_version('GtkLayerShell','0.1')",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
}

/// RAII handle owning a spawned transparent Wayland layer-shell HUD overlay process.
pub struct ArgusOverlayGuard {
    child: Child,
}

impl ArgusOverlayGuard {
    pub fn spawn() -> Result<Self> {
        if !overlay_supported() {
            bail!("Wayland GTK3 + GtkLayerShell overlay unavailable on this session");
        }
        let child = Command::new("python3")
            .args([
                "-c",
                OVERLAY_PY_SCRIPT,
                DEFAULT_ARGUS_OVERLAY_PATH,
                DEFAULT_ARGUS_OVERLAY_PID_PATH,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("spawning Wayland GtkLayerShell Argus overlay")?;
        Ok(Self { child })
    }
}

impl Drop for ArgusOverlayGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(DEFAULT_ARGUS_OVERLAY_PID_PATH);
    }
}

/// Return the embedded Wayland layer-shell overlay script source (also runnable standalone via `prom argus overlay`).
pub fn overlay_script_source() -> &'static str {
    OVERLAY_PY_SCRIPT
}
