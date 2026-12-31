"""unittest-compatible tests for upgraded Kitty protocol & `gintools/live_watch.py`."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from gintools.cli_viewer import _emit_ansi_halfblock, _emit_kitty_rgb, _kitty_delete_image
from gintools.live_watch import LiveAssetState, emit_popup_frame, run_live_watch


class TestKittyAndLiveWatch(unittest.TestCase):
    def test_kitty_in_place_id_and_raw_rgb_and_delete(self) -> None:
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        img[:, :, 1] = 200
        seq_png = _emit_kitty_rgb(img, image_id=77, placement_id=1, cols=40, rows=18, pos=(3, 5), no_cursor_move=True)
        self.assertIn("\x1b[3;5H", seq_png)
        self.assertIn("a=T,f=100,q=2,i=77,p=1,c=40,r=18,C=1", seq_png)

        seq_raw = _emit_kitty_rgb(img, image_id=77, raw_rgb=True, no_cursor_move=True)
        self.assertIn("f=24,s=32,v=32", seq_raw)
        self.assertIn("i=77", seq_raw)

        self.assertEqual(_kitty_delete_image(77), "\x1b_Ga=d,d=I,i=77,q=2\x1b\\")
        self.assertEqual(_kitty_delete_image(None), "\x1b_Ga=d,d=a,q=2\x1b\\")

    def test_ansi_halfblock_positioned_popup(self) -> None:
        img = np.full((24, 32, 3), 120, dtype=np.uint8)
        out = _emit_ansi_halfblock(img, cols=24, pos=(4, 10))
        self.assertTrue(out.startswith("\x1b[4;10H"))
        self.assertIn("▀", out)

    def test_emit_popup_frame_auto_selects_backend(self) -> None:
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        k = emit_popup_frame(img, use_kitty=True, image_id=55, cols=20, rows=10, pos=(1, 1))
        self.assertIn("i=55", k)
        a = emit_popup_frame(img, use_kitty=False, cols=24, pos=(2, 2))
        self.assertIn("▀", a)

    def test_live_watch_renders_real_glb_and_reads_stage(self) -> None:
        glb = Path("/tmp/male_studio_custom_anim.glb")
        if not glb.is_file():
            self.skipTest("male_studio_custom_anim.glb not available")
        with tempfile.TemporaryDirectory() as td:
            ev = Path(td) / "events.jsonl"
            ev.write_text('{"stage": "rigging:53_bones"}\n', encoding="utf-8")
            st = LiveAssetState(target=glb, events_path=ev)
            try:
                self.assertTrue(st.poll_reload(force=True, width=160, height=160))
                self.assertFalse(st.poll_reload(force=False, width=160, height=160))
                self.assertEqual(st.read_latest_stage(), "rigging:53_bones")
                rgb = st.render_rgb(width=160, height=160, yaw_deg=24.0)
                self.assertEqual(rgb.shape, (160, 160, 3))
            finally:
                st.close()
            # Run 2 frames headless (capture ANSI output so test log stays clean)
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                rc = run_live_watch(glb, width=128, height=128, force_ansi=True, max_frames=2)
            self.assertEqual(rc, 0)
            self.assertIn("▀", buf.getvalue())

    def test_cmd_media_3d_watch_kitty_overlay(self) -> None:
        from engine.cmd_media import handle_asset_cmd

        lines: list[str] = []
        sess = SimpleNamespace(
            state=SimpleNamespace(cwd="/tmp", conv_vars={"LAST_3D": "/tmp/male_studio_custom_anim.glb"}),
            server_manager=None,
            async_term=None,
            _println=lines.append,
        )
        with patch.dict("os.environ", {"KITTY_WINDOW_ID": "1"}), patch("shutil.which", return_value="/usr/bin/kitty"), patch("subprocess.Popen") as m_pop:
            handle_asset_cmd(sess, "3d", "watch")
            m_pop.assert_called_once()
            cmd = m_pop.call_args.args[0]
            self.assertIn("--type=overlay", cmd)
            self.assertIn("gintools.live_watch", cmd)
        self.assertTrue(any("Kitty Live 3D overlay" in ln for ln in lines))


if __name__ == "__main__":
    unittest.main()
