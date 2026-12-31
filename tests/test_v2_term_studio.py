"""unittest-compatible tests for the 2-zone Terminal 3D Character Studio (`gintools/term_studio.py`)."""
from __future__ import annotations

import contextlib
import io
import random
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gintools.cli_viewer import load_glb_scene
from gintools.term_studio import TermStudioState, build_panel_lines, run_term_studio


class TestTermStudio(unittest.TestCase):
    def test_state_tabs_sliders_compare_randomize_and_preset_v2(self) -> None:
        glb = Path("/tmp/male_studio_custom_anim.glb")
        if not glb.is_file():
            self.skipTest("male_studio_custom_anim.glb not available")
        scene = load_glb_scene(glb, max_tex_dim=128)
        st = TermStudioState(glb_path=glb, scene=scene)
        st.rebuild_renderer(160, 160)
        try:
            # Body height + morph adjustment
            st.tab_idx = 0
            st.cursor = 0
            st.adjust_selected(+0.2)
            self.assertAlmostEqual(st.height_val, 0.2, places=3)
            st.cursor = 1
            st.adjust_selected(+0.25)
            self.assertAlmostEqual(st.morph_values[st.body_keys[0]], 0.25, places=3)

            # Face preset, Outfit preset, Skin/Eye/Backdrop, Hair/Beard switcher
            st.cycle_face_preset()
            st.apply_outfit("Suit", vp_w=160, vp_h=160)
            self.assertIn("Suit", st.status_msg)
            st.tab_idx = 2  # Look tab
            for row_i in (1, 2, 7):  # Skin, Eye, Backdrop
                st.cursor = row_i
                st.adjust_selected(+1.0, vp_w=160, vp_h=160)
            if st.hair_prims:
                st.set_hair(st.hair_prims[0], vp_w=160, vp_h=160)
            if st.beard_prims:
                st.set_beard("", vp_w=160, vp_h=160)

            # Silhouette preset & Randomize NPC
            st.cycle_silhouette()
            st.randomize_look(random.Random(42), vp_w=160, vp_h=160)
            preset = st.to_studio_preset_v2()
            self.assertEqual(preset["version"], 2)
            self.assertIn("layer_vis", preset)
            self.assertIn("skin_tint", preset)

            # Round-trip reload into fresh state
            st2 = TermStudioState(glb_path=glb, scene=load_glb_scene(glb, max_tex_dim=128))
            st2.load_studio_preset_v2(preset)
            self.assertAlmostEqual(st2.height_val, st.height_val, places=2)

            # Ghost A/B side-by-side compare renders double-width frame
            st.compare_snap = st.snapshot_look()
            st.compare_active = True
            cmp_rgb = st.render_viewport(width=320, height=160)
            self.assertEqual(cmp_rgb.shape, (160, 320, 3))

            # Panel renders cleanly across all 7 tabs + help overlay
            for ti in range(7):
                st.tab_idx = ti
                st.cursor = 0
                lines = build_panel_lines(st, width=44, max_rows=22)
                self.assertEqual(len(lines), 22)
            st.show_help = True
            help_lines = build_panel_lines(st, width=44, max_rows=22)
            self.assertTrue(any("BIG Cinema" in ln for ln in help_lines))

            # Headless 2-frame run
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                rc = run_term_studio(glb, size=128, force_ansi=True, max_frames=2)
            self.assertEqual(rc, 0)
            self.assertIn("▀", buf.getvalue())
        finally:
            st.close()

    def test_cmd_media_3d_edit_opens_kitty_overlay(self) -> None:
        from engine.cmd_media import handle_asset_cmd

        glb = Path("/tmp/male_studio_custom_anim.glb")
        if not glb.is_file():
            self.skipTest("male_studio_custom_anim.glb not available")
        lines: list[str] = []
        sess = SimpleNamespace(
            state=SimpleNamespace(cwd="/tmp", conv_vars={"LAST_3D": str(glb)}),
            server_manager=None,
            async_term=None,
            _println=lines.append,
        )
        with patch.dict("os.environ", {"KITTY_WINDOW_ID": "1"}), patch("shutil.which", return_value="/usr/bin/kitty"), patch("subprocess.Popen") as m_pop:
            handle_asset_cmd(sess, "3d", "edit")
            m_pop.assert_called_once()
            cmd = m_pop.call_args.args[0]
            self.assertIn("--type=overlay", cmd)
            self.assertIn("gintools.term_studio", cmd)
        self.assertTrue(any("Terminal 3D Studio overlay" in ln for ln in lines))


if __name__ == "__main__":
    unittest.main()
