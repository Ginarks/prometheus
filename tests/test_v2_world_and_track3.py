"""unittest-compatible tests for v87: world_inspect separation, erosion/buildings/trails, and Track #3 creatures."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path


class TestWorldAndTrack3(unittest.TestCase):
    def test_procedural_buildings_all_styles(self) -> None:
        from gintools.building_gen import STYLES, generate_building_glb

        with tempfile.TemporaryDirectory() as td:
            for st in STYLES:
                out_p = Path(td) / f"{st}.glb"
                rep = generate_building_glb(out_p, style=st, biome="island")
                self.assertTrue(rep["ok"])
                self.assertTrue(out_p.is_file())
                self.assertEqual(out_p.read_bytes()[:4], b"glTF")
                self.assertGreater(rep["triangles"], 50)

    def test_procedural_creatures_rigged_and_framed(self) -> None:
        from gintools.cli_viewer import load_glb_scene
        from gintools.creature_gen import CREATURE_TYPES, generate_creature_glb

        with tempfile.TemporaryDirectory() as td:
            for ck in CREATURE_TYPES:
                out_p = Path(td) / f"{ck}.glb"
                rep = generate_creature_glb(out_p, kind=ck)
                self.assertTrue(rep["ok"])
                self.assertEqual(out_p.read_bytes()[:4], b"glTF")
                self.assertIn("Walk_Loop", rep["animations"])
                self.assertIn("Idle_Loop", rep["animations"])
                scene = load_glb_scene(out_p)
                # Rest-world transform bbox must reflect articulated body height above Y=0
                self.assertGreater(scene.center[1], 0.25)
                self.assertGreater(scene.height, 0.5)

    def test_eroded_world_buildings_and_dedicated_world_inspect(self) -> None:
        from gintools.scene_compose import compose_scene_glb
        from gintools.world_gen import generate_world_glb
        from gintools.world_inspect import audit_world_glb, inspect_world_glb
        from gintools.creature_gen import generate_creature_glb

        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "village.glb"
            wrep = generate_world_glb(wp, biome="island", seed=42, size_m=64.0, grid_res=48, tex_size=128, building_count=3)
            self.assertEqual(wrep["buildings"], 3)
            self.assertGreater(wrep["trees"], 10)
            aud = audit_world_glb(wp)
            self.assertEqual(aud["kind"], "world")
            self.assertEqual(aud["grade"], "WORLD")
            self.assertGreater(aud["walkable_pct"], 30.0)
            self.assertEqual(aud["spawn_flat_std_m"], 0.0)
            self.assertGreater(aud["spawn_clearance_m"], 3.0)

            # Compose non-humanoid creature onto world and verify meshes are NEVER stripped!
            wolf_p = Path(td) / "wolf.glb"
            generate_creature_glb(wolf_p, kind="wolf")
            sc_p = Path(td) / "scene.glb"
            compose_scene_glb(wp, [{"glb": str(wolf_p), "name": "wolf", "x": 0.0, "z": 0.0}], sc_p)
            srep = inspect_world_glb(sc_p, Path(td) / "sheet.jpg")
            self.assertEqual(srep["audit"]["kind"], "composed")
            self.assertEqual(srep["audit"]["actor_checks"][0]["ground_delta_m"], 0.0)
            # 7 world meshes + 5 wolf meshes = 12 visible meshes (none stripped!)
            self.assertGreaterEqual(srep["visible_meshes"], 12)
            self.assertTrue(Path(srep["sheet"]).is_file())

    def test_world_qa_maps_and_creature_inspect_and_live_watch(self) -> None:
        from gintools.creature_gen import generate_creature_glb
        from gintools.live_watch import LiveAssetState
        from gintools.world_gen import generate_world_glb
        from gintools.world_inspect import inspect_creature_glb, inspect_world_glb

        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "qa_isle.glb"
            generate_world_glb(wp, biome="island", seed=11, size_m=48.0, grid_res=32, tex_size=128, building_count=2)
            qrep = inspect_world_glb(wp, Path(td) / "qa.jpg", mode="qa")
            self.assertEqual(qrep["mode"], "qa")
            self.assertEqual(qrep["audit"]["grade"], "WORLD")
            self.assertTrue(Path(qrep["sheet"]).is_file())

            # live_watch must recognize world GLBs and report WORLD grade instead of character FAIL!
            st = LiveAssetState(target=wp, max_tex_dim=128)
            try:
                self.assertTrue(st.poll_reload(width=160, height=120))
                self.assertTrue(st.is_world)
                self.assertEqual(st.audit["grade"], "WORLD")
                frame = st.render_rgb(width=160, height=120)
                self.assertEqual(frame.shape, (120, 160, 3))
            finally:
                st.close()

            cp = Path(td) / "golem.glb"
            generate_creature_glb(cp, kind="golem")
            crep = inspect_creature_glb(cp, Path(td) / "golem.jpg", panel_w=160, panel_h=160)
            self.assertEqual(crep["grade"], "CREATURE")
            self.assertTrue(Path(crep["sheet"]).is_file())

    def test_run_world_viewer_headless_and_panel_lines(self) -> None:
        import contextlib
        import io

        from gintools.world_gen import generate_world_glb
        from gintools.world_inspect import _build_world_panel_lines, audit_world_glb, run_world_viewer

        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "vw.glb"
            generate_world_glb(wp, biome="island", seed=5, size_m=48.0, grid_res=28, tex_size=64, building_count=2)
            aud = audit_world_glb(wp)
            lines = _build_world_panel_lines(
                aud, "vw.glb", "CPU",
                preset_lbl="Aerial 3/4", cam_presets=["Aerial 3/4", "Top Overview"],
                cur_mode="textured", view_modes=("textured", "clay", "wire", "walkmap", "elevation"),
                clip_nm="static", playing=False, spin=False, status="", width=36, max_rows=32,
            )
            self.assertTrue(any("WORLD INSPECTOR" in ln for ln in lines))
            self.assertTrue(any("Walkable" in ln for ln in lines))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run_world_viewer(wp, width=160, height=120, force_ansi=True, max_frames=2)
            self.assertTrue(len(buf.getvalue()) > 50)

    def test_repl_subcommands_and_palette_entries(self) -> None:
        from engine import cmd_registry, ux_palette

        spec_3d = next(s for s in cmd_registry.SLASH_CMD_SPECS if s.name == "/3d")
        for sub in ("world-check", "building", "creature"):
            self.assertIn(sub, spec_3d.subcommands)
        for q in ("@3d world-check", "@3d building", "@3d creature"):
            hits = ux_palette.search_palette(q, limit=10)
            self.assertTrue(hits, f"expected palette hit for {q}")


if __name__ == "__main__":
    unittest.main()
