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
                clip_nm="static", playing=False, spin=False, status="", width=36, max_rows=14,
            )
            self.assertLessEqual(len(lines), 14)
            self.assertTrue(any("WORLD INSPECTOR" in ln for ln in lines))
            self.assertTrue(any("Walkable" in ln for ln in lines))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run_world_viewer(wp, width=160, height=120, force_ansi=True, max_frames=2)
            self.assertTrue(len(buf.getvalue()) > 50)

    def test_playable_hero_free_cam_and_node_overrides(self) -> None:
        import numpy as np

        from gintools.cli_viewer import evaluate_pose, load_glb_scene
        from gintools.creature_gen import generate_creature_glb
        from gintools.scene_compose import compose_scene_glb, parse_glb
        from gintools.world_gen import generate_world_glb
        from gintools.world_inspect import PlayableWorldState, _load_sidecar

        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "play.glb"
            wrep = generate_world_glb(wp, biome="island", seed=42, size_m=64.0, grid_res=48, tex_size=64, building_count=3)
            cp = Path(td) / "hero.glb"
            generate_creature_glb(cp, kind="golem")
            sc_p = Path(td) / "scene.glb"
            compose_scene_glb(wp, [{"glb": str(cp), "name": "hero", "x": 0.0, "z": 0.0}], sc_p)

            scene = load_glb_scene(sc_p)
            gdoc, _ = parse_glb(sc_p)
            hero_ni = next(i for i, n in enumerate(gdoc["nodes"]) if n.get("name") == "Actor_hero")
            ps = PlayableWorldState(scene, _load_sidecar(wp.with_suffix(".world.json")), _load_sidecar(sc_p.with_suffix(".scene.json")), hero_node_idx=hero_ni)
            self.assertTrue(ps.has_hero())

            # Walk forward on flat plaza -> moves +Z and stays grounded
            self.assertTrue(ps.move_hero(+1.0, 0.0, now=1.0))
            self.assertGreater(ps.hero_z, 0.5)
            self.assertAlmostEqual(ps.hero_y, ps.sample_height(ps.hero_x, ps.hero_z), places=3)

            # Sprint doubles step distance
            ps.sprint = True
            z0 = ps.hero_z
            self.assertTrue(ps.move_hero(+1.0, 0.0, now=2.0))
            self.assertGreater(ps.hero_z - z0, 1.5)

            # Building collision blocks walking into first building center
            if wrep.get("building_list"):
                b0 = wrep["building_list"][0]
                ps.hero_x, ps.hero_z = float(b0["x"]) - 3.6, float(b0["z"])
                ps.hero_yaw_deg = 90.0  # facing +X toward building
                self.assertFalse(ps.move_hero(+1.0, 0.0, now=3.0))
                self.assertEqual(ps.blocked_msg, "building wall")

            # Live node override moves actor matrix in evaluate_pose
            ovr = ps.hero_node_overrides()
            self.assertIsNotNone(ovr)
            wm = evaluate_pose(scene, 0, 0.0, node_overrides=ovr)
            self.assertAlmostEqual(float(wm[hero_ni][0, 3]), ps.hero_x, places=3)
            self.assertAlmostEqual(float(wm[hero_ni][2, 3]), ps.hero_z, places=3)

            # Free-cam never clips below terrain
            ps.move_fly(+1.0, 0.0, -50.0)
            self.assertGreaterEqual(ps.fly_y, ps.sample_height(ps.fly_x, ps.fly_z) + 0.85)

    def test_world_builder_api_and_creature_fx_materials(self) -> None:
        from engine.world_api import WorldBuilder
        from gintools.creature_gen import MATERIAL_FX, generate_creature_glb
        from gintools.scene_compose import parse_glb

        with tempfile.TemporaryDirectory() as td:
            for fx in ("gel", "chrome", "holo"):
                self.assertIn(fx, MATERIAL_FX)
                cp = Path(td) / f"c_{fx}.glb"
                rep = generate_creature_glb(cp, kind="golem", material=fx)
                self.assertTrue(rep["ok"])
                self.assertGreater(rep["triangles"], 400)
                doc, _ = parse_glb(cp)
                if fx == "chrome":
                    self.assertGreater(doc["materials"][0]["pbrMetallicRoughness"]["metallicFactor"], 0.8)
                elif fx in ("gel", "holo"):
                    self.assertEqual(doc["materials"][0].get("alphaMode"), "BLEND")

            out_p = Path(td) / "api_level.glb"
            wb = WorldBuilder(biome="island", seed=17, size_m=48.0, grid_res=32, buildings=2)
            wb.spawn_creature("wolf", name="wolf", x=-1.2, z=0.2, yaw_deg=25.0)
            wb.spawn_creature("slime", name="slime", x=1.2, z=0.3, material="gel")
            rep = wb.build(out_p, inspect_qa=True)
            self.assertTrue(out_p.is_file())
            self.assertEqual(rep["audit"]["actors"], 2)
            self.assertTrue(Path(rep["qa_sheet"]).is_file())

    def test_cc0_world_packs_loader_and_world_builder(self) -> None:
        from engine.world_api import WorldBuilder
        from gintools.world_packs import list_installed_cc0_assets, resolve_cc0_asset

        inv = list_installed_cc0_assets()
        if not inv["buildings"] or not inv["creatures"]:
            self.skipTest("optional CC0 world_packs not installed locally")
        self.assertIsNotNone(resolve_cc0_asset("building", "castle"))
        self.assertIsNotNone(resolve_cc0_asset("creature", "wolf"))
        self.assertIsNotNone(resolve_cc0_asset("creature", "dragon"))
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "cc0_test.glb"
            wb = WorldBuilder(biome="island", seed=42, size_m=48.0, grid_res=32, buildings=0)
            wb.spawn_cc0_building("castle", name="castle", x=0.0, z=-12.0, scale=3.8, pad_radius_m=4.5)
            wb.spawn_cc0_creature("fox", name="fox", x=-1.2, z=0.2, scale=0.3)
            wb.spawn_cc0_creature("wolf", name="wolf", x=1.2, z=0.2, scale=0.32)
            rep = wb.build(out_p, inspect_qa=True)
            self.assertTrue(out_p.is_file())
            self.assertEqual(rep["audit"]["actors"], 3)
            self.assertTrue(Path(rep["qa_sheet"]).is_file())

    def test_world_catalog_scan_search_and_clean_terrain_flags(self) -> None:
        from gintools.world_catalog import scan_world_catalog, search_world_catalog
        from gintools.world_gen import generate_world_glb

        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "clean.glb"
            rep = generate_world_glb(wp, biome="island", seed=1, size_m=48.0, grid_res=32, tex_size=64, building_count=0, ruins=False, scatter_trees=False)
            self.assertEqual(rep["buildings"], 0)
            self.assertEqual(rep["ruins"], 0)
            self.assertEqual(rep["trees"], 0)

        cat = scan_world_catalog(make_thumbs=False)
        if cat["count"] == 0:
            self.skipTest("optional CC0 world_packs not installed locally")
        self.assertGreaterEqual(cat["count"], 20)
        self.assertGreaterEqual(cat["categories"]["building"], 5)
        self.assertGreaterEqual(cat["categories"]["creature"], 4)
        hits = search_world_catalog("dragon")
        self.assertTrue(hits and any("dragon" in h["name"] for h in hits))
        self.assertTrue(all(h.get("has_textures") for h in hits))

    def test_polyhaven_catalog_offline_and_pbr_mask_alpha(self) -> None:
        from unittest import mock

        from gintools.cli_viewer import load_glb_scene
        from gintools.polyhaven_catalog import fetch_polyhaven_texture, search_polyhaven
        from gintools.world_gen import _bake_biome_albedo, _load_tiled_ph_texture, generate_world_glb, BIOMES
        from gintools.world_packs import resolve_cc0_asset
        import numpy as np

        fake_idx = {
            "leafy_grass": {"name": "Leafy Grass", "download_count": 9000, "categories": ["ground"], "tags": ["grass"]},
            "rock_face_03": {"name": "Rock Face 03", "download_count": 5000, "categories": ["rock"], "tags": ["cliff"]},
        }
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            (td_p / "_index_textures.json").write_text(json.dumps(fake_idx), encoding="utf-8")
            with mock.patch("gintools.polyhaven_catalog.DEFAULT_PH_ROOT", td_p):
                hits = search_polyhaven("textures", "grass")
                self.assertEqual(hits[0]["id"], "leafy_grass")
                self.assertEqual(hits[0]["license"], "CC0 1.0")

            # Missing texture slug falls back cleanly to None
            self.assertIsNone(_load_tiled_ph_texture("nonexistent_slug_xyz_999", 128, tiles=4))

            # Mocked fetch downloads into temp cache
            fake_files = {"Diffuse": {"1k": {"jpg": {"url": "https://example.com/a.jpg"}}}}
            with (
                mock.patch("gintools.polyhaven_catalog._get_json", return_value=fake_files),
                mock.patch("gintools.polyhaven_catalog._download", side_effect=lambda _u, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"x" * 300), p)[2]),
            ):
                got = fetch_polyhaven_texture("demo_tex", res="1k", root=td_p)
                self.assertIn("albedo", got)
                self.assertTrue(Path(got["albedo"]).is_file())

            # Terrain bake returns (albedo_png, optional normal_png) and GLB loader reads PBR fields
            hm = np.full((16, 16), 0.5, dtype=np.float32)
            ny = np.full((16, 16), 1.0, dtype=np.float32)
            albedo_png, _norm_png = _bake_biome_albedo(hm, ny, BIOMES["island"], tex_size=64)
            self.assertEqual(albedo_png[:4], b"\x89PNG")

            wp = td_p / "pbr_world.glb"
            generate_world_glb(wp, biome="island", seed=7, size_m=48.0, grid_res=32, tex_size=128, building_count=0, ruins=False, scatter_trees=False)
            sc = load_glb_scene(wp, max_tex_dim=128)
            terrain = next(p for p in sc.prims if p.name == "Terrain")
            self.assertAlmostEqual(terrain.roughness, 0.88, places=2)
            self.assertEqual(terrain.metallic, 0.0)
            if resolve_cc0_asset("nature", "rock_moss") is not None:
                self.assertIsNotNone(terrain.tex_norm)

    def test_pick_focus_actors_never_picks_castle(self) -> None:
        from gintools.world_inspect import _pick_focus_actors

        sc_meta = {
            "actors": [
                {"name": "bldg_castle", "focus_xyz": [0.0, 12.0, -16.0], "height_m": 22.0},
                {"name": "nat_ph_tree_L", "focus_xyz": [-7.0, 5.0, -4.0], "height_m": 7.0},
                {"name": "hero", "focus_xyz": [0.0, 1.0, 0.0], "height_m": 1.8},
                {"name": "direwolf", "focus_xyz": [1.5, 0.6, 0.4], "height_m": 1.1},
            ]
        }
        anchor, near, f0, _ah, _sp = _pick_focus_actors(sc_meta, (0.0, 0.0, 0.0))
        self.assertEqual(anchor["name"], "hero")
        self.assertEqual([a["name"] for a in near], ["hero", "direwolf"])
        self.assertLess(f0[1], 2.0)

    def test_metric_auto_scale_and_web_world_studio(self) -> None:
        from engine.world_api import WorldBuilder
        from gintools.web_world_studio import build_catalog_payload, create_world_studio_server
        from gintools.world_packs import REAL_HEIGHT_M, resolve_cc0_asset

        self.assertGreater(REAL_HEIGHT_M["castle"], REAL_HEIGHT_M["home"])
        self.assertLess(REAL_HEIGHT_M["direwolf"], 1.3)
        self.assertLess(REAL_HEIGHT_M["barrel"], 1.0)
        if resolve_cc0_asset("creature", "wolf") is not None:
            wb = WorldBuilder(biome="island", seed=42, size_m=48, grid_res=24, buildings=0)
            wb.spawn_cc0_creature("wolf", name="w")
            self.assertGreater(wb._actors[0]["scale"], 0.3)
            self.assertLess(wb._actors[0]["scale"], 1.2)
            # Check exact scaled height ~= 0.92m
            from gintools.cli_viewer import load_glb_scene
            sc = load_glb_scene(wb._actors[0]["glb"], max_tex_dim=32)
            self.assertAlmostEqual(float(sc.height) * wb._actors[0]["scale"], REAL_HEIGHT_M["wolf"], places=2)

        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "dummy.glb"
            gp.write_bytes(b"glTF")
            srv = create_world_studio_server(gp, port=0)
            try:
                self.assertGreater(srv.server_address[1], 0)
            finally:
                srv.server_close()
        cat_payload = build_catalog_payload()
        self.assertIsInstance(cat_payload, dict)
        # Longest-key match must assign island_tree_02_lod -> 7.6m (NOT generic tree=6.4m!) & hero_dragon -> 4.8m!
        for a in cat_payload.get("assets") or []:
            if a.get("name") == "hero_dragon":
                self.assertEqual(a.get("target_h_m"), REAL_HEIGHT_M["hero_dragon"])
            elif a.get("name") == "island_tree_02_lod":
                self.assertEqual(a.get("target_h_m"), REAL_HEIGHT_M["island_tree"])

    def test_repl_subcommands_and_palette_entries(self) -> None:
        from engine import cmd_registry, ux_palette

        spec_3d = next(s for s in cmd_registry.SLASH_CMD_SPECS if s.name == "/3d")
        for sub in ("world-check", "world-studio", "building", "creature"):
            self.assertIn(sub, spec_3d.subcommands)
        for q in ("@3d world-check", "@3d world-studio", "@3d building", "@3d creature"):
            hits = ux_palette.search_palette(q, limit=10)
            self.assertTrue(hits, f"expected palette hit for {q}")


if __name__ == "__main__":
    unittest.main()
