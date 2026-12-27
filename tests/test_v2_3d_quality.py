"""Tests for 3D humanoid A-pose framing, Hunyuan3D quality flags, and paint fixes."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.state import AgentState
from engine.asset_ops import _BLENDER_PROCEDURAL_SCRIPT, _format_concept_prompt, _parse_asset_spec, is_humanoid_prompt, native_gen_3d
from engine.cmd_registry import complete_slash_line


class TestThreeDQualityUpgrades(unittest.TestCase):
    def test_is_humanoid_prompt_distinguishes_characters_from_props(self) -> None:
        self.assertTrue(is_humanoid_prompt("armored knight"))
        self.assertTrue(is_humanoid_prompt("cyberpunk humanoid robot"))
        self.assertTrue(is_humanoid_prompt("stylized wizard character"))
        self.assertFalse(is_humanoid_prompt("pirate galleon"))
        self.assertFalse(is_humanoid_prompt("wooden treasure chest"))
        self.assertFalse(is_humanoid_prompt("low poly fox"))

    def test_humanoid_concept_prompt_uses_symmetrical_a_or_t_pose(self) -> None:
        a_pose = _format_concept_prompt("armored knight")
        self.assertIn("strict front view", a_pose)
        self.assertIn("symmetrical A-pose", a_pose)
        self.assertIn("separated fingers", a_pose)
        self.assertIn("crisp PBR surface detail", a_pose)

        t_pose = _format_concept_prompt("low poly cyber ninja", pose="t")
        self.assertIn("T-pose", t_pose)
        self.assertIn("matching the requested art style", t_pose)

        back_p = _format_concept_prompt("armored knight", pose="t", view="back")
        self.assertIn("rear back view", back_p)
        side_p = _format_concept_prompt("armored knight", pose="t", view="side")
        self.assertIn("left side profile view", side_p)

        # User explicit view / background stays respected
        custom = _format_concept_prompt("armored knight, white background")
        self.assertEqual(custom, "armored knight, white background")
        three_q = _format_concept_prompt("armored knight bust portrait")
        self.assertIn("three-quarter view", three_q)

    def test_parse_asset_spec_supports_pose_draft_and_faces(self) -> None:
        prompt, out_p, opts = _parse_asset_spec(
            "cyber knight | hero.glb | pose:t | faces:65000 | draft",
            default_ext=".glb",
            default_prefix="model",
            cwd="/tmp",
        )
        self.assertEqual(prompt, "cyber knight")
        self.assertEqual(out_p, Path("/tmp/hero.glb"))
        self.assertEqual(opts["pose"], "t")
        self.assertEqual(opts["faces"], 65000)
        self.assertTrue(opts["draft"])

    def test_native_gen_3d_auto_enables_character_hq_and_respects_draft(self) -> None:
        seen_argvs: list[list[str]] = []

        def fake_run(argv, **kwargs):
            seen_argvs.append(list(argv))
            for idx, tok in enumerate(argv):
                if tok in ("-o", "--out") and idx + 1 < len(argv):
                    Path(argv[idx + 1]).write_bytes(b"ok")
            if seen_argvs and any("sd-cli" in a for a in argv):
                pass
            return mock.Mock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            out_hero = Path(tmp) / "knight.glb"
            out_draft = Path(tmp) / "draft.glb"
            with mock.patch.dict(
                os.environ,
                {"GIN_IMG_CMD": "sd-cli -p {prompt} -o {out}", "GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"},
                clear=False,
            ):
                with mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_run):
                    res_hq = native_gen_3d(f"armored knight | {out_hero}", cwd=tmp, state=AgentState(cwd=tmp))
                    res_draft = native_gen_3d(f"armored knight | {out_draft} | draft", cwd=tmp, state=AgentState(cwd=tmp))

            self.assertIn("[3d] generated", res_hq)
            self.assertIn("[3d] generated", res_draft)
            hy_calls = [a for a in seen_argvs if any("hunyuan3d_cli.py" in t for t in a)]
            self.assertEqual(len(hy_calls), 2)

            self.assertIn("--octree-res", hy_calls[0])
            self.assertIn("464", hy_calls[0])
            self.assertIn("70000", hy_calls[0])
            self.assertIn("8", hy_calls[0])

            self.assertIn("352", hy_calls[1])
            self.assertIn("30000", hy_calls[1])

    def test_procedural_blender_script_has_humanoid_branch_and_subcommands(self) -> None:
        self.assertIn("humanoid", _BLENDER_PROCEDURAL_SCRIPT)
        opts = complete_slash_line("/3d ")
        self.assertIn("pose:a", opts)
        self.assertIn("pose:t", opts)
        self.assertIn("draft", opts)

    def test_hy3dpaint_upstream_bugs_fixed_and_cli_exposes_octree_flags(self) -> None:
        tgp = Path("/home/ginarks/Hunyuan3D-2.1/hy3dpaint/textureGenPipeline.py")
        pu = Path("/home/ginarks/Hunyuan3D-2.1/hy3dpaint/utils/pipeline_utils.py")
        if tgp.is_file():
            txt = tgp.read_text(encoding="utf-8")
            self.assertIn('range(len(enhance_images["albedo"]))', txt)
            self.assertNotIn("range(len(enhance_images)):", txt)
        if pu.is_file():
            lines = pu.read_text(encoding="utf-8").splitlines()
            bake_idx = next(i for i, ln in enumerate(lines) if "fast_bake_texture(" in ln)
            # fast_bake_texture must be at 8-space method-body indent (outside the 12-space for loop)
            self.assertEqual(len(lines[bake_idx]) - len(lines[bake_idx].lstrip()), 8)

        cli_txt = (ROOT / "scripts" / "hunyuan3d_cli.py").read_text(encoding="utf-8")
        self.assertIn("--octree-res", cli_txt)
        self.assertIn("--num-chunks", cli_txt)
        self.assertIn("--guidance", cli_txt)
        self.assertIn("0.22", cli_txt)

        mu = Path("/home/ginarks/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer/mesh_utils.py")
        if mu.is_file():
            self.assertIn('image_format: str = ".png"', mu.read_text(encoding="utf-8"))
        mv_u = Path("/home/ginarks/Hunyuan3D-2.1/hy3dpaint/utils/multiview_utils.py")
        if mv_u.is_file():
            mv_txt = mv_u.read_text(encoding="utf-8")
            self.assertNotIn("input_images[0:1]", mv_txt)
            self.assertIn("self.dino_v2(input_images)", mv_txt)
        tgp = Path("/home/ginarks/Hunyuan3D-2.1/hy3dpaint/textureGenPipeline.py")
        if tgp.is_file():
            self.assertIn("isinstance(image_path, (list, tuple))", tgp.read_text(encoding="utf-8"))

    def test_multiref_refs_dir_and_pose_reroll_gate(self) -> None:
        from PIL import Image, ImageDraw
        from engine.asset_ops import _score_humanoid_pose_image
        from scripts.hunyuan3d_cli import _discover_reference_images

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            refs = root / "hero_refs"
            refs.mkdir()
            (refs / "03_back.png").write_bytes(b"b")
            (refs / "02_side.png").write_bytes(b"s")
            (refs / "01_front.png").write_bytes(b"f")

            ordered = _discover_reference_images(refs / "01_front.png", refs_dir=str(refs))
            self.assertEqual([p.name for p in ordered], ["01_front.png", "02_side.png", "03_back.png"])

            # Pose scoring: standing wide T-pose passes, narrow kneeling/arms-down fails
            t_im = Image.new("RGBA", (200, 200), (240, 240, 240, 255))
            dt = ImageDraw.Draw(t_im)
            dt.rectangle([90, 20, 110, 180], fill=(80, 90, 120, 255))  # tall body
            dt.rectangle([25, 50, 175, 65], fill=(80, 90, 120, 255))  # wide T-arms
            t_p = root / "tpose.png"
            t_im.save(t_p)
            ok_t, sc_t, _ = _score_humanoid_pose_image(t_p, pose="t")
            self.assertTrue(ok_t)
            self.assertGreater(sc_t, 0.7)

            narrow_im = Image.new("RGBA", (200, 200), (240, 240, 240, 255))
            dn = ImageDraw.Draw(narrow_im)
            dn.rectangle([85, 20, 115, 180], fill=(80, 90, 120, 255))  # arms tucked
            n_p = root / "narrow.png"
            narrow_im.save(n_p)
            ok_n, sc_n, _ = _score_humanoid_pose_image(n_p, pose="t")
            self.assertFalse(ok_n)
            self.assertLess(sc_n, 0.3)

            # 1) multiref generates 01_front/02_side/03_back in <stem>_refs/ and passes --refs-dir
            # 2) pose check rerolls narrow attempt #1 with --seed when T-pose fails
            seen_argvs: list[list[str]] = []
            sd_calls = 0

            def fake_run(argv, **kwargs):
                nonlocal sd_calls
                seen_argvs.append(list(argv))
                if "sd-cli" in argv[0]:
                    sd_calls += 1
                    out_p = Path(argv[argv.index("-o") + 1])
                    if sd_calls == 1 and "01_front" in out_p.name:
                        narrow_im.save(out_p)
                    else:
                        t_im.save(out_p)
                else:
                    out_p = Path(argv[argv.index("--out") + 1])
                    out_p.write_bytes(b"glb")
                    out_p.with_suffix(".preview.png").write_bytes(b"prev")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.dict(
                os.environ,
                {"GIN_IMG_CMD": "sd-cli -p {prompt} -o {out}", "GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"},
                clear=False,
            ):
                with mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_run):
                    res = native_gen_3d(
                        f"cyber knight | {root / 'knight.glb'} | multiref | pose:t",
                        cwd=tmp,
                        state=AgentState(cwd=tmp),
                    )
            self.assertIn("knight_refs (3 views", res)
            self.assertTrue((root / "knight_refs" / "01_front.png").is_file())
            self.assertTrue((root / "knight_refs" / "02_side.png").is_file())
            self.assertTrue((root / "knight_refs" / "03_back.png").is_file())
            sd_front_calls = [a for a in seen_argvs if "sd-cli" in a[0] and any("01_front.png" in t for t in a)]
            self.assertEqual(len(sd_front_calls), 2)
            self.assertIn("--seed", sd_front_calls[1])
            hy_calls = [a for a in seen_argvs if any("hunyuan3d_cli.py" in t for t in a)]
            self.assertIn("--refs-dir", hy_calls[0])
            self.assertIn(str(root / "knight_refs"), hy_calls[0])

            # 3) refs:<dir> skips sd-cli completely and reuses folder
            seen_argvs.clear()
            with mock.patch.dict(
                os.environ,
                {"GIN_IMG_CMD": "sd-cli -p {prompt} -o {out}", "GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"},
                clear=False,
            ):
                with mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_run):
                    res2 = native_gen_3d(
                        f"cyber knight | {root / 'knight2.glb'} | refs:knight_refs | pose:t",
                        cwd=tmp,
                        state=AgentState(cwd=tmp),
                    )
            self.assertIn("knight_refs (3 views", res2)
            self.assertFalse(any("sd-cli" in a[0] for a in seen_argvs))
            self.assertIn("--refs-dir", seen_argvs[0])

    def test_tight_crop_square_rgba_and_pbr_roughness_calibration(self) -> None:
        import numpy as np
        from PIL import Image
        from engine.asset_ops import _format_concept_prompt
        from scripts.hunyuan3d_cli import _calibrate_pbr_maps, _tight_crop_square_rgba

        self.assertIn("no specular highlights", _format_concept_prompt("armored knight"))

        # Loose 400x400 image with tiny 40x120 centered figure gets tightly cropped + 6% padded
        rgba = Image.new("RGBA", (400, 400), (255, 255, 255, 0))
        for y in range(140, 260):
            for x in range(180, 220):
                rgba.putpixel((x, y), (200, 100, 50, 255))
        cropped = _tight_crop_square_rgba(rgba, pad_ratio=0.06)
        self.assertEqual(cropped.size[0], cropped.size[1])
        self.assertLess(cropped.size[0], 160)

        with tempfile.TemporaryDirectory() as tmp:
            obj_p = Path(tmp) / "textured_mesh.obj"
            obj_p.write_text("# obj\n", encoding="utf-8")
            rough_p = Path(tmp) / "textured_mesh_roughness.png"
            metal_p = Path(tmp) / "textured_mesh_metallic.png"
            # Left half dielectric (metal=0), right half metallic (metal=220), both start very glossy (40)
            r_arr = np.full((8, 8), 40, dtype=np.uint8)
            m_arr = np.zeros((8, 8), dtype=np.uint8)
            m_arr[:, 4:] = 220
            Image.fromarray(r_arr, mode="L").save(rough_p)
            Image.fromarray(m_arr, mode="L").save(metal_p)

            _calibrate_pbr_maps(obj_p, min_dielectric_roughness=108)
            out_r = np.asarray(Image.open(rough_p), dtype=np.uint8)
            self.assertEqual(int(out_r[0, 0]), 108)
            self.assertEqual(int(out_r[0, 6]), 40)

    def test_doctor_reports_blender_library_failure_cleanly(self) -> None:
        from scripts.doctor import collect_doctor_checks

        bad_proc = mock.Mock(returncode=127, stdout="", stderr="blender: error while loading shared libraries: libhiprt0300264.so")
        with (
            mock.patch("scripts.doctor.shutil.which", side_effect=lambda name: "/usr/bin/blender" if name == "blender" else None),
            mock.patch("scripts.doctor.subprocess.run", return_value=bad_proc),
        ):
            ok, items = collect_doctor_checks(check_server=False)
        row = next((msg for _st, label, msg in items if label == "3D Gen (/3d)"), "")
        self.assertIn("blender broken", row)
        self.assertIn("libhiprt", row)

    def test_wrap_module_offload_wraps_super_model_upsampler_enhance(self) -> None:
        import types
        from scripts.hunyuan3d_cli import _wrap_module_offload

        moves: list[str] = []

        class _FakeInnerModel:
            def to(self, dev):
                moves.append(f"model:{dev}")

        class _FakeUpsampler:
            def __init__(self):
                self.model = _FakeInnerModel()
                self.device = "init"

            def enhance(self, arr):
                moves.append(f"enhance:{self.device}")
                return arr, None

        class _FakeImageSuperNet:
            def __init__(self):
                self.upsampler = _FakeUpsampler()

            def __call__(self, img):
                return self.upsampler.enhance(img)

        fake_torch = types.SimpleNamespace(
            device=lambda d: d,
            cuda=types.SimpleNamespace(empty_cache=lambda: None),
        )
        sup = _FakeImageSuperNet()
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            _wrap_module_offload(sup, "cuda")
            self.assertEqual(moves, ["model:cpu"])
            moves.clear()
            sup("img")
            self.assertEqual(moves, ["model:cuda", "enhance:cuda", "model:cpu"])

    def test_remote_edit_image_layerize_and_online_multiref_repose(self) -> None:
        import base64
        import io
        import json
        from PIL import Image
        from engine.asset_ops import native_gen_img
        from engine.remote import remote_edit_image

        tiny_buf = io.BytesIO()
        Image.new("RGBA", (32, 32), (180, 90, 60, 255)).save(tiny_buf, format="PNG")
        tiny_b64 = base64.b64encode(tiny_buf.getvalue()).decode("ascii")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.png"
            src.write_bytes(tiny_buf.getvalue())

            # Blocked offline
            off_res = native_gen_img(
                f"edit {src} | standing T-pose | {root / 'out.png'}",
                cwd=tmp,
                online_mode="offline",
            )
            self.assertIn("requires `/online auto` or `/online remote`", off_res)

            seen_payloads: list[dict[str, object]] = []

            class _FakeResp:
                def __init__(self, data: dict[str, object]):
                    self._raw = json.dumps(data).encode("utf-8")

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self):
                    return self._raw

            def fake_remote_open(req, timeout=90, require_vpn="mullvad"):
                body = json.loads(req.data.decode("utf-8"))
                seen_payloads.append(body)
                if "layerize" in str(body.get("model", "")):
                    return _FakeResp({"data": [{"b64_json": tiny_b64}, {"b64_json": tiny_b64}]})
                return _FakeResp({"data": [{"b64_json": tiny_b64}]})

            with mock.patch("engine.remote.resolve_remote_api_key", return_value="sk-test"):
                with mock.patch("engine.remote.resolve_remote_base_url", return_value="https://nano-gpt.com/api/v1"):
                    with mock.patch("engine.remote.open_remote_request", side_effect=fake_remote_open):
                        # Single edit
                        ok_e, msg_e = remote_edit_image(
                            prompt="strict standing T-pose",
                            image_path=src,
                            out_path=root / "edited.png",
                            model_override="qwen-edit-uncensored",
                            require_vpn="mullvad",
                        )
                        self.assertTrue(ok_e, msg_e)
                        self.assertTrue((root / "edited.png").is_file())
                        self.assertEqual(seen_payloads[-1]["model"], "qwen-edit-uncensored")
                        self.assertTrue(
                            str(seen_payloads[-1]["input_references"][0]["image_url"]["url"]).startswith("data:image/png;base64,")
                        )

                        # Layerize multi-layer extraction via /img layerize
                        lay_res = native_gen_img(
                            f"layerize {src} | {root / 'layers'}",
                            cwd=tmp,
                            online_mode="hybrid",
                            require_vpn="mullvad",
                        )
                        self.assertIn("[img] layerized", lay_res)
                        self.assertIn("2 layers", lay_res)
                        self.assertEqual(seen_payloads[-1]["n"], 1)
                        self.assertEqual(seen_payloads[-1]["resolution"], "auto")
                        self.assertNotIn("aspect_ratio", seen_payloads[-1])
                        self.assertTrue((root / "layers" / "layer_00.png").is_file())
                        self.assertTrue((root / "layers" / "layer_01.png").is_file())

                        # Layerize region/policy block falls back automatically to multi-part segmentation
                        import io as _io_mod
                        import urllib.error as _uerr

                        fallback_calls: list[str] = []

                        def fake_region_block(req, timeout=90, require_vpn="mullvad"):
                            body = json.loads(req.data.decode("utf-8"))
                            fallback_calls.append(str(body.get("model")))
                            if body.get("model") == "bytedance/seedream/v5/flash/layerize":
                                err_body = _io_mod.BytesIO(
                                    b'{"error":"safety filter","code":"content_policy_violation","region_rule":"country_restrict"}'
                                )
                                raise _uerr.HTTPError(req.full_url, 400, "Bad Request", {}, err_body)
                            return _FakeResp({"data": [{"b64_json": tiny_b64}]})

                        with mock.patch("engine.remote.open_remote_request", side_effect=fake_region_block):
                            fb_res = native_gen_img(
                                f"layerize {src} | {root / 'layers_fb'}",
                                cwd=tmp,
                                online_mode="hybrid",
                                require_vpn="mullvad",
                            )
                        self.assertIn("4 layers", fb_res)
                        self.assertEqual(
                            fallback_calls,
                            [
                                "bytedance/seedream/v5/flash/layerize",
                                "bria/rmbg-3",
                                "qwen-image-2.1/edit",
                                "meta/sam-3.1/image",
                                "qwen-image-2.1/edit",
                            ],
                        )
                        self.assertTrue((root / "layers_fb" / "layer_00_full_cutout.png").is_file())
                        self.assertTrue((root / "layers_fb" / "layer_01_head_bust.png").is_file())
                        self.assertTrue((root / "layers_fb" / "layer_02_hair.png").is_file())
                        self.assertTrue((root / "layers_fb" / "layer_03_headless_body.png").is_file())

                        # Explicit parts: list segments custom components without calling Doubao first
                        fallback_calls.clear()
                        with mock.patch("engine.remote.open_remote_request", side_effect=fake_region_block):
                            parts_res = native_gen_img(
                                f"layerize {src} | {root / 'layers_custom'} | parts:head,cape,sword",
                                cwd=tmp,
                                online_mode="hybrid",
                                require_vpn="mullvad",
                            )
                        self.assertIn("3 layers", parts_res)
                        self.assertEqual(fallback_calls, ["meta/sam-3.1/image", "meta/sam-3.1/image", "meta/sam-3.1/image"])
                        self.assertTrue((root / "layers_custom" / "layer_00_head.png").is_file())
                        self.assertTrue((root / "layers_custom" / "layer_01_cape.png").is_file())
                        self.assertTrue((root / "layers_custom" / "layer_02_sword.png").is_file())

                        # Online multiref + repose produces 4 remote-edited views (front repose + left side + right side + back)
                        seen_payloads.clear()
                        with mock.patch.dict(os.environ, {"GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"}, clear=False):
                            with mock.patch(
                                "engine.asset_ops.subprocess.run",
                                side_effect=lambda argv, **kw: (
                                    Path(argv[argv.index("--out") + 1]).write_bytes(b"glb"),
                                    mock.Mock(returncode=0, stdout="", stderr=""),
                                )[1],
                            ):
                                res_3d = native_gen_3d(
                                    f"armored knight | {root / 'hero.glb'} | img:{src} | multiref | repose | pose:t",
                                    cwd=tmp,
                                    state=AgentState(cwd=tmp),
                                    online_mode="hybrid",
                                    require_vpn="mullvad",
                                )
                        self.assertIn("remote-edit", res_3d)
                        self.assertEqual(len(seen_payloads), 4)
                        self.assertTrue((root / "hero_refs" / "01_front.png").is_file())
                        self.assertTrue((root / "hero_refs" / "02_side_left.png").is_file())
                        self.assertTrue((root / "hero_refs" / "03_side_right.png").is_file())
                        self.assertTrue((root / "hero_refs" / "04_back.png").is_file())

    def test_assemble_glb_socket_assembler_and_tool_norm(self) -> None:
        import shutil
        import trimesh
        from engine.asset_ops import _parse_assemble_part_token, dispatch_native_asset, native_assemble_glb
        from engine.tool_norm import normalize_tool_syntax

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body_p = root / "body.glb"
            head_p = root / "head.glb"
            cape_p = root / "cape.glb"
            out_p = root / "assembled.glb"

            body_m = trimesh.creation.box(extents=[0.6, 1.4, 0.4])
            head_m = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
            cape_m = trimesh.creation.box(extents=[0.8, 1.2, 0.1])
            body_m.export(str(body_p))
            head_m.export(str(head_p))
            cape_m.export(str(cape_p))

            spec, err = _parse_assemble_part_token(f"head:{head_p}@0.95@0,0.01,0.02", cwd=tmp)
            self.assertEqual(err, "")
            self.assertIsNotNone(spec)
            self.assertAlmostEqual(float(spec["scale"]), 0.95)
            self.assertEqual(spec["offset"], [0.0, 0.01, 0.02])

            norm = normalize_tool_syntax(
                f'<tool_call>{{"name": "assemble_glb", "arguments": {{"base_path": "{body_p}", "out": "{out_p}", "parts": "head:{head_p}"}}}}</tool_call>'
            )
            self.assertIn("[tool] assemble_glb", norm)

            blender_bin = shutil.which("blender")
            self.assertIsNotNone(blender_bin, "blender required for socket assembly verification")
            res = dispatch_native_asset(
                f"[tool] assemble_glb {body_p} | {out_p} | head:{head_p} | cape:{cape_p}",
                cwd=tmp,
            )
            self.assertIsNotNone(res)
            self.assertIn("[3d] assembled", str(res))
            self.assertTrue(out_p.is_file())
            scene = trimesh.load(str(out_p), process=False)
            if isinstance(scene, trimesh.Scene):
                node_names = set(scene.graph.nodes)
                self.assertIn("Head", node_names)
                self.assertIn("Cape", node_names)
                bmin, bmax = scene.bounds
                self.assertGreaterEqual(float(bmin[1]), -0.02)
                self.assertGreater(float(bmax[1]), 1.4)

    def test_face_focus_flag_and_hy3dpaint_head_zoom_camera(self) -> None:
        import subprocess

        seen_argvs: list[list[str]] = []

        def fake_run(argv, **kwargs):
            seen_argvs.append(list(argv))
            for idx, tok in enumerate(argv):
                if tok in ("-o", "--out") and idx + 1 < len(argv):
                    Path(argv[idx + 1]).write_bytes(b"ok")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                os.environ,
                {"GIN_IMG_CMD": "sd-cli -p {prompt} -o {out}", "GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"},
                clear=False,
            ):
                with mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_run):
                    native_gen_3d(f"armored knight | {Path(tmp) / 'hero.glb'}", cwd=tmp, state=AgentState(cwd=tmp))
                    native_gen_3d(f"wooden crate | {Path(tmp) / 'crate.glb'}", cwd=tmp, state=AgentState(cwd=tmp))

        hy_calls = [a for a in seen_argvs if any("hunyuan3d_cli.py" in t for t in a)]
        self.assertEqual(len(hy_calls), 2)
        self.assertIn("--face-focus", hy_calls[0])
        self.assertIn("--hand-focus", hy_calls[0])
        self.assertNotIn("--face-focus", hy_calls[1])
        self.assertNotIn("--hand-focus", hy_calls[1])

        hy_root = Path("/home/ginarks/Hunyuan3D-2.1")
        hy_py = Path("/home/ginarks/ooo/bin/python")
        if (hy_root / "hy3dpaint").is_dir() and hy_py.is_file():
            check_code = r"""
import sys
import types
import numpy as np
import trimesh
from PIL import Image
import torch
sys.modules.setdefault("bpy", types.ModuleType("bpy"))
for p in ("/home/ginarks/Hunyuan3D-2.1", "/home/ginarks/Hunyuan3D-2.1/hy3dpaint"):
    if p not in sys.path:
        sys.path.insert(0, p)
from utils.pipeline_utils import ViewProcessor
from utils.uvwrap_utils import _build_roi_weighted_uv_verts
from textureGenPipeline import Hunyuan3DPaintPipeline

full_rgba = Image.new("RGBA", (512, 512), (255, 255, 255, 0))
for y in range(60, 460):
    for x in range(180, 330):
        col = (240, 200, 160, 255) if y < 180 else (40, 50, 80, 255)
        full_rgba.putpixel((x, y), col)
head_crop = Hunyuan3DPaintPipeline._crop_head_reference(full_rgba, target_size=512)
assert head_crop.size == (512, 512) and head_crop.mode == "RGB"
assert head_crop.getpixel((256, 256))[0] > 180
hand_crop = Hunyuan3DPaintPipeline._crop_hand_reference(full_rgba, u_norm=0.1, v_norm=0.35, target_size=512)
assert hand_crop.size == (512, 512) and hand_crop.mode == "RGB"

# In MeshRender vtx_pos: head is at -Z (z_min), feet at +Z (z_max), outstretched arms along +/-X.
pts = [[0.06 * (1 if i % 2 else -1), 0.04, -0.5 + (i / 95.0)] for i in range(96)]
for side in (-1.0, 1.0):
    for j in range(28):
        pts.append([side * (0.28 + 0.14 * (j / 27.0)), 0.02, -0.22 + 0.02 * ((j % 3) - 1)])
class _FakeRender:
    def __init__(self):
        self.vtx_pos = torch.tensor(pts, dtype=torch.float32)
        self.ortho_scale = 1.2
        self.seen_scales = []
    def set_orth_scale(self, s):
        self.ortho_scale = float(s)
    def render_normal(self, elev, azim, center=None, use_abs_coor=True, return_type="pl"):
        self.seen_scales.append((self.ortho_scale, center))
        return "n"
    def back_project(self, view, elev, azim, center=None):
        self.seen_scales.append((self.ortho_scale, center))
        return torch.zeros((4, 4, 3)), torch.ones((4, 4, 1)), None

fake_r = _FakeRender()
vp = ViewProcessor(type("_Cfg", (), {"bake_exp": 4})(), fake_r)
hc = vp.compute_head_focus_camera()
assert hc is not None
head_center, head_ortho = hc
assert head_center[2] < -0.25 and head_ortho < 0.65, f"bad head cam: {hc}"
hand_cams = vp.compute_hand_focus_cameras()
assert len(hand_cams) == 2, f"expected 2 hand cams, got {hand_cams}"
assert {c["side"] for c in hand_cams} == {"hand_l", "hand_r"}
vp.render_normal_multiview([0], [0], center=head_center, ortho_scale=head_ortho)
assert abs(fake_r.ortho_scale - 1.2) < 1e-6
vp.bake_multiview_maps(["v"], [0], [0], [2.5], centers=[head_center], ortho_scales=[head_ortho])
assert abs(fake_r.ortho_scale - 1.2) < 1e-6
assert len(fake_r.seen_scales) == 2 and abs(fake_r.seen_scales[0][0] - head_ortho) < 1e-6

# ROI UV boost expands Y-up humanoid head/hand vertex spacing smoothly for xatlas
y_up = np.array([[p[0], -p[2], p[1]] for p in pts], dtype=np.float32)
warped = _build_roi_weighted_uv_verts(y_up)
assert warped is not None and warped.shape == y_up.shape
print("HY3D_HEAD_ZOOM_OK")
"""
            proc = subprocess.run([str(hy_py), "-c", check_code], capture_output=True, text=True, timeout=45)
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            self.assertIn("HY3D_HEAD_ZOOM_OK", proc.stdout)

    def test_clean_isolated_alpha_components_and_automated_split_pipeline(self) -> None:
        import shutil
        import subprocess
        import trimesh
        from PIL import Image, ImageDraw
        from engine.asset_ops import _clean_isolated_alpha_components

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Connected-component filter strips detached shoulder-hair islands below head cutout
            rgba_im = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
            d = ImageDraw.Draw(rgba_im)
            d.ellipse([80, 16, 176, 112], fill=(220, 190, 160, 255))  # main head
            d.rectangle([50, 140, 82, 185], fill=(210, 170, 90, 255))  # detached left curl
            d.rectangle([174, 140, 206, 185], fill=(210, 170, 90, 255))  # detached right curl
            island_p = root / "head_islands.png"
            rgba_im.save(island_p)
            cleaned = _clean_isolated_alpha_components(island_p, keep_largest_only=True)
            self.assertTrue(cleaned)
            with Image.open(island_p) as post_im:
                self.assertGreater(post_im.getpixel((128, 64))[3], 200)
                self.assertEqual(post_im.getpixel((66, 162))[3], 0)
                self.assertEqual(post_im.getpixel((190, 162))[3], 0)

            # 2) End-to-end /3d ... | out.glb | split automates ref isolation + multiref + Blender neck assembly
            src_png = root / "hero.png"
            Image.new("RGB", (512, 512), (210, 210, 210)).save(src_png, format="PNG")
            out_glb = root / "hero_split.glb"

            body_m = trimesh.creation.box(extents=[0.5, 1.3, 0.35])
            head_m = trimesh.creation.icosphere(subdivisions=2, radius=0.3)

            real_subproc_run = subprocess.run
            hy_calls: list[list[str]] = []

            def fake_subproc_run(argv, **kw):
                if any("hunyuan3d_cli.py" in str(t) for t in argv):
                    hy_calls.append(list(argv))
                    target = Path(argv[argv.index("--out") + 1])
                    if "head" in target.stem:
                        head_m.export(str(target))
                    else:
                        body_m.export(str(target))
                    return mock.Mock(returncode=0, stdout="", stderr="")
                return real_subproc_run(argv, **kw)

            def fake_remote_edit(**kwargs):
                op = Path(kwargs["out_path"])
                op.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (256, 256), (225, 225, 225)).save(op, format="PNG")
                return True, "via remote:qwen-image-2.1/edit"

            blender_bin = shutil.which("blender")
            self.assertIsNotNone(blender_bin)
            with mock.patch.dict(os.environ, {"GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"}, clear=False):
                with mock.patch("engine.remote.remote_edit_image", side_effect=fake_remote_edit):
                    with mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_subproc_run):
                        res = native_gen_3d(
                            f"fantasy heroine | {out_glb} | img:{src_png} | split | draft | no-stitch",
                            cwd=tmp,
                            state=AgentState(cwd=tmp),
                            online_mode="hybrid",
                            require_vpn="mullvad",
                        )

            self.assertIn("[3d] assembled", res)
            self.assertIn("sockets=neck", res)
            self.assertTrue(out_glb.is_file())
            self.assertEqual(len(hy_calls), 2)
            self.assertTrue((root / "hero_split_parts" / "head_front.png").is_file())
            self.assertTrue((root / "hero_split_parts" / "body_front.png").is_file())
            scene = trimesh.load(str(out_glb), process=False)
            if isinstance(scene, trimesh.Scene):
                self.assertIn("Head", set(scene.graph.nodes))
                bmin, bmax = scene.bounds
                self.assertGreaterEqual(float(bmin[1]), -0.02)
                self.assertGreater(float(bmax[1]), 1.35)

    def test_strip_unquoted_br_tags_preserves_write_html(self) -> None:
        from engine.tool_norm import normalize_tool_syntax

        raw_cmd = "[tool] run cd /tmp/prom_hard_test && sed -n 1,80p open_b5_blender.py</br>"
        norm_cmd = normalize_tool_syntax(raw_cmd)
        self.assertEqual(norm_cmd, "[tool] run cd /tmp/prom_hard_test && sed -n 1,80p open_b5_blender.py")
        self.assertNotIn("</br>", norm_cmd)

        raw_xml = '<tool_call>{"name":"run","arguments":{"command":"ls -la<br/> && pwd</br>"}}</tool_call>'
        norm_xml = normalize_tool_syntax(raw_xml)
        self.assertIn("[tool] run ls -la && pwd", norm_xml)
        self.assertNotIn("<br", norm_xml.lower())

        raw_quoted = '[tool] run echo "a</br>b" && ls</br>'
        norm_quoted = normalize_tool_syntax(raw_quoted)
        self.assertIn('"a</br>b"', norm_quoted)
        self.assertFalse(norm_quoted.rstrip().endswith("</br>"))

        raw_block = "[run]\nls -la<br>\npwd</br>\n[/run]"
        norm_block = normalize_tool_syntax(raw_block)
        self.assertNotIn("<br", norm_block.lower())

        raw_html = "[write] index.html\n<p>hello<br>world</br></p>\n[/write]"
        norm_html = normalize_tool_syntax(raw_html)
        self.assertIn("<p>hello<br>world</br></p>", norm_html)

    def test_extract_foreground_bbox_and_blender_stitch_watertight(self) -> None:
        import shutil
        import trimesh
        from PIL import Image, ImageDraw
        from engine.asset_ops import (
            _bbox_is_sane,
            _extract_foreground_bbox,
            _to_relative_bbox,
            native_assemble_glb,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full_p = root / "full.png"
            arm_l_p = root / "arm_l.png"
            full_im = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
            ImageDraw.Draw(full_im).rectangle([100, 40, 300, 360], fill=(200, 180, 160, 255))
            full_im.save(full_p)
            arm_im = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
            ImageDraw.Draw(arm_im).rectangle([240, 110, 300, 170], fill=(200, 180, 160, 255))
            arm_im.save(arm_l_p)

            full_box = _extract_foreground_bbox(full_p)
            arm_box = _extract_foreground_bbox(arm_l_p)
            self.assertIsNotNone(full_box)
            self.assertIsNotNone(arm_box)
            rel_arm = _to_relative_bbox(arm_box, full_box)
            self.assertIsNotNone(rel_arm)
            self.assertTrue(_bbox_is_sane(rel_arm, min_cx=0.48))
            self.assertGreater(rel_arm[0], 0.70)
            self.assertGreater(rel_arm[2], rel_arm[1])

            torso_p = root / "torso.glb"
            legs_p = root / "legs.glb"
            head_p = root / "head.glb"
            out_p = root / "stitched.glb"
            trimesh.creation.box(extents=[0.4, 0.7, 0.3]).export(str(torso_p))
            trimesh.creation.box(extents=[0.35, 0.9, 0.3]).export(str(legs_p))
            trimesh.creation.icosphere(subdivisions=2, radius=0.22).export(str(head_p))

            blender_bin = shutil.which("blender")
            self.assertIsNotNone(blender_bin)
            res = native_assemble_glb(
                f"{torso_p} | {out_p} | legs:{legs_p}@bbox:0.5,0.0,0.52,0.35,0.52 | head:{head_p}@bbox:0.5,0.78,1.0,0.22,0.22 | stitch",
                cwd=tmp,
                base_bbox=[0.5, 0.45, 0.82, 0.32, 0.37],
            )
            self.assertIn("[3d] assembled", res)
            self.assertIn("| stitched", res)
            self.assertTrue(out_p.is_file())
            scene = trimesh.load(str(out_p), process=False)
            meshes = list(scene.geometry.values()) if isinstance(scene, trimesh.Scene) else [scene]
            self.assertEqual(len(meshes), 1)
            m = meshes[0]
            m.merge_vertices(merge_tex=True, merge_norm=True)
            self.assertTrue(m.is_watertight)
            bmin, bmax = scene.bounds
            self.assertAlmostEqual(float(bmin[1]), 0.0, delta=0.02)
            self.assertAlmostEqual(float(bmax[1] - bmin[1]), 1.80, delta=0.04)

    def test_deep_split_pipeline_generates_six_parts_multiref_and_stitches(self) -> None:
        import shutil
        import subprocess
        import trimesh
        from PIL import Image, ImageDraw

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_png = root / "hero.png"
            base_im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
            ImageDraw.Draw(base_im).rectangle([120, 40, 392, 472], fill=(190, 170, 150, 255))
            base_im.save(src_png, format="PNG")
            out_glb = root / "hero_deep.glb"

            def _make_part_png(op: Path, rect: list[int], color: tuple[int, int, int, int]) -> None:
                op.parent.mkdir(parents=True, exist_ok=True)
                im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
                ImageDraw.Draw(im).rectangle(rect, fill=color)
                im.save(op, format="PNG")

            def fake_remote_edit(**kwargs):
                op = Path(kwargs["out_path"])
                stem = op.stem.lower()
                if "hair" in stem:
                    _make_part_png(op, [195, 36, 317, 150], (230, 190, 90, 255))
                elif "head" in stem:
                    _make_part_png(op, [215, 50, 297, 138], (235, 200, 175, 255))
                elif "torso" in stem:
                    _make_part_png(op, [195, 130, 317, 290], (80, 120, 190, 255))
                elif "legs" in stem:
                    _make_part_png(op, [195, 275, 317, 472], (50, 60, 80, 255))
                elif "arm_l" in stem:
                    _make_part_png(op, [302, 135, 392, 235], (235, 200, 175, 255))
                elif "arm_r" in stem:
                    _make_part_png(op, [120, 135, 210, 235], (235, 200, 175, 255))
                else:
                    _make_part_png(op, [160, 60, 352, 440], (200, 180, 170, 255))
                return True, "via remote:mock"

            real_subproc_run = subprocess.run
            hy_calls: list[list[str]] = []
            meshes = {
                "torso": trimesh.creation.box(extents=[0.42, 0.65, 0.28]),
                "legs": trimesh.creation.box(extents=[0.36, 0.90, 0.28]),
                "arm_l": trimesh.creation.box(extents=[0.45, 0.20, 0.20]),
                "arm_r": trimesh.creation.box(extents=[0.45, 0.20, 0.20]),
                "head": trimesh.creation.icosphere(subdivisions=2, radius=0.22),
                "hair": trimesh.creation.icosphere(subdivisions=2, radius=0.24),
            }

            def fake_subproc_run(argv, **kw):
                if any("hunyuan3d_cli.py" in str(t) for t in argv):
                    hy_calls.append(list(argv))
                    target = Path(argv[argv.index("--out") + 1])
                    meshes.get(target.stem, meshes["torso"]).export(str(target))
                    return mock.Mock(returncode=0, stdout="", stderr="")
                return real_subproc_run(argv, **kw)

            blender_bin = shutil.which("blender")
            self.assertIsNotNone(blender_bin)
            with mock.patch.dict(os.environ, {"GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"}, clear=False):
                with mock.patch("engine.remote.remote_edit_image", side_effect=fake_remote_edit):
                    with mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_subproc_run):
                        res = native_gen_3d(
                            f"armored paladin | {out_glb} | img:{src_png} | split | draft",
                            cwd=tmp,
                            state=AgentState(cwd=tmp),
                            online_mode="hybrid",
                            require_vpn="mullvad",
                        )

            self.assertIn("[3d] assembled", res)
            self.assertIn("sockets=legs,arm_l,arm_r,neck,hair", res)
            self.assertIn("| stitched", res)
            self.assertTrue(out_glb.is_file())
            from scripts.hunyuan3d_cli import _discover_reference_images

            self.assertEqual(len(hy_calls), 6)
            for call in hy_calls:
                self.assertIn("--refs-dir", call)
            for part_stem in ("torso", "legs", "arm_l", "arm_r", "head", "hair"):
                refs_d = root / "hero_deep_parts" / f"{part_stem}_refs"
                ordered = _discover_reference_images(refs_d / "01_front.png", refs_dir=str(refs_d))
                self.assertEqual(
                    [p.name for p in ordered],
                    ["01_front.png", "02_side_left.png", "03_side_right.png", "04_back.png"],
                )
            head_calls = [c for c in hy_calls if c[c.index("--out") + 1].endswith("head.glb")]
            self.assertEqual(len(head_calls), 1)
            self.assertIn("--face-focus", head_calls[0])

            scene = trimesh.load(str(out_glb), process=False)
            geoms = list(scene.geometry.values()) if isinstance(scene, trimesh.Scene) else [scene]
            self.assertEqual(len(geoms), 1)
            merged = geoms[0]
            merged.merge_vertices(merge_tex=True, merge_norm=True)
            self.assertTrue(merged.is_watertight)
            bmin, bmax = scene.bounds
            self.assertAlmostEqual(float(bmax[1] - bmin[1]), 1.80, delta=0.04)

            # Fast split mode falls back to body + head only (2 sculptor calls)
            fast_glb = root / "hero_fast.glb"
            hy_calls.clear()
            with mock.patch.dict(os.environ, {"GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"}, clear=False):
                with mock.patch("engine.remote.remote_edit_image", side_effect=fake_remote_edit):
                    with mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_subproc_run):
                        res_fast = native_gen_3d(
                            f"armored paladin | {fast_glb} | img:{src_png} | split:fast | draft",
                            cwd=tmp,
                            state=AgentState(cwd=tmp),
                            online_mode="hybrid",
                            require_vpn="mullvad",
                        )
            self.assertIn("| stitched", res_fast)
            self.assertEqual(len(hy_calls), 2)

    def test_graft_glb_head_and_hands_tube_graft_and_pipeline(self) -> None:
        import shutil
        import subprocess
        import numpy as np
        import trimesh
        from PIL import Image
        from engine.asset_ops import dispatch_native_asset
        from engine.mesh_graft import normalize_graft_slot, parse_graft_part_token
        from engine.tool_norm import normalize_tool_syntax

        self.assertEqual(normalize_graft_slot("neck"), "head")
        self.assertEqual(normalize_graft_slot("left_hand"), "hand_l")
        self.assertEqual(normalize_graft_slot("wrist_r"), "hand_r")
        self.assertEqual(normalize_graft_slot("ankle_l"), "foot_l")

        _p, _o, opts = _parse_asset_spec(
            "heroine | out.glb | graft:head,hands | octree:480",
            default_ext=".glb",
            default_prefix="model",
            cwd="/tmp",
        )
        self.assertTrue(opts["graft"])
        self.assertEqual(opts["graft_slots"], ["head", "hand_l", "hand_r"])
        self.assertEqual(opts["octree"], 480)

        norm = normalize_tool_syntax(
            '<tool_call>{"name":"graft_glb","arguments":{"base_path":"full.glb","out":"out.glb","parts":"head:h.glb"}}</tool_call>'
        )
        self.assertIn("[tool] graft_glb full.glb | out.glb | head:h.glb", norm)

        blender_bin = shutil.which("blender")
        self.assertIsNotNone(blender_bin)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build a realistic synthetic Y-up humanoid base (torso+neck+head+legs+outstretched arms/hands)
            parts = []
            # Legs + torso + neck + head (Y-up in trimesh GLB)
            leg_l = trimesh.creation.cylinder(radius=0.09, height=0.90, sections=24)
            leg_l.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            leg_l.apply_translation([0.11, 0.45, 0.0])
            leg_r = leg_l.copy()
            leg_r.apply_translation([-0.22, 0.0, 0.0])
            torso = trimesh.creation.cylinder(radius=0.18, height=0.58, sections=24)
            torso.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            torso.apply_translation([0.0, 1.15, 0.0])
            neck = trimesh.creation.cylinder(radius=0.065, height=0.20, sections=24)
            neck.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            neck.apply_translation([0.0, 1.48, 0.0])
            head_orig = trimesh.creation.icosphere(subdivisions=3, radius=0.12)
            head_orig.apply_translation([0.0, 1.66, 0.0])
            # Outstretched arms along +X (left) and -X (right)
            arm_l = trimesh.creation.cylinder(radius=0.048, height=0.68, sections=24)
            arm_l.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            arm_l.apply_translation([0.48, 1.34, 0.0])
            hand_l_orig = trimesh.creation.icosphere(subdivisions=2, radius=0.065)
            hand_l_orig.apply_scale([1.5, 0.6, 0.9])
            hand_l_orig.apply_translation([0.85, 1.34, 0.0])
            arm_r = trimesh.creation.cylinder(radius=0.048, height=0.68, sections=24)
            arm_r.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            arm_r.apply_translation([-0.48, 1.34, 0.0])
            hand_r_orig = hand_l_orig.copy()
            hand_r_orig.apply_translation([-1.70, 0.0, 0.0])
            parts.extend([leg_l, leg_r, torso, neck, head_orig, arm_l, hand_l_orig, arm_r, hand_r_orig])
            base_mesh = trimesh.util.concatenate(parts)
            base_p = root / "full.glb"
            base_mesh.export(str(base_p))

            # Replacement high-res head with a DIFFERENT (thinner) neck radius to exercise radial collar morphing!
            rep_neck = trimesh.creation.cylinder(radius=0.042, height=0.18, sections=24)
            rep_neck.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            rep_neck.apply_translation([0.0, 0.09, 0.0])
            rep_cranium = trimesh.creation.icosphere(subdivisions=3, radius=0.13)
            rep_cranium.apply_translation([0.0, 0.26, 0.0])
            head_rep_p = root / "hi_head.glb"
            trimesh.util.concatenate([rep_neck, rep_cranium]).export(str(head_rep_p))

            # Replacement high-res hand (elongated wrist + palm)
            rep_wrist = trimesh.creation.cylinder(radius=0.036, height=0.10, sections=20)
            rep_wrist.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            rep_wrist.apply_translation([0.05, 0.0, 0.0])
            rep_palm = trimesh.creation.icosphere(subdivisions=3, radius=0.06)
            rep_palm.apply_scale([1.4, 0.55, 0.85])
            rep_palm.apply_translation([0.15, 0.0, 0.0])
            hand_rep_p = root / "hi_hand.glb"
            trimesh.util.concatenate([rep_wrist, rep_palm]).export(str(hand_rep_p))

            spec, err = parse_graft_part_token(f"head:{head_rep_p}@1.05@0,0,0.01", cwd=tmp)
            self.assertEqual(err, "")
            self.assertEqual(spec["slot"], "head")
            self.assertAlmostEqual(float(spec["scale"]), 1.05)

            out_p = root / "grafted.glb"
            res = dispatch_native_asset(
                f"[tool] graft_glb {base_p} | {out_p} | head:{head_rep_p} | hand_l:{hand_rep_p} | hand_r:{hand_rep_p} | no-bake",
                cwd=tmp,
            )
            self.assertIsNotNone(res)
            self.assertIn("[3d] grafted", str(res))
            self.assertIn("head:", str(res))
            self.assertIn("hand_l:", str(res))
            self.assertIn("hand_r:", str(res))
            self.assertTrue(out_p.is_file())
            scene = trimesh.load(str(out_p), process=False)
            geoms = list(scene.geometry.values()) if isinstance(scene, trimesh.Scene) else [scene]
            self.assertEqual(len(geoms), 1)
            bmin, bmax = scene.bounds
            self.assertAlmostEqual(float(bmin[1]), 0.0, delta=0.03)
            self.assertAlmostEqual(float(bmax[1] - bmin[1]), 1.80, delta=0.15)

            # End-to-end automated /3d ... | graft:head,hands pipeline builds full.glb + head + hand_l + hand_r and grafts
            src_png = root / "concept.png"
            Image.new("RGBA", (256, 256), (200, 180, 160, 255)).save(src_png, format="PNG")
            auto_out = root / "hero_grafted.glb"
            real_subproc_run = subprocess.run
            hy_calls: list[list[str]] = []

            def fake_run(argv, **kw):
                if any("hunyuan3d_cli.py" in str(t) for t in argv):
                    hy_calls.append(list(argv))
                    target = Path(argv[argv.index("--out") + 1])
                    if target.stem == "head":
                        shutil.copy2(head_rep_p, target)
                    elif "hand" in target.stem:
                        shutil.copy2(hand_rep_p, target)
                    else:
                        shutil.copy2(base_p, target)
                    return mock.Mock(returncode=0, stdout="", stderr="")
                return real_subproc_run(argv, **kw)

            with mock.patch.dict(os.environ, {"GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"}, clear=False):
                with mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_run):
                    auto_res = native_gen_3d(
                        f"heroic archer | {auto_out} | img:{src_png} | graft:head,hands | draft",
                        cwd=tmp,
                        state=AgentState(cwd=tmp),
                        online_mode="offline",
                    )
            self.assertIn("[3d] grafted", auto_res)
            self.assertIn("graft_dir=", auto_res)
            self.assertTrue(auto_out.is_file())
            self.assertEqual(len(hy_calls), 4)  # full + head + hand_l + hand_r

    def test_mpfb_human_preset_macros_base_and_rigged_finalize(self) -> None:
        import shutil
        import subprocess
        import trimesh
        from PIL import Image
        from engine.character_base import build_mpfb_base, finalize_rigged_character, infer_mpfb_macros, mpfb_is_available

        fem = infer_mpfb_macros("curvy tall blonde woman heroine")
        self.assertEqual(fem["gender"], 0.0)
        self.assertGreater(fem["cupsize"], 0.7)
        self.assertGreater(fem["height"], 0.7)
        mal = infer_mpfb_macros("muscular barbarian man")
        self.assertEqual(mal["gender"], 1.0)
        self.assertGreater(mal["muscle"], 0.7)

        _p, _o, opts_h = _parse_asset_spec("knight | hero.glb | hero+hands", default_ext=".glb", default_prefix="m", cwd="/tmp")
        self.assertEqual(opts_h["preset"], "hero+hands")
        self.assertEqual(opts_h["graft_slots"], ["hand_l", "hand_r"])
        self.assertEqual(opts_h["octree"], 480)
        self.assertEqual(opts_h["faces"], 70000)

        _p2, _o2, opts_m = _parse_asset_spec("woman | h.glb | human | no-rig", default_ext=".glb", default_prefix="m", cwd="/tmp")
        self.assertEqual(opts_m["preset"], "human")
        self.assertFalse(opts_m["rig"])

        blender_bin = shutil.which("blender")
        if not blender_bin or not mpfb_is_available(blender_bin):
            return

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_png = root / "concept.png"
            Image.new("RGBA", (256, 256), (220, 180, 150, 255)).save(src_png, format="PNG")
            out_glb = root / "heroine.glb"
            real_run = subprocess.run
            hy_calls: list[list[str]] = []

            def fake_run(argv, **kw):
                if any("hunyuan3d_cli.py" in str(t) for t in argv):
                    hy_calls.append(list(argv))
                    maps_d = Path(argv[argv.index("--save-maps-dir") + 1])
                    maps_d.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (64, 64), (218, 175, 145)).save(maps_d / "albedo.png")
                    Image.new("L", (64, 64), 140).save(maps_d / "roughness.png")
                    Image.new("L", (64, 64), 0).save(maps_d / "metallic.png")
                    Path(argv[argv.index("--out") + 1]).write_bytes(b"tmp")
                    return mock.Mock(returncode=0, stdout="", stderr="")
                return real_run(argv, **kw)

            with mock.patch.dict(os.environ, {"GIN_3D_CMD": "python3 hunyuan3d_cli.py --image {image} --out {out}"}, clear=False):
                with mock.patch("engine.asset_ops.subprocess.run", side_effect=fake_run):
                    res = native_gen_3d(
                        f"curvy woman | {out_glb} | img:{src_png} | human | draft",
                        cwd=tmp,
                        state=AgentState(cwd=tmp),
                        online_mode="offline",
                    )

            self.assertIn("[3d] generated", res)
            self.assertIn("preset=human", res)
            self.assertIn("rigged(53b)", res)
            self.assertTrue(out_glb.is_file())
            self.assertEqual(len(hy_calls), 1)
            self.assertIn("--mesh", hy_calls[0])
            self.assertIn("--keep-uv", hy_calls[0])
            self.assertIn("--save-maps-dir", hy_calls[0])
            scene = trimesh.load(str(out_glb), process=False)
            bmin, bmax = scene.bounds
            self.assertGreater(float(bmax[1] - bmin[1]), 1.3)

    def test_agent_tool_schema_normalization_and_online_dispatch_for_3d_presets(self) -> None:
        from engine.asset_ops import dispatch_native_asset
        from engine.prompts import compose_phase_prompt
        from engine.tool_norm import normalize_tool_syntax
        from engine.tool_registry import build_openai_tool_schemas

        # 1) OpenAI function-calling schema exposes structured gen_3d preset args and graft_glb
        schemas = {t["function"]["name"]: t["function"] for t in build_openai_tool_schemas(scope="chat")}
        self.assertIn("gen_3d", schemas)
        self.assertIn("graft_glb", schemas)
        g3_props = schemas["gen_3d"]["parameters"]["properties"]
        for key in ("prompt", "out", "preset", "image", "pose", "hair", "anim", "rig"):
            self.assertIn(key, g3_props)

        # 2) Structured JSON tool_call normalizes all gen_3d preset args cleanly into pipe syntax
        norm = normalize_tool_syntax(
            '<tool_call>{"name":"gen_3d","arguments":{"prompt":"curvy blonde woman","out":"assets/hero.glb","preset":"human","image":"assets/ref.png","pose":"a","hair":"assets/hair.glb","anim":"bob","rig":false}}</tool_call>'
        )
        self.assertEqual(
            norm.strip(),
            "[tool] gen_3d curvy blonde woman | assets/hero.glb | human | img:assets/ref.png | pose:a | hair:assets/hair.glb | anim:bob | no-rig",
        )
        norm_setup = normalize_tool_syntax('<tool_call>{"name":"gen_3d","arguments":{"prompt":"setup-human"}}</tool_call>')
        self.assertEqual(norm_setup.strip(), "[tool] gen_3d setup-human")

        # 3) Chat & Executor system prompts teach the agent preset selection
        chat_p = compose_phase_prompt("chat")
        exec_p = compose_phase_prompt("executor")
        self.assertIn("| human", chat_p)
        self.assertIn("hero+hands", chat_p)
        self.assertIn("graft_glb", chat_p)
        self.assertIn("human|hero|hero+hands|prop|draft", exec_p)

        # 4) dispatch_native_asset forwards live session online_mode to native_gen_3d / native_gen_img
        seen: dict[str, object] = {}

        def fake_gen_3d(arg, **kw):
            seen["arg"] = arg
            seen["online_mode"] = kw.get("online_mode")
            return "[3d] ok"

        with mock.patch("engine.asset_ops.native_gen_3d", side_effect=fake_gen_3d):
            out = dispatch_native_asset(
                "[tool] gen_3d curvy woman | hero.glb | human",
                cwd="/tmp",
                online_mode="hybrid",
            )
        self.assertEqual(out, "[3d] ok")
        self.assertEqual(seen["online_mode"], "hybrid")


if __name__ == "__main__":
    unittest.main()
