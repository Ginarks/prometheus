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
        self.assertIn("full-body front view", a_pose)
        self.assertIn("symmetrical A-pose", a_pose)
        self.assertIn("separated fingers", a_pose)
        self.assertIn("crisp PBR surface detail", a_pose)

        t_pose = _format_concept_prompt("low poly cyber ninja", pose="t")
        self.assertIn("symmetrical T-pose", t_pose)
        self.assertIn("matching the requested art style", t_pose)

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


if __name__ == "__main__":
    unittest.main()
