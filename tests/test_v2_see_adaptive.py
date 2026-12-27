"""Tests for adaptive `see` visual inspection (`fast`, `auto`, `detailed`, `ocr`, `ui`, `3d`, `diff`, `meta`)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]

from core.state import AgentState
from engine import adapters, cmd_registry, media_ops, remote, tool_norm, tool_registry, vision_ops


def _make_png(path: Path, size: tuple[int, int], color: tuple[int, int, int] | None = None) -> Path:
    assert Image is not None
    im = Image.new("RGB", size, color or (0, 0, 0))
    if color is None:
        px = im.load()
        w, h = size
        for y in range(h):
            for x in range(w):
                px[x, y] = ((x * 3) % 256, (y * 5) % 256, ((x + y) * 2) % 256)
    im.save(path, format="PNG")
    return path


class _FakeHTTPResp:
    def __init__(self, body: dict):
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class AdaptiveSeeTests(unittest.TestCase):
    def test_parse_see_request_variants(self):
        r1 = vision_ops.parse_see_request("@assets/hero.glb | detailed | zoom:hands | check fingers")
        self.assertEqual(r1.primary_path, "assets/hero.glb")
        self.assertEqual(r1.mode, "detailed")
        self.assertEqual(r1.zoom, "hands")
        self.assertTrue(r1.prompt.startswith("check fingers"))

        r2 = vision_ops.parse_see_request("fast shot.png what is broken?")
        self.assertEqual(r2.primary_path, "shot.png")
        self.assertEqual(r2.mode, "fast")
        self.assertTrue(r2.prompt.startswith("what is broken?"))

        r3 = vision_ops.parse_see_request("before.png,after.png | compare hands")
        self.assertEqual(r3.primary_path, "before.png")
        self.assertEqual(r3.compare_path, "after.png")
        self.assertEqual(r3.mode, "diff")
        self.assertTrue(r3.prompt.startswith("compare hands"))

        r4 = vision_ops.parse_see_request("hero.glb")
        self.assertEqual(r4.mode, "3d")

        r5 = vision_ops.parse_see_request("shot.png | crop:0.1,0.2,0.8,0.9 | ocr")
        self.assertEqual(r5.mode, "ocr")
        self.assertEqual(r5.zoom, "0.1,0.2,0.8,0.9")

    def test_meta_mode_and_blank_canvas_detection(self):
        if Image is None:
            self.skipTest("Pillow not installed")
        with tempfile.TemporaryDirectory() as tmp:
            blank = _make_png(Path(tmp) / "blank.png", (128, 128), color=(12, 12, 12))
            textured = _make_png(Path(tmp) / "tex.png", (128, 96), color=None)

            # Meta mode makes zero HTTP / VLM calls.
            with mock.patch("engine.media_ops.urllib.request.urlopen", side_effect=AssertionError("should not call VLM")):
                out_blank = media_ops.native_see(f"{blank.name} | meta", cwd=tmp, online_mode="offline")
                out_tex = media_ops.native_see(f"{textured.name} | meta", cwd=tmp, online_mode="offline")

            self.assertIn("128x128", out_blank)
            self.assertIn("WARNING: uniform/blank canvas detected", out_blank)
            self.assertIn("128x96", out_tex)
            self.assertNotIn("WARNING: uniform/blank canvas", out_tex)

    def test_mode_encoding_crop_and_side_by_side_diff(self):
        if Image is None:
            self.skipTest("Pillow not installed")
        with tempfile.TemporaryDirectory() as tmp:
            big = _make_png(Path(tmp) / "big.png", (2400, 1200))
            other = _make_png(Path(tmp) / "other.png", (800, 600))

            # Fast mode caps at 512px JPEG.
            b_fast, m_fast = vision_ops.prepare_vision_payload(big, mode="fast")
            self.assertEqual(m_fast, "image/jpeg")
            with Image.open(io.BytesIO(b_fast)) as im:
                self.assertLessEqual(max(im.size), 512)

            # OCR mode preserves lossless PNG up to 2048px.
            b_ocr, m_ocr = vision_ops.prepare_vision_payload(big, mode="ocr")
            self.assertEqual(m_ocr, "image/png")
            with Image.open(io.BytesIO(b_ocr)) as im:
                self.assertEqual(max(im.size), 2048)

            # Named crop shrinks region prior to encoding.
            b_crop, _ = vision_ops.prepare_vision_payload(big, mode="detailed", zoom="face")
            with Image.open(io.BytesIO(b_crop)) as im:
                self.assertLess(im.size[0], 2400)
                self.assertLess(im.size[1], 1200)

            # Diff mode builds a side-by-side composite wider than tall.
            b_diff, _ = vision_ops.prepare_vision_payload(big, mode="diff", compare_path=other)
            with Image.open(io.BytesIO(b_diff)) as im:
                self.assertGreater(im.size[0], im.size[1])

    def test_native_see_passes_mode_budgets_and_blank_warning(self):
        if Image is None:
            self.skipTest("Pillow not installed")
        with tempfile.TemporaryDirectory() as tmp:
            blank = _make_png(Path(tmp) / "blank_ui.png", (256, 256), color=(255, 255, 255))
            captured: dict = {}

            def _fake_urlopen(req, timeout=120):
                if req.full_url.endswith("/v1/models"):
                    return _FakeHTTPResp({"data": [{"id": "vl-local", "architecture": {"input_modalities": ["text", "image"]}}]})
                captured["payload"] = json.loads(req.data.decode("utf-8"))
                return _FakeHTTPResp({"choices": [{"message": {"content": "White empty page."}}]})

            with mock.patch("engine.media_ops.urllib.request.urlopen", side_effect=_fake_urlopen):
                out = media_ops.native_see(
                    f"{blank.name} | fast | check if blank",
                    cwd=tmp,
                    base_url="http://127.0.0.1:8080/v1",
                    online_mode="offline",
                )
            self.assertEqual(captured["payload"]["max_tokens"], 280)
            self.assertIn("WARNING: uniform/blank canvas detected", out)
            self.assertIn("White empty page.", out)

    def test_remote_chat_vision_model_fallback_and_detail(self):
        calls: list[dict] = []

        def _fake_open_remote(req, timeout=90.0, require_vpn="mullvad"):
            body = json.loads(req.data.decode("utf-8"))
            calls.append(body)
            if len(calls) == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    404,
                    "Not Found",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error":"model unavailable"}'),
                )
            return _FakeHTTPResp({"choices": [{"message": {"content": "Fallback VLM succeeded."}}]})

        with mock.patch("engine.remote.open_remote_request", side_effect=_fake_open_remote):
            ok, text = remote.remote_chat_vision(
                prompt="check hands",
                image_bytes=b"\x89PNG\r\n\x1a\n",
                mime="image/png",
                api_key="sk-test",
                base_url="https://nano-gpt.com/api/v1",
                require_vpn="off",
                model_override="broken/model",
                max_tokens=1600,
                max_chars=4200,
                detail="detailed",
            )
        self.assertTrue(ok, msg=text)
        self.assertEqual(text, "Fallback VLM succeeded.")
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(calls[0]["model"], "broken/model")
        self.assertEqual(calls[0]["max_tokens"], 1600)
        self.assertEqual(calls[0]["messages"][0]["content"][1]["image_url"]["detail"], "high")
        self.assertNotEqual(calls[1]["model"], "broken/model")

    def test_adapters_forwards_online_mode_and_base_url_to_see(self):
        fake_sm = mock.Mock()
        fake_sm.base_url = "http://127.0.0.1:8080/v1"
        seen_kwargs: dict = {}

        def _fake_dispatch(line, **kwargs):
            seen_kwargs["line"] = line
            seen_kwargs.update(kwargs)
            return "ok"

        tool_fn = adapters.make_tool_fn(
            server_manager=fake_sm,
            online_mode_fn=lambda: "online",
        )
        state = AgentState(cwd="/tmp")
        with mock.patch("engine.adapters.dispatch_native_media", side_effect=_fake_dispatch):
            res = tool_fn("[tool] see hero.glb | detailed | zoom:hands", state)
        self.assertIsNotNone(res)
        self.assertEqual(res.output, "ok")
        self.assertEqual(seen_kwargs["online_mode"], "online")
        self.assertEqual(seen_kwargs["base_url"], "http://127.0.0.1:8080/v1")

    def test_tool_schema_normalization_and_slash_completions(self):
        raw = '<tool_call>{"name": "see", "arguments": {"path": "assets/hero.glb", "mode": "detailed", "zoom": "hands", "question": "count fingers"}}</tool_call>'
        norm = tool_norm.normalize_tool_syntax(raw)
        self.assertIn("[tool] see assets/hero.glb | detailed | zoom:hands | count fingers", norm)

        schemas = tool_registry.build_openai_tool_schemas(scope="chat")
        see_schema = next(s for s in schemas if s["function"]["name"] == "see")
        props = see_schema["function"]["parameters"]["properties"]
        for key in ("path", "mode", "zoom", "compare", "question"):
            self.assertIn(key, props)

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            comp = cmd_registry.complete_slash_with_hints("/see shot.png | zo", cwd=tmp)
            labels = [c[0] for c in comp]
            self.assertIn("zoom:hands", labels)
            self.assertIn("zoom:face", labels)

            comp_cmp = cmd_registry.complete_slash_with_hints("/see shot.png | compare:sh", cwd=tmp)
            self.assertIn("compare:shot.png", [c[0] for c in comp_cmp])

    def test_direct_glb_inspection_with_blender_meta(self):
        if Image is None or not vision_ops.shutil.which("blender"):
            self.skipTest("Pillow or blender not installed")
        try:
            import trimesh
        except ImportError:
            self.skipTest("trimesh not installed")
        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "box.glb"
            trimesh.creation.box(extents=[0.6, 1.7, 0.35]).export(glb)
            out = media_ops.native_see(f"{glb.name} | meta | zoom:face", cwd=tmp, online_mode="offline")
            self.assertNotIn("error:", out)
            self.assertIn("768x768", out)
            self.assertNotIn("WARNING: uniform/blank canvas", out)


if __name__ == "__main__":
    unittest.main()
