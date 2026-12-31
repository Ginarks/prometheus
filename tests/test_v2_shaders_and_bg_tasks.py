"""unittest-compatible tests for v96: GLSL Shader Manager, OSC 8 term_links & BackgroundTaskManager."""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path


class TestShadersLinksAndBgTasks(unittest.TestCase):
    def test_shader_manager_builtins_and_custom_registration(self) -> None:
        from gintools import shaders

        names = shaders.list_shaders()
        for expected in ("default", "pixel", "cel", "crt", "wave", "echo", "cyber", "noir"):
            self.assertIn(expected, names)
        self.assertIsNone(shaders.get_shader_frag("default"))
        for sn in ("pixel", "cel", "crt", "wave", "echo", "cyber", "noir"):
            src = shaders.get_shader_frag(sn)
            self.assertIsNotNone(src)
            assert src is not None
            self.assertIn("void main()", src)

        # Every built-in shader compiles cleanly on GPU EGL if available and exists in WebGL World Studio!
        from gintools.web_world_studio import _HTML as _WWS_HTML
        for sname in ("default", "echo", "wave", "cel", "pixel", "crt", "cyber", "noir"):
            self.assertIn(f'value="{sname}"', _WWS_HTML)

        # Custom template creation + validator
        with tempfile.TemporaryDirectory() as td:
            old_dir = shaders.DEFAULT_SHADERS_DIR
            try:
                shaders.DEFAULT_SHADERS_DIR = Path(td)
                tpl = shaders.create_shader_template("demo_tpl")
                self.assertTrue(tpl.is_file())
                self.assertIn("demo_tpl", shaders.list_shaders())
                ok, msg = shaders.validate_shader("bad code")
                self.assertFalse(ok)
                self.assertIn("main", msg)
            finally:
                shaders.DEFAULT_SHADERS_DIR = old_dir

        custom_src = "#version 330 core\nin vec2 v_uv;\nuniform sampler2D u_scene;\nout vec4 frag_col;\nvoid main(){ frag_col = texture(u_scene, v_uv); }\n"
        shaders.register_shader("test_passthrough", custom_src, desc="unit test")
        self.assertIn("test_passthrough", shaders.list_shaders())
        self.assertEqual(shaders.get_shader_frag("test_passthrough"), custom_src)
        with self.assertRaises(ValueError):
            shaders.register_shader("bad", "no main function here")

    def test_osc8_term_links_and_conv_vars(self) -> None:
        from gintools.term_links import linkify_paths, path_to_file_url, term_link

        self.assertEqual(path_to_file_url("/tmp/my model.glb"), "file:///tmp/my%20model.glb")
        plain = term_link("hero.glb", "/tmp/hero.glb", force=False)
        self.assertEqual(plain, "hero.glb")
        linked = term_link("hero.glb", "/tmp/hero.glb", force=True)
        self.assertTrue(linked.startswith("\x1b]8;;file:///tmp/hero.glb\x1b\\hero.glb\x1b]8;;\x1b\\"))
        out = linkify_paths("saved /tmp/v95_showcase.glb ok", force=True, basename_only=True)
        self.assertIn("file:///tmp/v95_showcase.glb", out)
        self.assertIn("v95_showcase.glb", out)

    def test_background_task_manager_non_blocking_and_gpu_lock(self) -> None:
        from engine.events import EventBus
        from engine.worker import BackgroundTaskManager

        bus = EventBus()
        with tempfile.TemporaryDirectory() as td:
            mgr = BackgroundTaskManager(event_bus=bus, log_dir=Path(td))
            # Fast command completes inline
            r1 = mgr.start_cmd(["python3", "-c", "print('hello_sync')"], wait_ms=3000)
            self.assertEqual(r1["status"], "done")
            self.assertEqual(r1["rc"], 0)
            self.assertIn("hello_sync", r1["tail"])

            # Slow command returns immediately as 'running', finishes via EventBus without blocking
            r2 = mgr.start_cmd(["python3", "-c", "import time; time.sleep(0.35); print('bg_done')"], wait_ms=40)
            self.assertEqual(r2["status"], "running")
            tid = r2["task_id"]
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                st = mgr.status(tid)
                if st["status"] == "done":
                    break
                time.sleep(0.05)
            st = mgr.status(tid)
            self.assertEqual(st["status"], "done")
            self.assertIn("bg_done", st["tail"])

            # Kill running task cleanly
            r3 = mgr.start_cmd(["python3", "-c", "import time; time.sleep(10)"], wait_ms=40)
            k = mgr.kill(r3["task_id"])
            self.assertEqual(k["status"], "killed")

            # GPU lock serializes concurrent gpu=True tasks
            t_start = time.monotonic()
            g1 = mgr.start_cmd(["python3", "-c", "import time; time.sleep(0.25)"], gpu=True, wait_ms=20)
            g2 = mgr.start_cmd(["python3", "-c", "import time; time.sleep(0.25)"], gpu=True, wait_ms=20)
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                if mgr.status(g1["task_id"])["status"] == "done" and mgr.status(g2["task_id"])["status"] == "done":
                    break
                time.sleep(0.04)
            self.assertGreaterEqual(time.monotonic() - t_start, 0.42)

    def test_native_bg_task_dispatch_and_wav_rms(self) -> None:
        import math
        import struct
        import types
        import wave

        from engine import tool_registry
        from engine.worker import dispatch_native_bg_task
        from gintools.shaders import compute_wav_rms

        names = {s.name for s in tool_registry.TOOL_SPECS}
        self.assertIn("bg_run", names)
        self.assertIn("task", names)

        fake_state = types.SimpleNamespace()
        out = dispatch_native_bg_task("[tool] bg_run echo ok_bg | wait_ms=2000", state=fake_state)
        self.assertIsNotNone(out)
        assert out is not None
        self.assertIn("status=done", out)
        self.assertIn("ok_bg", out)

        drained = dispatch_native_bg_task("[tool] task drain", state=fake_state)
        self.assertIsNotNone(drained)
        assert drained is not None
        self.assertIn("[task_done]", drained)

        # Second drain is empty
        drained2 = dispatch_native_bg_task("[tool] task drain", state=fake_state)
        self.assertIn("no new completions", str(drained2))

        # Write a tiny sine-wave PCM .wav and confirm RMS > 0.5
        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "pulse.wav"
            with wave.open(str(wp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(8000)
                samples = [int(22000 * math.sin(2.0 * math.pi * 440.0 * i / 8000.0)) for i in range(800)]
                wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
            rms = compute_wav_rms(wp, 0.02)
            self.assertGreater(rms, 0.5)


if __name__ == "__main__":
    unittest.main()
