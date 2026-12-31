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
        for expected in ("default", "pixel", "cel", "crt", "wave", "cyber", "noir"):
            self.assertIn(expected, names)
        self.assertIsNone(shaders.get_shader_frag("default"))
        for sn in ("pixel", "cel", "crt", "wave", "cyber", "noir"):
            src = shaders.get_shader_frag(sn)
            self.assertIsNotNone(src)
            assert src is not None
            self.assertIn("void main()", src)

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


if __name__ == "__main__":
    unittest.main()
