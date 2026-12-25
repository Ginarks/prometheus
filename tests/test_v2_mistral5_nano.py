"""Tests for Mistral 5 Nano live model visibility, routing/reasoning_effort, and setup templates."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_runtime_config
from core.state import AgentState
from engine import chat_client, hardware, router, server
from engine.events import read_recent_events
from scripts import doctor, model_setup
from ui.tui import build_welcome_panel


class _RespCtx:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __iter__(self):
        return iter(self._body.splitlines(keepends=True))

    def __enter__(self):
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestMistral5NanoIntegration(unittest.TestCase):
    def test_fetch_server_model_info_v1_models_and_props_fallback(self) -> None:
        v1_body = json.dumps(
            {
                "data": [
                    {
                        "id": "mistral-5-nano",
                        "meta": {
                            "n_ctx": 32768,
                            "n_params": 95192439439,
                            "ftype": "MXFP4 MoE",
                        },
                    }
                ]
            }
        ).encode("utf-8")
        with mock.patch("engine.server.urllib.request.urlopen", return_value=_RespCtx(v1_body)):
            info = server.fetch_server_model_info("http://127.0.0.1:8080")
        self.assertEqual(info["id"], "mistral-5-nano")
        self.assertEqual(info["n_ctx"], 32768)
        self.assertEqual(info["n_params"], 95192439439)
        self.assertEqual(info["ftype"], "MXFP4 MoE")

        # Fallback to /props when /v1/models omits n_ctx
        v1_min = json.dumps({"data": [{"id": "mistral-5-nano"}]}).encode("utf-8")
        props_body = json.dumps({"default_generation_settings": {"n_ctx": 24576}}).encode("utf-8")

        def _fake_open(req, timeout=1.5):
            if req.full_url.endswith("/v1/models"):
                return _RespCtx(v1_min)
            return _RespCtx(props_body)

        with mock.patch("engine.server.urllib.request.urlopen", side_effect=_fake_open):
            info2 = server.fetch_server_model_info("http://127.0.0.1:8080")
        self.assertEqual(info2["id"], "mistral-5-nano")
        self.assertEqual(info2["n_ctx"], 24576)

    def test_doctor_and_welcome_panel_separate_live_model_vs_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_gguf = Path(tmp) / "Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-00001-of-00002.gguf"
            fake_gguf.write_bytes(b"GGUF" + b"\x00" * 128)
            cmd = (
                f"/home/ginarks/dev/llama.cpp/build/bin/llama-server -m {fake_gguf} "
                "--moe-cache-fit --fit-target 5120 --load-mode none --no-mmproj -c 32768 --jinja"
            )
            live_info = {
                "id": "mistral-5-nano",
                "n_ctx": 32768,
                "n_params": 95192439439,
                "ftype": "MXFP4 MoE",
            }
            with (
                mock.patch.dict(os.environ, {"GIN_LLAMA_CMD": cmd, "GIN_REASONING_EFFORT": "auto"}, clear=False),
                mock.patch.object(doctor, "detect_vram", return_value=None),
                mock.patch.object(doctor, "_check_http_health", return_value=(True, "online (:8080 HTTP 200)")),
                mock.patch("engine.server.fetch_server_model_info", return_value=live_info),
            ):
                _ok, items = doctor.collect_doctor_checks(
                    check_server=True,
                    settings_path=Path(tmp) / "settings.json",
                )
            labels = {lbl: detail for _st, lbl, detail in items}
            self.assertIn("Live :8080", labels)
            self.assertIn("mistral-5-nano", labels["Live :8080"])
            self.assertIn("n_ctx=32768", labels["Live :8080"])
            self.assertIn("95.2B params", labels["Live :8080"])
            self.assertIn("GGUF Fallback", labels)
            self.assertIn("moe-cache-fit (target=5120)", labels["GGUF Fallback"])
            self.assertIn("reason=auto", labels["Runtime"])

            st = AgentState(cwd=tmp, reasoning_effort="max")
            cfg = load_runtime_config()
            panel = build_welcome_panel(
                st,
                cfg,
                server_online=True,
                live_model="mistral-5-nano",
                live_ctx=32768,
            )
            from rich.console import Console

            buf = io.StringIO()
            Console(file=buf, width=120, force_terminal=False).print(panel)
            out = buf.getvalue()
            self.assertIn("mistral-5-nano", out)
            self.assertIn("32k ctx", out)
            self.assertIn("reason max", out)

    def test_route_event_logs_backend_and_reasoning_sampling_hygiene(self) -> None:
        from cli import ReplSession

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            events_p = root / "events.jsonl"
            sess = ReplSession(
                state=AgentState(cwd=str(root)),
                headless=True,
                chat_fn=lambda _m, _d: ("ok", "stop"),
                sessions_dir=root / "sess",
                settings_path=root / "settings.json",
                events_path=events_p,
                plan_path=root / "plan.json",
                heartbeat_path=root / "hb.json",
            )
            try:
                sess._on_chat_route(False, "mistral-5-nano", "xs", "low")
                sess._on_chat_route(True, "TEE/llama3-3-70b", "xl", "high")
                self.assertTrue(sess.handle_line("/reasoning max"))
                self.assertEqual(sess.state.reasoning_effort, "max")
                self.assertTrue(sess.handle_line("/settings reasoning low"))
                self.assertEqual(sess.state.reasoning_effort, "low")
                self.assertIn("reasoning_effort", sess.current_settings_dict())
            finally:
                sess.shutdown()
            evs = [ev for ev in read_recent_events(events_p, limit=20) if ev.kind == "route"]
            self.assertEqual(len(evs), 2)
            self.assertEqual(evs[0].data["backend"], "local")
            self.assertEqual(evs[0].data["model"], "mistral-5-nano")
            self.assertEqual(evs[0].data["tier"], "xs")
            self.assertEqual(evs[0].data["reasoning_effort"], "low")
            self.assertEqual(evs[1].data["backend"], "tee")
            self.assertEqual(evs[1].data["reasoning_effort"], "high")

        # Verify auto gear mapping & explicit overrides (low, high, max, off)
        st = AgentState(cwd="/tmp", reasoning_effort="auto")
        with mock.patch.dict(os.environ, {"GIN_REASONING_EFFORT": "auto"}, clear=False):
            dec_xs = router.route_step(st, "hi", subturn=1, max_subturns=6)
            dec_exec = router.route_step(st, "edit mod.py", subturn=1, max_subturns=6, app_mode="executor")
            dec_retry = router.route_step(st, "edit mod.py", attempt=2, subturn=1, max_subturns=6, app_mode="executor")
            dec_wrap = router.route_step(st, "step", subturn=5, max_subturns=6, attempt=1, app_mode="executor")
            dec_xl = router.route_step(st, "step", subturn=1, max_subturns=6, route_mode="xl")
        self.assertEqual(dec_xs.reasoning_effort, "low")
        self.assertEqual(dec_exec.reasoning_effort, "high")
        self.assertEqual(dec_retry.reasoning_effort, "high")
        self.assertTrue(dec_wrap.wrap_up)
        self.assertEqual(dec_wrap.reasoning_effort, "low")
        self.assertEqual(dec_xl.reasoning_effort, "high")

        st_max = AgentState(cwd="/tmp", reasoning_effort="max")
        self.assertEqual(router.route_step(st_max, "hi", subturn=1, max_subturns=6).reasoning_effort, "max")
        st_off = AgentState(cwd="/tmp", reasoning_effort="off")
        self.assertIsNone(router.route_step(st_off, "hi", subturn=1, max_subturns=6).reasoning_effort)

        # Verify stream_llama_chat omits prompt_caching & sampling overrides locally, and falls back on 400 reasoning_effort
        chat_client._REASONING_EFFORT_UNSUPPORTED.clear()
        payloads: list[dict] = []
        sse_ok = b'data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'

        def _fake_urlopen(req, timeout=45.0):
            body = json.loads(req.data.decode("utf-8"))
            payloads.append(body)
            if len(payloads) == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},
                    io.BytesIO(b'{"error":{"message":"unknown field: reasoning_effort"}}'),
                )
            return _RespCtx(sse_ok)

        with mock.patch("engine.chat_client.urllib.request.urlopen", side_effect=_fake_urlopen):
            reply, done = chat_client.stream_llama_chat(
                "http://127.0.0.1:18080",
                "mistral-5-nano",
                [{"role": "user", "content": "hi"}],
                max_tokens=3072,
                reasoning_effort="low",
                suppress_stream=True,
            )
            # Second call should skip reasoning_effort right away from cached incompatibility.
            chat_client.stream_llama_chat(
                "http://127.0.0.1:18080",
                "mistral-5-nano",
                [{"role": "user", "content": "hi again"}],
                max_tokens=3072,
                reasoning_effort="low",
                suppress_stream=True,
            )

        self.assertEqual(reply, "done")
        self.assertEqual(done, "stop")
        self.assertEqual(len(payloads), 3)
        self.assertEqual(payloads[0]["reasoning_effort"], "low")
        self.assertNotIn("prompt_caching", payloads[0])
        self.assertNotIn("temperature", payloads[0])
        self.assertNotIn("top_p", payloads[0])
        self.assertNotIn("min_p", payloads[0])
        self.assertNotIn("reasoning_effort", payloads[1])
        self.assertNotIn("reasoning_effort", payloads[2])

        # Verify wrap_up max_tokens uses 3072 headroom on live 32768 n_ctx
        mgr = mock.MagicMock(spec=server.LlamaServerManager)
        mgr.base_url = "http://127.0.0.1:8080"
        mgr.live_n_ctx = 32768
        mgr.check_health.return_value = True
        seen_max: list[int] = []

        def _cap_stream(*args, **kwargs):
            seen_max.append(kwargs["max_tokens"])
            return ("summary", "stop")

        chat_fn = chat_client.make_chat_fn(st, mgr, suppress_stream=True, use_heartbeat=False)
        st.active_server_model = "mistral-5-nano"
        with mock.patch("engine.chat_client.stream_llama_chat", side_effect=_cap_stream):
            chat_fn(
                [{"role": "user", "content": "wrap"}],
                router.RouteDecision(tier="xs", model="mistral-5-nano", wrap_up=True, reason="wrap", reasoning_effort="low"),
            )
        self.assertEqual(seen_max, [3072])

    def test_mistral5_nano_setup_hardware_and_server_cache_fit_guard(self) -> None:
        v16 = hardware.VramInfo(16 * 1024**3, 1 * 1024**3, 15 * 1024**3)
        p64 = hardware.select_auto_model_profile("uncensored", vram_info=v16, ram_bytes=64 * 1024**3, physical_cores=16)
        self.assertIn("Mistral-5-Nano", p64.repo_id)
        self.assertIn("MXFP4_MOE", p64.preferred_quants)

        matched = model_setup._match_quant_group(
            [
                "Q4_K_M/model.gguf",
                "MXFP4_MOE/Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-00001-of-00002.gguf",
                "MXFP4_MOE/Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-00002-of-00002.gguf",
            ],
            ("MXFP4_MOE", "IQ4_XS"),
        )
        self.assertEqual(len(matched), 2)
        self.assertTrue(matched[0].startswith("MXFP4_MOE/"))

        with tempfile.TemporaryDirectory() as tmp:
            nano_p = Path(tmp) / "Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-00001-of-00002.gguf"
            nano_p.write_bytes(b"GGUF" + b"\x00" * 64)
            fake_mmproj = Path(tmp) / "mmproj-stale.gguf"
            fake_mmproj.write_bytes(b"GGUF" + b"\x00" * 64)
            with mock.patch("scripts.model_setup._find_binary", return_value=Path("/home/ginarks/dev/llama.cpp/build/bin/llama-server")):
                upd = model_setup.build_env_updates_for_model(nano_p, p64)
            self.assertIn("--moe-cache-fit", upd["GIN_LLM_CMD"])
            self.assertIn("--fit-target 5120", upd["GIN_LLM_CMD"])
            self.assertIn("--load-mode none", upd["GIN_LLM_CMD"])
            self.assertIn("--no-mmproj", upd["GIN_LLM_CMD"])
            self.assertIn("--alias mistral-5-nano", upd["GIN_LLM_CMD"])
            self.assertNotIn("--n-cpu-moe", upd["GIN_LLM_CMD"])

            mgr = server.LlamaServerManager(
                tier_cmds={"xs": upd["GIN_LLM_CMD"]},
                tier_models={"xs": str(nano_p)},
            )
            with (
                mock.patch.dict(os.environ, {"GIN_MMPROJ": str(fake_mmproj), "GIN_MMPROJ_NO_OFFLOAD": "1"}, clear=False),
                mock.patch("engine.server.compute_n_cpu_moe") as m_moe,
            ):
                argv = mgr.build_tier_command("xs", prefer="gpu", spec_mode="off")
            m_moe.assert_not_called()
            self.assertNotIn("--mmproj", argv)
            self.assertNotIn("--n-cpu-moe", argv)
            self.assertIn("--moe-cache-fit", argv)


if __name__ == "__main__":
    unittest.main()
