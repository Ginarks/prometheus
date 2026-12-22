import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import config, settings
from engine import chat_client
from scripts import doctor


class TestConfigPrecedence(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_dotenv = dict(chat_client._DOTENV_VALUES)

    def tearDown(self) -> None:
        chat_client._DOTENV_VALUES.clear()
        chat_client._DOTENV_VALUES.update(self._orig_dotenv)

    def test_dotenv_tracking_and_override_preserves_explicit_shell_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env1 = Path(tmp) / "one.env"
            env2 = Path(tmp) / "two.env"
            env1.write_text("GIN_ONLINE_MODE=hybrid\n", encoding="utf-8")
            env2.write_text("GIN_ONLINE_MODE=online\nGIN_REMOTE_LANE=tee\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"GIN_REMOTE_LANE": "coding"}, clear=True):
                chat_client._DOTENV_VALUES.clear()
                chat_client.load_dotenv([env1])
                self.assertEqual(os.environ["GIN_ONLINE_MODE"], "hybrid")
                self.assertFalse(chat_client.is_explicit_env("GIN_ONLINE_MODE"))
                self.assertTrue(chat_client.is_explicit_env("GIN_REMOTE_LANE"))

                # Default reload keeps existing values.
                chat_client.load_dotenv([env2])
                self.assertEqual(os.environ["GIN_ONLINE_MODE"], "hybrid")

                # override=True refreshes .env-loaded keys but keeps explicit shell env.
                chat_client.load_dotenv([env2], override=True)
                self.assertEqual(os.environ["GIN_ONLINE_MODE"], "online")
                self.assertEqual(os.environ["GIN_REMOTE_LANE"], "coding")

                # Mutating a .env-loaded key in os.environ promotes it to explicit env.
                os.environ["GIN_ONLINE_MODE"] = "offline"
                self.assertTrue(chat_client.is_explicit_env("GIN_ONLINE_MODE"))

    def test_config_toml_preserves_false_and_ignores_whitespace_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            toml_p = Path(tmp) / "config.toml"
            toml_p.write_text(
                "[agent]\n"
                'name = "atlas"\n'
                "diff_critic = true\n"
                "static_lint = true\n"
                "[limits]\n"
                "diff_critic = false\n"
                "static_lint = false\n"
                "max_replans = 0\n"
                "exec_backoff_seconds = 0.0\n",
                encoding="utf-8",
            )
            env = {
                "GIN_AGENT_NAME": "   ",
                "GIN_DIFF_CRITIC": "  ",
                "GIN_LINT": "",
                "GIN_MAX_REPLANS": "   ",
            }
            with mock.patch.dict(os.environ, env, clear=True):
                cfg = config.load_runtime_config(toml_p)
            self.assertEqual(cfg.agent_name, "atlas")
            self.assertFalse(cfg.diff_critic)
            self.assertFalse(cfg.static_lint)
            self.assertEqual(cfg.max_replans, 0)
            self.assertEqual(cfg.exec_backoff_seconds, 0.0)

    def test_sparse_settings_precedence_and_empty_string_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_p = root / ".env"
            set_p = root / "settings.json"
            env_p.write_text(
                "GIN_ONLINE_MODE=hybrid\n"
                "GIN_REMOTE_LANE=uncensored\n"
                "GIN_REQUIRE_VPN=tor\n"
                "GIN_REMOTE_MODEL=env-model\n",
                encoding="utf-8",
            )

            with mock.patch.dict(os.environ, {}, clear=True):
                chat_client._DOTENV_VALUES.clear()
                # Check unset default before loading .env so _DOTENV_VALUES stays intact below.
                self.assertEqual(settings.default_settings()["online_mode"], "offline")

                chat_client.load_dotenv([env_p])

                # Sparse update writes only the touched key.
                settings.update_settings(set_p, {"remote_lane": "tee"})
                disk = json.loads(set_p.read_text(encoding="utf-8"))
                self.assertEqual(disk, {"remote_lane": "tee"})

                # Empty enum strings don't clobber .env; remote_model="" clears it.
                set_p.write_text(
                    json.dumps(
                        {
                            "remote_lane": "tee",
                            "online_mode": "",
                            "require_vpn": "   ",
                            "remote_model": "",
                        }
                    ),
                    encoding="utf-8",
                )
                eff = settings.load_settings(set_p)
                self.assertEqual(eff["remote_lane"], "tee")
                self.assertEqual(eff["online_mode"], "hybrid")
                self.assertEqual(eff["require_vpn"], "tor")
                self.assertEqual(eff["remote_model"], "")

                # Explicit shell env overrides settings.json.
                with mock.patch.dict(os.environ, {"GIN_REMOTE_LANE": "coding"}, clear=False):
                    eff_shell = settings.load_settings(set_p)
                    self.assertEqual(eff_shell["remote_lane"], "coding")

                # Full-snapshot save only persists keys differing from defaults (or already saved).
                set_p.unlink()
                full = settings.default_settings()
                full["autonomy"] = "autonomous"
                settings.save_settings(set_p, full)
                self.assertEqual(json.loads(set_p.read_text(encoding="utf-8")), {"autonomy": "autonomous"})

                # Reset to {} lets new .env values flow through.
                settings.save_settings(set_p, {})
                self.assertEqual(json.loads(set_p.read_text(encoding="utf-8")), {})
                self.assertEqual(settings.load_settings(set_p)["remote_lane"], "uncensored")

    def test_doctor_reflects_settings_json_unless_shell_env_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            set_p = Path(tmp) / "settings.json"
            set_p.write_text(
                json.dumps(
                    {
                        "autonomy": "autonomous",
                        "prefer_device": "cpu",
                        "spec_mode": "ngram",
                        "auto_test": True,
                        "online_mode": "hybrid",
                        "require_vpn": "off",
                        "remote_provider": "nanogpt",
                        "remote_lane": "tee",
                        "remote_memory": "strip",
                    }
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(doctor, "detect_vram", return_value=None),
                mock.patch("engine.media_ops.list_audio_sources", return_value=("", [])),
                mock.patch("engine.remote.verify_vpn_guard", return_value=(True, "off")),
                mock.patch("engine.remote.resolve_remote_api_key", return_value="sk-test"),
            ):
                chat_client._DOTENV_VALUES.clear()
                _, items = doctor.collect_doctor_checks(check_server=False, settings_path=set_p)
                by_label = {lbl: det for _, lbl, det in items}
                self.assertIn("autonomy=autonomous", by_label["Runtime"])
                self.assertIn("compute=cpu", by_label["Runtime"])
                self.assertIn("spec=ngram", by_label["Runtime"])
                self.assertIn("auto_test=True", by_label["Runtime"])
                self.assertIn("mode=hybrid", by_label["Privacy/Net"])
                self.assertIn("lane=tee", by_label["Privacy/Net"])
                self.assertIn("mem=strip", by_label["Privacy/Net"])

                with mock.patch.dict(os.environ, {"GIN_REMOTE_LANE": "coding"}, clear=False):
                    _, items2 = doctor.collect_doctor_checks(check_server=False, settings_path=set_p)
                    by_label2 = {lbl: det for _, lbl, det in items2}
                    self.assertIn("lane=coding", by_label2["Privacy/Net"])


    def test_max_subturns_ceiling_allows_40(self) -> None:
        self.assertEqual(settings.sanitize_settings({"max_subturns": 40})["max_subturns"], 40)
        self.assertEqual(settings.sanitize_settings({"max_subturns": 99})["max_subturns"], 40)


if __name__ == "__main__":
    unittest.main()
