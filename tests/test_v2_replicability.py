import os
import pathlib
import tempfile
import unittest
from unittest import mock

from core import settings
from scripts import privacy_wizard


class TestReplicabilityAndWizardGuards(unittest.TestCase):
    def test_voice_defaults_read_env_vars(self) -> None:
        clean = {
            k: v
            for k, v in os.environ.items()
            if k not in (
                "GIN_VOICE_VAD",
                "GIN_VOICE_SILENCE_SEC",
                "GIN_VOICE_MAX_SEC",
                "GIN_VOICE_MODE",
            )
        }
        with mock.patch.dict(os.environ, clean, clear=True):
            d = settings.default_settings()
        self.assertTrue(d["voice_vad"])
        self.assertEqual(d["voice_silence_sec"], 5.0)
        self.assertEqual(d["voice_max_sec"], 0)
        self.assertEqual(d["tts_voice"], "auto")

        with mock.patch.dict(
            os.environ,
            {
                "GIN_VOICE_VAD": "0",
                "GIN_VOICE_SILENCE_SEC": "3.5",
                "GIN_VOICE_MAX_SEC": "120",
            },
            clear=False,
        ):
            d2 = settings.default_settings()
        self.assertFalse(d2["voice_vad"])
        self.assertEqual(d2["voice_silence_sec"], 3.5)
        self.assertEqual(d2["voice_max_sec"], 120)

    def test_whisper_download_tor_uses_proxy_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = pathlib.Path(tmp) / "ggml-base.bin"
            with (
                mock.patch.object(privacy_wizard, "verify_vpn_guard", return_value=(True, "tor ok")),
                mock.patch.object(privacy_wizard.shutil, "which", return_value="/bin/curl"),
                mock.patch.object(
                    privacy_wizard.subprocess,
                    "run",
                    return_value=mock.Mock(returncode=7),
                ) as mr,
                mock.patch.object(privacy_wizard.urllib.request, "urlopen") as mu,
            ):
                ok = privacy_wizard._download_whisper_base(dest, require_vpn="tor")
            self.assertFalse(ok)
            cmd = mr.call_args.args[0]
            self.assertIn("--proxy", cmd)
            mu.assert_not_called()

    def test_env_example_contains_canonical_defaults(self) -> None:
        txt = pathlib.Path(".env.example").read_text(encoding="utf-8")
        for key in (
            "GIN_VOICE_VAD=",
            "GIN_VOICE_SILENCE_SEC=",
            "GIN_VOICE_MAX_SEC=",
            "GIN_VOICE_MODE=",
            "GIN_TERMUX_STT=",
            "GIN_REMOTE_MEMORY=",
        ):
            self.assertIn(key, txt)


if __name__ == "__main__":
    unittest.main()
