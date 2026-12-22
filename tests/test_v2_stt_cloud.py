from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import engine.adapters  # noqa: F401 - verifies core.sandbox is gone
import engine.media_ops as media_ops
import engine.remote as remote
import engine.stt_cloud as stt_cloud


class _FakeResp:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *args) -> None:
        pass


class TestCloudSTTHardening(unittest.TestCase):
    def test_api_v1_url_normalization(self) -> None:
        f = stt_cloud._api_v1_url
        self.assertEqual(
            f("https://api.nano-gpt.com", "/audio/transcriptions"),
            "https://api.nano-gpt.com/api/v1/audio/transcriptions",
        )
        self.assertEqual(
            f("https://api.nano-gpt.com/api/v1", "/audio/transcriptions"),
            "https://api.nano-gpt.com/api/v1/audio/transcriptions",
        )
        self.assertEqual(
            f("http://abc.onion/api/v1", "/audio-models"),
            "http://abc.onion/api/v1/audio-models",
        )
        self.assertEqual(
            f("https://api.openai.com/v1", "/audio/transcriptions"),
            "https://api.openai.com/v1/audio/transcriptions",
        )
        with self.assertRaises(ValueError):
            f("file:///etc/passwd", "/audio-models")

    def test_transcribe_uses_guarded_open_and_multipart(self) -> None:
        seen = []

        def fake_open(req, timeout=30.0, require_vpn="off"):
            seen.append((req.full_url, req.get_method(), req.data, require_vpn))
            if req.full_url.endswith("/audio-models?type=stt"):
                return _FakeResp({"data": [{"id": "whisper-1"}]})
            return _FakeResp({"text": "  hello termux  "})

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / 'clip"test.wav'
            wav.write_bytes(b"RIFFdata")
            with mock.patch.object(stt_cloud, "open_remote_request", side_effect=fake_open):
                cli = stt_cloud.CloudSTT(
                    api_base="https://api.nano-gpt.com",
                    api_key="sk-test",
                    require_vpn="mullvad",
                )
                out = cli.transcribe(wav)
        self.assertEqual(out, "hello termux")
        self.assertEqual(len(seen), 2)
        self.assertTrue(seen[0][0].endswith("/api/v1/audio-models?type=stt"))
        self.assertTrue(seen[1][0].endswith("/api/v1/audio/transcriptions"))
        self.assertIn(b'filename="clip_test.wav"', seen[1][2])
        self.assertEqual(seen[1][3], "mullvad")

    def test_tor_onion_uses_socks5_http_and_https_handlers(self) -> None:
        fake_opener = mock.Mock()
        fake_opener.open.return_value = _FakeResp({"text": "tor ok"})
        req = remote.urllib.request.Request(
            "http://nanogpt.onion/api/v1/audio/transcriptions",
            method="POST",
        )
        with (
            mock.patch.object(remote, "verify_vpn_guard", return_value=(True, "ok")),
            mock.patch.object(
                remote, "_parse_tor_proxy_host_port", return_value=("127.0.0.1", 9050)
            ),
            mock.patch.object(
                remote.urllib.request, "build_opener", return_value=fake_opener
            ) as m_build,
        ):
            with remote.open_remote_request(req, require_vpn="tor") as resp:
                self.assertEqual(json.loads(resp.read())["text"], "tor ok")
        h_types = tuple(type(h) for h in m_build.call_args.args)
        self.assertIn(remote._Socks5HTTPHandler, h_types)
        self.assertIn(remote._Socks5HTTPSHandler, h_types)

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "t.wav"
            wav.write_bytes(b"RIFFtor")
            with mock.patch.object(
                stt_cloud, "open_remote_request", return_value=_FakeResp({"text": "delegated"})
            ) as m_open:
                cli = stt_cloud.CloudSTT(
                    api_base="http://nanogpt.onion/api/v1",
                    api_key="sk-test",
                    require_vpn="tor",
                )
                out = cli.transcribe(wav, discover=False)
        self.assertEqual(out, "delegated")
        self.assertEqual(m_open.call_args.kwargs["require_vpn"], "tor")

    def test_fallback_blocked_when_offline(self) -> None:
        def fake_env(*names, default=""):
            return "offline" if "GIN_ONLINE_MODE" in names else default

        with (
            mock.patch("core.config.get_env_first", side_effect=fake_env),
            mock.patch("engine.remote.resolve_remote_api_key", return_value="sk-test"),
            mock.patch.object(stt_cloud.CloudSTT, "transcribe") as m_tr,
        ):
            res = media_ops._transcribe_with_cloud_fallback(Path("x.wav"))
        self.assertIsNone(res)
        m_tr.assert_not_called()

    def test_fallback_vpn_guard_logs_without_nameerror(self) -> None:
        def fake_env(*names, default=""):
            if "GIN_ONLINE_MODE" in names:
                return "online"
            if "GIN_REQUIRE_VPN" in names:
                return "tor"
            return default

        with (
            mock.patch("core.config.get_env_first", side_effect=fake_env),
            mock.patch("engine.remote.resolve_remote_api_key", return_value="sk-test"),
            mock.patch("engine.remote.verify_vpn_guard", return_value=(False, "tor down")),
            mock.patch.object(stt_cloud.CloudSTT, "transcribe") as m_tr,
        ):
            res = media_ops._transcribe_with_cloud_fallback(Path("x.wav"))
        self.assertIsNone(res)
        m_tr.assert_not_called()


    def test_transcribe_wav_without_wh_bin_uses_cloud_fallback(self) -> None:
        with (
            mock.patch.object(media_ops, "_transcribe_with_python_whisper", return_value=None),
            mock.patch.object(
                media_ops, "_transcribe_with_cloud_fallback", return_value=(True, "cloud hi")
            ) as m_cloud,
        ):
            res = media_ops._transcribe_wav_file(None, "", Path("x.wav"))
        self.assertEqual(res, (True, "cloud hi"))
        m_cloud.assert_called_once()

    def test_transcribe_wav_without_wh_bin_offline_reports_missing(self) -> None:
        with (
            mock.patch.object(media_ops, "_transcribe_with_python_whisper", return_value=None),
            mock.patch.object(media_ops, "_transcribe_with_cloud_fallback", return_value=None),
        ):
            ok, msg = media_ops._transcribe_wav_file(None, "", Path("x.wav"))
        self.assertFalse(ok)
        self.assertIn("no local whisper backend", msg)

    def test_preflight_accepts_cloud_stt_only_when_guarded(self) -> None:
        def env_online(*names, default=""):
            if "GIN_ONLINE_MODE" in names:
                return "online"
            if "GIN_REQUIRE_VPN" in names:
                return "tor"
            return default

        def env_offline(*names, default=""):
            return "offline" if "GIN_ONLINE_MODE" in names else default

        with (
            mock.patch.object(media_ops, "_can_import_python_whisper", return_value=""),
            mock.patch("core.config.get_env_first", side_effect=env_online),
            mock.patch("engine.remote.resolve_remote_api_key", return_value="sk-test"),
            mock.patch("engine.remote.verify_vpn_guard", return_value=(True, "ok")),
        ):
            self.assertEqual(media_ops._preflight_whisper_backend(None, ""), (True, "cloud:nanogpt"))

        with (
            mock.patch.object(media_ops, "_can_import_python_whisper", return_value=""),
            mock.patch("core.config.get_env_first", side_effect=env_offline),
        ):
            ok, msg = media_ops._preflight_whisper_backend(None, "")
            self.assertFalse(ok)
            self.assertIn("no local whisper CLI", msg)


if __name__ == "__main__":
    unittest.main()
