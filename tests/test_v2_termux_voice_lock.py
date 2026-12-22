import fcntl
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from engine import cmd_media, media_ops


class _FakeSession:
    def __init__(self, cwd: str) -> None:
        self.state = SimpleNamespace(cwd=cwd)
        self.voice_max_sec = 0
        self.voice_silence_sec = 5.0
        self.voice_vad = True
        self.async_term = None
        self._termux_rec_file: str | None = None
        self.lines: list[str] = []

    def _println(self, msg: str) -> None:
        self.lines.append(msg)


class TestTermuxVoiceLockAndCleanup(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.lock_p = self.root / "termux_voice.lock"
        self.state_p = self.root / "termux_voice_state.json"
        self.patches = [
            mock.patch.object(media_ops, "TERMUX_VOICE_LOCK_PATH", self.lock_p),
            mock.patch.object(media_ops, "TERMUX_VOICE_STATE_PATH", self.state_p),
            mock.patch.object(media_ops, "_OWNED_TERMUX_REC_PATH", None),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self._tmp.cleanup()

    def test_lock_contention_blocks_start_and_fixed_native_listen(self) -> None:
        fd = os.open(str(self.lock_p), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            bins = {
                "termux-microphone-record": "/bin/termux-microphone-record",
                "ffmpeg": "/bin/ffmpeg",
                "whisper-cli": "/bin/whisper-cli",
            }
            with mock.patch.object(media_ops.subprocess, "run") as m_run:
                ok_s, path_s, msg_s = media_ops.start_termux_recording("/bin/termux-microphone-record")
                self.assertFalse(ok_s)
                self.assertIsNone(path_s)
                self.assertIn("busy", msg_s)
                m_run.assert_not_called()

            with (
                mock.patch.dict(media_ops.os.environ, {"TERMUX_VERSION": "0.118.3"}, clear=False),
                mock.patch.object(media_ops.shutil, "which", side_effect=lambda k: bins.get(k)),
                mock.patch.object(media_ops, "_find_whisper_model", return_value="/m.bin"),
                mock.patch.object(
                    media_ops, "_preflight_whisper_backend", return_value=(True, "cli:whisper-cli")
                ),
                mock.patch.object(
                    media_ops, "_record_raw_pcm_vad", return_value=(False, "raw-unsupported")
                ),
                mock.patch.object(media_ops.subprocess, "run") as m_run,
            ):
                ok_n, msg_n = media_ops.native_listen(seconds=2)
                self.assertFalse(ok_n)
                self.assertIn("busy", msg_n)
                m_run.assert_not_called()
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def test_start_persist_recover_and_stop_cleans_up_artifacts(self) -> None:
        def fake_run(cmd, **kw):
            if cmd[0].endswith("termux-microphone-record"):
                if "-f" in cmd:
                    Path(cmd[cmd.index("-f") + 1]).write_bytes(b"a" * 300)
                    return mock.Mock(returncode=0, stdout="Recording started", stderr="")
                if "-q" in cmd:
                    return mock.Mock(returncode=0, stdout="", stderr="")
                if "-i" in cmd:
                    return mock.Mock(returncode=0, stdout='{"isRecording": false}', stderr="")
            if cmd[0].endswith("ffmpeg"):
                Path(cmd[-1]).write_bytes(b"w" * 300)
                return mock.Mock(returncode=0, stdout="", stderr="")
            raise AssertionError(f"unexpected cmd: {cmd}")

        bins = {
            "termux-microphone-record": "/bin/termux-microphone-record",
            "ffmpeg": "/bin/ffmpeg",
            "whisper-cli": "/bin/whisper-cli",
        }
        with (
            mock.patch.object(media_ops.shutil, "which", side_effect=lambda k: bins.get(k)),
            mock.patch.object(media_ops.subprocess, "run", side_effect=fake_run),
            mock.patch.object(media_ops, "_transcribe_wav_file", return_value=(True, "recovered text")),
            mock.patch.object(media_ops.time, "sleep"),
        ):
            ok_s, rec_file, err_s = media_ops.start_termux_recording()
            self.assertTrue(ok_s, err_s)
            assert rec_file is not None
            self.assertTrue(self.state_p.is_file())
            self.assertRegex(Path(rec_file).name, r"^gin_voice_\d+_[0-9a-f]{8}\.m4a$")

            # Second start while owning PID is alive is rejected.
            ok_s2, rec2, err_s2 = media_ops.start_termux_recording()
            self.assertFalse(ok_s2)
            self.assertIsNone(rec2)
            self.assertIn("already recording", err_s2)

            # Stopping without explicit path recovers from persisted state and cleans up.
            ok_t, text = media_ops.stop_and_transcribe_termux_recording(None)
            self.assertTrue(ok_t, text)
            self.assertEqual(text, "recovered text")
            self.assertFalse(Path(rec_file).exists())
            self.assertFalse(Path(rec_file).with_suffix(".wav").exists())
            self.assertFalse(self.state_p.exists())

    def test_dead_pid_stale_state_is_reconciled_on_start(self) -> None:
        stale_m4a = self.root / "gin_voice_old_deadbeef.m4a"
        stale_wav = stale_m4a.with_suffix(".wav")
        stale_m4a.write_bytes(b"old")
        stale_wav.write_bytes(b"old")
        self.state_p.write_text(
            json.dumps({"pid": 999999, "m4a_path": str(stale_m4a), "started_at": 1.0, "mode": "unlimited"}),
            encoding="utf-8",
        )
        cmds = []

        def fake_run(cmd, **kw):
            cmds.append(cmd)
            return mock.Mock(returncode=0, stdout="Recording started", stderr="")

        with (
            mock.patch.object(media_ops, "_pid_is_alive", side_effect=lambda p: p != 999999),
            mock.patch.object(media_ops.subprocess, "run", side_effect=fake_run),
        ):
            ok_s, rec_file, err_s = media_ops.start_termux_recording("/bin/termux-microphone-record")
        self.assertTrue(ok_s, err_s)
        assert rec_file is not None
        self.assertTrue(any("-q" in c for c in cmds))
        self.assertFalse(stale_m4a.exists())
        self.assertFalse(stale_wav.exists())
        Path(rec_file).unlink(missing_ok=True)

    def test_start_timeout_unlinks_partial_file_and_stops_mic(self) -> None:
        cmds = []

        def fake_run(cmd, **kw):
            cmds.append(cmd)
            if "-f" in cmd:
                Path(cmd[cmd.index("-f") + 1]).write_bytes(b"partial")
                raise subprocess.TimeoutExpired(cmd, 6.0)
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(media_ops.subprocess, "run", side_effect=fake_run):
            ok_s, rec_file, err_s = media_ops.start_termux_recording("/bin/termux-microphone-record")
        self.assertFalse(ok_s)
        self.assertIsNone(rec_file)
        self.assertIn("failed to start mic", err_s)
        self.assertFalse(self.state_p.exists())
        f_path = Path(cmds[0][cmds[0].index("-f") + 1])
        self.assertFalse(f_path.exists())
        self.assertTrue(any("-q" in c for c in cmds[1:]))

    def test_native_listen_timeout_sends_q_and_cleans_m4a(self) -> None:
        bins = {
            "termux-microphone-record": "/bin/termux-microphone-record",
            "ffmpeg": "/bin/ffmpeg",
            "whisper-cli": "/bin/whisper-cli",
        }
        cmds = []

        def fake_run(cmd, **kw):
            cmds.append(cmd)
            if cmd[0].endswith("termux-microphone-record") and "-f" in cmd:
                Path(cmd[cmd.index("-f") + 1]).write_bytes(b"a" * 200)
                raise subprocess.TimeoutExpired(cmd, 7.0)
            return mock.Mock(returncode=0, stdout="", stderr="")

        with (
            mock.patch.dict(media_ops.os.environ, {"TERMUX_VERSION": "0.118.3"}, clear=False),
            mock.patch.object(media_ops.shutil, "which", side_effect=lambda k: bins.get(k)),
            mock.patch.object(media_ops, "_find_whisper_model", return_value="/m.bin"),
            mock.patch.object(
                media_ops, "_preflight_whisper_backend", return_value=(True, "cli:whisper-cli")
            ),
            mock.patch.object(
                media_ops, "_record_raw_pcm_vad", return_value=(False, "raw-unsupported")
            ),
            mock.patch.object(media_ops.subprocess, "run", side_effect=fake_run),
        ):
            ok_n, msg_n = media_ops.native_listen(seconds=2)
        self.assertFalse(ok_n)
        self.assertIn("voice error", msg_n)
        m4a_path = Path(cmds[0][cmds[0].index("-f") + 1])
        self.assertFalse(m4a_path.exists())
        self.assertFalse(self.state_p.exists())
        self.assertTrue(any("-q" in c for c in cmds[1:]))

    def test_stop_cleans_m4a_when_ffmpeg_missing(self) -> None:
        m4a_p = self.root / "gin_voice_1_aaaa1111.m4a"
        m4a_p.write_bytes(b"a" * 200)
        self.state_p.write_text(
            json.dumps({"pid": os.getpid(), "m4a_path": str(m4a_p), "started_at": 1.0, "mode": "unlimited"}),
            encoding="utf-8",
        )
        bins = {"termux-microphone-record": "/bin/termux-microphone-record"}
        with (
            mock.patch.object(media_ops.shutil, "which", side_effect=lambda k: bins.get(k)),
            mock.patch.object(media_ops.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")) as m_run,
        ):
            ok_t, msg_t = media_ops.stop_and_transcribe_termux_recording(m4a_p)
        self.assertFalse(ok_t)
        self.assertIn("ffmpeg required", msg_t)
        self.assertFalse(m4a_p.exists())
        self.assertFalse(self.state_p.exists())
        self.assertTrue(any("-q" in call.args[0] for call in m_run.call_args_list))

    def test_cleanup_stale_artifacts_skips_active_and_fresh(self) -> None:
        tmp_dir = self.root / "tmp"
        tmp_dir.mkdir()
        active_m4a = tmp_dir / "gin_voice_1_active00.m4a"
        old_m4a = tmp_dir / "gin_voice_2_stale000.m4a"
        fresh_m4a = tmp_dir / "gin_voice_3_fresh000.m4a"
        for p in (active_m4a, old_m4a, fresh_m4a):
            p.write_bytes(b"data")
        very_old = time.time() - 7200
        os.utime(active_m4a, (very_old, very_old))
        os.utime(old_m4a, (very_old, very_old))
        self.state_p.write_text(
            json.dumps({"pid": os.getpid(), "m4a_path": str(active_m4a), "started_at": very_old, "mode": "unlimited"}),
            encoding="utf-8",
        )
        with mock.patch.object(media_ops.tempfile, "gettempdir", return_value=str(tmp_dir)):
            removed = media_ops.cleanup_stale_termux_voice_artifacts(max_age_seconds=3600.0)
        self.assertEqual(removed, 1)
        self.assertTrue(active_m4a.exists())
        self.assertFalse(old_m4a.exists())
        self.assertTrue(fresh_m4a.exists())

    def test_handle_voice_stop_without_active_and_cancel_from_disk(self) -> None:
        sess = _FakeSession(str(self.root))
        with mock.patch.object(media_ops, "_termux_mic_pipeline_ready", return_value=True):
            cmd_media.handle_voice_cmd(sess, "stop")
        self.assertTrue(any("no active recording to stop" in ln for ln in sess.lines))

        orphan = self.root / "gin_voice_9_orphan01.m4a"
        orphan.write_bytes(b"a" * 200)
        self.state_p.write_text(
            json.dumps({"pid": os.getpid(), "m4a_path": str(orphan), "started_at": 1.0, "mode": "unlimited"}),
            encoding="utf-8",
        )
        sess2 = _FakeSession(str(self.root))
        with (
            mock.patch.object(media_ops.shutil, "which", return_value="/bin/termux-microphone-record"),
            mock.patch.object(media_ops.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")),
        ):
            cmd_media.handle_voice_cmd(sess2, "cancel")
        self.assertFalse(orphan.exists())
        self.assertFalse(self.state_p.exists())
        self.assertTrue(any("cancelled active Termux recording" in ln for ln in sess2.lines))

    def test_dbus_cleanup_matches_basename_and_uses_sigterm_first(self) -> None:
        my_pid = os.getpid()
        ps_out = (
            "  PID COMMAND\n"
            f"  101 /data/data/com.termux/files/usr/bin/dbus-daemon --session\n"
            f"  102 /data/data/com.termux/files/usr/bin/dbus-daemon --session\n"
            f"  103 grep dbus-daemon termux\n"
            f"  {my_pid} /data/data/com.termux/files/usr/bin/dbus-daemon --self\n"
        )
        kills = []

        def fake_kill(pid, sig):
            kills.append((pid, sig))

        with (
            mock.patch.object(media_ops.shutil, "which", return_value="/prefix/libexec/termux-api"),
            mock.patch.object(media_ops, "_termux_api_app_running", return_value=False),
            mock.patch.object(media_ops.os, "kill", side_effect=fake_kill),
            mock.patch.object(media_ops, "_pid_is_alive", return_value=False),
            mock.patch.object(media_ops.time, "sleep"),
            mock.patch.object(
                media_ops.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout=ps_out, stderr=""),
            ),
        ):
            ok, msg = media_ops._termux_stt_available()
        self.assertFalse(ok)
        self.assertIn("not running", msg)
        self.assertEqual(kills, [(102, media_ops.signal.SIGTERM)])


if __name__ == "__main__":
    unittest.main()
