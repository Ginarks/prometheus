"""Tests for Linux AMDGPU/Ryzen `/power` inspection, sweet-spot switching, and `--power` CLI flag."""

from __future__ import annotations

import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cli
from core.state import AgentState
from engine import cmd_registry
from engine.power import (
    apply_power_profile,
    build_systemd_service_snippet,
    format_power_compact,
    format_power_detail,
    normalize_power_mode,
    read_power_snapshot,
)


class TestPowerProfileIntegration(unittest.TestCase):
    def _write_fake_sysfs(self, root: Path) -> tuple[Path, Path]:
        drm = root / "drm"
        hm = drm / "card1" / "device" / "hwmon" / "hwmon5"
        hm.mkdir(parents=True)
        (hm / "name").write_text("amdgpu\n", encoding="utf-8")
        (hm / "power1_cap").write_text("304000000\n", encoding="utf-8")
        (hm / "power1_cap_min").write_text("212000000\n", encoding="utf-8")
        (hm / "power1_cap_default").write_text("304000000\n", encoding="utf-8")
        (hm / "power1_cap_max").write_text("340000000\n", encoding="utf-8")
        (hm / "power1_average").write_text("177000000\n", encoding="utf-8")
        (hm / "temp1_input").write_text("46000\n", encoding="utf-8")
        (hm / "temp2_input").write_text("48000\n", encoding="utf-8")
        (hm / "temp3_input").write_text("68000\n", encoding="utf-8")
        dev = drm / "card1" / "device"
        (dev / "power_dpm_force_performance_level").write_text("auto\n", encoding="utf-8")
        (dev / "pp_power_profile_mode").write_text(
            " 0 BOOTUP_DEFAULT*:\n 2 POWER_SAVING :\n",
            encoding="utf-8",
        )

        cpu = root / "cpu"
        cpu0 = cpu / "cpu0" / "cpufreq"
        cpu0.mkdir(parents=True)
        (cpu0 / "scaling_governor").write_text("powersave\n", encoding="utf-8")
        (cpu0 / "energy_performance_preference").write_text("balance_performance\n", encoding="utf-8")
        (cpu / "cpufreq").mkdir(parents=True)
        (cpu / "cpufreq" / "boost").write_text("1\n", encoding="utf-8")
        return drm, cpu

    def test_read_snapshot_and_formatting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(read_power_snapshot(drm_root=root / "none_drm", cpu_root=root / "none_cpu"))
            drm, cpu = self._write_fake_sysfs(root)
            snap = read_power_snapshot(drm_root=drm, cpu_root=cpu)
            self.assertIsNotNone(snap)
            assert snap is not None
            self.assertEqual(snap.gpu_cap_w, 304)
            self.assertEqual(snap.gpu_min_w, 212)
            self.assertEqual(snap.gpu_avg_w, 177)
            self.assertEqual(snap.gpu_temp_edge_c, 46)
            self.assertEqual(snap.cpu_epp, "balance_performance")
            self.assertTrue(snap.cpu_boost)

            compact = format_power_compact(snap)
            self.assertIn("GPU 304W cap", compact)
            self.assertIn("177W avg", compact)
            self.assertIn("balance_performance", compact)

            detail = "\n".join(format_power_detail(snap))
            self.assertIn("cap=304W (min=212W", detail)
            self.assertIn("/power eco", detail)

    def test_apply_profile_sudo_tty_suspend_and_systemd_snippet(self) -> None:
        self.assertEqual(normalize_power_mode("sweetspot"), "eco")
        self.assertEqual(normalize_power_mode("night"), "overnight")
        self.assertEqual(normalize_power_mode("stock"), "auto")

        unit, cmd = build_systemd_service_snippet("eco")
        self.assertIn("ExecStart=", unit)
        self.assertIn("power_tune.sh eco", unit)
        self.assertIn("printf '%s\\n'", cmd)
        self.assertNotIn("<<", cmd)
        self.assertIn("systemctl enable --now prometheus-power.service", cmd)

        with tempfile.TemporaryDirectory() as tmp:
            fake_script = Path(tmp) / "power_tune.sh"
            fake_script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

            events: list[str] = []

            class _FakeTerm:
                _active = True

                def restore(self) -> None:
                    events.append("restore")

                def enter(self) -> None:
                    events.append("enter")

                def redraw_prompt(self) -> None:
                    events.append("redraw")

            seen_cmds: list[list[str]] = []

            def _ok_run(c, **_kw):
                seen_cmds.append(list(c))
                events.append("run")
                return subprocess.CompletedProcess(c, 0, stdout="", stderr="")

            ok, msg = apply_power_profile(
                "eco",
                script_path=fake_script,
                async_term=_FakeTerm(),
                interactive=True,
                runner=_ok_run,
                euid_fn=lambda: 1000,
            )
            self.assertTrue(ok)
            self.assertIn("eco", msg)
            self.assertEqual(seen_cmds[0], ["sudo", str(fake_script.resolve()), "eco"])
            self.assertEqual(events, ["restore", "run", "enter", "redraw"])

            # Non-TTY fallback uses `sudo -n` and returns clear shell hint on permission failure
            seen_cmds.clear()

            def _fail_run(c, **_kw):
                seen_cmds.append(list(c))
                return subprocess.CompletedProcess(c, 1, stdout="", stderr="a password is required")

            ok2, msg2 = apply_power_profile(
                "overnight",
                script_path=fake_script,
                interactive=False,
                runner=_fail_run,
                euid_fn=lambda: 1000,
            )
            self.assertFalse(ok2)
            self.assertEqual(seen_cmds[0], ["sudo", "-n", str(fake_script.resolve()), "overnight"])
            self.assertIn("sudo", msg2)

    def test_repl_power_command_completion_and_cli_flag(self) -> None:
        self.assertEqual(
            cmd_registry.complete_slash_line("/power "),
            ["status", "eco", "overnight", "auto", "persist"],
        )
        hints = dict(cmd_registry.complete_slash_with_hints("/power "))
        self.assertIn("212W", hints["eco"])

        parser = cli._build_arg_parser()
        ns = parser.parse_args(["--power", "eco"])
        self.assertEqual(ns.power, "eco")
        ns_def = parser.parse_args(["--power"])
        self.assertEqual(ns_def.power, "status")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = io.StringIO()
            sess = cli.ReplSession(
                state=AgentState(cwd=tmp),
                plan_path=root / "plan.json",
                state_path=root / "state.md",
                out=out,
            )
            try:
                with mock.patch("engine.power.read_power_snapshot", return_value=None):
                    self.assertTrue(sess.handle_line("/watt status"))
                self.assertIn("[power]", out.getvalue())

                out.truncate(0)
                out.seek(0)
                self.assertTrue(sess.handle_line("/power persist eco"))
                persist_out = out.getvalue()
                self.assertIn("prometheus-power.service", persist_out)
                self.assertIn("printf '%s\\n'", persist_out)
                self.assertNotIn("<<'EOF'", persist_out)
            finally:
                sess.shutdown()


if __name__ == "__main__":
    unittest.main()
