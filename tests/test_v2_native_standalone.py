"""Tests verifying v2 standalone native modules (memory, notes, inventory, media, shell, web enrichments)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.state import AgentState
from engine import adapters, cli_helpers, media_ops, memory_ops, store_ops, web_ops


class _FakeHttpResponse:
    def __init__(self, data: bytes, headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(data)
        self.headers = headers or {}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestNativeStandaloneModules(unittest.TestCase):
    def test_memory_ops_remember_recall_forget_and_patterns(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db = tmp_dir / "memory.db"
            mem_md = tmp_dir / "memory.md"
            state_md = tmp_dir / "state.md"
            mem_md.write_text("# User\n- Prefers concise output\n", encoding="utf-8")
            state_md.write_text("## Active Plan\n- Verify standalone v2\n", encoding="utf-8")

            r1 = memory_ops.native_remember("decision | router | Use XS before Caveman", db_path=db)
            self.assertIn("remembered [decision/project]", r1)
            recalled = memory_ops.native_recall("router Caveman", db_path=db)
            self.assertIn("Use XS before Caveman", recalled)

            for _ in range(5):
                memory_ops.track_tool_outcome(
                    "read",
                    "error: No such file or directory",
                    "error: No such file or directory: missing.py",
                    db_path=db,
                )
            warnings = memory_ops.get_pattern_warnings(db_path=db)
            self.assertTrue(any("read fails x5" in w for w in warnings))
            fixes = memory_ops.suggest_fixes(db_path=db)
            self.assertTrue(any("verify with ls" in f for f in fixes))

            prompt = memory_ops.build_memory_system_prompt(
                "Base system",
                "router",
                mem_path=mem_md,
                state_path=state_md,
                db_path=db,
            )
            self.assertNotIn("Prefers concise output", prompt)
            self.assertNotIn("# tool analytics", prompt)
            self.assertNotIn("(last:", prompt)
            self.assertIn("Verify standalone v2", prompt)
            self.assertIn("Use XS before Caveman", prompt)

            opt_in_prompt = memory_ops.build_memory_system_prompt(
                "Base system",
                "router",
                mem_path=mem_md,
                state_path=state_md,
                db_path=db,
                include_legacy_memory_md=True,
            )
            self.assertIn("Prefers concise output", opt_in_prompt)

            forgot = memory_ops.native_forget("Caveman", db_path=db)
            self.assertIn("forgotten 1 memories", forgot)

    def test_store_ops_notes_and_inventory_crud(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            notes_dir = tmp_dir / "notes"
            notes_db = tmp_dir / "notes.db"
            inv_db = tmp_dir / "inventory.db"

            add_res = store_ops.native_note("add Arch Checklist | Enable nftables and Tor", notes_dir=notes_dir, db_path=notes_db)
            self.assertIn("note created:", add_res)
            find_res = store_ops.native_note("find nftables", notes_dir=notes_dir, db_path=notes_db)
            self.assertIn("Arch Checklist", find_res)
            read_res = store_ops.native_note("read arch-checklist", notes_dir=notes_dir, db_path=notes_db)
            self.assertIn("Enable nftables and Tor", read_res)
            del_res = store_ops.native_note("rm arch-checklist", notes_dir=notes_dir, db_path=notes_db)
            self.assertIn("deleted note", del_res)

            i_add = store_ops.native_inv("add AA Battery | 4 pcs | Desk | electronics | rechargeable", db_path=inv_db)
            self.assertIn("added: #1 AA Battery: 4 pcs @ Desk", i_add)
            i_use = store_ops.native_inv("use AA Battery 2", db_path=inv_db)
            self.assertIn("used 2 -> #1 AA Battery: 2 pcs", i_use)
            i_find = store_ops.native_inv("find Desk", db_path=inv_db)
            self.assertIn("AA Battery", i_find)
            i_rm = store_ops.native_inv("rm #1", db_path=inv_db)
            self.assertIn("deleted inventory item #1", i_rm)

    def test_native_shell_and_epub_reader_without_legacy_gintools(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            st = AgentState(cwd=str(tmp_dir), autonomy="autonomous")
            tool_fn = adapters.make_tool_fn(allow_path=tmp_dir / "allow.txt")

            # Native single-line & multiline shell execution works cleanly in explicit cwd
            out1 = tool_fn("[tool] run pwd", st)
            self.assertIsNotNone(out1)
            assert out1 is not None
            self.assertFalse(out1.failed)
            self.assertEqual(Path(out1.output.strip()).resolve(), tmp_dir.resolve())

            multi_res = adapters._run_shell_native("X=hello\necho $X", cwd=str(tmp_dir))
            self.assertEqual(multi_res.strip(), "hello")

            # Native EPUB extraction works without legacy gintools.files
            epub_path = tmp_dir / "sample.epub"
            with zipfile.ZipFile(epub_path, "w") as zf:
                zf.writestr(
                    "META-INF/container.xml",
                    '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    "<rootfiles><rootfile full-path=\"OEBPS/content.opf\" media-type=\"application/oebps-package+xml\"/></rootfiles></container>",
                )
                zf.writestr(
                    "OEBPS/content.opf",
                    '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
                    "<manifest><item id=\"c1\" href=\"chap1.xhtml\" media-type=\"application/xhtml+xml\"/></manifest>"
                    "<spine><itemref idref=\"c1\"/></spine></package>",
                )
                zf.writestr("OEBPS/chap1.xhtml", "<html><body><h1>Chapter One</h1><p>Local agents win.</p></body></html>")

            read_epub = tool_fn(f"[tool] read {epub_path}", st)
            self.assertIsNotNone(read_epub)
            assert read_epub is not None
            self.assertFalse(read_epub.failed)
            self.assertIn("Local agents win.", read_epub.output)

    def test_media_vision_and_web_enrichment_mdn_and_wiki_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "shot.png"
            # Minimal valid 1x1 PNG header bytes (vision endpoint is mocked)
            img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)

            def _fake_vision_open(req, timeout=10.0):
                if req.full_url.endswith("/v1/models"):
                    return _FakeHttpResponse(json.dumps({"data": [{"id": "vl-test"}]}).encode())
                return _FakeHttpResponse(
                    json.dumps({"choices": [{"message": {"content": "A clean screenshot."}}]}).encode()
                )

            with mock.patch("engine.media_ops.urllib.request.urlopen", side_effect=_fake_vision_open):
                vis_out = media_ops.native_see(f"{img.name} describe", cwd=tmp, base_url="http://127.0.0.1:8080")
            self.assertEqual(vis_out, "A clean screenshot.")

            # Text-only llama-server (`input_modalities: ["text"]`, --no-mmproj) skips /v1/chat/completions
            # and falls back over Ollama HTTP API selecting the `-vl` model ahead of generic text Qwen models.
            seen_urls: list[str] = []
            ollama_chat_models: list[str] = []

            def _fake_text_only_and_ollama_open(req, timeout=10.0):
                u = req.full_url
                seen_urls.append(u)
                if u.endswith("/v1/models"):
                    return _FakeHttpResponse(
                        json.dumps(
                            {
                                "data": [
                                    {
                                        "id": "mistral-5-nano",
                                        "architecture": {"input_modalities": ["text"]},
                                    }
                                ]
                            }
                        ).encode()
                    )
                if u.endswith("/api/tags"):
                    return _FakeHttpResponse(
                        json.dumps(
                            {
                                "models": [
                                    {"name": "hf.co/dealignai/Qwen4-35B-A3B:Q4_K_M"},
                                    {"name": "huihui_ai/qwen3-vl-abliterated:4b-instruct"},
                                ]
                            }
                        ).encode()
                    )
                if u.endswith("/api/chat"):
                    body = json.loads(req.data.decode("utf-8"))
                    ollama_chat_models.append(body.get("model", ""))
                    self.assertEqual(body.get("keep_alive"), "15s")
                    return _FakeHttpResponse(
                        json.dumps({"message": {"content": "Fallback VL saw a 1x1 test image."}}).encode()
                    )
                raise AssertionError(f"unexpected URL called: {u}")

            with (
                mock.patch.object(media_ops, "ollama", None),
                mock.patch("engine.media_ops.urllib.request.urlopen", side_effect=_fake_text_only_and_ollama_open),
            ):
                vis_fb = media_ops.native_see(f"{img.name} describe", cwd=tmp, base_url="http://127.0.0.1:8080")
            self.assertEqual(vis_fb, "Fallback VL saw a 1x1 test image.")
            self.assertNotIn("http://127.0.0.1:8080/v1/chat/completions", seen_urls)
            self.assertEqual(ollama_chat_models, ["huihui_ai/qwen3-vl-abliterated:4b-instruct"])

        def _fake_web_open(req, timeout=10.0):
            u = req.full_url
            if "api.duckduckgo.com" in u:
                return _FakeHttpResponse(json.dumps({"RelatedTopics": []}).encode())
            if "wikipedia.org/w/api.php" in u:
                return _FakeHttpResponse(
                    json.dumps(
                        {"query": {"search": [{"title": "List of cat breeds", "snippet": "Short snippet"}]}}
                    ).encode()
                )
            if "wikipedia.org/api/rest_v1/page/summary/" in u:
                return _FakeHttpResponse(
                    json.dumps({"extract": "Over 70 cat breeds are recognized by feline registries worldwide."}).encode()
                )
            if "developer.mozilla.org/api/v1/search" in u:
                return _FakeHttpResponse(
                    json.dumps(
                        {"documents": [{"title": "Array.prototype.map()", "mdn_url": "/en-US/docs/Web/JavaScript/Reference/Global_Objects/Array/map", "summary": "Creates a new array"}]}
                    ).encode()
                )
            return _FakeHttpResponse(json.dumps({}).encode())

        web_ops.reset_web_budget()
        with mock.patch.dict(os.environ, {"BRAVE_API_KEY": "", "GIN_SEARXNG_URL": "", "GIN_WEB_TOR": "off"}), \
             mock.patch("engine.web_ops.urllib.request.urlopen", side_effect=_fake_web_open):
            gen_res = web_ops.web_search("cat breeds different types")
            self.assertIn("Over 70 cat breeds are recognized", gen_res)

            mdn_res = web_ops.web_search("mdn Array.map")
            self.assertIn("Array.prototype.map()", mdn_res)
            self.assertIn("developer.mozilla.org", mdn_res)


if __name__ == "__main__":
    unittest.main()
