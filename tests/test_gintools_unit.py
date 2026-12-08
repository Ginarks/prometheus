import os
import tempfile
import unittest
from unittest import mock

from gintools import audio, files, inventory, memory, notes, routing, vision, web


class TestRouting(unittest.TestCase):
    def test_ttl_clamping_and_command(self):
        handled, mode, ttl = routing.handle_model_command("/q4 -5", "auto", 0)
        self.assertTrue(handled)
        self.assertEqual(mode, "q4")
        self.assertEqual(ttl, 0)

        handled, mode, ttl = routing.handle_model_command("/q8 3", mode, ttl)
        self.assertTrue(handled)
        self.assertEqual(mode, "q8")
        self.assertEqual(ttl, 3)

    def test_escalation_and_gear_selection(self):
        model, reason, floor = routing.resolve_model("rm -rf /tmp/test", "auto", auto_floor=routing.AUTO_FLOOR_Q3)
        self.assertEqual(model, routing.Q4_MODEL)
        self.assertEqual(floor, routing.AUTO_FLOOR_Q4)
        self.assertIn("risky", reason)

        msgs = [{"role": "user", "content": "x" * 3000}]
        self.assertEqual(routing.pick_gear(msgs), 4096)


class TestWebSafetyAndParsing(unittest.TestCase):
    def test_query_safety_word_boundaries(self):
        cleaned, err = web._check_query_safety("accounting books")
        self.assertIsNone(err)
        self.assertEqual(cleaned, "accounting books")

        _, err_bad = web._check_query_safety("show my api_key please")
        self.assertIsNotNone(err_bad)

        def test_fetch_url_blocks_private_and_link_local(self):
            for bad in ("http://127.0.0.1/x", "http://169.254.169.254/latest/meta-data/", "http://100.64.0.1/"):
                _, err = web._validate_fetch_url(bad)
                self.assertIsNotNone(err, f"Expected error for {bad}")
    
            ok, err_ok = web._validate_fetch_url("https://example.com/doc.pdf")
            self.assertIsNone(err_ok)
            self.assertEqual(ok, "https://example.com/doc.pdf")
    
    def test_parse_book_filename(self):
        meta = web.parse_book_filename("L'apprenti-épouvanteur -- Joseph Delaney -- 2005 -- 9782747017107.epub")
        self.assertEqual(meta["year"], 2005)
        self.assertEqual(meta["isbn"], "9782747017107")


class TestFilesAndStores(unittest.TestCase):
    def test_write_edit_append_read_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "sample.txt")
            self.assertTrue(files.t_write(p, "Ligne un: café\nLigne deux").startswith("wrote "))
            self.assertTrue(files.t_edit(p, "Ligne deux", "Ligne deux: élève").startswith("edited "))
            self.assertTrue(files.t_append(p, "Ligne trois: château").startswith("appended "))
            out = files.t_read(p)
            self.assertIn("café", out)
            self.assertIn("élève", out)
            self.assertIn("château", out)

    def test_notes_and_inventory_isolated_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            ndir = os.path.join(tmp, "notes")
            ndb = os.path.join(tmp, "notes.db")
            idb = os.path.join(tmp, "inv.db")

            self.assertIn("created", notes.t_note("add Kaolin Notes | Matte paste notes", notes_dir=ndir, db_path=ndb))
            found = notes.t_note("find Kaolin", db_path=ndb)
            self.assertIn("kaolin-notes", found)
            read_out = notes.t_note("read kaolin-notes", notes_dir=ndir, db_path=ndb)
            self.assertIn("Matte paste notes", read_out)

            self.assertIn("added:", inventory.t_inv("add Kaolin clay | 200g | shelf | cosmetic", db_path=idb))
            self.assertIn("used 50", inventory.t_inv("use Kaolin clay 50", db_path=idb))
            self.assertIn("150 g", inventory.t_inv("find kaolin", db_path=idb))


class TestVisionAndAudioHelpers(unittest.TestCase):
    def test_see_arg_unclosed_quote(self):
        path_part, prompt_part = vision._parse_see_arg('"/tmp/my scan.png')
        self.assertEqual(path_part, '"/tmp/my')
        self.assertEqual(prompt_part, "scan.png")

    def test_audio_env_override_and_speak_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_model = os.path.join(tmp, "custom.onnx")
            with open(fake_model, "wb") as f:
                f.write(b"onnx")
            with mock.patch.dict(os.environ, {"GIN_PIPER_MODEL": fake_model}):
                selected, tag = audio._select_voice_model("bonjour tout le monde")
                self.assertTrue(bool(selected))
                self.assertTrue(bool(tag))

        txt, hint_voice, err = audio._resolve_speak_input("hello world")
        self.assertIsNone(err)
        self.assertIsNone(hint_voice)
        self.assertEqual(txt, "hello world")
    

if __name__ == "__main__":
    unittest.main()
