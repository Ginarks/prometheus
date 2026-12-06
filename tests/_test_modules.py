import os
import tempfile

from gintools import files, memory, routing, tools


def test_routing():
    assert routing.resolve_model("hello", "auto")[1] == "auto->iq3"
    assert routing.resolve_model("rm -rf /tmp/x", "auto")[1] == "q4 (risky op)"
    assert routing.resolve_model("hello", "auto", auto_floor=routing.AUTO_FLOOR_Q4)[1] == "floor q4"
    assert routing.resolve_model("hello", "q8")[1] == "manual q8"

    handled, mode, ttl = routing.handle_model_command("/q8 3", "auto", 0)
    assert handled and mode == "q8" and ttl == 3

    handled, mode, ttl = routing.handle_model_command("/q8 bad", "q8", 2)
    assert handled and mode == "q8" and ttl == 2

    handled, mode, ttl = routing.handle_model_command("/auto", "q8", 2)
    assert handled and mode == "auto" and ttl == 0

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "tool result:\n" + ("x" * 50000)},
        {"role": "assistant", "content": "ok"},
        *[{"role": "user", "content": f"m{i}"} for i in range(10)],
    ]
    routing.trim_history(msgs, keep_recent=8, max_old_chars=40000)
    assert msgs[1]["content"].startswith("tool result:\n[trimmed 50000 chars")
    assert routing.pick_gear(msgs) in routing.GEARS


def test_memory_and_tools():
    with tempfile.TemporaryDirectory() as tmp:
        orig_db = memory.DB_PATH
        try:
            memory.DB_PATH = os.path.join(tmp, "test_memory.db")
            res = memory.t_remember("decision | modular-split | 4 files")
            assert "stored" in res
            rec = memory.t_recall("modular-split")
            assert "4 files" in rec
            prompt = memory.build_system_prompt("BASE", "tell me about modular-split")
            assert "4 files" in prompt

            target = os.path.join(tmp, "sample.txt")
            assert "wrote " in files.t_write(target, "alpha\nbeta_target\ngamma\n")
            assert "error: [find] cannot be empty" in files.t_edit(target, "", "x")
            assert "edited " in files.t_edit(target, "beta_target", "beta_updated")
            grep_out = files.t_grep(f"beta_updated {target}")
            assert "beta_updated" in grep_out
            assert "edited " in tools.dispatch(
                f"[edit] {target}\n[find] beta_updated\n[replace] beta_final\nEND"
            )
        finally:
            memory.DB_PATH = orig_db


def test_fetch_validation():
    import http.server
    import socketserver
    import threading
    from gintools import web

    assert web.t_fetch("http://127.0.0.1/secret.pdf").startswith("error:")
    assert web.t_fetch("ftp://example.com/book.epub").startswith("error:")
    assert web.t_fetch("https://example.com/notes.html").startswith("error:")

    pdf_bytes = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"

    class _PdfHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(len(pdf_bytes)))
            self.end_headers()
            self.wfile.write(pdf_bytes)

        def log_message(self, *args):
            pass

    orig_validate = web._validate_fetch_url
    orig_downloads = web.DOWNLOADS_DIR
    try:
        with tempfile.TemporaryDirectory() as tmp:
            web.DOWNLOADS_DIR = os.path.join(tmp, "downloads")
            web._validate_fetch_url = lambda u: (u, None)
            with socketserver.TCPServer(("127.0.0.1", 0), _PdfHandler) as srv:
                port = srv.server_address[1]
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                web.reset_web_budget()
                res = web.t_fetch(f"http://127.0.0.1:{port}/sample.pdf")
                assert res.startswith("fetched PDF -> "), f"unexpected result: {res}"
                saved_path = os.path.join(web.DOWNLOADS_DIR, "sample.pdf")
                assert os.path.isfile(saved_path)
                srv.shutdown()
    finally:
        web._validate_fetch_url = orig_validate
        web.DOWNLOADS_DIR = orig_downloads


if __name__ == "__main__":
    test_routing()
    test_memory_and_tools()
    test_fetch_validation()
    print("ALL MODULE TESTS PASSED")


def test_speak_validation():
    from gintools import audio

    assert audio.t_speak("").startswith("error:")
    assert audio.t_speak("@/nonexistent/file.txt").startswith("error:")
