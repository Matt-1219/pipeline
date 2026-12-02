import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pipeline_agents.page_vision import collapse_runs, degenerate, stream_call


class _Handler(BaseHTTPRequestHandler):
    sent = {"chunks": 0}

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        loop = body["messages"][0]["content"] == "loop"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        pieces = ["x_{j} = ", "\\frac{a}{b}"] + (["\\qquad "] * 5000 if loop else [" done"])
        try:
            for p in pieces:
                chunk = {"choices": [{"delta": {"content": p}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                _Handler.sent["chunks"] += 1
                time.sleep(0.0005)
            done = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode())
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client aborted: what a llama-server sees on disconnect


def _server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_stream_aborts_loops_early_and_passes_clean_output():
    srv, base = _server()
    try:
        ok = stream_call(base, "k", [{"role": "user", "content": "clean"}], 100, 10)
        assert ok["finish_reason"] == "stop" and ok["content"].endswith("done")
        _Handler.sent["chunks"] = 0
        bad = stream_call(base, "k", [{"role": "user", "content": "loop"}], 100, 10)
        assert bad["finish_reason"] == "loop_aborted"
        assert degenerate(bad["content"], bad["finish_reason"])
        assert _Handler.sent["chunks"] < 1000  # stopped long before the 5,000-piece loop ended
        assert collapse_runs(bad["content"]).count("\\qquad") <= 2
    finally:
        srv.shutdown()


class _OlmHandler(BaseHTTPRequestHandler):
    bodies = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _OlmHandler.bodies.append(body)
        loop = body["temperature"] == 0.1
        text = "---\nprimary_language: en\nis_table: False\n---\n\\[ x_{t} = \\mu \\]\n"
        pieces = ["\\qquad "] * 3000 if loop else [text]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            for p in pieces:
                chunk = {"choices": [{"delta": {"content": p}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            done = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode())
        except (BrokenPipeError, ConnectionResetError):
            pass


def test_olmocr_uses_its_trained_prompt_layout_and_retries_hotter(monkeypatch):
    from pipeline_agents import page_vision as pv

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _OlmHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    calls = []
    monkeypatch.setattr(pv, "render_page", lambda pdf, page, dpi=150, scale_to=0:
                        calls.append(scale_to) or b"\x89PNG fake")  # fmt: skip
    try:
        text, record = pv.transcribe_olmocr(f"http://127.0.0.1:{srv.server_address[1]}", "k",
                                            "x.pdf")  # fmt: skip
    finally:
        srv.shutdown()
    assert calls == [1288]
    first = _OlmHandler.bodies[0]
    assert [c["type"] for c in first["messages"][0]["content"]] == ["text", "image_url"]
    assert first["max_tokens"] == 8000 and "Convert equations to LateX" in pv.OLMOCR_PROMPT
    assert [a["temperature"] for a in record["attempts"]] == [0.1, 0.2]
    assert record["attempts"][0]["degenerate"] and not record["uncertain"]
    assert text.strip() == "\\[ x_{t} = \\mu \\]"  # front matter removed


def test_strip_front_matter_only_strips_a_leading_block():
    from pipeline_agents.page_vision import strip_front_matter

    assert strip_front_matter("---\na: 1\n---\nbody") == "body"
    assert strip_front_matter("body\n---\nx\n---\n") == "body\n---\nx\n---\n"


