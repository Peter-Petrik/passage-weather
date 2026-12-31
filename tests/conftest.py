"""A small public server and a small world, so the tests need no network."""

import http.server
import threading
import time

import numpy as np
import pytest


class Server:
    """Serves `files`; `faults` maps a path to a list of answers given before the real one."""

    def __init__(self):
        self.files, self.faults, self.asked = {}, {}, []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                outer.asked.append(self.path)
                fault = (outer.faults.get(self.path) or [None]).pop(0) if outer.faults.get(self.path) else None
                if isinstance(fault, int):
                    self.send_response(fault)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = outer.files.get(self.path)
                if body is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 200
                if wanted := self.headers.get("Range"):
                    first, last = wanted.removeprefix("bytes=").split("-")
                    body, status = body[int(first):int(last) + 1], 206
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if fault == "trickle":
                    try:
                        for i in range(len(body)):
                            self.wfile.write(body[i:i + 1])
                            time.sleep(0.05)
                    except OSError:
                        self.close_connection = True
                    return
                self.wfile.write(body[: len(body) // 2] if fault == "cut" else body)
                if fault == "cut":
                    self.close_connection = True

            def log_message(self, *_):
                pass

        self.http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def server():
    server = Server()
    yield server
    server.http.shutdown()


@pytest.fixture
def world():
    """A grid of 49 by 60 points: two squares and one row over, as the real globe has."""
    lat, lon = np.linspace(90, -90, 49), np.arange(60) * 6.0
    return lat, lon
