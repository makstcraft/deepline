"""Local control API for debugging. 127.0.0.1 only, random port, random token.

Started only when debug mode is on. The port and token are written to
%APPDATA%\\Deepline\\debug\\control.json and deleted on shutdown.

  GET  /status            engine + watchdog + last detections
  POST /pause | /resume | /stop | /snapshot | /record?seconds=30

Every request needs header  X-Deepline-Token: <token>  (keeps other local
software/web pages from poking it). Nothing listens on any other interface.
"""
from __future__ import annotations

import json
import logging
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

log = logging.getLogger(__name__)


class ControlServer:
    def __init__(self, app):
        self.app = app
        self.token = secrets.token_urlsafe(24)
        self.httpd: ThreadingHTTPServer | None = None
        self.path = None

    def start(self) -> None:
        app, token = self.app, self.token

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # keep the console quiet
                pass

            def _send(self, code: int, body: dict) -> None:
                data = json.dumps(body, default=str).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _auth(self) -> bool:
                if self.headers.get("X-Deepline-Token") != token:
                    self._send(403, {"error": "bad token"})
                    return False
                return True

            def do_GET(self):
                if not self._auth():
                    return
                if urlparse(self.path).path == "/status":
                    return self._send(200, app.debug_status())
                self._send(404, {"error": "not found"})

            def do_POST(self):
                if not self._auth():
                    return
                u = urlparse(self.path)
                e = app.engine
                if u.path == "/pause":
                    e.pause("control API")
                elif u.path == "/resume":
                    e.resume()
                elif u.path == "/stop":
                    e.stop("control API")
                elif u.path == "/snapshot":
                    return self._send(200, {"files": app.snapshot_all("manual")})
                elif u.path == "/record":
                    s = float(parse_qs(u.query).get("seconds", ["30"])[0])
                    return self._send(200, {"dir": str(app.start_recording(min(120.0, s)))})
                else:
                    return self._send(404, {"error": "not found"})
                self._send(200, {"ok": True, "state": e.state.value, "paused": e.paused})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        port = self.httpd.server_address[1]
        self.path = app.debug.dir() / "control.json"
        self.path.write_text(json.dumps({"host": "127.0.0.1", "port": port, "token": token}),
                             encoding="utf-8")
        threading.Thread(target=self.httpd.serve_forever, daemon=True, name="control").start()
        log.info("control API on 127.0.0.1:%d (see debug/control.json)", port)

    def stop(self) -> None:
        if self.httpd:
            self.httpd.shutdown()
        if self.path:
            self.path.unlink(missing_ok=True)
