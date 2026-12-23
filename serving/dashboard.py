"""Web dashboard: login required, localhost-only by default.

Shows recent alerts with their reasons, system health, and a
correct / false-alarm button. Feedback is stored for review only and is
never used to retrain the model. Bind to 127.0.0.1 by default; deploy behind
an SSH tunnel or VPN — never expose it to the internet.

    python -m serving.dashboard --db data/ids.db
"""

from __future__ import annotations

import argparse
import html
import os
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

from serving.store import Store

SESSIONS: set = set()


def _login_page(error: str = "") -> str:
    return f"""<!doctype html><title>IDS Dashboard</title>
<h1>IDS Dashboard</h1>{f"<p style='color:red'>{html.escape(error)}</p>" if error else ""}
<form method="post" action="/login">
<label>Username <input name="username"></label><br>
<label>Password <input name="password" type="password"></label><br>
<button type="submit">Login</button>
</form>"""


def _alerts_page(store: Store) -> str:
    alerts = store.list_alerts(limit=50)
    health = store.health()
    rows = "".join(
        "<tr><td>{ts}</td><td>{sev}</td><td>{label}</td><td>{score}</td><td>{reason}</td>"
        "<td><form method='post' action='/feedback' style='display:inline'>"
        "<input type='hidden' name='alert_id' value='{aid}'>"
        "<button name='verdict' value='correct'>Correct</button>"
        "<button name='verdict' value='false_alarm'>False alarm</button>"
        "</form></td></tr>".format(
            ts=html.escape(str(a["ts"])), sev=html.escape(str(a["severity"])),
            label=html.escape(str(a["predicted_label"])), score=a["anomaly_score"],
            reason=html.escape(str(a["reason"])), aid=a["id"],
        )
        for a in alerts
    )
    return f"""<!doctype html><title>IDS Dashboard</title>
<h1>IDS Dashboard</h1>
<h2>System health</h2><pre>{html.escape(str(health))}</pre>
<h2>Recent alerts</h2>
<table border="1"><tr><th>Time</th><th>Severity</th><th>Predicted</th><th>Anomaly score</th><th>Reason</th><th>Feedback</th></tr>{rows}</table>
<p><a href="/logout">Logout</a></p>"""


class DashboardHandler(BaseHTTPRequestHandler):
    store: Store = None  # type: ignore[assignment]
    username: str = ""
    password: str = ""

    def log_message(self, *args):  # keep stdout quiet in tests
        pass

    def _send(self, status: int, body: str, headers: Optional[dict] = None) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def _session_token(self) -> Optional[str]:
        cookie = self.headers.get("Cookie", "")
        for part in cookie.split(";"):
            if part.strip().startswith("session="):
                return part.strip().split("=", 1)[1]
        return None

    def _authenticated(self) -> bool:
        return self._session_token() in SESSIONS

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/login":
            return self._send(200, _login_page())
        if not self._authenticated():
            return self._send(401, _login_page("Login required."))
        if path == "/health":
            return self._send(200, str(self.store.health()))
        if path == "/logout":
            SESSIONS.discard(self._session_token() or "")
            return self._send(303, "", {"Location": "/login", "Set-Cookie": "session=; Max-Age=0"})
        return self._send(200, _alerts_page(self.store))

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0") or 0)
        form = parse_qs(self.rfile.read(length).decode("utf-8"))
        if path == "/login":
            if (
                form.get("username", [""])[0] == self.username
                and form.get("password", [""])[0] == self.password
                and self.username
            ):
                token = secrets.token_urlsafe(32)
                SESSIONS.add(token)
                return self._send(303, "", {"Location": "/", "Set-Cookie": f"session={token}; HttpOnly"})
            return self._send(401, _login_page("Invalid credentials."))
        if not self._authenticated():
            return self._send(401, _login_page("Login required."))
        if path == "/feedback":
            try:
                self.store.add_feedback(
                    int(form["alert_id"][0]), form["verdict"][0]
                )
            except Exception as exc:  # noqa: BLE001 - surface, do not crash
                return self._send(400, f"Feedback rejected: {html.escape(str(exc))}")
            return self._send(303, "", {"Location": "/"})
        return self._send(404, "Not found")


def build_server(host: str, port: int, store: Store, username: str, password: str) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (DashboardHandler,), {"store": store, "username": username, "password": password})
    return ThreadingHTTPServer((host, port), handler)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("IDS_DB", "data/ids.db"))
    parser.add_argument("--host", default=os.environ.get("DASHBOARD_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DASHBOARD_PORT", "8080")))
    args = parser.parse_args(argv)
    username = os.environ.get("DASHBOARD_USER", "")
    password = os.environ.get("DASHBOARD_PASSWORD", "")
    if not username or not password:
        raise SystemExit("DASHBOARD_USER and DASHBOARD_PASSWORD must be set (see .env.example).")
    store = Store(args.db)
    server = build_server(args.host, args.port, store, username, password)
    print(f"Dashboard on http://{args.host}:{args.port} (localhost only)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
