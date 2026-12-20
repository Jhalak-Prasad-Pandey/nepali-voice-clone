"""Hold ONE CDP connection to the user's Brave (so Brave asks for permission only once) and run browser commands
sent from the local client. Listens on 127.0.0.1 only; every request must carry a random token stored in a
0600 file. Commands are Python snippets executed with: pg (Colab tab), ctx, browser, time, os, shot(name).

Start (background):  .venv-tools/bin/python scripts/browser/cdp_server.py
Send:                .venv-tools/bin/python scripts/browser/send.py <<'EOF' ... EOF
"""
import contextlib
import io
import os
import secrets
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdp import colab_page, connect  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOKEN_FILE = os.path.expanduser("~/.cache/cdp_server_token")
PORT = 8765
SHOTS = os.path.join(PROJ, "outputs", "browser")


def main():
    token = secrets.token_hex(16)
    os.makedirs(os.path.dirname(TOKEN_FILE), exist_ok=True)
    with open(os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write(token)
    with sync_playwright() as p:
        browser, ctx = connect(p)
        state = {"pg": colab_page(ctx) or ctx.new_page()}
        print("CDP connected; tabs:", len(ctx.pages), flush=True)

        def shot(name):
            path = os.path.join(SHOTS, f"{name}.png")
            state["pg"].screenshot(path=path)
            print("screenshot:", path)

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                if self.headers.get("X-Token") != token:
                    self.send_response(403)
                    self.end_headers()
                    return
                code = self.rfile.read(int(self.headers["Content-Length"])).decode()
                buf = io.StringIO()
                g = {"pg": state["pg"], "ctx": ctx, "browser": browser, "time": time, "os": os, "shot": shot,
                     "state": state, "PROJ": PROJ}
                with contextlib.redirect_stdout(buf):
                    try:
                        exec(code, g)
                    except Exception:
                        traceback.print_exc(file=buf)
                state["pg"] = g.get("pg", state["pg"])
                out = buf.getvalue().encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = HTTPServer(("127.0.0.1", PORT), H)
        print(f"listening on 127.0.0.1:{PORT}", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
