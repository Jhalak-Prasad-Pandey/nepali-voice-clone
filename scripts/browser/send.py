"""Send a Python snippet (stdin) to the running cdp_server and print its output."""
import os
import sys
import urllib.request

token = open(os.path.expanduser("~/.cache/cdp_server_token")).read().strip()
req = urllib.request.Request("http://127.0.0.1:8765/", data=sys.stdin.read().encode(), headers={"X-Token": token})
print(urllib.request.urlopen(req, timeout=float(os.environ.get("CDP_TIMEOUT", "600"))).read().decode())
