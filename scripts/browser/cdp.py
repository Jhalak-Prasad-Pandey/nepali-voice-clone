"""Shared helper: connect Playwright to the user's running Brave over CDP (DevToolsActivePort)."""
import os

PORT_FILE = os.path.expanduser("~/snap/brave/current/.config/BraveSoftware/Brave-Browser/DevToolsActivePort")


def ws_url():
    port, path = open(PORT_FILE).read().split()[:2]
    return f"ws://127.0.0.1:{port}{path}"


def connect(p):
    browser = p.chromium.connect_over_cdp(ws_url(), timeout=120000)
    return browser, browser.contexts[0]


def colab_page(ctx):
    for pg in ctx.pages:
        if "colab.research.google.com" in pg.url:
            return pg
    return None
