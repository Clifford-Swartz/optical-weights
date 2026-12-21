"""Serve an explicit allowlist of Light visualization pages to the local subnet.

Standard-library transport helper; no optical simulation or GPU code runs here.
Run on Windows so the listener uses the host's LAN address directly.
"""
from __future__ import annotations
import argparse
import ipaddress
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--subnet", required=True)
    args = parser.parse_args()
    network = ipaddress.ip_network(args.subnet, strict=False)
    host = ipaddress.ip_address(args.host)
    if host not in network or not host.is_private:
        parser.error("host must be a private address within the allowed subnet")
    root = Path(__file__).resolve().parents[1] / "viz"
    pages = {
        "/": ("optical-matrix-block.html", "Light — Optical Matrix Block"),
        "/optical-matrix-block.html": ("optical-matrix-block.html", "Light — Optical Matrix Block"),
        "/light-through-the-plates.html": ("light-through-the-plates.html", "Light Through the Plates"),
        "/download/optical-matrix-block.html": ("optical-matrix-block.html", "Light — Optical Matrix Block"),
    }
    research = root.parent / "reports" / "system_levers"
    research_pages = {
        "/levers/": ("index.html", "text/html; charset=utf-8"),
        "/levers/index.html": ("index.html", "text/html; charset=utf-8"),
    }
    for name in ("frozen", "geometry", "scheduling", "audit", "hybrid_layer",
                 "measurement_plan", "validation", "manifest"):
        research_pages[f"/levers/{name}.json"] = (f"{name}.json", "application/json; charset=utf-8")
    research_pages["/levers/capture_template.csv"] = ("capture_template.csv", "text/csv; charset=utf-8")
    for name in ("adc-range", "input-precision", "outlier-bypass", "joint-noise",
                 "normalization", "geometry", "sharing", "pipeline", "route-phase", "hybrid-layer"):
        for ext, kind in (("svg", "image/svg+xml"), ("png", "image/png")):
            research_pages[f"/levers/plots/{name}.{ext}"] = (f"plots/{name}.{ext}", kind)

    class Handler(BaseHTTPRequestHandler):
        server_version = "LightViewer"
        sys_version = ""

        def send_content(self, status, body, kind, head=False, download=False):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if download:
                self.send_header("Content-Disposition", 'attachment; filename="optical-matrix-block.html"')
            self.end_headers()
            if not head:
                self.wfile.write(body)

        def serve(self, head=False):
            client = ipaddress.ip_address(self.client_address[0])
            if client not in network and not client.is_loopback:
                return self.send_content(403, b"Local network access only", "text/plain; charset=utf-8", head)
            path = urlsplit(self.path).path
            if path == "/levers":
                self.send_response(302)
                self.send_header("Location", "/levers/")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            if path in research_pages:
                filename, kind = research_pages[path]
                try:
                    content = (research / filename).read_bytes()
                except OSError:
                    return self.send_content(503, b"Report file unavailable", "text/plain; charset=utf-8", head)
                return self.send_content(200, content, kind, head)
            if path in pages:
                filename, title = pages[path]
                try:
                    content = (root / filename).read_bytes()
                except OSError:
                    return self.send_content(503, b"Viewer file unavailable", "text/plain; charset=utf-8", head)
                return self.send_content(200, content, "text/html; charset=utf-8", head, path.startswith("/download/"))
            if path == "/healthz":
                filename, title = pages["/"]
                body = json.dumps({"ok": True, "page": title, "bytes": (root / filename).stat().st_size}).encode()
                return self.send_content(200, body, "application/json; charset=utf-8", head)
            return self.send_content(404, b"Not found", "text/plain; charset=utf-8", head)

        def do_GET(self):
            self.serve()

        def do_HEAD(self):
            self.serve(True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Serving optical-matrix-block.html at http://{args.host}:{args.port}/", flush=True)
    print(f"Allowed subnet: {network}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

