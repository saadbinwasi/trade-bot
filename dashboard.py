"""
Local Dashboard (optional)
==========================
Vercel wala dashboard GitHub ka data dikhata hai. Laptop pe bot chala rahe ho to
yeh local dashboard seedha database se live data dikhata hai.

  python dashboard.py   ->   http://localhost:8000
"""

import json
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot"))
import db  # noqa: E402
from export import build_summary  # noqa: E402

PORT = 8000
PUBLIC = os.path.join(db.ROOT, "public")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=PUBLIC, **k)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/data/paper.json", "/data/backtest.json"):
            conn = db.connect()
            body = json.dumps(build_summary(conn, path.split("/")[-1][:-5])).encode()
            conn.close()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        return super().do_GET()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"Dashboard chal raha hai:  http://localhost:{PORT}   (Ctrl+C se band)")
    try:
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        print("\nBand.")
