"""Stand-in for Ollama so the container smoke test needs no model: python scripts/fake_ollama.py [port].

Answers every chat call with a fixed invoice classification; field extraction itself is rule-based.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

ANSWER = {"category": "Documents", "subcategory": "invoice", "confidence": 0.95,
          "reasoning": "stub", "suggested_filename": "invoice.txt"}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.dumps({"model": "stub", "created_at": "2024-01-01T00:00:00Z", "done": True,
                           "done_reason": "stop", "message": {"role": "assistant", "content": json.dumps(ANSWER)}})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args):
        pass


HTTPServer(("0.0.0.0", int(sys.argv[1]) if len(sys.argv) > 1 else 11434), Handler).serve_forever()
