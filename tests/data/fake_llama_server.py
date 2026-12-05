"""Stands in for llama.cpp's `llama-server` in tests (#16): answers /health and rates each image by the digit its prompt
names in the image's bytes. The image file holds `digit:<d>`; the answer carries that digit with its log probability,
plus a less likely neighbour, as the OpenAI-compatible endpoint does with `logprobs`."""

from __future__ import annotations

import base64
import json
import math
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
assert args[args.index("--reasoning") + 1] == "off"
with open(args[args.index("--model") + 1], "rb") as model:
    mode = model.read().decode()  # "logprobs" or "text"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._send(200 if self.path == "/health" else 404, {"status": "ok"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][0]["content"]
        # The last image is the one rated: a likeness check (#14) shows the reference images before the candidate.
        image = [part for part in content if part["type"] == "image_url"][-1]["image_url"]["url"].split(",", 1)[1]
        digit = int(base64.b64decode(image).decode().split(":")[1])
        choice = {"message": {"role": "assistant", "content": str(digit)}}
        if mode == "logprobs" and body.get("logprobs"):
            top = [{"token": str(digit), "logprob": math.log(0.75)}, {"token": str((digit + 1) % 10), "logprob": math.log(0.25)}]
            choice["logprobs"] = {"content": [{"token": str(digit), "logprob": math.log(0.75), "top_logprobs": top}]}
        self._send(200, {"choices": [choice]})


ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
