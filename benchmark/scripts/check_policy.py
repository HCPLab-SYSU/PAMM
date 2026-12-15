"""Serve stationary actions for an installation check."""
import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np

class Handler(BaseHTTPRequestHandler):
    def reply(self, content, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        self.reply(json.dumps({"name":"stationary-check","horizon":10,"action_dim":12}).encode(), "application/json")

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        with np.load(io.BytesIO(self.rfile.read(length)), allow_pickle=False) as obs:
            if obs["observation/state"].shape != (20,) or any(obs["observation/"+k].shape != (224,224,3) for k in ("image","wrist_image")):
                self.send_error(400, "Unexpected observation shapes")
                return
        actions = np.zeros((10,12), np.float32)
        actions[:,[6,11]] = -1
        packet = io.BytesIO()
        np.savez(packet, actions=actions, inference_seconds=np.array(0.0))
        self.reply(packet.getvalue(), "application/octet-stream")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5595)
    HTTPServer(("127.0.0.1",parser.parse_args().port),Handler).serve_forever()

