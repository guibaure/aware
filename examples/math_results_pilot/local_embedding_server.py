"""Serve local MiniLM embeddings through the OpenAI-compatible API shape."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 256


def build_server(model_dir: Path, port: int) -> HTTPServer:
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model_dir / "model_quint8_avx2.onnx"), sess_options=options)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/v1/embeddings":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 1_000_000:
                    raise ValueError("Invalid request size")
                request = json.loads(self.rfile.read(size))
                if request.get("model") != MODEL_ID:
                    raise ValueError("Unknown embedding model")
                texts = request.get("input")
                if (
                    not isinstance(texts, list)
                    or not texts
                    or any(not isinstance(text, str) or not text.strip() for text in texts)
                ):
                    raise ValueError("Expected non-empty input texts")

                data = []
                for index, text in enumerate(texts):
                    ids = tokenizer.encode(text).ids
                    if len(ids) > MAX_TOKENS:
                        ids = ids[: MAX_TOKENS - 1] + [ids[-1]]
                    values = np.asarray([ids], dtype=np.int64)
                    output = session.run(
                        None,
                        {
                            "input_ids": values,
                            "attention_mask": np.ones_like(values),
                            "token_type_ids": np.zeros_like(values),
                        },
                    )[0]
                    data.append({"index": index, "embedding": output[0].mean(axis=0).tolist()})
                    if len(ids) == MAX_TOKENS:
                        print("processed input at 256 tokens", flush=True)

                payload = json.dumps({"data": data}).encode()
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                self.send_error(400, str(exc))
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            # Avoid logging query or document text.
            super().log_message(format, *args)

    return HTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    server = build_server(args.model_dir, args.port)
    print(f"Serving {MODEL_ID} at http://127.0.0.1:{args.port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
