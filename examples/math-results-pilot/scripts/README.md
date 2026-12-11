# Pilot scripts

- `run_benchmark.py` runs lexical, semantic, and reciprocal-rank-fusion stages, calculates macro Recall@K, and records timing, API calls, and ranking digests. `--offline` makes a cache miss fail immediately. `--database` selects the SQLite catalogue and embedding cache.
- `local_embedding_server.py` serves locally generated MiniLM embeddings through the OpenAI-compatible endpoint expected by AWARE. It binds to loopback and does not send text to an external service.
- `requirements-local-model.txt` pins the optional local model runtime packages. The ONNX weights and tokenizer are downloaded separately; their expected hashes are in the performance report.

See the [pilot guide](../README.md) for reproduction commands and [results](../results/README.md) for the recorded cache and metrics.
