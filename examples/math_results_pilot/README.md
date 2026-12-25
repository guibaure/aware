# Math Results Pilot

This example shows AWARE matching formal Lean theorem statements to versioned declarations cited in their proof terms. It uses 50 problems, 882 candidates and 1,679 direct proof-reference labels from Mathlib and PFR.

The example exercises AWARE's retrieval, hybrid ranking, persistent embedding cache and reference-aware evaluation. It deliberately uses no LLM, so that anyone can replay the published rankings offline, for free, and get exactly the same ones. Its only model, MiniLM, turns text into vectors and generates no text.

| Path | Contents |
| --- | --- |
| `pilot.py` | Loads and checks the dataset, searches one problem or evaluates all of them. |
| `run_benchmark.py` | Runs the lexical, semantic and fused rankings, then records Recall@K, timings, API calls and ranking digests. |
| `local_embedding_server.py` | Serves MiniLM embeddings on loopback through the endpoint AWARE expects. It sends no text elsewhere. |
| `requirements-local-model.txt` | Pins the packages that only the local server needs. |
| [`data/`](data/README.md) | The dataset and its card. |
| [`results/`](results/README.md) | The [measured results](results/performance.json) and the prefilled embedding cache. |

## Run the lexical example

From the repository root, with Python 3.11+ and uv:

```console
uv sync --locked
uv run python -m examples.math_results_pilot.pilot --problem math-001 --top-k 5
```

The first result is `Cubic.eq_sum_three_roots`. Search uses only the problem and result files. It does not load annotations or call a model.

To reproduce the two lexical baselines and export every top-50 ranking:

```console
uv run python -m examples.math_results_pilot.pilot --output /tmp/math-pilot-rankings.json
```

The baseline recalls are:

| Method | Recall@1 | Recall@10 | Recall@50 |
| --- | ---: | ---: | ---: |
| Shared identifiers | 12.22% | 25.36% | 32.45% |
| IDF cosine | 12.61% | 28.81% | 41.38% |

These are macro averages: for each problem, divide retrieved annotated references by the references for that problem, then average the 50 per-problem recalls. An unlabelled pair is unknown, not negative. A problem has 33.6 references on average, so even a perfect ranking would stop at 16.53% for Recall@1, 64.41% for Recall@10 and 89.01% for Recall@50.

## Embeddings and hybrid ranking

The committed `results/embeddings.sqlite3` cache contains the 882 candidate records and 836 unique 384-dimensional document and query vectors. Git LFS stores the database. Run `git lfs pull` to fetch its contents after cloning.

The measured semantic experiment used `sentence-transformers/all-MiniLM-L6-v2` from a local quantised ONNX model. A local HTTP server generated mean-pooled token embeddings and AWARE normalised the vectors. The experiment fused IDF and semantic rankings with reciprocal rank fusion. It did not use an LLM reranker or make external API calls. The [theorem agent](../theorem_agent/README.md) compares an LLM with these rankings.

| Stage | Recall@1 | Recall@10 | Recall@50 |
| --- | ---: | ---: | ---: |
| IDF lexical | 12.61% | 28.81% | 41.38% |
| Semantic cosine | 12.98% | 25.26% | 34.30% |
| Hybrid fusion | 12.72% | 29.96% | 39.54% |

The hybrid result improves Recall@10 by about 1.14 percentage points over IDF. Recall@50 is 1.84 points lower. These measurements do not show an overall gain at every cutoff.

On the measured two-CPU Linux runner, the cold run sent 836 unique texts in 66 local embedding requests and took 35.83 seconds. The warm run sent no texts and took 3.06 seconds. Both produced identical rankings. These single-run timings describe this environment and should not be treated as general service benchmarks.

See `results/performance.json` for metrics, model and tokenizer hashes, cache metadata, and ranking digests.

### Replay the committed cache

The cached vectors are keyed by provider URL, model ID, revision, vector format and exact text. The committed cache uses `http://127.0.0.1:18765/v1` and revision `b941bf19-mean256-v1`.

```console
uv run python -m examples.math_results_pilot.run_benchmark \
  --offline --output /tmp/math-pilot-replay.json
```

Offline mode fails on any cache miss. The replay should report zero embedding API calls. Compare the output's `ranked_id_sha256` values with the recorded values in `results/performance.json`.

The benchmark saves rankings in `rankings.sqlite3` before scoring them. It uses the first available state folder from `--state-dir`, `AWARE_STATE_DIR` in the environment, `AWARE_STATE_DIR` in `.env` or `.aware`. It reuses rankings for the same configuration and repetition. Choose a new `--repetition` to run again.

Use `--evaluate-only` to score saved rankings without a model or embedding cache.

### Regenerate embeddings locally

The model weights are not committed. The local service requires Python 3.12+, because of the pinned NumPy release, and these optional packages:

```console
python -m venv .venv-math-embeddings
.venv-math-embeddings/bin/pip install \
  -r examples/math_results_pilot/requirements-local-model.txt
mkdir -p ~/.cache/aware/all-MiniLM-L6-v2
curl -L \
  https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json \
  -o ~/.cache/aware/all-MiniLM-L6-v2/tokenizer.json
curl -L \
  https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model_quint8_avx2.onnx \
  -o ~/.cache/aware/all-MiniLM-L6-v2/model_quint8_avx2.onnx
sha256sum ~/.cache/aware/all-MiniLM-L6-v2/*
```

Check the hashes against `results/performance.json`. Start the local service in one terminal:

```console
.venv-math-embeddings/bin/python \
  examples/math_results_pilot/local_embedding_server.py \
  --model-dir ~/.cache/aware/all-MiniLM-L6-v2
```

In another terminal, generate a cold cache:

```console
uv run python -m examples.math_results_pilot.run_benchmark \
  --database /tmp/math-pilot-cold.sqlite3 --repetition cold \
  --output /tmp/math-pilot-cold.json
```

Then stop the server and verify that the same database works offline:

```console
uv run python -m examples.math_results_pilot.run_benchmark \
  --database /tmp/math-pilot-cold.sqlite3 --repetition warm --offline \
  --output /tmp/math-pilot-warm.json
```

The local model truncates inputs to 256 tokens. In the recorded run, 350 of 836 unique texts exceeded that limit. The benchmark records a 384-dimensional output and model-file hashes. It does not validate whether a retrieved declaration is mathematically sufficient or whether its proof is correct.

## Test the example

```console
uv run pytest -q tests/examples/test_math_results_pilot.py
```

The wider testing and benchmark framework is documented in [Testing, benchmarking and evaluation](../../docs/testing-and-evaluation.md). The root README describes AWARE's workflow, recovery and evaluation APIs.

## Data and reuse

The dataset retains pinned source IDs so declarations with the same name remain distinct. Its `formal_exact` labels record theorem or axiom constants referenced directly by the supplied Lean proof terms. They do not claim those declarations are required by every proof.

The snapshot includes material from PFR, whose pinned repository has no general repository licence in the reviewed source metadata. Review `data/sources.json` before redistributing corpus data. AWARE's MIT licence applies to library code; it does not relicense upstream corpus material.
