# Retrieving Lean proof dependencies

Search a single statement with `uv run python -m aware.examples.math_pilot --problem math-001 --top-k 5`.
Use `--method overlap` for raw overlap or keep the default `idf_cosine`.
Search requires only manifest.json, problems.jsonl and results.jsonl.
Use `--data PATH` for an external corpus. In Python, call
`load_pilot("data/math-pilot").search("math-001")` from `aware.examples.math_pilot`.
Evaluation checks the references and warns if the Apache notice is missing.
The full comparison groups queries into nine eligible catalogues per method.

Run from the repository root with Python 3.10+ and uv.

```console
uv run python -m aware.examples.math_pilot --output rankings.json
```

The example checks the manifest hashes and runs locally without a model or Lean.
Inspect the JSON by selecting the method first, for example
`report["idf_cosine"]["rankings"]["math-001"]` in Python. Each entry gives the
version-specific ID, declaration name and whether the proof directly cites it.
Use the ID to look up its type in results.jsonl. For an annotated match, follow
the problem/result pair in links.jsonl through evidence_id to evidence.jsonl.

## How AWARE runs the example

Each problem has its own eligible catalogue. The adapter removes candidate_exclusions
before preparation, including before document frequencies are computed.
BuilderPreparation extracts sets of Lean identifiers from query.formal_statement
and candidate formal_type. The regex is a lexical approximation and retains some
binder and universe names. The retriever ranks by intersection size or cosine
similarity on binary vectors weighted by 1 + log((N + 1)/(df + 1)).
Unseen query terms have unit weight. Ties follow ascending result ID.
The comparison retrieves 50 candidates per query. Only after ranking does the evaluator read
the 1,679 links. No provenance, proof terms or French summaries enter scoring.

| Method | Recall@1 | Recall@10 | Recall@50 |
| --- | ---: | ---: | ---: |
| Shared identifiers | 12.22% | 25.36% | 32.45% |
| IDF cosine | 12.61% | 28.81% | 41.38% |

For each problem, divide the number of annotated references retrieved by the
number annotated for that problem, then average over all 50 problems.
A missing link means unknown relevance. This pilot evaluates retrieval for specific
proofs. It has no held-out split and does not establish proof validity or necessity.

## Source and reuse

The [original corpus notes](../data/math-pilot/README.md) refer to extraction
scripts and a review report from the source project that are absent here.
The licence file was restored from Mathlib revision 29dcec0 and matches the
manifest. Consult [source notices](../data/math-pilot/sources.json) before
redistribution. The pinned PFR snapshot lacks a general repository licence.
The AWARE MIT licence covers the example code and does not relicense the corpus.
