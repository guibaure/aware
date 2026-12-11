# Results and cached embeddings

`performance.json` records the dataset scope, evaluation method, lexical baselines, embedding model and artifact hashes, cache metadata, cold and warm timings, API call counts, and ranking digests. The measured timings come from one two-CPU Linux container and are included for reproducibility, not as a general service guarantee.

`embeddings.sqlite3` is a prefilled `SQLiteCatalogue` used to replay the experiment without an embedding service. Git LFS stores the database contents. After cloning, install Git LFS and run `git lfs pull` to retrieve them. The cache key includes the local endpoint, model ID, revision, vector format, and exact text. Changing any of these values causes cache misses.

Replay and validate the ranking digests with the command in the [pilot guide](../README.md#replay-the-committed-cache). Offline mode fails on a miss, so it cannot silently regenerate different vectors.
