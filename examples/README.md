# Examples

Clone the repository, run `uv sync`, then run these commands from its root. The installed package does not include the examples, and only the pilot's optional embedding server needs extra packages.

| Example | What it shows | Run it |
| --- | --- | --- |
| [Document review](document_review.py) | A workflow with matching, a branch, a reusable subworkflow, simulated approval and an evaluated benchmark. | `uv run python -m examples.document_review` |
| [Hybrid search](hybrid_search.py) | Lexical and semantic rankings merged by reciprocal rank fusion, then reordered by a model. The demo uses local stand-ins and makes no network calls. | `uv run python -m examples.hybrid_search` |
| [Casting](casting.py) | A benchmark that scores your own predictor against a director's labels. | Import it; you supply the predictor. |
| [Math Results Pilot](math_results_pilot/README.md) | Retrieval over 882 Lean declarations for 50 theorems, with measured lexical, semantic and hybrid results and a prefilled embedding cache. | `uv run python -m examples.math_results_pilot.pilot --problem math-001` |
| [Theorem agent](theorem_agent/README.md) | An LLM agent on the pilot's 50 theorems: its scores beside those rankings, a page to review each suggestion with its reason, evidence and rule checks, and a loop that learns from the reviews. Plug a model in with a `.env` file; until then, a local placeholder answers. | `uv run python -m examples.theorem_agent.run` |
| [Matching quick start](../docs/matching-quickstart.md) | Build a workflow for application records with a text projection, eligibility rules, model stages and evaluation. | |
