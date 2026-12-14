# Math Results Pilot Dataset

This pilot contains 50 formal theorem statements: 40 from Mathlib and 10 from the Polynomial Freiman–Ruzsa (PFR) project. It evaluates retrieval of declarations cited by the supplied proofs. It does not measure general mathematical understanding or theorem proving.

The 50 proofs contribute 1,679 `formal_exact` links to 882 versioned catalogue entries. An entry's identity includes its source environment and library revision. The count therefore does not represent 882 distinct mathematical concepts. The two lower-priority evidence tiers are unused.

The curated French summaries and historical notes received an AI-assisted review on 22 December 2026. They have not received human validation. The Lean statements and pinned source metadata remain authoritative. Review notes mentioned in the source dataset are outside this repository.

## Files

| File | Purpose |
| --- | --- |
| `problems.jsonl` | Query IDs, formal statements, domains, families, exclusions and provenance. |
| `results.jsonl` | Versioned candidate IDs, Lean types, declarations and source metadata. |
| `links.jsonl` | Positive problem-to-result associations and evidence IDs. |
| `evidence.jsonl` | Direct proof references extracted from each Lean proof. |
| `sources.json` | Pinned revisions, source notices and licence metadata. |
| `manifest.json` | Counts, label scope and SHA-256 digests. |
| `LICENSE-Apache-2.0.txt` | Apache 2.0 text for components identified as Apache licensed. |

JSON Lines files contain one UTF-8 JSON object per line. The manifest hashes all listed data files. The dataset README is descriptive and is not included in the hash list.

## Matching inputs

Provide only `problems.jsonl.query.formal_statement` as query text. Use each `results.jsonl.formal_type` as candidate text. Remove that problem's `candidate_exclusions` before calculating catalogue statistics or ranking. Keep result IDs as identities because names repeat across pinned source environments.

Keep provenance, links and evidence outside the matching inputs. Use them only during evaluation. The French summary can help a person read a case, but it does not replace formal hypotheses. The declaration being proved is not part of the query.

## Annotation scope

A `formal_exact` association is a direct `Expr.const` reference in `ConstantInfo.thmInfo.value` whose referenced declaration is a theorem or axiom (`thmInfo` or `axiomInfo`). The extraction does not unfold other definitions. Lean classifies both lemmas and theorems as `theorem`.

Direct constants referenced by a proof differ from axioms in its transitive closure. Definitions, instances, constructors and generated helper lemmas can make formal proof dependencies differ from a textbook account. The manifest defines the extraction boundary. The links do not claim that a theorem requires those results under every possible proof.

A missing pair means unknown relevance, not a negative label. The dataset has no train/test split. Keep variants of one theorem family together in any future split. All ten PFR cases come from one project. Public proof sources also create possible pretraining contamination. Scores measure retrieval of references in these supplied proofs, not mathematical necessity or completeness.

## Historical and domain coverage

A period records a documented historical milestone for a mathematical family or the date of a reference edition. It does not date the Lean declaration. A modern generalisation of Rolle's theorem is not attributed to Rolle as-is. Historical sources and formalisation revisions remain separate.

| Historical period | Problems |
| --- | ---: |
| 1500–1699 | 8 |
| 1700–1799 | 11 |
| 1800–1899 | 11 |
| 1900–1999 | 10 |
| 2000–2026 | 10 |

The strata diversify this small pilot and do not represent the literature. The contemporary group covers PFR. Several major mathematical areas are absent. Books and theses identified during research remain possible sources for an extension. The corpus does not claim to ingest those works in full.

The historical marker for Bernoulli's inequality is the 1713 edition of *Ars conjectandi*. The sources reviewed do not establish its first use. The 2023 PFR marker dates the preprint behind the development, while Lean lemma dates are recorded separately.

## Reproducing the source extraction

The recorded extraction used separate checkouts at these revisions and Lean toolchains:

| Source ID | Repository revision | Lean |
| --- | --- | --- |
| `mathlib-29dcec0` | `leanprover-community/mathlib4` at `29dcec074de168ac2bf835a77ef68bbe069194c5` | `4.10.0-rc1` |
| `pfr-6aeed6d` | `teorth/pfr` at `6aeed6ddf7dd02470b3196e44527a6f3d32e54cf` | `4.7.0` |

Install each pinned Lean toolchain and retrieve its compiled imports with `lake exe cache get`. The source extraction scripts and their original SHA-256 values are listed in `manifest.json`, but those scripts are not included here. This repository reproduces retrieval and evaluation from the supplied data; it does not rebuild the formal extraction.

The source metadata records that all 50 proof closures are free of `sorryAx`; their axioms are subsets of `Classical.choice`, `propext` and `Quot.sound`. Cache downloads do not constitute a full local rebuild of Mathlib dependencies.

## Licensing

The source notices in `sources.json` distinguish licences by component. The Apache notice applies to components declared Apache 2.0. The pinned PFR repository has no general repository licence in the reviewed snapshot. Its miniCTX card declares Apache 2.0 for its own data. Do not treat this pilot as having one blanket upstream licence. AWARE's MIT licence covers the library code and does not relicense these sources.

The curated French summaries, IDs and historical annotations are additions. The source metadata's `classification: internal` field is an internal management category. It does not state that public source material is confidential.
