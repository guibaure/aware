# Theorem agent

An LLM agent searches the 882 declarations of the [Math Results Pilot](../math_results_pilot/README.md) for those that the proofs of its 50 theorems cite. This example measures the agent beside the pilot's rankings, shows why it made each suggestion, and feeds people's decisions back to it.

**Scores so far, with `gpt-6-luna`:** choosing from IDF's first 50 declarations, the model raises precision at 10 from 27.4% to 41.4%. Searching by itself, it reaches 34.6%. [The comparison](#compare-the-approaches) gives the details.

Until you plug a model in, a placeholder answers: it searches once and submits the first ten declarations it finds, offline and for free. It lets you try every step. Its suggestions never count as scores.

```mermaid
flowchart LR
    theorem[Theorem] --> model[Ask the model]
    model -->|search, read| catalogue[(882 declarations)]
    catalogue --> model
    model -->|submit| check[Check by rule]
    check --> score[Precision and recall]
    check --> person[A person accepts or rejects]
    person --> decisions[(operations.sqlite3)]
    decisions --> export[(decisions.jsonl)]
    decisions -->|similar theorems| model
```

## Plug a model in

From the root of the repository:

```console
uv sync
cp .env.example .env
```

Then fill in the three lines of `.env`. Git ignores this file, and variables of the environment win over it.

| Setting | Anthropic | OpenAI | Local, with Ollama |
| --- | --- | --- | --- |
| `MODEL_BASE_URL` | `https://api.anthropic.com/v1` | `https://api.openai.com/v1` | `http://127.0.0.1:11434/v1` |
| `MODEL_API_KEY` | your key | your key | empty |
| `AGENT_MODEL` | `claude-sonnet-5-6`, for example | `gpt-6.2-sol`, for example | a model you pulled |

Another server works too if it offers the `chat/completions` endpoint of the OpenAI API and accepts `max_completion_tokens`. [Mistral's API](https://docs.mistral.ai/api/endpoint/chat) calls this field `max_tokens`: change the word in `durable.py`. The agent exchanges plain JSON messages with the model rather than [tool calls](https://developers.openai.com/api/docs/guides/function-calling), which some OpenAI models accept on another endpoint only.

On a graphics card with less than 24 GiB, Ollama gives a model about 4,000 tokens of context, and one theorem often takes several times more. Start it with [`OLLAMA_CONTEXT_LENGTH=64000 ollama serve`](https://docs.ollama.com/context-length).

## Run it

1. Try the model on three theorems. The command prints the tokens it used, and roughly how many all 50 would take:

   ```console
   uv run python -m examples.theorem_agent.run --limit 3
   ```

2. Run the others. Expect a few hundred requests. You can stop with Ctrl-C and repeat the command. The journal saves each raw reply before the agent reads it. The command reuses saved replies. If a reply was lost, check with the provider before adding `--retry-uncertain`. You may pay twice.

   ```console
   uv run python -m examples.theorem_agent.run
   ```

3. Review the suggestions as an `analyst`, an `operator` or a `user`. Open the address that this command prints in your browser:

   ```console
   uv run python -m examples.theorem_agent.review --reviewer Ada --role analyst
   ```

4. Run the agent again with those decisions:

   ```console
   uv run python -m examples.theorem_agent.run agent-with-decisions
   ```

5. Compare every approach at any time, offline and for free:

   ```console
   uv run python -m examples.theorem_agent.evaluate
   ```

To run a researcher, a ranker and a critic as separate agents, use the `team` approach. [Durable execution](../../docs/durable-execution.md#run-the-offline-example) gives the commands, which also work offline.

To improve the instructions, compare your versions with `--limit 29`, which leaves the [held-out theorems](#held-out-theorems) alone. Run the others once you have chosen.

## Compare the approaches

| Approach | What the model does |
| --- | --- |
| `rerank-50` | Picks ten of the first 50 declarations that IDF finds. It shows what a model adds without searching. |
| `strict-agent` | Searches the catalogue itself, in at most ten replies. |
| `agent-with-decisions` | Does the same, after reading the reviewers' decisions on similar theorems. |
| `rerank`, `agent` | The first versions, kept so that anyone can reproduce their scores. |

The first three are strict. They search only the version of the library that the theorem comes from, and refuse any id that the model was not shown. The first versions search both versions of the library, accept any id, and choose from 20 declarations.

| Approach                                                | Theorems |    P@1 |   P@5 |  P@10 |   R@1 |   R@5 |  R@10 | P@10 against IDF | Accepted |
| ------------------------------------------------------- | -------: | -----: | ----: | ----: | ----: | ----: | ----: | ---------------: | -------: |
| Shared identifiers                                      |       50 |  70.0% | 31.6% | 20.4% | 12.2% | 21.6% | 25.4% |       -7.0 ± 2.9 |          |
| IDF                                                     |       50 |  72.0% | 40.4% | 27.4% | 12.6% | 25.6% | 28.8% |                  |          |
| IDF, theorem's library only                             |       50 |  72.0% | 41.6% | 28.8% | 13.1% | 26.0% | 30.2% |       +1.4 ± 2.2 |          |
| Semantic                                                |       50 |  66.0% | 35.6% | 22.4% | 13.0% | 23.0% | 25.3% |       -5.0 ± 3.8 |          |
| Hybrid                                                  |       50 |  66.0% | 38.0% | 27.0% | 12.7% | 25.2% | 30.0% |       -0.4 ± 3.2 |          |
| LLM agent, gpt-6-luna, c00cb4fd                         |       50 |  60.0% | 35.6% | 24.2% |  9.8% | 20.9% | 23.4% |       -3.2 ± 5.6 |          |
| LLM choosing from IDF's first 50, gpt-6-luna, bf9867b4  |       50 |  84.0% | 55.2% | 41.4% | 14.5% | 34.4% | 40.1% |      +14.0 ± 4.8 |          |
| LLM choosing from IDF's first 20, gpt-6-luna, dd07163c  |       50 |  92.0% | 53.2% | 35.0% | 15.1% | 31.7% | 35.1% |       +7.6 ± 2.9 |          |
| Strict LLM agent, gpt-6-luna, 6a6c2377                  |       50 |  80.0% | 51.6% | 34.6% | 14.7% | 33.5% | 37.3% |       +7.2 ± 5.0 |          |
| Strict LLM agent with reviewers' decisions, not run yet |        0 |        |       |       |       |       |       |                  |          |
| *Best possible ranking*                                 |       50 | 100.0% | 88.4% | 76.4% | 16.5% | 49.1% | 64.4% |      +49.0 ± 7.8 |          |

P@K is the share of the first K suggestions that the known proof cites. R@K is the share of the cited declarations found among the first K. Both are averages over the theorems. The next column gives the difference with IDF on the same theorems, in points, with its 95% margin. When the margin exceeds the difference, the theorems cannot tell the two approaches apart. Below 20 theorems, the column says `too few`. The last one counts what the reviewers accepted.

Each model, set of instructions and set of decisions gets a row of its own, so a score always names what produced it. The semantic and hybrid rows need `git lfs pull`.

The LLM scores come from `gpt-6-luna` on 23 December 2026: 918 requests, for $1.18 at most.

- **Choosing from 50 works best.** It gains 6.4 ± 3.4 points over the choice from 20, and has more room left: a perfect choice would give 55.2% among these 50 declarations, against 37.0% among the 20.
- **The strict agent beats IDF, but not the choice from 50.** It gains 10.4 ± 5.3 points over the first agent, which submitted names from memory on 11 theorems instead of searching. It stays 6.8 ± 5.1 points below the choice from 50. One of its runs repeated an id in its last reply, and so lost its ten suggestions.
- **The model brings most of the gain.** Without a model, IDF gains only 1.4 ± 2.2 points when it keeps to the theorem's library.

`evaluate` also lists a trial of `gpt-4o-mini` on three theorems, too few to compare.

### Held-out theorems

Instructions tuned on a theorem get a flattering score on it. So 21 theorems, in 19 families, are kept for the scores. The SHA-256 of the families' names picked them. The draw left out the families of the first trials, and PFR, whose ten theorems come from one project.

| Approach                                               |  P@10 |  R@10 | P@10 against IDF |
| ------------------------------------------------------ | ----: | ----: | ---------------: |
| IDF                                                    | 28.6% | 34.1% |                  |
| IDF, theorem's library only                            | 31.4% | 36.6% |       +2.9 ± 4.9 |
| LLM agent, gpt-6-luna, c00cb4fd                        | 20.5% | 26.6% |       -8.1 ± 8.3 |
| LLM choosing from IDF's first 50, gpt-6-luna, bf9867b4 | 47.1% | 51.4% |      +18.6 ± 7.2 |
| LLM choosing from IDF's first 20, gpt-6-luna, dd07163c | 36.2% | 43.8% |       +7.6 ± 3.8 |
| Strict LLM agent, gpt-6-luna, 6a6c2377                 | 36.7% | 44.8% |       +8.1 ± 9.0 |

There too, the choice from 50 beats IDF. The gain of the strict agent stays within its margin. This first comparison may still flatter both: they answer weaknesses seen in the first scores, which covered all 50 theorems.

## See the errors

Beside each suggestion, the review page shows the model's reason, a quote of the theorem and one of the declaration as evidence, and the result of four rules that need no model:

| Rule | What it catches |
| --- | --- |
| The declaration is among the candidates. | An invented declaration, in the first versions only. |
| The theorem holds the first quote, word for word. | False evidence. |
| The declaration holds the second quote, word for word. | False evidence. |
| The declaration comes from the theorem's version of the library. | A twin from the other version, which no proof here cites. Only the first versions suggest one. |

The first three decide whether a suggestion is `accepted` or `refused`, and each saved run records that status beside the suggestion. The last one only informs. In the `team` approach, a critic's objection leaves a suggestion `disputed` until a person [rules on it](../../docs/durable-execution.md#settle-an-objection).

The rules remove nothing. The page shows what the known proof cites only once you have saved, so that the answer does not sway you. It then lists what the model missed.

## Learn from the decisions

The journal in `results/operations.sqlite3` saves each review once. You can also review published runs from another machine. Use `--offline` to review the placeholder when both sets of runs exist.

Each command exports its runs to `results/runs/`. Reviews go to `results/decisions.jsonl`, one line per suggestion. The placeholder keeps both exports under `results/placeholder/`. Set `--state-dir` or `AWARE_STATE_DIR` to use another folder in place of `results`.

Repeat a run command to rebuild its export. Open the review page to rebuild the decisions. It keeps shared decisions too. Commit the JSONL files to share them. If the repository is public, give a pseudonym.

`agent-with-decisions` shows the model the decisions on the three most similar theorems. It leaves out theorems of the same family, which could give the answer away. The declarations that people accept although the known proof does not cite them are new labels for the dataset, and the comparison counts them.

## Limits

- The scores measure what one known proof cites. Another proof could use other declarations, so a suggestion that is not cited is not always wrong.
- Mathlib is public, so a model may remember these proofs. The example hides the names of the declarations from it, which does not remove the risk.
- The search matches identifiers only. It ignores meaning.
- Only 21 theorems are held out, so their margins are wide. None comes from PFR.
- The provider receives the statements, and the reviewers' notes with `agent-with-decisions`.

## Files

| Path | Contents |
| --- | --- |
| `model.py` | The settings of `.env`, and the placeholder. |
| `agent.py` | The instructions, the tools, the rules, the objective, and the policy. |
| `run.py` | Runs the approaches that need a model. |
| `durable.py` | Runs them on the operation journal, alone or as a team. |
| `rule.py` | Records a person's ruling on an objection. |
| `evaluate.py` | Prints the comparison. |
| `review.py`, `review.html` | The review page. It runs on your machine only. |
