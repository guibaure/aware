# Theorem agent

An LLM agent searches the 882 declarations of the [Math Results Pilot](../math_results_pilot/README.md) for those that the proofs of its 50 theorems cite. This example measures the agent beside the pilot's rankings, shows why it made each suggestion, and feeds people's decisions back to it.

**First scores, with `gpt-6-luna`:** choosing from IDF's first 20 declarations, the model raises precision at 10 from 27.4% to 35.0%. Searching by itself, it does not beat IDF yet. [The comparison](#compare-the-approaches) gives the details.

Until you plug a model in, a placeholder answers: it searches once and submits the first ten declarations it finds, offline and for free. It lets you try every step. Its suggestions never count as scores.

```mermaid
flowchart LR
    theorem[Theorem] --> model[Ask the model]
    model -->|search, read| catalogue[(882 declarations)]
    catalogue --> model
    model -->|submit| check[Check by rule]
    check --> score[Precision and recall]
    check --> person[A person accepts or rejects]
    person --> decisions[(decisions.jsonl)]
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

Another server works too if it offers the `chat/completions` endpoint of the OpenAI API and accepts `max_completion_tokens`. [Mistral's API](https://docs.mistral.ai/api/endpoint/chat) calls this field `max_tokens`: change the word in `agent.py`. The agent exchanges plain JSON messages with the model rather than [tool calls](https://developers.openai.com/api/docs/guides/function-calling), which some OpenAI models accept on another endpoint only.

On a graphics card with less than 24 GiB, Ollama gives a model about 4,000 tokens of context, and one theorem often takes several times more. Start it with [`OLLAMA_CONTEXT_LENGTH=64000 ollama serve`](https://docs.ollama.com/context-length).

## Run it

1. Try the model on three theorems. The command prints the tokens it used, and roughly how many all 50 would take:

   ```console
   uv run python -m examples.theorem_agent.run --limit 3
   ```

2. Run the others. Expect a few hundred requests. You can stop with Ctrl-C and repeat the command: it continues from the last saved step, without asking again for the answers it has.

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

## Compare the approaches

| Approach                                               | Theorems |    P@1 |   P@5 |  P@10 |   R@1 |   R@5 |  R@10 | P@10 against IDF | Accepted |
| ------------------------------------------------------ | -------: | -----: | ----: | ----: | ----: | ----: | ----: | ---------------: | -------: |
| Shared identifiers                                     |       50 |  70.0% | 31.6% | 20.4% | 12.2% | 21.6% | 25.4% |       -7.0 ± 2.9 |          |
| IDF                                                    |       50 |  72.0% | 40.4% | 27.4% | 12.6% | 25.6% | 28.8% |                  |          |
| Semantic                                               |       50 |  66.0% | 35.6% | 22.4% | 13.0% | 23.0% | 25.3% |       -5.0 ± 3.8 |          |
| Hybrid                                                 |       50 |  66.0% | 38.0% | 27.0% | 12.7% | 25.2% | 30.0% |       -0.4 ± 3.2 |          |
| LLM agent, gpt-6-luna, c00cb4fd                        |       50 |  60.0% | 35.6% | 24.2% |  9.8% | 20.9% | 23.4% |       -3.2 ± 5.6 |          |
| LLM choosing from IDF's first 20, gpt-6-luna, dd07163c |       50 |  92.0% | 53.2% | 35.0% | 15.1% | 31.7% | 35.1% |       +7.6 ± 2.9 |          |
| LLM agent with reviewers' decisions, not run yet       |        0 |        |       |       |       |       |       |                  |          |
| *Best possible ranking*                                |       50 | 100.0% | 88.4% | 76.4% | 16.5% | 49.1% | 64.4% |      +49.0 ± 7.8 |          |

P@K is the share of the first K suggestions that the known proof cites. R@K is the share of the cited declarations found among the first K. Both are averages over the theorems. The next column gives the difference with IDF on the same theorems, in points, with its 95% margin. When the margin exceeds the difference, the theorems cannot tell the two approaches apart. Below 20 theorems, the column says `too few`. The last one counts what the reviewers accepted.

The LLM that chooses reads IDF's first 20 declarations and picks ten. It shows what a model adds without searching. The agent searches the catalogue itself, in at most ten replies.

Each model, set of instructions and set of decisions gets a row of its own, so a score always names what produced it. The semantic and hybrid rows need `git lfs pull`.

Both LLM scores come from `gpt-6-luna` on 23 December 2026: 416 requests, for $0.52 at most.

- **Choosing helps, and is close to its limit.** Precision at 10 rises on 24 theorems and falls on none. A perfect choice among the same 20 declarations would give 37.0%; among IDF's first 50, it would give 50.0%.
- **Searching does not beat IDF yet.** On 11 theorems the agent never searched: it submitted names from memory, such as `Cubic.roots`, instead of ids of the catalogue, and scored 0. Counting those names would not save it, because the proofs cite only 9 of the 92. On the other 39 theorems it reaches 31.0% against 28.7% for IDF, a difference within the margin (+2.3 ± 5.7).

`evaluate` also lists a trial of `gpt-4o-mini` on three theorems, too few to compare.

## See the errors

Beside each suggestion, the review page shows the model's reason, a quote of the theorem and one of the declaration as evidence, and the result of four rules that need no model:

| Rule | What it catches |
| --- | --- |
| The declaration is among the candidates. | An invented declaration. |
| The theorem holds the first quote, word for word. | False evidence. |
| The declaration holds the second quote, word for word. | False evidence. |
| The declaration comes from the theorem's version of the library. | A twin from the other version, which no proof here cites. |

The rules inform the reviewer and remove nothing. The page shows what the known proof cites only once you have saved, so that the answer does not sway you. It then lists what the model missed.

## Learn from the decisions

Each run is a [workflow with checkpoints](../../docs/architecture.md#run-lifecycle) whose last step waits for a person's approval. Saving a review gives this approval, and adds one line per suggestion to `results/decisions.jsonl`: the decision, your note, your name and your role. Commit this file and `results/runs/` to share them. If the repository is public, give a pseudonym.

`agent-with-decisions` shows the model the decisions on the three most similar theorems. It leaves out theorems of the same family, which could give the answer away. The declarations that people accept although the known proof does not cite them are new labels for the dataset, and the comparison counts them.

## Limits

- The scores measure what one known proof cites. Another proof could use other declarations, so a suggestion that is not cited is not always wrong.
- Mathlib is public, so a model may remember these proofs. The example hides the names of the declarations from it, which does not remove the risk.
- The search matches identifiers only. It ignores meaning.
- The dataset has no held-out theorems. If you tune the instructions against these scores, keep some families aside.
- The provider receives the statements, and the reviewers' notes with `agent-with-decisions`.

## Files

| Path | Contents |
| --- | --- |
| `model.py` | The settings of `.env`, and the placeholder. |
| `agent.py` | The instructions, the tools, the rules, and the workflow that ends in a review. |
| `run.py` | Runs the approaches that need a model. |
| `evaluate.py` | Prints the comparison. |
| `review.py`, `review.html` | The review page. It runs on your machine only. |
