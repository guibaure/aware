"""Run the pilot with durable operation boundaries."""

import json
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from aware.agents import BudgetGrant, DelegationSpec, child_session, delegate, finish, join
from aware.execution import (
    ExecutionManifest,
    Executor,
    Journal,
    OperationContext,
    OperationResult,
    Session,
    digest,
    encode,
)
from aware.prompts import PromptDefinition, render_prompt
from aware.remote import remote_workers
from aware.service import local_worker, ownership
from examples.math_results_pilot.pilot import DATA, Pilot, load_pilot
from examples.theorem_agent.agent import SHORT, Series, State, agent_tools, find, shown
from examples.theorem_agent.model import Placeholder, connect, settings


def exact_messages(messages: Any) -> Any:
    definition = PromptDefinition.freeze(
        {
            "revision": "pilot-v1",
            "messages": [{"role": m["role"], "parts": [m["content"]]} for m in messages],
        }
    )
    rendered = json.loads(render_prompt(definition, {}).messages)
    if rendered != messages:
        raise ValueError("Unsupported message structure")
    return rendered


def single(
    pilot: Pilot, problem: str, series: Series, session: Session, executor: Executor
) -> State:
    state = series.start_state(pilot, problem)
    step = 0

    class Recorded:
        def chat(self, model: str, messages: Any, **options: object) -> Any:
            job = {
                "model": model,
                "messages": exact_messages(messages),
                "max_completion_tokens": session.settings["max_completion_tokens"],
            }
            return session.perform(f"{step}/chat", job, executor, lambda raw: raw, model=True)

    tools = agent_tools(pilot, Recorded(), series.model)
    while state["suggestions"] is None:
        tool = state["call"]["tool"] if state["call"] else "ask_model"
        if tool == "ask_model":
            state = tools[tool].run(state, str(step))
        else:

            def apply(op: OperationContext, name: str = tool) -> OperationResult:
                return OperationResult(tools[name].run(op.inputs, op.attempt), {})

            state = session.perform(f"{step}/{tool}", state, apply, lambda output: output)
        step += 1
    return state


def role(
    parent: Session,
    name: str,
    inputs: Any,
    execute: Executor,
    validate: Any,
    *,
    model: bool = False,
) -> Any:
    spec = DelegationSpec(
        name + "-v1",
        inputs,
        ("model",) if model else ("local",),
        BudgetGrant(
            min(parent.settings["max_attempts"], parent.settings["max_model_calls"]) if model else 0
        ),
    )
    (key,) = delegate(parent, name, (spec,))
    result = join(parent, name)
    if result is None:
        child = child_session(parent, key)
        child.retry_pending = parent.retry_pending
        output = child.perform(name, child.settings["context"], execute, validate, model=model)
        finish(child, output)
        result = join(parent, name)
    if result is None:
        raise RuntimeError("Missing child")
    return result.children[0].output


def team(pilot: Pilot, problem: str, session: Session, executor: Executor) -> State:
    theorem = pilot.problems[problem]["query"]["formal_statement"]

    def research(op: OperationContext) -> OperationResult:
        ids = find(pilot, problem, op.inputs, True, 50)
        return OperationResult(
            [
                {**r, "source": pilot.results[r["id"]]["source_id"]}
                for r in shown(pilot, ids, SHORT)
            ],
            {},
        )

    pool = role(session, "researcher", theorem, research, lambda rows: rows)

    def model_for(role_name: str) -> str:
        selected = session.settings[role_name + "_model"]
        return str(
            session.settings["model"]
            if selected == "inherit" or session.settings["simulation"]
            else selected
        )

    series = Series("rerank-50", model_for("ranker"))
    state = series.start_state(pilot, problem)
    state["messages"][1]["content"] = json.dumps(
        {"theorem": theorem, "candidates": pool, "replies_left": 10}, ensure_ascii=False
    )

    def rank(raw: Any) -> State:
        class Replay:
            def chat(self, model: str, messages: Any, **options: object) -> Any:
                return raw

        tools = agent_tools(pilot, Replay(), series.model)
        answer = tools["ask_model"].run(state, "ranker")
        if not answer["call"]:
            raise ValueError("Invalid ranker reply")
        result = tools["submit"].run(answer, "ranker")
        if result["suggestions"] is None:
            raise ValueError("Invalid selection")
        return result

    ranked: State = role(
        session,
        "ranker",
        {
            "model": series.model,
            "messages": exact_messages(state["messages"]),
            "max_completion_tokens": session.settings["max_completion_tokens"],
        },
        executor,
        rank,
        model=True,
    )

    def critique(op: OperationContext) -> OperationResult:
        return OperationResult(
            [
                {
                    "id": s["id"],
                    "objections": [k for k, v in s["checks"].items() if not v],
                    "evidence": s["declaration_quote"],
                }
                for s in op.inputs
                if not all(s["checks"].values())
            ],
            {},
        )

    objections = role(session, "critic", ranked["suggestions"], critique, lambda x: x)
    ranked["resolution"] = {
        "disputed": objections,
        "retained": [s["id"] for s in ranked["suggestions"] if all(s["checks"].values())],
        "status": "unresolved" if objections else "resolved",
    }
    resolution = ranked["resolution"]
    if session.settings["arbiter"] == "model" and objections:
        advice: list[str] = []
        for turn in range(session.settings["arbitration"]):
            job = {
                "model": model_for("arbiter"),
                "max_completion_tokens": session.settings["max_completion_tokens"],
                "messages": [
                    {"role": "system", "content": "Assess the objections. Give advice only."},
                    {
                        "role": "user",
                        "content": encode(
                            {"theorem": theorem, "objections": objections, "prior": advice}
                        ),
                    },
                ],
            }
            advice.append(
                role(
                    session,
                    f"arbiter-{turn}",
                    job,
                    executor,
                    lambda raw: raw["choices"][0]["message"]["content"],
                    model=True,
                )
            )
        resolution["advice"] = advice
    if session.settings["supervisor"] == "audit":

        def audit(op: OperationContext) -> OperationResult:
            ids = [*op.inputs["retained"], *(r["id"] for r in op.inputs["disputed"])]
            if len(set(ids)) != len(ids) or set(ids) != {s["id"] for s in ranked["suggestions"]}:
                raise ValueError("Incomplete resolution")
            return OperationResult({"review_required": bool(op.inputs["disputed"])}, {})

        resolution["audit"] = role(session, "supervisor", resolution, audit, lambda x: x)
    return ranked


def run(
    options: dict[str, Any],
    origins: dict[str, str],
    approaches: list[str],
    limit: int | None,
    offline: bool,
    review: str,
    repetition: str,
    retry: bool = False,
) -> None:
    chosen = settings() if not offline else {}
    if chosen and origins["model"] != "default":
        chosen["AGENT_MODEL"] = options["model"]
    model, name = (Placeholder(), "placeholder") if offline else connect(chosen)
    options = {
        **options,
        "model": name,
        "provider": digest(chosen.get("MODEL_BASE_URL", "")),
        "review": review,
        "repetition": repetition,
        "simulation": isinstance(model, Placeholder),
    }
    root = Path(options["state_dir"])
    root.mkdir(parents=True, exist_ok=True)
    journal = Journal(root / "operations.sqlite3")
    pilot = load_pilot(DATA)

    def embedded(op: OperationContext) -> OperationResult:
        raw = model.chat(**op.inputs)
        return OperationResult(raw, raw.get("usage", {}))

    transport: AbstractContextManager[Executor] = (
        local_worker(model, options["timeout"], options["parallelism"])
        if options["execution"] == "distributed-local"
        else nullcontext(embedded)
    )
    if options["execution"] == "remote":
        transport = remote_workers(options["timeout"], options["parallelism"])
    with ownership(root), transport as execute:
        for approach in approaches:
            series = Series(approach, name)
            definition = digest([approach, series.version, pilot.manifest, "pilot-v1"])
            manifest = ExecutionManifest(definition, options, origins)
            label = f"{approach}-{digest(vars(manifest))[:16]}"
            directory = root / ("placeholder" if options["simulation"] else "model") / "runs"
            directory.mkdir(parents=True, exist_ok=True)
            file = directory / f"{label}.jsonl"
            rows: list[str] = []
            from examples.theorem_agent.evaluate import held_out

            held = held_out(pilot)
            for problem in sorted(pilot.problems, key=lambda q: q in held):
                key = f"{label}:{problem}"
                with journal.transaction() as db:
                    saved = db.execute(
                        "select output from operations where run=? and location='export'",
                        (key,),
                    ).fetchone()
                if saved and saved[0]:
                    rows.append(saved[0])
                    continue
                if limit is not None and len(rows) >= limit:
                    continue
                session = journal.open(key, manifest)
                session.retry_pending = retry
                state = (
                    team(pilot, problem, session, execute)
                    if approach == "team"
                    else single(pilot, problem, series, session, execute)
                )
                row: State = {
                    "run_id": key,
                    "problem_id": problem,
                    "model": name,
                    "version": label.split("-")[-1],
                    "approach": approach,
                    "simulation": options["simulation"],
                    "review": review,
                    **{
                        k: state[k]
                        for k in ("suggestions", "searches", "usage", "resolution")
                        if k in state
                    },
                }
                output = session.perform(
                    "export", row, lambda op: OperationResult(op.inputs, {}), lambda x: x
                )
                rows.append(encode(output))
                print(key, len(row["suggestions"]), "suggestions")
            temp = file.with_suffix(".tmp")
            temp.write_text("".join(line + "\n" for line in rows), encoding="utf8")
            temp.replace(file)
            print(file)
