"""Versioned JSON prompt composition without expression evaluation."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from aware.execution import Executor, Session, digest, encode


@dataclass(frozen=True)
class PromptDefinition:
    """Immutable snapshot of messages, typed variables and named fragments."""

    source: str

    @classmethod
    def freeze(cls, definition: dict[str, Any]) -> "PromptDefinition":
        """Detach a definition from mutable caller data."""
        if (
            not isinstance(definition, dict)
            or not isinstance(definition.get("revision"), str)
            or not definition["revision"].strip()
            or not isinstance(definition.get("messages"), list)
            or not definition["messages"]
        ):
            raise ValueError("Missing revision or messages")
        return cls(encode(definition))


@dataclass(frozen=True)
class RenderedPrompt:
    """Exact messages and output schema."""

    messages: str
    schema: str


@dataclass(frozen=True)
class ModelInvocationIdentity:
    """Model, revision and canonical generation options alongside the rendered prompt."""

    prompt: RenderedPrompt
    provider: str
    model: str
    revision: str
    parameters: str

    @property
    def fingerprint(self) -> str:
        """Identify the exact request."""
        return digest(
            [
                vars(self.prompt),
                self.provider,
                self.model,
                self.revision,
                json.loads(self.parameters),
            ]
        )


def render_prompt(definition: PromptDefinition, values: dict[str, Any]) -> RenderedPrompt:
    """Resolve literal strings, variable segments and fragment references."""
    doc = json.loads(definition.source)
    types = {"string": str, "integer": int, "boolean": bool, "array": list, "object": dict}
    declared = doc.get("variables", {})
    if (
        not isinstance(declared, dict)
        or declared.keys() != values.keys()
        or any(
            not isinstance(t, str) or type(values[k]) is not types.get(t)
            for k, t in declared.items()
        )
    ):
        raise ValueError("Invalid prompt variables")
    fragments = doc.get("fragments", {})

    if not isinstance(fragments, dict):
        raise ValueError("Invalid prompt fragments")

    def render(parts: Any, path: tuple[str, ...]) -> str:
        if not isinstance(parts, list):
            raise ValueError("Expected ordered prompt segments")
        result = []
        for part in parts:
            if isinstance(part, str):
                result.append(part)
            elif (
                isinstance(part, dict)
                and set(part) == {"variable"}
                and isinstance(part["variable"], str)
                and part["variable"] in values
            ):
                value = values[part["variable"]]
                result.append(value if isinstance(value, str) else encode(value))
            elif (
                isinstance(part, dict)
                and set(part) == {"fragment"}
                and isinstance(part["fragment"], str)
                and part["fragment"] in fragments
            ):
                name = part["fragment"]
                if name in path:
                    raise ValueError("Cyclic prompt")
                result.append(render(fragments[name], (*path, name)))
            else:
                raise ValueError("Invalid prompt segment")
        return "".join(result)

    for name, parts in fragments.items():
        render(parts, (name,))
    messages = []
    for msg in doc["messages"]:
        if (
            not isinstance(msg, dict)
            or "parts" not in msg
            or msg.get("role") not in ("system", "assistant", "user", "tool")
        ):
            raise ValueError("Invalid role")
        messages.append({"role": msg["role"], "content": render(msg["parts"], ())})
    return RenderedPrompt(encode(messages), encode(doc.get("schema")))


def generate_prompt(
    session: Session,
    location: str,
    request: ModelInvocationIdentity,
    execute: Executor,
    values: dict[str, Any],
    check: Callable[[RenderedPrompt], object] | None = None,
) -> RenderedPrompt:
    """Persist a generated definition before interpreting its declarative segments.

    The executor returns a definition object. Only the caller supplies bindings.

    AWARE doesn't check that `schema` is a valid JSON Schema, nor what the messages ask. To refuse
    a definition before it is published, pass a `check` that raises, such as a full validator.
    """

    def validate(raw: Any) -> str:
        definition = PromptDefinition.freeze(raw)
        rendered = render_prompt(definition, values)
        if check:
            check(rendered)
        return definition.source

    source = session.perform(
        location,
        {
            "identity": request.fingerprint,
            "messages": json.loads(request.prompt.messages),
            "schema": json.loads(request.prompt.schema),
            "model": request.model,
            "parameters": json.loads(request.parameters),
            "provider": request.provider,
            "revision": request.revision,
        },
        execute,
        validate,
        model=True,
    )
    return render_prompt(PromptDefinition(source), values)
