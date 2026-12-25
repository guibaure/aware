"""The chat model that the agent asks.

To plug one in, copy `.env.example` to `.env` at the root of the repository and fill it in.
Until then a placeholder answers, so the whole example runs offline and for free.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from aware.config import read_env
from aware.matching.model_api import ModelAPI
from examples.math_results_pilot.pilot import symbols

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
SETTINGS = ("MODEL_BASE_URL", "MODEL_API_KEY", "AGENT_MODEL")
PLACEHOLDER = "placeholder"


class ChatModel(Protocol):
    def chat(
        self, model: str, messages: Sequence[Mapping[str, object]], **options: object
    ) -> dict[str, Any]: ...


class Placeholder:
    """Searches once with the whole theorem, then submits the first ten declarations it gets."""

    def chat(
        self, model: str, messages: Sequence[Mapping[str, object]], **options: object
    ) -> dict[str, Any]:
        theorem = json.loads(str(messages[1]["content"]))["theorem"]
        given = json.loads(str(messages[-1]["content"]))
        if given.get("role") == "critic":
            return {"choices": [{"message": {"content": json.dumps({"objections": []})}}]}
        shown = given.get("candidates") or given.get("results")
        reply = (
            {"submit": [_suggestion(theorem, row) for row in shown[:10]]}
            if shown
            else {"search": theorem}
        )
        content = json.dumps(reply, ensure_ascii=False)
        return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def _suggestion(theorem: str, row: Mapping[str, str]) -> dict[str, str]:
    shared = sorted(symbols(theorem) & symbols(row["type"]), key=lambda s: (-len(s), s))[:3]
    quote = shared[0] if shared else ""
    return {
        "id": row["id"],
        "reason": f"Placeholder, not a model: both texts mention {', '.join(shared)}.",
        "theorem_quote": quote,
        "declaration_quote": quote,
    }


def settings(file: Path = ENV_FILE) -> dict[str, str]:
    """Read the settings from the environment, or else from the file."""
    found = read_env(file)
    return {name: os.environ.get(name, found.get(name, "")).strip() for name in SETTINGS}


def connect(chosen: Mapping[str, str], *, timeout: int = 600) -> tuple[ChatModel, str]:
    """Return the model that the settings name, or the placeholder when they are all empty."""
    if not any(chosen.values()):
        return Placeholder(), PLACEHOLDER
    local = urlsplit(chosen["MODEL_BASE_URL"]).hostname in {"localhost", "127.0.0.1", "::1"}
    missing = [
        name for name in SETTINGS if not chosen[name] and not (local and name == "MODEL_API_KEY")
    ]
    if missing:
        raise ValueError(f"Set {' and '.join(missing)} in {ENV_FILE}")
    client = ModelAPI(chosen["MODEL_BASE_URL"], chosen["MODEL_API_KEY"], timeout=timeout)
    return client, chosen["AGENT_MODEL"]
