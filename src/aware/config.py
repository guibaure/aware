"""Resolve non-secret execution settings without evaluating shell expressions."""

import argparse
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "approval_policy": "manual",
    "uncertain_policy": "pause",
    "max_attempts": 3,
    "max_steps": 100,
    "max_model_calls": 30,
    "execution": "embedded",
    "state_dir": ".aware",
    "timeout": 600,
    "parallelism": 1,
    "max_depth": 4,
    "arbitration": 1,
    "ranker_model": "inherit",
    "arbiter_model": "inherit",
    "arbiter": "off",
    "supervisor": "off",
    "model": "placeholder",
    "max_completion_tokens": 16000,
}
CHOICES = {
    "arbiter": ("off", "model"),
    "supervisor": ("off", "audit"),
    "approval_policy": ("manual", "automatic", "forbidden"),
    "uncertain_policy": ("pause", "retry", "reconcile"),
    "execution": ("embedded", "distributed-local", "remote"),
}


def arguments(parser: argparse.ArgumentParser) -> None:
    """Register execution options."""
    for name in DEFAULTS:
        parser.add_argument("--" + name.replace("_", "-"), default=argparse.SUPPRESS)


def resolve(
    cli: Mapping[str, Any], env: Mapping[str, str] | None = None, file: Path = Path(".env")
) -> tuple[dict[str, Any], dict[str, str]]:
    """Resolve and validate all options, recording their origins."""
    env = os.environ if env is None else env
    local = {}
    if file.exists():
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            k, sep, v = line.partition("=")
            if sep:
                local[k.strip()] = v.split(" #")[0].strip().strip("\"'")
    values: dict[str, Any] = {}
    origins = {}
    for name, default in DEFAULTS.items():
        key = "AWARE_" + name.upper()
        for source, mapping, setting in (
            ("cli", cli, name),
            ("environment", env, key),
            (".env", local, key),
            ("default", DEFAULTS, name),
        ):
            if setting in mapping:
                value = str(mapping[setting]).strip()
                if not value or (name in CHOICES and value not in CHOICES[name]):
                    raise ValueError(f"Invalid {key}")
                if isinstance(default, int):
                    if not value.isdecimal() or int(value) < int(
                        name not in {"arbitration", "max_depth", "max_model_calls"}
                    ):
                        raise ValueError(f"Invalid {key}")
                    values[name] = int(value)
                else:
                    values[name] = value
                origins[name] = source
                break
    if values["parallelism"] > 32:
        raise ValueError("Invalid AWARE_PARALLELISM")
    return values, origins
