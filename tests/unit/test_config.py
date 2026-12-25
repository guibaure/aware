"""Where each execution setting comes from, and which source wins."""

import pytest

from aware.config import DEFAULTS, resolve

# One value per source, from the strongest to the weakest.
VALUES = {
    "max_model_calls": (0, 5, 6),
    "critic_model": ("strong", "medium", "small"),
    "arbiter": ("model", "off", "model"),
    "approval_policy": ("forbidden", "automatic", "manual"),
    "uncertain_policy": ("reconcile", "retry", "pause"),
    "execution": ("remote", "distributed-local", "embedded"),
}
SOURCES = "cli", "environment", ".env", "default"


@pytest.mark.parametrize("name", VALUES)
@pytest.mark.parametrize("position", range(4))
def test_the_strongest_source_wins_and_is_recorded(tmp_path, name, position):
    key, source = "AWARE_" + name.upper(), SOURCES[position]
    cli, environment, local = VALUES[name]
    file = tmp_path / ".env"
    file.write_text(f"{key}={local}" if position <= 2 else "")
    values, origins = resolve(
        {name: cli} if position == 0 else {}, {key: str(environment)} if position <= 1 else {}, file
    )
    assert values[name] == (cli, environment, local, DEFAULTS[name])[position]
    assert origins == {**dict.fromkeys(DEFAULTS, "default"), name: source}


@pytest.mark.parametrize("name", ["approval_policy", "arbiter", "execution", "uncertain_policy"])
def test_an_unknown_mode_is_refused_without_being_shown(tmp_path, name):
    with pytest.raises(ValueError, match="AWARE_" + name.upper()) as error:
        resolve({}, {"AWARE_" + name.upper(): "private-key"}, tmp_path / ".env")
    assert "private-key" not in str(error.value)
