import shutil
import subprocess
from pathlib import Path

import pytest

from aware.matching.model_api import ModelAPI
from examples.theorem_agent.model import SETTINGS, Placeholder, connect, settings

REPOSITORY = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)


def test_settings_come_from_the_file_then_from_the_environment(tmp_path, monkeypatch):
    file = tmp_path / ".env"
    assert settings(file) == dict.fromkeys(SETTINGS, "")
    file.write_text(
        "\ufeff# MODEL_API_KEY=commented\nMODEL_BASE_URL = https://example.org/v1\n"
        "MODEL_API_KEY='from=file'  # a comment\nOTHER=ignored\n\n",
        encoding="utf8",
    )
    assert settings(file) == {
        "MODEL_BASE_URL": "https://example.org/v1",
        "MODEL_API_KEY": "from=file",
        "AGENT_MODEL": "",
    }
    monkeypatch.setenv("MODEL_API_KEY", "from environment")
    assert settings(file)["MODEL_API_KEY"] == "from environment"


def test_the_placeholder_answers_until_a_model_is_set(tmp_path):
    template = tmp_path / ".env"
    shutil.copy(REPOSITORY / ".env.example", template)
    model, name = connect(settings(template))
    assert isinstance(model, Placeholder) and name == "placeholder"


def test_settings_name_what_is_missing():
    hosted = {"MODEL_BASE_URL": "https://example.org/v1", "MODEL_API_KEY": "", "AGENT_MODEL": ""}
    with pytest.raises(ValueError, match="MODEL_API_KEY and AGENT_MODEL"):
        connect(hosted)
    with pytest.raises(ValueError, match="MODEL_BASE_URL"):
        connect({"MODEL_BASE_URL": "", "MODEL_API_KEY": "secret", "AGENT_MODEL": "m"})
    model, name = connect({**hosted, "MODEL_API_KEY": "secret", "AGENT_MODEL": "m"})
    assert isinstance(model, ModelAPI) and name == "m"
    assert "secret" not in repr(model)
    local = {"MODEL_BASE_URL": "http://127.0.0.1:11434/v1", "MODEL_API_KEY": "", "AGENT_MODEL": "m"}
    assert connect(local)[1] == "m"


@pytest.mark.parametrize("name,ignored", [(".env", True), (".env.example", False)])
def test_git_ignores_the_key(name, ignored):
    git = shutil.which("git")
    if git is None or not (REPOSITORY / ".git").exists():
        pytest.skip("not a Git checkout")
    done = subprocess.run([git, "check-ignore", "-q", name], cwd=REPOSITORY)
    assert done.returncode == (0 if ignored else 1)
