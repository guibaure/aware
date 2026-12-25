"""An objective for the tests that only need one to exist."""

from aware.objectives import ObjectiveSpec

RULES = {"has-output-v1": lambda output, observations: output is not None}
OBJECTIVE = ObjectiveSpec("test-v1", {"has_output": "has-output-v1"})
