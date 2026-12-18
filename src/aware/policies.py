"""Rules that decide whether a tool may run."""

from __future__ import annotations

from enum import StrEnum


class ActionPolicy(StrEnum):
    """What the runner does before it runs a tool.

    Without a policy, a tool with an external effect is forbidden and any other tool is
    automatic.

    Attributes:
        AUTOMATIC: Run the tool without asking.
        APPROVAL: Stop until the caller approves the action.
        FORBIDDEN: Never run the tool.
    """

    AUTOMATIC = "automatic"
    APPROVAL = "approval"
    FORBIDDEN = "forbidden"
