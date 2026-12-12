from __future__ import annotations

from enum import StrEnum


class ActionPolicy(StrEnum):
    AUTOMATIC = "automatic"
    APPROVAL = "approval"
    FORBIDDEN = "forbidden"
