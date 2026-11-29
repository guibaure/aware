from __future__ import annotations

from enum import Enum


class ActionPolicy(str, Enum):
    AUTOMATIC = "automatic"
    APPROVAL = "approval"
    FORBIDDEN = "forbidden"
