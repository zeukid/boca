import json
import re
from dataclasses import dataclass
from typing import Any


REPAIR_INSTRUCTION = (
    "The JSON above is malformed. Fix only the syntax and return valid JSON "
    "— nothing else."
)


def extract_valid_json(output: str) -> str | None:
    candidate = output.strip()
    try:
        json.loads(candidate)
        return candidate
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", output, re.DOTALL)
    if not match:
        return None

    candidate = match.group(0)
    try:
        json.loads(candidate)
        return candidate
    except json.JSONDecodeError:
        return None


@dataclass
class JsonRepairError(Exception):
    agent: str
    attempts: int
    last_output: str

    def __str__(self) -> str:
        return (
            f"{self.agent} agent returned malformed JSON after "
            f"{self.attempts} repair attempts"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "json_repair_failed",
            "agent": self.agent,
            "message": str(self),
            "repair_attempts": self.attempts,
            "last_output": self.last_output[-4000:],
        }
