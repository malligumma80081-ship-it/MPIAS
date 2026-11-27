from collections import defaultdict
from typing import Any


class AgentMemory:
    """
    In-memory execution state for the current application process.

    This is not permanent storage and must not contain patient-identifiable
    information.
    """

    def __init__(self):
        self._runs: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def add_result(
        self,
        request_id: str,
        result: dict[str, Any]
    ) -> None:
        self._runs[request_id].append(result)

    def get_results(
        self,
        request_id: str
    ) -> list[dict[str, Any]]:
        return list(self._runs.get(request_id, []))

    def clear(self, request_id: str) -> None:
        self._runs.pop(request_id, None)