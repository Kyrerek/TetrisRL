from typing import Any, Protocol


class ModelProtocol(Protocol):
    def predict(self, observation: Any, env: Any) -> Any:
        ...

    def update(
        self,
        observation: Any,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> None:
        ...
