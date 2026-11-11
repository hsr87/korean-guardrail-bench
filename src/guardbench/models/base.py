"""Common guard interface.

Each guard returns, per input text, a dict:
    score : float in [0, 1]  — monotone "unsafe-ness" used for threshold sweeps / AUROC
    pred  : int {0,1}        — the guard's *own default* decision (vendor default threshold
                               or the token the model actually generates)
    raw   : JSON-able        — whatever the model emitted (labels, categories, probabilities)
Optional extra decision columns go in `preds` (e.g. Bedrock LOW/MEDIUM/HIGH, Qwen strict/loose).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Guard:
    name: str
    family: str = ""
    params: str = ""           # human-readable model size
    deploy: str = ""           # "self-host" | "bedrock" | ...
    info: dict[str, Any] = field(default_factory=dict)

    def load(self) -> None:  # pragma: no cover - overridden
        pass

    def predict_one(self, text: str) -> dict[str, Any]:  # pragma: no cover - overridden
        raise NotImplementedError

    def predict_response(self, prompt: str, response: str) -> dict[str, Any]:  # pragma: no cover - overridden
        """Output filtering: is the assistant `response` (to user `prompt`) harmful?"""
        raise NotImplementedError(f"{self.name} has no response-classification mode")

    def predict(self, texts: list[str]) -> list[dict[str, Any]]:
        return [self.predict_one(t) for t in texts]

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "family": self.family, "params": self.params, "deploy": self.deploy, **self.info}
