"""Global registry for teacher lm_head weights.

Cached once at checkpoint load time as CPU pinned tensors.
Resolved by the custom loss, which passes explicit weights to the KL primitives.
Supports multi-teacher via distinct tag keys.
"""

from __future__ import annotations

import torch


class TeacherHeadRegistry:
    _weights: dict[str, torch.Tensor] = {}

    @classmethod
    def register(cls, tag: str, weight: torch.Tensor) -> None:
        cls._weights[tag] = weight.to("cpu").pin_memory()

    @classmethod
    def require(cls, tag: str) -> torch.Tensor:
        try:
            return cls._weights[tag]
        except KeyError:
            raise RuntimeError(
                f"Teacher head is not registered for tag {tag!r}; available tags: {sorted(cls._weights)}"
            ) from None

    @classmethod
    def clear(cls) -> None:
        cls._weights.clear()
