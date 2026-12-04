"""InstinctProvider protocol."""

from __future__ import annotations

from typing import Protocol

from canopy.types import InstinctInput, InstinctOutput


class InstinctProvider(Protocol):
    async def init(self, config: dict) -> None: ...

    async def infer(self, input: InstinctInput) -> InstinctOutput: ...

    async def destroy(self) -> None: ...
