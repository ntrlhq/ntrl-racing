"""Learned Instinct is the only brain for provider=learned."""

from __future__ import annotations

import pytest

from canopy.instinct.factory import create_instinct
from canopy.instinct.learned import LearnedInstinct
from canopy.instinct.placeholder import PlaceholderInstinct


@pytest.mark.asyncio
async def test_factory_learned_is_learned():
    brain = create_instinct({"provider": "learned"})
    assert isinstance(brain, LearnedInstinct)


@pytest.mark.asyncio
async def test_factory_hybrid_alias_is_learned():
    brain = create_instinct({"provider": "hybrid"})
    assert isinstance(brain, LearnedInstinct)


@pytest.mark.asyncio
async def test_factory_placeholder():
    brain = create_instinct({"provider": "placeholder"})
    assert isinstance(brain, PlaceholderInstinct)
