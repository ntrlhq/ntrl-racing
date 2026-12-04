"""Heightmap grids cover the whole world, square or not."""

from __future__ import annotations

import random

from sim.worldgen import MAX_HEIGHT_M, _build_heightmap


def _heightmap(size, *, salt: int = 7, n: int = 33):
    return _build_heightmap(random.Random(salt), size, n, salt)


def _covers(size: tuple[float, float], samples_n: int = 33):
    sx, sy = size
    hm = _heightmap(size, n=samples_n)
    assert len(hm.samples) == hm.nx * hm.ny
    assert hm.origin == (-sx / 2.0, -sy / 2.0)
    # grid must reach the far corner of the map
    assert hm.origin[0] + (hm.nx - 1) * hm.cell_size >= sx / 2.0 - 1e-6
    assert hm.origin[1] + (hm.ny - 1) * hm.cell_size >= sy / 2.0 - 1e-6
    assert max(hm.samples) <= MAX_HEIGHT_M + 1e-6
    return hm


def test_square_world_grid_is_square():
    hm = _covers((60.0, 60.0))
    assert hm.nx == hm.ny


def test_wide_world_gets_more_columns_than_rows():
    hm = _covers((120.0, 60.0))
    assert hm.nx > hm.ny


def test_tall_world_gets_more_rows_than_columns():
    hm = _covers((60.0, 120.0))
    assert hm.ny > hm.nx


def test_cells_stay_square_across_aspect_ratios():
    wide = _heightmap((120.0, 45.0), salt=3, n=33)
    tall = _heightmap((45.0, 120.0), salt=3, n=33)
    assert wide.cell_size == tall.cell_size


def test_heightmap_is_deterministic_per_salt():
    a = _heightmap((80.0, 50.0), salt=11, n=25)
    b = _heightmap((80.0, 50.0), salt=11, n=25)
    assert a.samples == b.samples
