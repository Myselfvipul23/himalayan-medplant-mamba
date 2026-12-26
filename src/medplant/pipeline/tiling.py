from __future__ import annotations


def _axis(n: int, tile: int, stride: int) -> list[int]:
    if n <= tile:
        return [0]
    xs = list(range(0, n - tile + 1, stride))
    if xs[-1] != n - tile:
        xs.append(n - tile)
    return xs


def tile_coords(width: int, height: int, tile: int = 640, overlap: float = 0.25) -> list[tuple[int, int]]:
    """Top-left corners of overlapping square tiles that fully cover a large drone frame."""
    stride = max(1, int(tile * (1 - overlap)))
    return [(x, y) for y in _axis(height, tile, stride) for x in _axis(width, tile, stride)]
