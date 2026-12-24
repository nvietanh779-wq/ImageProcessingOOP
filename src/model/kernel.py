"""Module 1.0 - Kernel and StructuringElement abstractions."""

from __future__ import annotations

from typing import Iterable, List


class Kernel:
    """Encapsulates a 2D convolution kernel matrix with odd dimensions."""

    def __init__(self, weights: Iterable[Iterable[float]]) -> None:
        rows = [[float(v) for v in row] for row in weights]
        if not rows or not rows[0]:
            raise ValueError("Kernel weights cannot be empty.")
        height = len(rows)
        width = len(rows[0])
        if any(len(r) != width for r in rows):
            raise ValueError("Kernel rows must all have the same length.")
        if width % 2 == 0 or height % 2 == 0:
            raise ValueError(f"Kernel dimensions must be odd, got {width}x{height}.")

        self._weights: List[List[float]] = rows
        self._width: int = width
        self._height: int = height

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def radius_x(self) -> int:
        return self._width // 2

    @property
    def radius_y(self) -> int:
        return self._height // 2

    def get(self, ky: int, kx: int) -> float:
        """Return kernel weight at (ky, kx)."""
        return self._weights[ky][kx]

    def normalized(self) -> Kernel:
        """Return a new Kernel whose weights sum to 1.0 (if sum != 0)."""
        total = sum(sum(row) for row in self._weights)
        if total == 0.0:
            return Kernel(self._weights)
        return Kernel([[v / total for v in row] for row in self._weights])

    def to_matrix(self) -> List[List[float]]:
        return [list(row) for row in self._weights]


class StructuringElement:
    """Binary structuring element used by morphological operators."""

    def __init__(self, mask: Iterable[Iterable[int]]) -> None:
        rows = [[1 if v else 0 for v in row] for row in mask]
        if not rows or not rows[0]:
            raise ValueError("Structuring element mask cannot be empty.")
        height = len(rows)
        width = len(rows[0])
        if any(len(r) != width for r in rows):
            raise ValueError("All rows in structuring element must have equal length.")
        if width % 2 == 0 or height % 2 == 0:
            raise ValueError(f"Structuring element dimensions must be odd, got {width}x{height}.")

        self._mask: List[List[int]] = rows
        self._width: int = width
        self._height: int = height

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def radius_x(self) -> int:
        return self._width // 2

    @property
    def radius_y(self) -> int:
        return self._height // 2

    def active_offsets(self) -> List[tuple[int, int]]:
        """Return (dx, dy) offsets relative to center where mask == 1."""
        offsets: List[tuple[int, int]] = []
        rx, ry = self.radius_x, self.radius_y
        for ky in range(self._height):
            for kx in range(self._width):
                if self._mask[ky][kx] == 1:
                    offsets.append((kx - rx, ky - ry))
        return offsets

    @classmethod
    def square(cls, size: int = 3) -> StructuringElement:
        """Create a size x size all-ones square structuring element."""
        if size <= 0 or size % 2 == 0:
            raise ValueError("Size must be a positive odd integer.")
        return cls([[1 for _ in range(size)] for _ in range(size)])

    @classmethod
    def cross(cls, size: int = 3) -> StructuringElement:
        """Create a plus-shaped (+) structuring element."""
        if size <= 0 or size % 2 == 0:
            raise ValueError("Size must be a positive odd integer.")
        mid = size // 2
        mask = [[1 if (x == mid or y == mid) else 0 for x in range(size)] for y in range(size)]
        return cls(mask)
