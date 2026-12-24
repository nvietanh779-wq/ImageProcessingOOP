"""Module 1.0 - Core ImageBuffer encapsulating pixel matrix and image metadata."""

from __future__ import annotations

from typing import Iterable, List, Optional


class ImageBuffer:
    """Encapsulates a 2D multi-channel digital image buffer.

    Applies OOP Encapsulation & Single Responsibility Principle (SRP):
    - Internal pixel storage ``_data`` is private and validated on access.
    - Dimensions and channel counts are read-only properties.
    - Operations return new ``ImageBuffer`` instances (immutable-friendly)
      or mutate safely via validated setters.
    """

    def __init__(
        self,
        width: int,
        height: int,
        channels: int = 1,
        fill_value: float = 0.0,
        data: Optional[List[List[List[float]]]] = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Image dimensions must be positive, got {width}x{height}.")
        if channels not in (1, 3, 4):
            raise ValueError(f"Supported channels are 1, 3, or 4; got {channels}.")

        self._width: int = int(width)
        self._height: int = int(height)
        self._channels: int = int(channels)

        if data is not None:
            if len(data) != self._height or any(len(row) != self._width for row in data):
                raise ValueError("Provided data dimensions do not match width x height.")
            for row in data:
                for px in row:
                    if len(px) != self._channels:
                        raise ValueError("Pixel channel count does not match image channels.")
            self._data: List[List[List[float]]] = [
                [[float(v) for v in px] for px in row] for row in data
            ]
        else:
            val = float(fill_value)
            self._data = [
                [[val for _ in range(self._channels)] for _ in range(self._width)]
                for _ in range(self._height)
            ]

    @property
    def width(self) -> int:
        """Image width in pixels."""
        return self._width

    @property
    def height(self) -> int:
        """Image height in pixels."""
        return self._height

    @property
    def channels(self) -> int:
        """Number of color channels (1=Grayscale, 3=RGB, 4=RGBA)."""
        return self._channels

    def _validate_coords(self, x: int, y: int, channel: int = 0) -> None:
        if not (0 <= x < self._width and 0 <= y < self._height):
            raise IndexError(
                f"Pixel coordinate ({x}, {y}) out of bounds for {self._width}x{self._height}."
            )
        if not (0 <= channel < self._channels):
            raise IndexError(
                f"Channel {channel} out of bounds for {self._channels}-channel image."
            )

    def get_pixel(self, x: int, y: int, channel: int = 0) -> float:
        """Return pixel intensity at (x, y, channel)."""
        self._validate_coords(x, y, channel)
        return self._data[y][x][channel]

    def set_pixel(self, x: int, y: int, value: float, channel: int = 0) -> None:
        """Set pixel intensity at (x, y, channel)."""
        self._validate_coords(x, y, channel)
        self._data[y][x][channel] = float(value)

    def get_pixel_clamped(self, x: int, y: int, channel: int = 0) -> float:
        """Return pixel intensity with coordinates clamped to image borders."""
        if not (0 <= channel < self._channels):
            raise IndexError(f"Channel {channel} out of bounds.")
        cx = min(max(x, 0), self._width - 1)
        cy = min(max(y, 0), self._height - 1)
        return self._data[cy][cx][channel]

    def clone(self) -> ImageBuffer:
        """Return a deep copy of this ImageBuffer."""
        return ImageBuffer(
            width=self._width,
            height=self._height,
            channels=self._channels,
            data=self._data,
        )

    def to_grayscale(self) -> ImageBuffer:
        """Convert image to single-channel grayscale using luminance weights."""
        if self._channels == 1:
            return self.clone()

        gray = ImageBuffer(self._width, self._height, channels=1)
        for y in range(self._height):
            for x in range(self._width):
                r, g, b = self._data[y][x][0], self._data[y][x][1], self._data[y][x][2]
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                gray.set_pixel(x, y, lum, 0)
        return gray

    def clamp(self, min_val: float = 0.0, max_val: float = 255.0) -> ImageBuffer:
        """Return a new ImageBuffer with all pixel values clamped to [min_val, max_val]."""
        result = self.clone()
        for y in range(self._height):
            for x in range(self._width):
                for c in range(self._channels):
                    v = result._data[y][x][c]
                    if v < min_val:
                        result._data[y][x][c] = float(min_val)
                    elif v > max_val:
                        result._data[y][x][c] = float(max_val)
        return result

    def normalize(self, low: float = 0.0, high: float = 255.0) -> ImageBuffer:
        """Min-max normalize pixel intensities per buffer into [low, high]."""
        min_p, max_p = self.min_max()
        result = self.clone()
        span = max_p - min_p
        if span == 0.0:
            return ImageBuffer(self._width, self._height, self._channels, fill_value=low)
        scale = (high - low) / span
        for y in range(self._height):
            for x in range(self._width):
                for c in range(self._channels):
                    result._data[y][x][c] = low + (result._data[y][x][c] - min_p) * scale
        return result

    def min_max(self) -> tuple[float, float]:
        """Return (min_intensity, max_intensity) across all pixels and channels."""
        min_v = float("inf")
        max_v = float("-inf")
        for row in self._data:
            for px in row:
                for v in px:
                    if v < min_v:
                        min_v = v
                    if v > max_v:
                        max_v = v
        return min_v, max_v

    def to_2d_matrix(self, channel: int = 0) -> List[List[float]]:
        """Export a single channel as a defensive 2D float matrix [y][x]."""
        if not (0 <= channel < self._channels):
            raise IndexError(f"Channel {channel} out of bounds.")
        return [[self._data[y][x][channel] for x in range(self._width)] for y in range(self._height)]

    @classmethod
    def from_2d_matrix(cls, matrix: Iterable[Iterable[float]]) -> ImageBuffer:
        """Construct a 1-channel ImageBuffer from a 2D numeric matrix [y][x]."""
        rows = [list(r) for r in matrix]
        if not rows or not rows[0]:
            raise ValueError("Matrix cannot be empty.")
        height = len(rows)
        width = len(rows[0])
        if any(len(r) != width for r in rows):
            raise ValueError("All rows in matrix must have equal length.")
        data = [[[float(v)] for v in r] for r in rows]
        return cls(width=width, height=height, channels=1, data=data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ImageBuffer):
            return NotImplemented
        return (
            self._width == other._width
            and self._height == other._height
            and self._channels == other._channels
            and self._data == other._data
        )

    def __repr__(self) -> str:
        return f"ImageBuffer(width={self._width}, height={self._height}, channels={self._channels})"
