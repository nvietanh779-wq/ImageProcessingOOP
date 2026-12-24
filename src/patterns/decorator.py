"""Design Pattern 1 - Decorator Pattern for dynamically extending IImageFilter."""

from __future__ import annotations

import logging
import time
from abc import ABC
from typing import List, Optional

from src.model.image_buffer import ImageBuffer
from src.model.interfaces import IImageFilter

logger = logging.getLogger(__name__)


class FilterDecorator(IImageFilter, ABC):
    """Base Decorator implementing IImageFilter and wrapping another IImageFilter.

    Participants in Decorator Pattern:
    - Component: ``IImageFilter``
    - ConcreteComponent: ``GaussianBlurFilter``, ``SobelEdgeFilter``, etc.
    - Decorator: ``FilterDecorator``
    - ConcreteDecorator: ``TimingLoggingFilterDecorator``,
      ``NormalizationFilterDecorator``, ``RegionOfInterestDecorator``
    """

    def __init__(self, wrapped_filter: IImageFilter) -> None:
        if wrapped_filter is None:
            raise ValueError("wrapped_filter cannot be None.")
        self._wrapped_filter: IImageFilter = wrapped_filter

    @property
    def wrapped_filter(self) -> IImageFilter:
        return self._wrapped_filter

    @property
    def name(self) -> str:
        return self._wrapped_filter.name

    def apply(self, image: ImageBuffer) -> ImageBuffer:
        return self._wrapped_filter.apply(image)


class TimingLoggingFilterDecorator(FilterDecorator):
    """ConcreteDecorator: Measures execution time and logs filter invocation."""

    def __init__(
        self,
        wrapped_filter: IImageFilter,
        log_sink: Optional[List[str]] = None,
    ) -> None:
        super().__init__(wrapped_filter)
        self._log_sink = log_sink
        self._last_duration_ms: float = 0.0

    @property
    def last_duration_ms(self) -> float:
        return self._last_duration_ms

    @property
    def name(self) -> str:
        return f"Timed({self._wrapped_filter.name})"

    def apply(self, image: ImageBuffer) -> ImageBuffer:
        start = time.perf_counter()
        result = self._wrapped_filter.apply(image)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._last_duration_ms = elapsed_ms

        msg = (
            f"[{self._wrapped_filter.name}] "
            f"input={image.width}x{image.height}x{image.channels} "
            f"-> output={result.width}x{result.height}x{result.channels} "
            f"in {elapsed_ms:.2f} ms"
        )
        logger.info(msg)
        if self._log_sink is not None:
            self._log_sink.append(msg)
        return result


class NormalizationFilterDecorator(FilterDecorator):
    """ConcreteDecorator: Min-max normalizes the wrapped filter's output to [low, high]."""

    def __init__(
        self,
        wrapped_filter: IImageFilter,
        low: float = 0.0,
        high: float = 255.0,
    ) -> None:
        if high <= low:
            raise ValueError(f"Normalization requires high > low, got [{low}, {high}].")
        super().__init__(wrapped_filter)
        self._low = float(low)
        self._high = float(high)

    @property
    def name(self) -> str:
        return f"Normalized({self._wrapped_filter.name}, [{self._low:.0f},{self._high:.0f}])"

    def apply(self, image: ImageBuffer) -> ImageBuffer:
        filtered = self._wrapped_filter.apply(image)
        return filtered.normalize(self._low, self._high)


class RegionOfInterestDecorator(FilterDecorator):
    """ConcreteDecorator: Applies the wrapped filter only inside a rectangular ROI."""

    def __init__(
        self,
        wrapped_filter: IImageFilter,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("ROI width and height must be positive.")
        super().__init__(wrapped_filter)
        self._roi_x = int(x)
        self._roi_y = int(y)
        self._roi_w = int(width)
        self._roi_h = int(height)

    @property
    def name(self) -> str:
        return (
            f"ROI({self._wrapped_filter.name}, "
            f"x={self._roi_x}, y={self._roi_y}, w={self._roi_w}, h={self._roi_h})"
        )

    def apply(self, image: ImageBuffer) -> ImageBuffer:
        filtered = self._wrapped_filter.apply(image)
        if filtered.channels != image.channels:
            base = image.to_grayscale()
        else:
            base = image.clone()

        x_start = max(0, self._roi_x)
        y_start = max(0, self._roi_y)
        x_end = min(image.width, self._roi_x + self._roi_w)
        y_end = min(image.height, self._roi_y + self._roi_h)

        for py in range(y_start, y_end):
            for px in range(x_start, x_end):
                for c in range(base.channels):
                    base.set_pixel(px, py, filtered.get_pixel(px, py, c), c)
        return base


class ThresholdFilterDecorator(FilterDecorator):
    """ConcreteDecorator (Extensibility Demo): Binarizes filter output using a threshold."""

    def __init__(
        self,
        wrapped_filter: IImageFilter,
        threshold: float = 128.0,
        high_value: float = 255.0,
    ) -> None:
        if not (0.0 <= threshold <= 255.0):
            raise ValueError(f"Threshold must be in [0, 255], got {threshold}.")
        super().__init__(wrapped_filter)
        self._threshold = float(threshold)
        self._high_value = float(high_value)

    @property
    def name(self) -> str:
        return f"Threshold({self._wrapped_filter.name}, t={self._threshold:.1f})"

    def apply(self, image: ImageBuffer) -> ImageBuffer:
        filtered = self._wrapped_filter.apply(image)
        out = ImageBuffer(filtered.width, filtered.height, filtered.channels)
        for y in range(filtered.height):
            for x in range(filtered.width):
                for c in range(filtered.channels):
                    v = filtered.get_pixel(x, y, c)
                    out.set_pixel(x, y, self._high_value if v >= self._threshold else 0.0, c)
        return out

