"""Module 1.0 & 1.1 - MorphologicalOperator base class and Erosion/Dilation/Opening/Closing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from src.model.image_buffer import ImageBuffer
from src.model.interfaces import BorderMode, IImageFilter
from src.model.kernel import StructuringElement


class MorphologicalOperator(IImageFilter, ABC):
    """Module 1.0: Abstract base class for mathematical morphology operators.

    Uses ``StructuringElement`` (Association) and Template Method pattern:
    subclasses in Module 1.1 override ``_reduce_neighborhood`` (Erosion/Dilation)
    or ``apply`` (Opening/Closing).
    """

    def __init__(
        self,
        structuring_element: Optional[StructuringElement] = None,
        border_mode: BorderMode = BorderMode.CLAMP,
    ) -> None:
        self._se = structuring_element or StructuringElement.square(3)
        self._border_mode = border_mode

    @property
    def structuring_element(self) -> StructuringElement:
        return self._se

    def _sample_pixel(self, image: ImageBuffer, x: int, y: int, channel: int) -> float:
        if 0 <= x < image.width and 0 <= y < image.height:
            return image.get_pixel(x, y, channel)
        if self._border_mode == BorderMode.ZERO:
            return 0.0
        return image.get_pixel_clamped(x, y, channel)

    @abstractmethod
    def _reduce_neighborhood(self, values: List[float]) -> float:
        """Compute output pixel intensity from neighborhood values."""

    def apply(self, image: ImageBuffer) -> ImageBuffer:
        """Apply morphological reduction over active structuring element offsets."""
        offsets = self._se.active_offsets()
        output = ImageBuffer(image.width, image.height, image.channels)

        for c in range(image.channels):
            for y in range(image.height):
                for x in range(image.width):
                    neighborhood = [self._sample_pixel(image, x + dx, y + dy, c) for dx, dy in offsets]
                    output.set_pixel(x, y, self._reduce_neighborhood(neighborhood), c)

        return output


class ErosionFilter(MorphologicalOperator):
    """Module 1.1: Morphological Erosion (local minimum under structuring element)."""

    @property
    def name(self) -> str:
        return f"Erosion({self._se.width}x{self._se.height})"

    def _reduce_neighborhood(self, values: List[float]) -> float:
        return min(values)


class DilationFilter(MorphologicalOperator):
    """Module 1.1: Morphological Dilation (local maximum under structuring element)."""

    @property
    def name(self) -> str:
        return f"Dilation({self._se.width}x{self._se.height})"

    def _reduce_neighborhood(self, values: List[float]) -> float:
        return max(values)


class OpeningFilter(MorphologicalOperator):
    """Module 1.1: Morphological Opening (Erosion followed by Dilation)."""

    @property
    def name(self) -> str:
        return f"Opening({self._se.width}x{self._se.height})"

    def _reduce_neighborhood(self, values: List[float]) -> float:
        return min(values)

    def apply(self, image: ImageBuffer) -> ImageBuffer:
        eroded = ErosionFilter(self._se, self._border_mode).apply(image)
        return DilationFilter(self._se, self._border_mode).apply(eroded)


class ClosingFilter(MorphologicalOperator):
    """Module 1.1: Morphological Closing (Dilation followed by Erosion)."""

    @property
    def name(self) -> str:
        return f"Closing({self._se.width}x{self._se.height})"

    def _reduce_neighborhood(self, values: List[float]) -> float:
        return max(values)

    def apply(self, image: ImageBuffer) -> ImageBuffer:
        dilated = DilationFilter(self._se, self._border_mode).apply(image)
        return ErosionFilter(self._se, self._border_mode).apply(dilated)
