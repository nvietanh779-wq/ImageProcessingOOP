"""Module 1.0 - Core IImageFilter interface and BorderMode enum."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum

from src.model.image_buffer import ImageBuffer


class BorderMode(str, Enum):
    """Border handling strategy for spatial neighborhood operations."""

    CLAMP = "clamp"
    ZERO = "zero"
    REFLECT = "reflect"


class IImageFilter(ABC):
    """Abstract interface for all image processing filters and operators.

    Applies Abstraction & Dependency Inversion Principle (DIP):
    High-level pipelines, decorators, and services depend only on ``IImageFilter``.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of the filter."""

    @abstractmethod
    def apply(self, image: ImageBuffer) -> ImageBuffer:
        """Apply the filter to ``image`` and return a new ``ImageBuffer``."""
