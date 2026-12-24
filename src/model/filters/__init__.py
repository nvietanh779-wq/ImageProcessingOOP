"""Concrete filter implementations extending Module 1.0 (Module 1.1)."""

from src.model.filters.convolution import (
    BoxBlurFilter,
    ConvolutionFilter,
    GaussianBlurFilter,
    SharpenFilter,
)
from src.model.filters.edge_detection import (
    BaseEdgeDetector,
    CannyEdgeFilter,
    LaplacianEdgeFilter,
    SobelEdgeFilter,
)
from src.model.filters.morphology import (
    ClosingFilter,
    DilationFilter,
    ErosionFilter,
    MorphologicalOperator,
    OpeningFilter,
)

__all__ = [
    "ConvolutionFilter",
    "GaussianBlurFilter",
    "BoxBlurFilter",
    "SharpenFilter",
    "BaseEdgeDetector",
    "SobelEdgeFilter",
    "CannyEdgeFilter",
    "LaplacianEdgeFilter",
    "MorphologicalOperator",
    "ErosionFilter",
    "DilationFilter",
    "OpeningFilter",
    "ClosingFilter",
]
