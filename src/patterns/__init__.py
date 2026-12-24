"""Design Patterns layer: Decorator and Pipeline patterns."""

from src.patterns.decorator import (
    FilterDecorator,
    NormalizationFilterDecorator,
    RegionOfInterestDecorator,
    ThresholdFilterDecorator,
    TimingLoggingFilterDecorator,
)
from src.patterns.pipeline import (
    ImageProcessingPipeline,
    PipelineBuilder,
    PipelineResult,
    StageMetrics,
)

__all__ = [
    "FilterDecorator",
    "TimingLoggingFilterDecorator",
    "NormalizationFilterDecorator",
    "RegionOfInterestDecorator",
    "ThresholdFilterDecorator",
    "ImageProcessingPipeline",
    "PipelineBuilder",
    "PipelineResult",
    "StageMetrics",
]
