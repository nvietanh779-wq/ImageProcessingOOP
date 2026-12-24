"""Design Pattern 2 - Pipeline Pattern (+ PipelineBuilder) for sequential filter chaining."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from src.model.filters.convolution import BoxBlurFilter, GaussianBlurFilter, SharpenFilter
from src.model.filters.edge_detection import CannyEdgeFilter, SobelEdgeFilter
from src.model.filters.morphology import (
    ClosingFilter,
    DilationFilter,
    ErosionFilter,
    OpeningFilter,
)
from src.model.image_buffer import ImageBuffer
from src.model.interfaces import BorderMode, IImageFilter
from src.model.kernel import StructuringElement
from src.patterns.decorator import NormalizationFilterDecorator, TimingLoggingFilterDecorator


@dataclass(frozen=True)
class StageMetrics:
    """Execution metrics collected for a single pipeline stage."""

    stage_index: int
    filter_name: str
    duration_ms: float
    min_intensity: float
    max_intensity: float


@dataclass
class PipelineResult:
    """Result object returned by ``ImageProcessingPipeline.execute()``."""

    output: ImageBuffer
    stage_metrics: List[StageMetrics] = field(default_factory=list)
    total_duration_ms: float = 0.0


class ImageProcessingPipeline(IImageFilter):
    """Design Pattern 2: Pipeline Pattern (also implements IImageFilter for composability).

    Chains multiple ``IImageFilter`` stages sequentially so that the output
    ``ImageBuffer`` of stage i becomes the input of stage i+1.
    """

    def __init__(self, pipeline_name: str = "ImageProcessingPipeline") -> None:
        self._pipeline_name = pipeline_name
        self._stages: List[IImageFilter] = []

    @property
    def name(self) -> str:
        stage_names = " -> ".join(s.name for s in self._stages) if self._stages else "empty"
        return f"{self._pipeline_name}[{stage_names}]"

    @property
    def stages(self) -> List[IImageFilter]:
        return list(self._stages)

    def add_stage(self, stage: IImageFilter) -> ImageProcessingPipeline:
        """Append a filter stage to the end of the pipeline."""
        if stage is None:
            raise ValueError("Pipeline stage cannot be None.")
        self._stages.append(stage)
        return self

    def insert_stage(self, index: int, stage: IImageFilter) -> None:
        """Insert a filter stage at a specific index."""
        if stage is None:
            raise ValueError("Pipeline stage cannot be None.")
        self._stages.insert(index, stage)

    def remove_stage(self, index: int) -> IImageFilter:
        """Remove and return the stage at ``index``."""
        return self._stages.pop(index)

    def clear(self) -> None:
        """Remove all stages from the pipeline."""
        self._stages.clear()

    def execute(
        self,
        image: ImageBuffer,
        on_stage_complete: Optional[Callable[[StageMetrics, ImageBuffer], None]] = None,
    ) -> PipelineResult:
        """Run all stages sequentially and return a detailed ``PipelineResult``."""
        if not self._stages:
            return PipelineResult(output=image.clone(), stage_metrics=[], total_duration_ms=0.0)

        current = image.clone()
        metrics: List[StageMetrics] = []
        total_start = time.perf_counter()

        for idx, stage in enumerate(self._stages):
            t0 = time.perf_counter()
            current = stage.apply(current)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            min_v, max_v = current.min_max()
            m = StageMetrics(
                stage_index=idx,
                filter_name=stage.name,
                duration_ms=dt_ms,
                min_intensity=min_v,
                max_intensity=max_v,
            )
            metrics.append(m)
            if on_stage_complete is not None:
                on_stage_complete(m, current)

        total_ms = (time.perf_counter() - total_start) * 1000.0
        return PipelineResult(output=current, stage_metrics=metrics, total_duration_ms=total_ms)

    def apply(self, image: ImageBuffer) -> ImageBuffer:
        """Implement IImageFilter.apply() by executing the pipeline and returning output."""
        return self.execute(image).output


class PipelineBuilder:
    """Fluent Builder for constructing decorated ImageProcessingPipeline instances."""

    def __init__(self, pipeline_name: str = "CustomPipeline") -> None:
        self._pipeline = ImageProcessingPipeline(pipeline_name=pipeline_name)
        self._wrap_timing: bool = False
        self._log_sink: Optional[List[str]] = None

    def with_timing(self, log_sink: Optional[List[str]] = None) -> PipelineBuilder:
        """Wrap every subsequently added stage with TimingLoggingFilterDecorator."""
        self._wrap_timing = True
        self._log_sink = log_sink
        return self

    def _maybe_wrap(self, flt: IImageFilter) -> IImageFilter:
        if self._wrap_timing:
            return TimingLoggingFilterDecorator(flt, log_sink=self._log_sink)
        return flt

    def add_filter(self, flt: IImageFilter) -> PipelineBuilder:
        self._pipeline.add_stage(self._maybe_wrap(flt))
        return self

    def add_gaussian(
        self,
        kernel_size: int = 5,
        sigma: float = 1.0,
        border_mode: BorderMode = BorderMode.CLAMP,
    ) -> PipelineBuilder:
        return self.add_filter(GaussianBlurFilter(kernel_size, sigma, border_mode))

    def add_box_blur(
        self,
        kernel_size: int = 3,
        border_mode: BorderMode = BorderMode.CLAMP,
    ) -> PipelineBuilder:
        return self.add_filter(BoxBlurFilter(kernel_size, border_mode))

    def add_sharpen(
        self,
        strength: float = 1.0,
        border_mode: BorderMode = BorderMode.CLAMP,
    ) -> PipelineBuilder:
        return self.add_filter(SharpenFilter(strength, border_mode))

    def add_sobel(
        self,
        border_mode: BorderMode = BorderMode.CLAMP,
        normalize_output: bool = False,
    ) -> PipelineBuilder:
        flt: IImageFilter = SobelEdgeFilter(border_mode=border_mode, clamp_output=not normalize_output)
        if normalize_output:
            flt = NormalizationFilterDecorator(flt, 0.0, 255.0)
        return self.add_filter(flt)

    def add_canny(
        self,
        low_threshold: float = 30.0,
        high_threshold: float = 90.0,
        gaussian_size: int = 5,
        sigma: float = 1.0,
    ) -> PipelineBuilder:
        return self.add_filter(CannyEdgeFilter(low_threshold, high_threshold, gaussian_size, sigma))

    def add_erosion(self, size: int = 3, shape: str = "square") -> PipelineBuilder:
        se = StructuringElement.cross(size) if shape == "cross" else StructuringElement.square(size)
        return self.add_filter(ErosionFilter(se))

    def add_dilation(self, size: int = 3, shape: str = "square") -> PipelineBuilder:
        se = StructuringElement.cross(size) if shape == "cross" else StructuringElement.square(size)
        return self.add_filter(DilationFilter(se))

    def add_opening(self, size: int = 3, shape: str = "square") -> PipelineBuilder:
        se = StructuringElement.cross(size) if shape == "cross" else StructuringElement.square(size)
        return self.add_filter(OpeningFilter(se))

    def add_closing(self, size: int = 3, shape: str = "square") -> PipelineBuilder:
        se = StructuringElement.cross(size) if shape == "cross" else StructuringElement.square(size)
        return self.add_filter(ClosingFilter(se))

    def build(self) -> ImageProcessingPipeline:
        return self._pipeline
