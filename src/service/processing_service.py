"""Service Layer - Orchestrates preset, single-filter, and custom image processing pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.model.filters import (
    BoxBlurFilter,
    CannyEdgeFilter,
    ClosingFilter,
    DilationFilter,
    ErosionFilter,
    GaussianBlurFilter,
    LaplacianEdgeFilter,
    OpeningFilter,
    SharpenFilter,
    SobelEdgeFilter,
)
from src.model.image_buffer import ImageBuffer
from src.model.interfaces import BorderMode, IImageFilter
from src.model.kernel import StructuringElement
from src.patterns.decorator import (
    RegionOfInterestDecorator,
    ThresholdFilterDecorator,
    TimingLoggingFilterDecorator,
)
from src.patterns.pipeline import ImageProcessingPipeline, PipelineBuilder, PipelineResult


class ImageProcessingService:
    """Business-logic service managing configuration, presets, filter factory, and pipelines."""

    DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "settings.json"

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self._config = self._load_config(config_path or self.DEFAULT_CONFIG_PATH)

    @property
    def config(self) -> Dict[str, Any]:
        return dict(self._config)

    @staticmethod
    def _load_config(path: Path) -> Dict[str, Any]:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {
            "default_border_mode": "clamp",
            "default_gaussian": {"kernel_size": 5, "sigma": 1.2},
            "default_canny": {"low_threshold": 30.0, "high_threshold": 90.0, "sigma": 1.0},
            "default_morphology": {"kernel_size": 3, "shape": "square"},
            "enable_timing_log": True,
        }

    def list_presets(self) -> List[str]:
        return ["gaussian_sobel", "canny_edges", "morph_denoise", "sharpen_edges"]

    def list_filters(self) -> List[str]:
        return [
            "gaussian",
            "box_blur",
            "sharpen",
            "sobel",
            "canny",
            "laplacian",
            "erosion",
            "dilation",
            "opening",
            "closing",
        ]

    def create_filter(self, filter_name: str, params: Optional[Dict[str, Any]] = None) -> IImageFilter:
        """Instantiate an ``IImageFilter`` by name and parameter dict."""
        p = params or {}
        border = BorderMode(p.get("border_mode", self._config.get("default_border_mode", "clamp")))
        name = filter_name.strip().lower()

        if name == "gaussian":
            return GaussianBlurFilter(
                kernel_size=int(p.get("kernel_size", 5)),
                sigma=float(p.get("sigma", 1.2)),
                border_mode=border,
            )
        if name == "box_blur":
            return BoxBlurFilter(kernel_size=int(p.get("kernel_size", 3)), border_mode=border)
        if name == "sharpen":
            return SharpenFilter(strength=float(p.get("strength", 1.0)), border_mode=border)
        if name == "sobel":
            return SobelEdgeFilter(border_mode=border)
        if name == "canny":
            return CannyEdgeFilter(
                low_threshold=float(p.get("low_threshold", 30.0)),
                high_threshold=float(p.get("high_threshold", 90.0)),
                gaussian_size=int(p.get("kernel_size", 5)),
                sigma=float(p.get("sigma", 1.0)),
                border_mode=border,
            )
        if name == "laplacian":
            return LaplacianEdgeFilter(
                use_diagonals=bool(p.get("use_diagonals", False)),
                border_mode=border,
            )

        m_size = int(p.get("kernel_size", 3))
        m_shape = str(p.get("shape", "square"))
        se = StructuringElement.cross(m_size) if m_shape == "cross" else StructuringElement.square(m_size)
        if name == "erosion":
            return ErosionFilter(se, border_mode=border)
        if name == "dilation":
            return DilationFilter(se, border_mode=border)
        if name == "opening":
            return OpeningFilter(se, border_mode=border)
        if name == "closing":
            return ClosingFilter(se, border_mode=border)

        raise ValueError(f"Unknown filter '{filter_name}'. Available: {self.list_filters()}")

    def build_preset_pipeline(
        self, preset_name: str, log_sink: Optional[List[str]] = None
    ) -> ImageProcessingPipeline:
        border = BorderMode(self._config.get("default_border_mode", "clamp"))
        g_cfg = self._config.get("default_gaussian", {})
        c_cfg = self._config.get("default_canny", {})
        m_cfg = self._config.get("default_morphology", {})
        enable_timing = bool(self._config.get("enable_timing_log", True))

        builder = PipelineBuilder(pipeline_name=f"Preset:{preset_name}")
        if enable_timing:
            builder.with_timing(log_sink=log_sink)

        if preset_name == "gaussian_sobel":
            return (
                builder.add_gaussian(
                    kernel_size=int(g_cfg.get("kernel_size", 5)),
                    sigma=float(g_cfg.get("sigma", 1.2)),
                    border_mode=border,
                )
                .add_sobel(border_mode=border, normalize_output=True)
                .build()
            )
        if preset_name == "canny_edges":
            return builder.add_canny(
                low_threshold=float(c_cfg.get("low_threshold", 30.0)),
                high_threshold=float(c_cfg.get("high_threshold", 90.0)),
                gaussian_size=int(g_cfg.get("kernel_size", 5)),
                sigma=float(c_cfg.get("sigma", 1.0)),
            ).build()
        if preset_name == "morph_denoise":
            size = int(m_cfg.get("kernel_size", 3))
            shape = str(m_cfg.get("shape", "square"))
            return builder.add_opening(size=size, shape=shape).add_closing(size=size, shape=shape).build()
        if preset_name == "sharpen_edges":
            return (
                builder.add_sharpen(strength=1.0, border_mode=border)
                .add_sobel(border_mode=border, normalize_output=True)
                .build()
            )
        raise ValueError(f"Unknown preset '{preset_name}'. Available: {self.list_presets()}")

    def build_custom_pipeline(
        self,
        filter_names: List[str],
        roi: Optional[tuple[int, int, int, int]] = None,
        threshold: Optional[float] = None,
        log_sink: Optional[List[str]] = None,
    ) -> ImageProcessingPipeline:
        """Build a custom pipeline from filter names with optional ROI/Threshold/Timing decorators."""
        if not filter_names:
            raise ValueError("At least one filter name must be provided for custom pipeline.")
        pipeline = ImageProcessingPipeline("CustomPipeline")
        enable_timing = bool(self._config.get("enable_timing_log", True))

        for fname in filter_names:
            flt: IImageFilter = self.create_filter(fname)
            if threshold is not None:
                flt = ThresholdFilterDecorator(flt, threshold=threshold)
            if roi is not None:
                rx, ry, rw, rh = roi
                flt = RegionOfInterestDecorator(flt, rx, ry, rw, rh)
            if enable_timing:
                flt = TimingLoggingFilterDecorator(flt, log_sink=log_sink)
            pipeline.add_stage(flt)
        return pipeline

    def run_pipeline(
        self, image: ImageBuffer, pipeline: ImageProcessingPipeline
    ) -> PipelineResult:
        return pipeline.execute(image)

    def run_filters(
        self, image: ImageBuffer, filters: List[IImageFilter]
    ) -> PipelineResult:
        pipeline = ImageProcessingPipeline("CustomFilters")
        for f in filters:
            pipeline.add_stage(f)
        return pipeline.execute(image)
