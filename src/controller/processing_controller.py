"""Controller Layer - 6 Use Cases mediating between View and Service layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.model.image_buffer import ImageBuffer
from src.patterns.decorator import TimingLoggingFilterDecorator
from src.patterns.pipeline import ImageProcessingPipeline, PipelineResult
from src.service.image_io import ImageIOService
from src.service.processing_service import ImageProcessingService


@dataclass
class ProcessingRequest:
    """Input DTO sent from View to Controller for preset pipelines (UC-01)."""

    preset_name: str
    input_path: Optional[str] = None
    output_path: Optional[str] = None
    use_sample_if_missing: bool = True


@dataclass
class ProcessingResponse:
    """Output DTO returned from Controller to View."""

    success: bool
    message: str
    preset_name: str = ""
    input_image: Optional[ImageBuffer] = None
    pipeline_result: Optional[PipelineResult] = None
    logs: List[str] = field(default_factory=list)
    saved_path: Optional[str] = None


@dataclass
class ImageInfoResponse:
    """Output DTO for UC-04 (Inspect ImageBuffer metadata & statistics)."""

    success: bool
    message: str
    width: int = 0
    height: int = 0
    channels: int = 0
    min_intensity: float = 0.0
    max_intensity: float = 0.0


class ImageProcessingController:
    """MVC Controller implementing 6 explicit Use Cases."""

    def __init__(
        self,
        processing_service: Optional[ImageProcessingService] = None,
        io_service: Optional[ImageIOService] = None,
    ) -> None:
        self._service = processing_service or ImageProcessingService()
        self._io = io_service or ImageIOService()

    def _resolve_input_image(
        self, input_path: Optional[str], use_sample_if_missing: bool
    ) -> ImageBuffer:
        if input_path:
            return self._io.load(input_path)
        if use_sample_if_missing:
            return self._io.create_sample_image(24, 24)
        raise ValueError("No input_path provided.")

    def available_presets(self) -> List[str]:
        return self._service.list_presets()

    # UC-05: List available presets and filters
    def list_available_presets_and_filters(self) -> Dict[str, List[str]]:
        """UC-05: Return catalog of supported presets and individual filters."""
        return {
            "presets": self._service.list_presets(),
            "filters": self._service.list_filters(),
        }

    # UC-01: Execute a preset pipeline
    def handle_preset_request(self, request: ProcessingRequest) -> ProcessingResponse:
        """UC-01: Execute a configured preset pipeline on an input or sample image."""
        if request.preset_name not in self._service.list_presets():
            return ProcessingResponse(
                success=False,
                message=f"Unsupported preset '{request.preset_name}'.",
                preset_name=request.preset_name,
            )
        try:
            image = self._resolve_input_image(request.input_path, request.use_sample_if_missing)
            logs: List[str] = []
            pipeline = self._service.build_preset_pipeline(request.preset_name, log_sink=logs)
            result = self._service.run_pipeline(image, pipeline)

            saved_path: Optional[str] = None
            if request.output_path:
                saved_path = str(self._io.save(result.output, Path(request.output_path)))

            return ProcessingResponse(
                success=True,
                message="Pipeline executed successfully.",
                preset_name=request.preset_name,
                input_image=image,
                pipeline_result=result,
                logs=logs,
                saved_path=saved_path,
            )
        except Exception as exc:
            return ProcessingResponse(
                success=False,
                message=f"Processing failed: {exc}",
                preset_name=request.preset_name,
            )

    # UC-02: Apply a single filter
    def apply_single_filter(
        self,
        filter_name: str,
        params: Optional[Dict[str, Any]] = None,
        input_path: Optional[str] = None,
        output_path: Optional[str] = None,
        use_sample_if_missing: bool = True,
    ) -> ProcessingResponse:
        """UC-02: Apply a single named filter (with TimingLoggingFilterDecorator)."""
        try:
            image = self._resolve_input_image(input_path, use_sample_if_missing)
            logs: List[str] = []
            flt = TimingLoggingFilterDecorator(
                self._service.create_filter(filter_name, params), log_sink=logs
            )
            pipeline = ImageProcessingPipeline(f"Single:{filter_name}").add_stage(flt)
            result = self._service.run_pipeline(image, pipeline)

            saved_path: Optional[str] = None
            if output_path:
                saved_path = str(self._io.save(result.output, Path(output_path)))

            return ProcessingResponse(
                success=True,
                message=f"Filter '{filter_name}' applied successfully.",
                preset_name=filter_name,
                input_image=image,
                pipeline_result=result,
                logs=logs,
                saved_path=saved_path,
            )
        except Exception as exc:
            return ProcessingResponse(
                success=False,
                message=f"Single filter failed: {exc}",
                preset_name=filter_name,
            )

    # UC-03: Run a custom multi-stage pipeline with optional ROI & Threshold decorators
    def run_custom_pipeline(
        self,
        filter_names: List[str],
        input_path: Optional[str] = None,
        output_path: Optional[str] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
        threshold: Optional[float] = None,
        use_sample_if_missing: bool = True,
    ) -> ProcessingResponse:
        """UC-03: Build and execute a custom sequence of filters with optional decorators."""
        try:
            image = self._resolve_input_image(input_path, use_sample_if_missing)
            logs: List[str] = []
            pipeline = self._service.build_custom_pipeline(
                filter_names=filter_names,
                roi=roi,
                threshold=threshold,
                log_sink=logs,
            )
            result = self._service.run_pipeline(image, pipeline)

            saved_path: Optional[str] = None
            if output_path:
                saved_path = str(self._io.save(result.output, Path(output_path)))

            return ProcessingResponse(
                success=True,
                message="Custom pipeline executed successfully.",
                preset_name="custom",
                input_image=image,
                pipeline_result=result,
                logs=logs,
                saved_path=saved_path,
            )
        except Exception as exc:
            return ProcessingResponse(
                success=False,
                message=f"Custom pipeline failed: {exc}",
                preset_name="custom",
            )

    # UC-04: Inspect image metadata and intensity statistics
    def inspect_image_info(self, input_path: str) -> ImageInfoResponse:
        """UC-04: Load an image and return its dimensions, channels, and intensity range."""
        try:
            img = self._io.load(input_path)
            min_v, max_v = img.min_max()
            return ImageInfoResponse(
                success=True,
                message="Image inspected successfully.",
                width=img.width,
                height=img.height,
                channels=img.channels,
                min_intensity=min_v,
                max_intensity=max_v,
            )
        except Exception as exc:
            return ImageInfoResponse(success=False, message=f"Inspection failed: {exc}")

    # UC-06: Generate and save a synthetic sample image
    def generate_sample_image(
        self, width: int = 24, height: int = 24, output_path: Optional[str] = None
    ) -> ProcessingResponse:
        """UC-06: Generate a synthetic grayscale test image and optionally save to disk."""
        try:
            img = self._io.create_sample_image(width=width, height=height)
            saved_path: Optional[str] = None
            if output_path:
                saved_path = str(self._io.save(img, Path(output_path)))
            return ProcessingResponse(
                success=True,
                message=f"Generated {width}x{height} sample image.",
                preset_name="sample_generator",
                input_image=img,
                saved_path=saved_path,
            )
        except Exception as exc:
            return ProcessingResponse(
                success=False,
                message=f"Sample generation failed: {exc}",
                preset_name="sample_generator",
            )
