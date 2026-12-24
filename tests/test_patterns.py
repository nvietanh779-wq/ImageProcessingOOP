"""Unit tests for Design Pattern 1 (Decorator) and Design Pattern 2 (Pipeline)."""

import unittest
from typing import List

from src.model.filters import GaussianBlurFilter, SobelEdgeFilter
from src.model.image_buffer import ImageBuffer
from src.patterns import (
    ImageProcessingPipeline,
    NormalizationFilterDecorator,
    PipelineBuilder,
    RegionOfInterestDecorator,
    ThresholdFilterDecorator,
    TimingLoggingFilterDecorator,
)


class TestDecoratorPattern(unittest.TestCase):
    def test_timing_decorator_logs_and_preserves_output(self) -> None:
        logs: List[str] = []
        base = GaussianBlurFilter(3, 1.0)
        timed = TimingLoggingFilterDecorator(base, log_sink=logs)

        img = ImageBuffer(8, 8, channels=1, fill_value=100.0)
        out = timed.apply(img)
        self.assertEqual(out, base.apply(img))
        self.assertEqual(len(logs), 1)
        self.assertIn("GaussianBlur", logs[0])
        self.assertGreaterEqual(timed.last_duration_ms, 0.0)

    def test_normalization_decorator_rescales_output(self) -> None:
        img = ImageBuffer(8, 8, channels=1, fill_value=10.0)
        for y in range(8):
            for x in range(4, 8):
                img.set_pixel(x, y, 50.0)

        norm_sobel = NormalizationFilterDecorator(SobelEdgeFilter(clamp_output=False), 0.0, 255.0)
        out = norm_sobel.apply(img)
        min_v, max_v = out.min_max()
        self.assertAlmostEqual(min_v, 0.0, places=4)
        self.assertAlmostEqual(max_v, 255.0, places=4)

    def test_roi_decorator_only_modifies_region(self) -> None:
        img = ImageBuffer(8, 8, channels=1, fill_value=0.0)
        img.set_pixel(1, 1, 200.0)  # Outside ROI
        img.set_pixel(5, 5, 200.0)  # Inside ROI

        roi_blur = RegionOfInterestDecorator(GaussianBlurFilter(3, 1.0), x=4, y=4, width=4, height=4)
        out = roi_blur.apply(img)
        # Pixel outside ROI stays untouched
        self.assertEqual(out.get_pixel(1, 1), 200.0)
        # Pixel inside ROI is blurred
        self.assertLess(out.get_pixel(5, 5), 200.0)

    def test_threshold_decorator_binarizes_output(self) -> None:
        img = ImageBuffer.from_2d_matrix([[10.0, 150.0], [127.0, 220.0]])
        th = ThresholdFilterDecorator(GaussianBlurFilter(3, 0.5), threshold=100.0)
        out = th.apply(img)
        for y in range(out.height):
            for x in range(out.width):
                self.assertIn(out.get_pixel(x, y), (0.0, 255.0))


class TestPipelinePattern(unittest.TestCase):
    def test_pipeline_execution_and_metrics(self) -> None:
        logs: List[str] = []
        pipeline = (
            PipelineBuilder("EdgeWorkflow")
            .with_timing(log_sink=logs)
            .add_gaussian(kernel_size=3, sigma=1.0)
            .add_sobel(normalize_output=True)
            .build()
        )
        img = ImageBuffer(10, 10, channels=1, fill_value=0.0)
        for y in range(10):
            for x in range(5, 10):
                img.set_pixel(x, y, 255.0)

        res = pipeline.execute(img)
        self.assertEqual(len(res.stage_metrics), 2)
        self.assertEqual(len(logs), 2)
        self.assertEqual(res.output.width, 10)
        self.assertGreaterEqual(res.total_duration_ms, 0.0)

    def test_pipeline_is_composable_as_iimagefilter(self) -> None:
        sub = ImageProcessingPipeline("Sub").add_stage(GaussianBlurFilter(3, 1.0))
        outer = ImageProcessingPipeline("Outer").add_stage(sub).add_stage(SobelEdgeFilter())
        img = ImageBuffer(8, 8, channels=1, fill_value=42.0)
        out = outer.apply(img)
        self.assertEqual(out.width, 8)


if __name__ == "__main__":
    unittest.main()
