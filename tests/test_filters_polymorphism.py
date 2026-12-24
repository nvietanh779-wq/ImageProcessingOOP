"""Unit tests for Module 1.0 & 1.1: Convolution, Edge Detection, Morphology & Polymorphism."""

import unittest
from typing import List

from src.model.filters import (
    BoxBlurFilter,
    CannyEdgeFilter,
    ClosingFilter,
    ConvolutionFilter,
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
from src.model.kernel import Kernel, StructuringElement


def _make_step_image(width: int = 12, height: int = 12) -> ImageBuffer:
    """Create a synthetic image with a sharp vertical step edge at x = width // 2."""
    buf = ImageBuffer(width, height, channels=1, fill_value=0.0)
    for y in range(height):
        for x in range(width // 2, width):
            buf.set_pixel(x, y, 200.0, 0)
    return buf


class TestFiltersAndPolymorphism(unittest.TestCase):
    def test_convolution_identity(self) -> None:
        identity = Kernel([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
        flt = ConvolutionFilter(identity, border_mode=BorderMode.CLAMP)
        img = _make_step_image(6, 6)
        out = flt.apply(img)
        self.assertEqual(out, img)

    def test_gaussian_and_box_blur_smooth_impulse(self) -> None:
        img = ImageBuffer(7, 7, channels=1, fill_value=0.0)
        img.set_pixel(3, 3, 255.0)

        gauss = GaussianBlurFilter(kernel_size=3, sigma=1.0)
        box = BoxBlurFilter(kernel_size=3)

        g_out = gauss.apply(img)
        b_out = box.apply(img)

        self.assertLess(g_out.get_pixel(3, 3), 255.0)
        self.assertGreater(g_out.get_pixel(3, 2), 0.0)
        self.assertAlmostEqual(b_out.get_pixel(3, 3), 255.0 / 9.0, places=4)

    def test_sharpen_enhances_contrast(self) -> None:
        img = ImageBuffer(5, 5, channels=1, fill_value=100.0)
        img.set_pixel(2, 2, 150.0)
        out = SharpenFilter(strength=1.0).apply(img)
        self.assertGreater(out.get_pixel(2, 2), 150.0)

    def test_sobel_detects_vertical_edge(self) -> None:
        img = _make_step_image(10, 10)
        sobel = SobelEdgeFilter()
        edges = sobel.apply(img)
        # Edge response at boundary x=5 must be much stronger than flat region x=1
        self.assertGreater(edges.get_pixel(5, 5), 100.0)
        self.assertAlmostEqual(edges.get_pixel(1, 5), 0.0, places=5)

    def test_canny_detects_thin_edges(self) -> None:
        img = _make_step_image(16, 16)
        canny = CannyEdgeFilter(low_threshold=30.0, high_threshold=90.0, gaussian_size=3, sigma=0.8)
        edges = canny.apply(img)
        # All Canny outputs must be binary (0 or 255)
        edge_pixels = 0
        for y in range(edges.height):
            for x in range(edges.width):
                v = edges.get_pixel(x, y)
                self.assertIn(v, (0.0, 255.0))
                if v == 255.0:
                    edge_pixels += 1
        self.assertGreater(edge_pixels, 0)

    def test_morphology_erosion_dilation_opening_closing(self) -> None:
        img = ImageBuffer(7, 7, channels=1, fill_value=0.0)
        # Bright 3x3 block in center + isolated noise pixel at (0, 0)
        for y in range(2, 5):
            for x in range(2, 5):
                img.set_pixel(x, y, 255.0)
        img.set_pixel(0, 0, 255.0)

        se = StructuringElement.square(3)
        eroded = ErosionFilter(se).apply(img)
        self.assertEqual(eroded.get_pixel(0, 0), 0.0)
        self.assertEqual(eroded.get_pixel(3, 3), 255.0)

        opened = OpeningFilter(se).apply(img)
        # Isolated noise removed while central 3x3 block is restored
        self.assertEqual(opened.get_pixel(0, 0), 0.0)
        self.assertEqual(opened.get_pixel(3, 3), 255.0)

        dilated = DilationFilter(se).apply(ImageBuffer(5, 5, 1, 0.0))
        self.assertEqual(dilated.get_pixel(2, 2), 0.0)

        # Closing fills a single dark hole inside a bright region
        hole_img = ImageBuffer(7, 7, channels=1, fill_value=255.0)
        hole_img.set_pixel(3, 3, 0.0)
        closed = ClosingFilter(se).apply(hole_img)
        self.assertEqual(closed.get_pixel(3, 3), 255.0)

    def test_polymorphic_dispatch_lsp(self) -> None:
        img = _make_step_image(10, 10)
        filters: List[IImageFilter] = [
            GaussianBlurFilter(3, 1.0),
            SobelEdgeFilter(),
            CannyEdgeFilter(20.0, 60.0, gaussian_size=3, sigma=0.8),
            LaplacianEdgeFilter(use_diagonals=True),
            ErosionFilter(),
            DilationFilter(),
        ]
        for flt in filters:
            out = flt.apply(img)
            self.assertEqual(out.width, img.width)
            self.assertEqual(out.height, img.height)
            self.assertTrue(len(flt.name) > 0)

    def test_laplacian_edge_filter_extensibility(self) -> None:
        img = _make_step_image(10, 10)
        lap = LaplacianEdgeFilter(use_diagonals=False)
        edges = lap.apply(img)
        self.assertGreater(edges.get_pixel(5, 5), 0.0)
        self.assertEqual(edges.get_pixel(1, 5), 0.0)


if __name__ == "__main__":
    unittest.main()
