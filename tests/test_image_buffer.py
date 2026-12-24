"""Unit tests for Module 1.0: ImageBuffer & Kernel encapsulation."""

import unittest

from src.model.image_buffer import ImageBuffer
from src.model.kernel import Kernel, StructuringElement


class TestImageBuffer(unittest.TestCase):
    def test_initialization_and_bounds(self) -> None:
        buf = ImageBuffer(4, 3, channels=1, fill_value=10.0)
        self.assertEqual(buf.width, 4)
        self.assertEqual(buf.height, 3)
        self.assertEqual(buf.channels, 1)
        self.assertEqual(buf.get_pixel(2, 1), 10.0)

        with self.assertRaises(IndexError):
            buf.get_pixel(4, 0)
        with self.assertRaises(IndexError):
            buf.set_pixel(0, 3, 5.0)
        with self.assertRaises(ValueError):
            ImageBuffer(0, 5)

    def test_clone_defensive_copy(self) -> None:
        buf = ImageBuffer(3, 3, channels=1, fill_value=50.0)
        cloned = buf.clone()
        cloned.set_pixel(1, 1, 200.0)
        self.assertEqual(buf.get_pixel(1, 1), 50.0)
        self.assertEqual(cloned.get_pixel(1, 1), 200.0)

    def test_to_grayscale_luminance(self) -> None:
        rgb = ImageBuffer(1, 1, channels=3)
        rgb.set_pixel(0, 0, 100.0, 0)
        rgb.set_pixel(0, 0, 200.0, 1)
        rgb.set_pixel(0, 0, 50.0, 2)
        gray = rgb.to_grayscale()
        self.assertEqual(gray.channels, 1)
        expected = 0.299 * 100.0 + 0.587 * 200.0 + 0.114 * 50.0
        self.assertAlmostEqual(gray.get_pixel(0, 0, 0), expected, places=5)

    def test_normalize_and_clamp(self) -> None:
        buf = ImageBuffer.from_2d_matrix([[-10.0, 50.0], [100.0, 300.0]])
        clamped = buf.clamp(0.0, 255.0)
        self.assertEqual(clamped.get_pixel(0, 0), 0.0)
        self.assertEqual(clamped.get_pixel(1, 1), 255.0)

        norm = buf.normalize(0.0, 255.0)
        self.assertAlmostEqual(norm.get_pixel(0, 0), 0.0)
        self.assertAlmostEqual(norm.get_pixel(1, 1), 255.0)


class TestKernelAndStructuringElement(unittest.TestCase):
    def test_kernel_normalization_and_validation(self) -> None:
        k = Kernel([[1, 2, 1], [2, 4, 2], [1, 2, 1]]).normalized()
        total = sum(k.get(y, x) for y in range(3) for x in range(3))
        self.assertAlmostEqual(total, 1.0, places=6)

        with self.assertRaises(ValueError):
            Kernel([[1, 1], [1, 1]])  # Even dimensions rejected

    def test_structuring_element_shapes(self) -> None:
        sq = StructuringElement.square(3)
        cr = StructuringElement.cross(3)
        self.assertEqual(len(sq.active_offsets()), 9)
        self.assertEqual(len(cr.active_offsets()), 5)


if __name__ == "__main__":
    unittest.main()
