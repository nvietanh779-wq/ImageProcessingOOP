"""Module 1.1 - Edge Detection filter hierarchy (BaseEdgeDetector, Sobel, Canny)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from typing import List, Tuple

from src.model.filters.convolution import ConvolutionFilter, GaussianBlurFilter
from src.model.image_buffer import ImageBuffer
from src.model.interfaces import BorderMode, IImageFilter
from src.model.kernel import Kernel


class BaseEdgeDetector(IImageFilter, ABC):
    """Abstract base class for edge detection filters (Template Method + Inheritance)."""

    def apply(self, image: ImageBuffer) -> ImageBuffer:
        """Convert input to grayscale and delegate to subclass ``_detect_edges``."""
        gray = image.to_grayscale()
        return self._detect_edges(gray)

    @abstractmethod
    def _detect_edges(self, gray: ImageBuffer) -> ImageBuffer:
        """Detect edges on a single-channel grayscale ImageBuffer."""


class SobelEdgeFilter(BaseEdgeDetector):
    """Module 1.1: Sobel gradient-magnitude edge detector."""

    _GX_KERNEL = Kernel(
        [
            [-1.0, 0.0, 1.0],
            [-2.0, 0.0, 2.0],
            [-1.0, 0.0, 1.0],
        ]
    )
    _GY_KERNEL = Kernel(
        [
            [-1.0, -2.0, -1.0],
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 1.0],
        ]
    )

    def __init__(self, border_mode: BorderMode = BorderMode.CLAMP, clamp_output: bool = True) -> None:
        self._border_mode = border_mode
        self._clamp_output = clamp_output
        self._conv_x = ConvolutionFilter(self._GX_KERNEL, border_mode=border_mode, clamp_output=False)
        self._conv_y = ConvolutionFilter(self._GY_KERNEL, border_mode=border_mode, clamp_output=False)

    @property
    def name(self) -> str:
        return "SobelEdge"

    def compute_gradients(
        self, gray: ImageBuffer
    ) -> Tuple[ImageBuffer, ImageBuffer, ImageBuffer, List[List[float]]]:
        """Compute (gx, gy, magnitude_buffer, angle_radians_2d) for a grayscale image."""
        gx = self._conv_x.apply(gray)
        gy = self._conv_y.apply(gray)

        mag = ImageBuffer(gray.width, gray.height, channels=1)
        angles: List[List[float]] = [[0.0] * gray.width for _ in range(gray.height)]

        for y in range(gray.height):
            for x in range(gray.width):
                vx = gx.get_pixel(x, y, 0)
                vy = gy.get_pixel(x, y, 0)
                m = math.hypot(vx, vy)
                if self._clamp_output:
                    m = min(m, 255.0)
                mag.set_pixel(x, y, m, 0)
                angles[y][x] = math.atan2(vy, vx)

        return gx, gy, mag, angles

    def _detect_edges(self, gray: ImageBuffer) -> ImageBuffer:
        _, _, mag, _ = self.compute_gradients(gray)
        return mag


class CannyEdgeFilter(BaseEdgeDetector):
    """Module 1.1: Multi-stage Canny edge detector.

    Stages:
    1. Gaussian noise reduction (reuses ``GaussianBlurFilter``)
    2. Gradient magnitude & orientation (reuses ``SobelEdgeFilter``)
    3. Non-Maximum Suppression (NMS)
    4. Double Thresholding & Hysteresis Edge Tracking
    """

    def __init__(
        self,
        low_threshold: float = 30.0,
        high_threshold: float = 90.0,
        gaussian_size: int = 5,
        sigma: float = 1.0,
        border_mode: BorderMode = BorderMode.CLAMP,
    ) -> None:
        if low_threshold < 0 or high_threshold < low_threshold:
            raise ValueError(
                f"Invalid Canny thresholds: low={low_threshold}, high={high_threshold}."
            )
        self._low_threshold = float(low_threshold)
        self._high_threshold = float(high_threshold)
        self._smoother = GaussianBlurFilter(
            kernel_size=gaussian_size, sigma=sigma, border_mode=border_mode
        )
        self._sobel = SobelEdgeFilter(border_mode=border_mode, clamp_output=False)

    @property
    def name(self) -> str:
        return f"CannyEdge(low={self._low_threshold:.1f}, high={self._high_threshold:.1f})"

    def _non_max_suppression(
        self, mag: ImageBuffer, angles: List[List[float]]
    ) -> List[List[float]]:
        w, h = mag.width, mag.height
        suppressed = [[0.0] * w for _ in range(h)]

        for y in range(1, h - 1):
            for x in range(1, w - 1):
                angle_deg = math.degrees(angles[y][x]) % 180.0
                curr = mag.get_pixel(x, y, 0)

                if (0.0 <= angle_deg < 22.5) or (157.5 <= angle_deg <= 180.0):
                    q = mag.get_pixel(x + 1, y, 0)
                    r = mag.get_pixel(x - 1, y, 0)
                elif 22.5 <= angle_deg < 67.5:
                    q = mag.get_pixel(x + 1, y - 1, 0)
                    r = mag.get_pixel(x - 1, y + 1, 0)
                elif 67.5 <= angle_deg < 112.5:
                    q = mag.get_pixel(x, y + 1, 0)
                    r = mag.get_pixel(x, y - 1, 0)
                else:
                    q = mag.get_pixel(x - 1, y - 1, 0)
                    r = mag.get_pixel(x + 1, y + 1, 0)

                if curr >= q and curr >= r:
                    suppressed[y][x] = curr

        return suppressed

    def _hysteresis_thresholding(self, suppressed: List[List[float]], w: int, h: int) -> ImageBuffer:
        STRONG = 255.0
        WEAK = 75.0
        result = ImageBuffer(w, h, channels=1, fill_value=0.0)
        queue: deque[Tuple[int, int]] = deque()

        for y in range(h):
            for x in range(w):
                val = suppressed[y][x]
                if val >= self._high_threshold:
                    result.set_pixel(x, y, STRONG, 0)
                    queue.append((x, y))
                elif val >= self._low_threshold:
                    result.set_pixel(x, y, WEAK, 0)

        neighbors = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
        while queue:
            cx, cy = queue.popleft()
            for dx, dy in neighbors:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h:
                    if result.get_pixel(nx, ny, 0) == WEAK:
                        result.set_pixel(nx, ny, STRONG, 0)
                        queue.append((nx, ny))

        for y in range(h):
            for x in range(w):
                if result.get_pixel(x, y, 0) != STRONG:
                    result.set_pixel(x, y, 0.0, 0)

        return result

    def _detect_edges(self, gray: ImageBuffer) -> ImageBuffer:
        smoothed = self._smoother.apply(gray)
        _, _, mag, angles = self._sobel.compute_gradients(smoothed)
        suppressed = self._non_max_suppression(mag, angles)
        return self._hysteresis_thresholding(suppressed, gray.width, gray.height)


class LaplacianEdgeFilter(BaseEdgeDetector):
    """Module 1.1 (Extensibility Demo): 3x3 Laplacian second-derivative edge detector."""

    _KERNEL_4 = Kernel(
        [
            [0.0, 1.0, 0.0],
            [1.0, -4.0, 1.0],
            [0.0, 1.0, 0.0],
        ]
    )
    _KERNEL_8 = Kernel(
        [
            [1.0, 1.0, 1.0],
            [1.0, -8.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )

    def __init__(
        self,
        use_diagonals: bool = False,
        border_mode: BorderMode = BorderMode.CLAMP,
    ) -> None:
        self._use_diagonals = use_diagonals
        kernel = self._KERNEL_8 if use_diagonals else self._KERNEL_4
        self._conv = ConvolutionFilter(kernel, border_mode=border_mode, clamp_output=False)

    @property
    def name(self) -> str:
        conn = 8 if self._use_diagonals else 4
        return f"LaplacianEdge({conn}-conn)"

    def _detect_edges(self, gray: ImageBuffer) -> ImageBuffer:
        resp = self._conv.apply(gray)
        out = ImageBuffer(resp.width, resp.height, channels=1)
        for y in range(resp.height):
            for x in range(resp.width):
                out.set_pixel(x, y, min(abs(resp.get_pixel(x, y, 0)), 255.0), 0)
        return out

