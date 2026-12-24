"""Module 1.0 & 1.1 - ConvolutionFilter base class and inherited blur/sharpen filters."""

from __future__ import annotations

import math
from typing import List

from src.model.image_buffer import ImageBuffer
from src.model.interfaces import BorderMode, IImageFilter
from src.model.kernel import Kernel


class ConvolutionFilter(IImageFilter):
    """Module 1.0: Concrete base class for 2D spatial convolution filters.

    Demonstrates Association/Composition with ``Kernel`` and ``BorderMode``.
    Subclasses in Module 1.1 inherit ``apply()`` and customize kernel generation
    or post-processing via inheritance and polymorphism.
    """

    def __init__(
        self,
        kernel: Kernel,
        border_mode: BorderMode = BorderMode.CLAMP,
        clamp_output: bool = True,
        filter_name: str = "ConvolutionFilter",
    ) -> None:
        self._kernel: Kernel = kernel
        self._border_mode: BorderMode = border_mode
        self._clamp_output: bool = clamp_output
        self._filter_name: str = filter_name

    @property
    def name(self) -> str:
        return self._filter_name

    @property
    def kernel(self) -> Kernel:
        return self._kernel

    @property
    def border_mode(self) -> BorderMode:
        return self._border_mode

    def _sample_pixel(self, image: ImageBuffer, x: int, y: int, channel: int) -> float:
        """Sample pixel at (x, y, channel) according to configured BorderMode."""
        if 0 <= x < image.width and 0 <= y < image.height:
            return image.get_pixel(x, y, channel)

        if self._border_mode == BorderMode.ZERO:
            return 0.0
        if self._border_mode == BorderMode.REFLECT:
            rx = x
            if rx < 0:
                rx = -rx
            if rx >= image.width:
                rx = max(0, 2 * image.width - rx - 2)
            ry = y
            if ry < 0:
                ry = -ry
            if ry >= image.height:
                ry = max(0, 2 * image.height - ry - 2)
            return image.get_pixel_clamped(rx, ry, channel)

        return image.get_pixel_clamped(x, y, channel)

    def _convolve_channel(self, image: ImageBuffer, output: ImageBuffer, channel: int) -> None:
        """Perform 2D discrete convolution on a single channel."""
        rx, ry = self._kernel.radius_x, self._kernel.radius_y
        kw, kh = self._kernel.width, self._kernel.height

        for y in range(image.height):
            for x in range(image.width):
                acc = 0.0
                for ky in range(kh):
                    dy = ky - ry
                    for kx in range(kw):
                        dx = kx - rx
                        acc += self._sample_pixel(image, x + dx, y + dy, channel) * self._kernel.get(ky, kx)
                if self._clamp_output:
                    acc = min(max(acc, 0.0), 255.0)
                output.set_pixel(x, y, acc, channel)

    def apply(self, image: ImageBuffer) -> ImageBuffer:
        """Apply 2D convolution across all channels of ``image``."""
        output = ImageBuffer(image.width, image.height, image.channels)
        for c in range(image.channels):
            self._convolve_channel(image, output, c)
        return output


class GaussianBlurFilter(ConvolutionFilter):
    """Module 1.1: Gaussian smoothing filter extending ConvolutionFilter."""

    def __init__(
        self,
        kernel_size: int = 5,
        sigma: float = 1.0,
        border_mode: BorderMode = BorderMode.CLAMP,
    ) -> None:
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("Gaussian kernel_size must be a positive odd integer.")
        if sigma <= 0:
            raise ValueError("Gaussian sigma must be positive.")

        self._kernel_size = kernel_size
        self._sigma = float(sigma)
        kernel = self._build_kernel(kernel_size, self._sigma)
        super().__init__(
            kernel=kernel,
            border_mode=border_mode,
            clamp_output=True,
            filter_name=f"GaussianBlur({kernel_size}x{kernel_size}, sigma={self._sigma:.2f})",
        )

    @property
    def sigma(self) -> float:
        return self._sigma

    @staticmethod
    def _build_kernel(size: int, sigma: float) -> Kernel:
        radius = size // 2
        two_sigma_sq = 2.0 * sigma * sigma
        weights: List[List[float]] = []
        for y in range(-radius, radius + 1):
            row: List[float] = []
            for x in range(-radius, radius + 1):
                val = math.exp(-(x * x + y * y) / two_sigma_sq)
                row.append(val)
            weights.append(row)
        return Kernel(weights).normalized()


class BoxBlurFilter(ConvolutionFilter):
    """Module 1.1: Uniform box averaging filter extending ConvolutionFilter."""

    def __init__(
        self,
        kernel_size: int = 3,
        border_mode: BorderMode = BorderMode.CLAMP,
    ) -> None:
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("BoxBlur kernel_size must be a positive odd integer.")
        weights = [[1.0 for _ in range(kernel_size)] for _ in range(kernel_size)]
        kernel = Kernel(weights).normalized()
        super().__init__(
            kernel=kernel,
            border_mode=border_mode,
            clamp_output=True,
            filter_name=f"BoxBlur({kernel_size}x{kernel_size})",
        )


class SharpenFilter(ConvolutionFilter):
    """Module 1.1: 3x3 spatial sharpening filter extending ConvolutionFilter."""

    def __init__(
        self,
        strength: float = 1.0,
        border_mode: BorderMode = BorderMode.CLAMP,
    ) -> None:
        s = float(strength)
        weights = [
            [0.0, -s, 0.0],
            [-s, 1.0 + 4.0 * s, -s],
            [0.0, -s, 0.0],
        ]
        super().__init__(
            kernel=Kernel(weights),
            border_mode=border_mode,
            clamp_output=True,
            filter_name=f"Sharpen(strength={s:.2f})",
        )
