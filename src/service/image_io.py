"""Service Layer - Image I/O (native PGM/PPM + optional Pillow) and sample generators."""

from __future__ import annotations

from pathlib import Path
from typing import List

from src.model.image_buffer import ImageBuffer


class ImageIOService:
    """Handles loading and saving ``ImageBuffer`` instances from/to disk."""

    @staticmethod
    def load(file_path: str | Path) -> ImageBuffer:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".pgm":
            return ImageIOService._load_pgm_ascii(path)

        try:
            from PIL import Image  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"Loading '{suffix}' requires Pillow, or use '.pgm' ASCII format."
            ) from exc

        with Image.open(path) as img:
            if img.mode == "L":
                w, h = img.size
                raw = list(img.getdata())
                data = [[[float(raw[y * w + x])] for x in range(w)] for y in range(h)]
                return ImageBuffer(w, h, channels=1, data=data)
            rgb = img.convert("RGB")
            w, h = rgb.size
            raw = list(rgb.getdata())
            data = [
                [[float(c) for c in raw[y * w + x]] for x in range(w)] for y in range(h)
            ]
            return ImageBuffer(w, h, channels=3, data=data)

    @staticmethod
    def save(image: ImageBuffer, file_path: str | Path) -> Path:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower()

        if suffix == ".pgm":
            ImageIOService._save_pgm_ascii(image, path)
            return path

        try:
            from PIL import Image  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"Saving '{suffix}' requires Pillow, or use '.pgm' ASCII format."
            ) from exc

        clamped = image.clamp(0.0, 255.0)
        if clamped.channels == 1:
            pixels = [
                int(round(clamped.get_pixel(x, y, 0)))
                for y in range(clamped.height)
                for x in range(clamped.width)
            ]
            pil_img = Image.new("L", (clamped.width, clamped.height))
            pil_img.putdata(pixels)
        else:
            pixels_rgb = [
                tuple(int(round(clamped.get_pixel(x, y, c))) for c in range(3))
                for y in range(clamped.height)
                for x in range(clamped.width)
            ]
            pil_img = Image.new("RGB", (clamped.width, clamped.height))
            pil_img.putdata(pixels_rgb)
        pil_img.save(path)
        return path

    @staticmethod
    def _load_pgm_ascii(path: Path) -> ImageBuffer:
        tokens: List[str] = []
        with path.open("r", encoding="ascii") as f:
            for line in f:
                stripped = line.split("#", 1)[0].strip()
                if stripped:
                    tokens.extend(stripped.split())

        if not tokens or tokens[0] != "P2":
            raise ValueError("Only ASCII PGM (magic 'P2') is supported natively.")
        width, height, max_val = int(tokens[1]), int(tokens[2]), int(tokens[3])
        values = [float(t) * (255.0 / max_val) for t in tokens[4:]]
        if len(values) != width * height:
            raise ValueError("PGM pixel count does not match width * height.")

        data = [[[values[y * width + x]] for x in range(width)] for y in range(height)]
        return ImageBuffer(width, height, channels=1, data=data)

    @staticmethod
    def _save_pgm_ascii(image: ImageBuffer, path: Path) -> None:
        gray = image.to_grayscale().clamp(0.0, 255.0)
        lines = ["P2", f"{gray.width} {gray.height}", "255"]
        for y in range(gray.height):
            row = [str(int(round(gray.get_pixel(x, y, 0)))) for x in range(gray.width)]
            lines.append(" ".join(row))
        path.write_text("\n".join(lines) + "\n", encoding="ascii")

    @staticmethod
    def create_sample_image(width: int = 24, height: int = 24) -> ImageBuffer:
        """Create a synthetic grayscale test image with a bright square and border."""
        buf = ImageBuffer(width, height, channels=1, fill_value=20.0)
        x0, x1 = width // 4, (3 * width) // 4
        y0, y1 = height // 4, (3 * height) // 4
        for y in range(y0, y1):
            for x in range(x0, x1):
                buf.set_pixel(x, y, 230.0, 0)
        # Add a single noisy pixel to demonstrate morphological opening/denoising
        if width > 4 and height > 4:
            buf.set_pixel(2, 2, 255.0, 0)
        return buf
