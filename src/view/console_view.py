"""View Layer - Console presentation for image previews and pipeline metrics."""

from __future__ import annotations

from src.controller.processing_controller import (
    ImageProcessingController,
    ProcessingRequest,
    ProcessingResponse,
)
from src.model.image_buffer import ImageBuffer


class ConsoleView:
    """Presentation layer rendering ImageBuffer ASCII previews and execution reports."""

    _ASCII_RAMP = " .:-=+*#%@"

    def __init__(self, controller: ImageProcessingController) -> None:
        self._controller = controller

    def render_ascii(self, image: ImageBuffer, max_width: int = 32) -> str:
        """Render a grayscale representation of ``image`` as ASCII art."""
        gray = image.to_grayscale().clamp(0.0, 255.0)
        step_x = max(1, gray.width // max_width)
        step_y = max(1, gray.height // (max_width // 2))
        lines = []
        ramp_max = len(self._ASCII_RAMP) - 1
        for y in range(0, gray.height, step_y):
            row_chars = []
            for x in range(0, gray.width, step_x):
                val = gray.get_pixel(x, y, 0)
                idx = min(ramp_max, max(0, int((val / 255.0) * ramp_max)))
                row_chars.append(self._ASCII_RAMP[idx])
            lines.append("".join(row_chars))
        return "\n".join(lines)

    def display_response(self, response: ProcessingResponse) -> None:
        print("=" * 64)
        print(f"Preset: {response.preset_name} | Status: {'OK' if response.success else 'ERROR'}")
        print(f"Message: {response.message}")
        if not response.success or response.pipeline_result is None:
            print("=" * 64)
            return

        res = response.pipeline_result
        print(f"Total Duration: {res.total_duration_ms:.2f} ms")
        print("-" * 64)
        print("Stage Metrics:")
        for m in res.stage_metrics:
            print(
                f"  [{m.stage_index}] {m.filter_name:<40} "
                f"{m.duration_ms:6.2f} ms | range=[{m.min_intensity:.1f}, {m.max_intensity:.1f}]"
            )
        if response.logs:
            print("-" * 64)
            print("Decorator Logs:")
            for line in response.logs:
                print(f"  {line}")
        if response.saved_path:
            print(f"Saved output to: {response.saved_path}")

        print("-" * 64)
        print("Output ASCII Preview:")
        print(self.render_ascii(res.output))
        print("=" * 64)

    def run_demo(self) -> None:
        """Run all built-in presets on a synthetic 24x24 sample image."""
        for preset in self._controller.available_presets():
            resp = self._controller.handle_preset_request(
                ProcessingRequest(preset_name=preset, use_sample_if_missing=True)
            )
            self.display_response(resp)

    def run_interactive(self) -> None:
        """Simple interactive console menu."""
        presets = self._controller.available_presets()
        while True:
            print("\n=== OOP Digital Image Processing (MVC) ===")
            for idx, name in enumerate(presets, start=1):
                print(f"  {idx}. Run preset: {name}")
            print("  0. Exit")
            choice = input("Select option: ").strip()
            if choice == "0":
                break
            if not choice.isdigit() or not (1 <= int(choice) <= len(presets)):
                print("Invalid choice.")
                continue
            preset = presets[int(choice) - 1]
            in_path = input("Input image path (Enter for synthetic sample): ").strip() or None
            out_path = input("Output .pgm/.png path (Enter to skip saving): ").strip() or None
            resp = self._controller.handle_preset_request(
                ProcessingRequest(
                    preset_name=preset,
                    input_path=in_path,
                    output_path=out_path,
                    use_sample_if_missing=True,
                )
            )
            self.display_response(resp)
